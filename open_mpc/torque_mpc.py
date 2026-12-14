"""Constrained output MPC on the same estimated 3R plant, using OSQP."""

from time import perf_counter

import numpy as np
import osqp
from scipy import sparse

from model.planar import motor
from simulation.capture import DT, dynamics, terms


class TorqueMPC:
    """Rebuild a condensed local prediction at each 20 ms control update."""

    def __init__(self, horizon, attitude_weight, *, statuses=None):
        self.n = horizon
        self.attitude_weight = attitude_weight
        self.dim = 3 * horizon
        rows, cols = np.indices((horizon, horizon))
        after = rows - cols
        self.integral = DT * (after >= 0)
        self.double_integral = DT**2 * np.where(after >= 0, after + 0.5, 0.0)
        self.times = DT * np.arange(1, horizon + 1)[:, None]
        self.eye = np.eye(self.dim)
        self.slacks = np.repeat(np.eye(3), self.dim, axis=0)
        self.solver = None
        self.previous = np.zeros(3)
        self.last = None
        self.diagnostics = []
        self.statuses = statuses

    @staticmethod
    def reference(refs, index, count):
        ends = index + np.arange(1, count + 1)
        segment = refs[np.minimum(ends, len(refs) - 1)].copy()
        extra = np.maximum(ends - len(refs) + 1, 0) * DT
        segment[:, :2] += (
            extra[:, None] * segment[:, 2:4]
            + 0.5 * extra[:, None] ** 2 * segment[:, 4:]
        )
        segment[:, 2:4] += extra[:, None] * segment[:, 4:]
        return (
            np.c_[segment[:, :2], np.zeros(count)],
            np.c_[segment[:, 2:4], np.zeros(count)],
        )

    def problem(self, q, g, x, v, refs, index, C, k, limits):
        stall, no_load, rate, att = limits
        M, h, J, _, jdot = dynamics(q, g, C, k)
        a, R, c = terms(M, h)
        inverse = np.linalg.inv(R)
        drift = -inverse @ c
        B = J[:, 1:] - np.outer(J[:, 0], a)
        map_y = np.vstack((B, -a))
        bias = np.r_[jdot - J[:, 0] * h[0] / M[0, 0], -h[0] / M[0, 0]] + map_y @ drift
        motor_map = inverse * stall
        to_output = map_y @ motor_map
        position_map = np.kron(self.double_integral, to_output)
        velocity_map = np.kron(self.integral, to_output)
        rate_map = np.kron(self.integral, motor_map)
        accel_map = np.kron(np.eye(self.n), motor_map)
        rate_initial = (g[None, 1:] + self.times * drift).ravel()
        accel_initial = np.tile(drift, self.n)
        p, vref = self.reference(refs, index, self.n)
        offset_pos = (
            np.r_[x, q[0]]
            + self.times * np.r_[v, g[0]]
            + 0.5 * self.times**2 * bias
            - p
        )
        offset_vel = np.r_[v, g[0]] + self.times * bias - vref
        weights_p = np.tile(
            [1 / 0.002, 1 / 0.002, np.sqrt(self.attitude_weight) / att], self.n
        )
        weights_v = np.tile(
            [1 / 0.04, 1 / 0.04, np.sqrt(self.attitude_weight) / 0.12], self.n
        )
        # Terminal tracking cost is the same cost with a multiplier.
        weights_p[-3:] *= np.sqrt(2)
        A = np.vstack(
            (position_map * weights_p[:, None], velocity_map * weights_v[:, None])
        )
        d = np.r_[offset_pos.ravel() * weights_p, offset_vel.ravel() * weights_v]
        increment = self.eye.copy()
        increment[3:, :-3] -= self.eye[:-3, :-3]
        last = np.zeros(self.dim)
        last[:3] = self.previous
        hess = np.zeros((self.dim + 3, self.dim + 3))
        hess[: self.dim, : self.dim] = (
            A.T @ A + 0.018 * self.eye + 0.025 * (increment.T @ increment)
        )
        hess[self.dim :, self.dim :] = np.diag([120.0, 100.0, 25.0])
        linear = np.r_[A.T @ d - 0.025 * (increment.T @ last), [10.0, 10.0, 4.0]]
        zeros = np.zeros((self.dim, 3))
        prior_rate_map = np.vstack((np.zeros((3, self.dim)), rate_map[:-3]))
        prior_rate = np.r_[g[1:], rate_initial[:-3]]
        speed_scaled_torque = self.eye + prior_rate_map / no_load
        lo, hi = motor(g[1:], stall, no_load)
        torque_lo, torque_hi = np.full(self.dim, -1.0), np.ones(self.dim)
        torque_lo[:3], torque_hi[:3] = lo / stall, hi / stall
        angle_map = position_map[2::3]
        angle_zero = (
            q[0] + self.times[:, 0] * g[0] + 0.5 * self.times[:, 0] ** 2 * bias[2]
        )
        speed_slack = np.tile([1.0, 0.0, 0.0], (self.dim, 1))
        angle_slack = np.tile([0.0, 1.0, 0.0], (self.n, 1))
        accel_slack = np.tile([0.0, 0.0, 1.0], (self.dim, 1))
        # Predicted state limits can relax after the contact or a noisy observation.
        # The finite motor bounds are never relaxed in the QP.
        constraints = np.vstack(
            (
                np.c_[self.eye, zeros],
                np.c_[speed_scaled_torque, zeros],
                np.c_[rate_map / rate, -speed_slack],
                np.c_[-rate_map / rate, -speed_slack],
                np.c_[angle_map / att, -angle_slack],
                np.c_[-angle_map / att, -angle_slack],
                np.c_[accel_map / 4, -accel_slack],
                np.c_[-accel_map / 4, -accel_slack],
                np.c_[np.zeros((3, self.dim)), np.eye(3)],
            )
        )
        uppers = np.r_[
            torque_hi,
            1 - prior_rate / no_load,
            0.98 - rate_initial / rate,
            0.98 + rate_initial / rate,
            0.98 - angle_zero / att,
            0.98 + angle_zero / att,
            0.95 - accel_initial / 4,
            0.95 + accel_initial / 4,
            np.full(3, np.inf),
        ]
        lowers = np.r_[
            torque_lo,
            -1 - prior_rate / no_load,
            np.full(4 * self.dim + 2 * self.n, -np.inf),
            np.zeros(3),
        ]
        return hess, linear, constraints, lowers, uppers, lo, hi, R, c

    def __call__(self, q, g, x, v, refs, index, C, k, limits):
        then = perf_counter()
        H, f, A, lo, hi, lo_tau, hi_tau, R, c = self.problem(
            q, g, x, v, refs, index, C, k, limits
        )
        if self.solver is None:
            # Use fixed sparsity including coefficients that can be zero at rest.
            row, col = np.triu_indices(H.shape[0])
            order = np.lexsort((row, col))
            self.triu = row[order], col[order]
            P = sparse.csc_matrix((H[self.triu], self.triu), shape=H.shape)
            data = A.ravel(order="F")
            indices = np.tile(np.arange(A.shape[0]), A.shape[1])
            indptr = np.arange(A.shape[1] + 1) * A.shape[0]
            mat = sparse.csc_matrix((data, indices, indptr), shape=A.shape)
            self.solver = osqp.OSQP()
            self.solver.setup(
                P=P,
                q=f,
                A=mat,
                l=lo,
                u=hi,
                verbose=False,
                max_iter=800,
                eps_abs=2e-4,
                eps_rel=2e-4,
                check_termination=15,
                polishing=False,
                warm_starting=True,
                adaptive_rho_interval=30,
            )
        else:
            self.solver.update(Px=H[self.triu], Ax=A.ravel(order="F"), q=f, l=lo, u=hi)
        if self.last is not None:
            warm = np.r_[self.last[3 : self.dim], self.last[self.dim - 3 :]]
            self.solver.warm_start(x=warm)
        sol = self.solver.solve(raise_error=False)
        status = sol.info.status
        violation = np.inf
        if status.startswith("solved") and np.isfinite(sol.x).all():
            mapped = A @ sol.x
            violation = max(float(np.max(mapped - hi)), float(np.max(lo - mapped)), 0.0)
        fallback = violation > 5e-3
        if fallback:
            # Estimated finite-acceleration rate damping if the optimizer fails.
            tau = R @ np.clip(-g[1:] / 0.08, -4.0, 4.0) + c
            self.last = None
            self.solver.warm_start(x=np.zeros(self.dim + 3), y=np.zeros(A.shape[0]))
        else:
            tau = limits[0] * sol.x[:3]
            self.last = sol.x.copy()
        tau = np.clip(tau, lo_tau, hi_tau)
        self.previous = tau / limits[0]
        self.diagnostics.append(
            (index, (perf_counter() - then) * 1e3, sol.info.iter, violation, fallback)
        )
        if self.statuses is not None:
            self.statuses.append(sol.info.status_val)
        return tau
