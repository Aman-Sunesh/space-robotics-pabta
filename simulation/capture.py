"""Simulate a free-floating arm through rigid attachment."""

import os
from pathlib import Path
from time import perf_counter

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ.setdefault(
    "NUMBA_CACHE_DIR", str(Path(__file__).resolve().parents[1] / ".numba_cache")
)

import numpy as np
from numba import njit

from adaptation.payload import fit, identify, observe, update
from controllers import xu as xu_model
from controllers.constraints import solve_qp
from controllers.pabta import command, optimize
from model import planar
from model.planar import dynamics, loaded_planar

DT = 0.02
ROBOT = planar.robot(3, 1.0, 1.0)
CAPTURE_ROBOT = (
    np.array([61.2, 6.3, 5.4, 5.1]),
    np.array([26.112, 1.029, 0.882, 0.833]),
    np.array(
        [[0.0, 0, 0, 0], [0.8, 0.7, 0, 0], [0.8, 1.4, 0.7, 0], [0.8, 1.4, 1.4, 0.7]]
    ),
    np.array([0.8, 1.4, 1.4, 1.4]),
)
OUT_DATA = Path(__file__).resolve().parents[1] / "data"


@njit(cache=True)
def plant(z, matrix, tip, H):
    q, u = z[:4], z[4:]
    g = np.concatenate((np.zeros(1), u))
    M, _, _, _, _ = dynamics(q, g, matrix, tip)
    g[0] = (H - M[0, 1:] @ u) / M[0, 0]
    M, h, J, x, bias = dynamics(q, g, matrix, tip)
    return g, M, h, J, x, bias


@njit(cache=True)
def terms(M, h):
    a = M[0, 1:] / M[0, 0]
    return a, M[1:, 1:] - np.outer(M[1:, 0], a), h[1:] - a * h[0]


@njit(cache=True)
def rhs(z, command, matrix, tip, H, stall, no_load):
    g, M, h, _, _, _ = plant(z, matrix, tip, H)
    _, R, c = terms(M, h)
    low, high = planar.motor(g[1:], stall, no_load)
    applied = np.minimum(np.maximum(command, low), high)
    accel = np.linalg.solve(R, applied - c)
    return np.concatenate((g, accel)), applied, low, high


@njit(cache=True)
def integrate(z, command, matrix, tip, H, stall, no_load, sub):
    dt = DT / sub
    history = np.empty((4 * sub, 13))
    work = 0.0
    for i in range(sub):
        rr = z.copy()
        total = np.zeros(7)
        for stage in range(4):
            d, applied, low, high = rhs(rr, command, matrix, tip, H, stall, no_load)
            history[4 * i + stage] = np.concatenate(
                (
                    rr[:1],
                    rr[4:],
                    d[4:],
                    applied,
                    np.maximum(low - applied, applied - high),
                )
            )
            k = 1 if stage == 0 or stage == 3 else 2
            work += dt * k / 6 * (applied @ rr[4:])
            total += k * d
            rr = z + dt * (0.5 if stage < 2 else 1.0) * d
        z = z + dt * total / 6
    return z, work, history


def body(robot, q, g, V, payload=None):
    m, I, w, ee = robot
    angles = np.cumsum(q)
    rates = np.cumsum(g)
    U = np.c_[np.cos(angles), np.sin(angles)]
    S = np.c_[-U[:, 1], U[:, 0]]
    r = w @ U
    v = w @ (rates[:, None] * S)
    if payload:
        mp, d, y, iz = payload
        r = np.vstack((r, ee @ U + d * U[-1] + y * S[-1]))
        v = np.vstack(
            (v, ee @ (rates[:, None] * S) + rates[-1] * (d * S[-1] - y * U[-1]))
        )
        m, I, rates = np.r_[m, mp], np.r_[I, iz], np.r_[rates, rates[-1]]
    r = r - m @ r / m.sum()
    v = v - m @ v / m.sum()
    P = m @ (v + V)
    H = m @ (r[:, 0] * v[:, 1] - r[:, 1] * v[:, 0]) + I @ rates
    E = 0.5 * (m @ np.sum((v + V) ** 2, axis=1) + I @ (rates * rates))
    return P, H, E


def load_model(robot, p):
    mass, dx, dy, iz = p
    if dy == 0.0:
        return planar.loaded(*robot, mass, dx, np.sqrt(2 * iz / mass))
    return loaded_planar(*robot, mass, dx, dy, iz)


def initial(robot, q, u, V, payload=None, world=None):
    if payload:
        C, k, centre = load_model(robot, payload)
    else:
        C, k, centre = planar.coeff(*robot)
    z = np.r_[q, u]
    g = np.r_[0.0, u]
    M, _, _, x, _ = dynamics(q, g, C, k)
    H = M[0] @ g
    U = np.c_[np.cos(np.cumsum(q)), np.sin(np.cumsum(q))]
    origin = centre[:4] @ U if world is None else world - x
    if world is None and len(centre) > 4:
        origin += centre[4] * np.array([-U[-1, 1], U[-1, 0]])
    return z, C, k, H, V, origin, payload


def impact(robot, current, payload, speed, time):
    z, C, k, H, V, origin, _ = current
    q = z[:4]
    mp, dx, dy, iz = payload
    mr = robot[0].sum()
    g, M, _, J, x, _ = plant(z, C, k, H)
    U = np.array([np.cos(q.sum()), np.sin(q.sum())])
    S = np.array([-U[1], U[0]])
    arm = dx * U + dy * S
    arm_perp = dx * S - dy * U
    velocity = V + J @ g + g.sum() * arm_perp - speed * U
    masses = np.zeros((9, 9))
    masses[:2, :2] = mr * np.eye(2)
    masses[2:6, 2:6] = M
    masses[6:8, 6:8] = mp * np.eye(2)
    masses[8, 8] = iz
    constraint = np.zeros((3, 9))
    constraint[:2, :2] = np.eye(2)
    constraint[:2, 2:6] = J
    constraint[:2, 6:8] = -np.eye(2)
    constraint[:2, 8] = arm_perp
    constraint[2, 2:6] = 1.0
    constraint[2, 8] = -1.0
    before = np.r_[V, g, velocity, g.sum()]
    response = np.linalg.solve(masses, constraint.T)
    impulse = -np.linalg.solve(constraint @ response, constraint @ before)
    after = before + response @ impulse
    Vnew = (mr * after[:2] + mp * after[6:8]) / (mr + mp)
    Cnew, knew, _ = load_model(robot, payload)
    gnew = after[2:6]
    znew = np.r_[q, gnew[1:]]
    Mnew, _, Jnew, xnew, _ = dynamics(q, gnew, Cnew, knew)
    Hnew = Mnew[0] @ gnew
    shift = mp / (mr + mp) * (x + arm)
    new_origin = origin + (V - Vnew) * time + shift
    rel = velocity - V
    Hbefore = (
        H
        + iz * g.sum()
        + mr * mp / (mr + mp) * np.cross(np.r_[x + arm, 0], np.r_[rel, 0])[2]
    )
    _, _, Enew = body(robot, q, gnew, Vnew, payload)
    records = dict(
        speed_m_s=speed,
        linear_residual=float(
            np.linalg.norm((mr + mp) * Vnew - mr * V - mp * velocity)
        ),
        angular_residual=float(abs(Hnew - Hbefore)),
        contact_residual=float(np.linalg.norm(constraint @ after)),
        position_residual=float(np.linalg.norm(xnew + shift - x)),
        velocity_jump=float(np.linalg.norm(Vnew + Jnew @ gnew - V - J @ g)),
        position_world=(x + origin + V * time).tolist(),
        impulse=impulse.tolist(),
        impact_loss=float(0.5 * (before @ masses @ before - after @ masses @ after)),
        impact_energy_residual=float(abs(Enew - 0.5 * after @ masses @ after)),
    )
    return (znew, Cnew, knew, Hnew, Vnew, new_origin, payload), records


class Xu:
    def __init__(self, C, k):
        self.C, self.k = C, k
        self.ad = np.r_[xu_model.pack(C), 0.0]
        self.ak = np.r_[k, 0.0, 0.0]
        self.cov = 100 * np.eye(6)
        self.first = True

    def solve(self, q, g, x, v, ref, stall, nl, cap, rls):
        ad, ak = self.ad, self.ak
        Yd, Yk = xu_model.regress(q, g)
        if self.first:
            ad[-1] = Yd[:-1] @ ad[:-1]
            ak[-2:] = v - Yk[:, :4] @ ak[:4]
            self.first = False
        M, h, J, _, _ = planar.dyn(q, g, xu_model.unpack(ad), ak[:4])
        hm = M[0, 1:]
        vdes = ref[2:4] - 20 * (x - ref[:2])
        if hm @ hm > 1e-16:
            uatt = hm * (ad[-1] + M[0, 0] * 60 * np.sin(q[0] / 2)) / (hm @ hm)
            T = np.eye(3) - np.outer(hm, hm) / (hm @ hm)
            cmd = uatt + T @ np.linalg.pinv(J[:, 1:] @ T, rcond=1e-10) @ (
                vdes - ak[-2:] - J[:, 1:] @ uatt
            )
        else:
            cmd = np.linalg.pinv(J[:, 1:], rcond=1e-10) @ (vdes - ak[-2:])
        if np.linalg.eigvalsh(M)[0] <= 1e-6:
            M, h, _, _, _ = planar.dyn(q, g, self.C, self.k)
        _, R, c = terms(M, h)
        tau = R @ (20 * (np.clip(cmd, -cap, cap) - g[1:])) + c
        lo, hi = planar.motor(g[1:], stall, nl)
        self.ad = xu_model.grad_exact(ad, Yd[None, :], np.zeros(1), xu_model.GD, DT)
        if rls:
            L = self.cov @ Yk.T @ np.linalg.inv(Yk @ self.cov @ Yk.T + 1e-8 * np.eye(2))
            self.ak = ak + L @ (v - Yk @ ak)
            D = np.eye(6) - L @ Yk
            self.cov = D @ self.cov @ D.T + 1e-8 * L @ L.T
        else:
            self.ak = xu_model.grad_exact(ak, Yk, v, xu_model.GK, DT)
        return np.clip(tau, lo, hi)


def allocator(
    q,
    g,
    x,
    v,
    ref,
    C,
    k,
    stall,
    nl,
    rate,
    att,
    warm,
    iters,
    beta,
    att_pen,
    speed_pen,
    augmented=False,
):
    # The penalty weights and attitude multiplier define the ablations.
    M, h, J, _, bias = dynamics(q, g, C, k) if augmented else planar.dyn(q, g, C, k)
    a, R, c = terms(M, h)
    Ri = np.linalg.inv(R)
    a0 = -Ri @ c
    B = J[:, 1:] - np.outer(J[:, 0], a)
    th0 = -h[0] / M[0, 0] - a @ a0
    th = -a @ Ri * stall
    X = B @ Ri * stall
    X0 = bias - J[:, 0] * h[0] / M[0, 0] + B @ a0
    target = ref[4:] + 20 * (ref[2:4] - 20 * (x - ref[:2]) - v) - X0
    sec = -20 * (g[0] + 60 * np.sin(q[0] / 2)) - th0
    wgt = (
        0.01 + 0.99 * min(1.0, (abs(q[0]) + 0.1 * abs(g[0])) / att) ** 2
        if beta is None
        else beta
    )
    sw = np.sqrt(np.sum(X * X) / (2 * max(1e-12, th @ th))) * wgt
    normal = max(0.1, np.sqrt(np.sum(X * X) / 3))
    eq = np.vstack((X, sw * th)) / normal
    soft = np.vstack((th / (100 * att), 0.05 * Ri * stall / rate))
    lo = np.r_[
        (-20 * g[0] - 100 * (att + q[0]) - th0) / (100 * att),
        (-rate - g[1:] - 0.05 * a0) / rate,
    ]
    hi = np.r_[
        (-20 * g[0] + 100 * (att - q[0]) - th0) / (100 * att),
        (rate - g[1:] - 0.05 * a0) / rate,
    ]
    low, high = planar.motor(g[1:], stall, nl)
    p = np.r_[att_pen, np.full(3, speed_pen)]
    return optimize(
        eq,
        np.r_[target, sw * sec] / normal,
        soft,
        lo,
        hi,
        p,
        low / stall,
        high / stall,
        warm,
        iters,
    )


def oracle(q, g, x, v, ref, C, k):
    M, h, J, _, bias = dynamics(q, g, C, k)
    a, R, c = terms(M, h)
    target = ref[4:] + 25 * (ref[:2] - x) + 10 * (ref[2:4] - v)
    alpha = -25 * q[0] - 10 * g[0]
    A = np.vstack((J[:, 1:] - np.outer(J[:, 0], a), -a))
    b = np.r_[target - bias + J[:, 0] * h[0] / M[0, 0], alpha + h[0] / M[0, 0]]
    acc = np.linalg.lstsq(A, b, rcond=1e-7)[0]
    return R @ acc + c


def computed_torque(q, g, x, v, ref, C, k, rate, beta, damping):
    """Damped task acceleration inverse followed by inverse dynamics."""
    M, h, J, _, bias = dynamics(q, g, C, k)
    a, R, c = terms(M, h)
    target = ref[4:] + 20 * (ref[2:4] - 20 * (x - ref[:2]) - v)
    alpha = -20 * (g[0] + 60 * np.sin(q[0] / 2))
    B = J[:, 1:] - np.outer(J[:, 0], a)
    weight = beta * np.linalg.norm(B) / max(np.sqrt(2) * np.linalg.norm(a), 1e-8)
    task = np.vstack((B, -weight * a))
    bias_without_torque = h[0] / M[0, 0]
    command = np.r_[
        target - bias + J[:, 0] * bias_without_torque,
        weight * (alpha + bias_without_torque),
    ]
    scale = max(np.linalg.norm(B) / np.sqrt(3), 1e-8)
    acc = np.linalg.solve(
        task.T @ task + (damping * scale) ** 2 * np.eye(3), task.T @ command
    )
    # Clip the requested 50 ms rate prediction. The true plant can still exceed it.
    acc = np.clip(acc, (-rate - g[1:]) / 0.05, (rate - g[1:]) / 0.05)
    return R @ acc + c


COLS = (
    "t",
    "rx",
    "ry",
    "x",
    "y",
    "theta",
    "q1",
    "q2",
    "q3",
    "u1",
    "u2",
    "u3",
    "a1",
    "a2",
    "a3",
    "tau1",
    "tau2",
    "tau3",
    "lo1",
    "lo2",
    "lo3",
    "hi1",
    "hi2",
    "hi3",
    "mp",
    "dx",
    "dy",
    "iz",
    "stage_att",
    "stage_speed",
    "stage_accel",
    "stage_motor_excess",
    "P_res",
    "H_res",
    "E_res",
    "residual",
)


def simulate(
    robot,
    scenario,
    tc=None,
    contact=0.01,
    method="PABTA",
    iters=4000,
    sub=8,
    limits=(54.2460596133, 8.0, 0.25, 1.0),
    noise=0.0,
    seed=3001,
    beta=None,
    att_pen=100.0,
    speed_pen=100.0,
    delay=False,
    rate_target=None,
    accel_filter=None,
    damping=0.03,
    stepper=None,
    fixed_commands=None,
    save_commands=None,
    torque_policy=None,
    control_timings=None,
    observation_error=None,
    reset_rls_at_capture=False,
    command_hook=None,
    stage_log=None,
    diagnostic_model=False,
):
    current, t, refs, payload = scenario
    stall, nl, rate, att_deg = limits
    att = np.deg2rad(att_deg)
    rate_target = rate if rate_target is None else rate_target
    base, base_tip, _ = planar.coeff(*robot)
    xu = Xu(base, base_tip)
    rng = np.random.default_rng(seed)
    sigma = (
        noise
        * np.r_[
            np.full(4, np.deg2rad(0.05)),
            0.002,
            np.full(3, 0.005),
            0.0005,
            0.0005,
            0.005,
            0.005,
        ]
    )
    errors = (
        rng.normal(size=(len(t), 12)) * sigma
        if observation_error is None
        else observation_error
    )
    E, F, S, zfit, hs = (
        np.zeros((2, 2)),
        np.zeros(2),
        np.zeros((2, 2)),
        np.zeros(2),
        np.zeros(4),
    )
    sums, normals, targets = np.zeros((3, 5)), np.zeros((3, 4, 4)), np.zeros((3, 4))
    count, warm, work = 0, np.zeros(3), 0.0
    p0 = h0 = e0 = last_command = previous = None
    capture = {}
    rows = []
    part = "Xu" if tc is not None else method
    for i, (time, ref) in enumerate(zip(t, refs)):
        if tc is not None and np.isclose(time, tc, rtol=0, atol=DT / 10):
            current, capture = impact(robot, current, payload, contact, time)
            part = method
            previous = None
            p0 = None
            if reset_rls_at_capture and part == "Xu + RLS":
                xu.cov = 100 * np.eye(6)
        z, C, k, H, V, origin, actual = current
        q = z[:4]
        g, M, _, J, x, _ = plant(z, C, k, H)
        x = x + origin + V * time
        v = V + J @ g
        P, Hbody, energy = body(robot, q, g, V, actual)
        if p0 is None:
            p0, h0, e0, work = P, H, energy, 0.0
        obs = np.r_[q, g, x, v] + errors[i]
        orig_obs = obs.copy()
        if delay and previous is not None:
            obs = previous
        previous = orig_obs
        nq, ng, nx, nv = obs[:4], obs[4:8], obs[8:10], obs[10:12]
        estimate = np.full(4, np.nan)
        residual = np.nan
        control_start = (
            perf_counter()
            if control_timings is not None or command_hook is not None
            else None
        )
        if i == len(t) - 1:
            tau = last_command
            estimate = rows[-1][24:28]
        elif part in ("Xu", "Xu + RLS"):
            tau = xu.solve(nq, ng, nx, nv, ref, stall, nl, rate, part == "Xu + RLS")
        elif part == "Exact witness":
            tau = oracle(q, g, x, v, ref, C, k)
        else:
            update(E, F, S, zfit, hs, nq, ng, nv, base, base_tip)
            count += 1
            fit_mode = 0 if part == "Fixed payload" else 1
            mp, dx, rad, Vh, Hh, _ = fit(
                E, F, S, zfit, hs, count, robot[0].sum(), 1.0, fit_mode
            )
            dy, iz = 0.0, 0.5 * mp * rad**2
            extended = part in ("Planar COM", "Planar COM + inertia")
            if extended:
                observe(sums, normals, targets, obs, base, base_tip, robot[0].sum())
                mp, dx, dy, identified, _ = identify(
                    sums, normals, targets, count, robot[0].sum(), 1.0
                )
                iz = identified if part == "Planar COM + inertia" else 0.5 * mp * rad**2
            estimate = np.array([mp, dx, dy, iz])
            if part == "Exact payload":
                Ch, kh, Vh, Hh = C, k, V, H
                estimate = np.array(actual)
            else:
                Ch, kh, _ = load_model(robot, estimate)
                if diagnostic_model:
                    Ch, kh = C, k
            if torque_policy is not None:
                tau = torque_policy(
                    nq, ng, nx, nv, refs, i, Ch, kh, (stall, nl, rate_target, att)
                )
            elif part == "Computed torque":
                tau = computed_torque(
                    nq, ng, nx, nv, ref, Ch, kh, rate_target, beta, damping
                )
            elif beta is None and att_pen == speed_pen == 100.0 and len(kh) == 4:
                warm, residual = command(
                    nq,
                    ng,
                    nx,
                    nv,
                    ref,
                    Ch,
                    kh,
                    Vh,
                    Hh,
                    stall,
                    nl,
                    rate_target,
                    att,
                    3,
                    warm,
                    100.0,
                    iters,
                )
                tau = warm * stall
            else:
                warm, residual = allocator(
                    nq,
                    ng,
                    nx,
                    nv,
                    ref,
                    Ch,
                    kh,
                    stall,
                    nl,
                    rate_target,
                    att,
                    warm,
                    iters,
                    beta,
                    att_pen,
                    speed_pen,
                    len(kh) > 4,
                )
                tau = warm * stall
            if accel_filter is not None:
                Mh, hh, _, _, _ = dynamics(nq, ng, Ch, kh)
                _, Rh, ch = terms(Mh, hh)
                inv = np.linalg.inv(Rh)
                offset = -inv @ ch
                low, high = planar.motor(ng[1:], stall, nl)
                projected, feasible = solve_qp(
                    np.eye(3),
                    tau,
                    np.vstack((np.eye(3), -np.eye(3), inv, -inv)),
                    np.r_[high, -low, accel_filter - offset, accel_filter + offset],
                )
                if feasible:
                    tau = projected
        if control_start is not None and i < len(t) - 1:
            elapsed = (perf_counter() - control_start) * 1000.0
            if control_timings is not None:
                control_timings.append((time, elapsed))
            if command_hook is not None:
                tau = command_hook(i, time, obs, tau, elapsed)
        if fixed_commands is not None and i < len(t) - 1:
            tau = fixed_commands[i]
        if save_commands is not None and i < len(t) - 1:
            save_commands.append(tau.copy())
        dz, ap, lo, hi = rhs(z, tau, C, k, H, stall, nl)
        stage = np.r_[
            abs(q[0]),
            np.abs(g[1:]).max(),
            np.abs(dz[4:]).max(),
            np.maximum(lo - ap, ap - hi).max(),
        ]
        rk = None
        if i < len(t) - 1:
            integrate_step = integrate if stepper is None else stepper
            next_z, dwork, rk = integrate_step(z, tau, C, k, H, stall, nl, sub)
            stage = np.maximum(
                stage,
                np.r_[
                    np.abs(rk[:, 0]).max(),
                    np.abs(rk[:, 1:4]).max(),
                    np.abs(rk[:, 4:7]).max(),
                    rk[:, 10:].max(),
                ],
            )
            current = next_z, C, k, H, V, origin, actual
        if stage_log is not None:
            stage_log(i, time, g[1:], ap, rk)
        rows.append(
            np.r_[
                time,
                ref[:2],
                x,
                np.rad2deg(q[0]),
                q[1:],
                g[1:],
                dz[4:],
                ap,
                lo,
                hi,
                estimate,
                np.rad2deg(stage[0]),
                stage[1:],
                np.linalg.norm(P - p0),
                abs(Hbody - h0),
                abs(energy - e0 - work),
                residual,
            ]
        )
        if i < len(t) - 1:
            work += dwork
            last_command = tau
    return np.asarray(rows), capture


def circle_capture(mass=10.0, end=15.0, period=6.0, radius=0.02):
    t = DT * np.arange(round(end / DT) + 1)
    w = 2 * np.pi / period
    p = w * t
    xy = np.c_[np.cos(p), np.sin(p)]
    refs = np.hstack(
        (
            [3.7, 0.2] + radius * xy,
            radius * w * np.c_[-xy[:, 1], xy[:, 0]],
            -radius * w * w * xy,
        )
    )
    q = np.r_[0.0, np.array([0.75, -1.15, 0.75]) + 0.18 * np.cos(np.arange(3) * 1.7)]
    u = 0.012 * np.sin(np.arange(3))
    current = initial(CAPTURE_ROBOT, q, u, np.zeros(2), world=refs[0, :2])
    z, C, k, H, V, origin, actual = current
    g, _, _, J, _, _ = plant(z, C, k, H)
    current = z, C, k, H, refs[0, 2:4] - J @ g, origin, actual
    return current, t, refs, (mass, 0.25, 0.0, 0.5 * mass * 0.15**2)


def metrics(a, limits, tc=0.0):
    d = a[a[:, 0] >= tc - 1e-9]
    error = 1000 * np.linalg.norm(d[:, 1:3] - d[:, 3:5], axis=1)
    rms = np.sqrt(np.trapezoid(error**2, dx=DT) / (d[-1, 0] - d[0, 0]))
    att, speed, accel, torque = np.max(d[:, 28:32], axis=0)
    peak_torque = np.abs(d[:, 15:18]).max()
    passed = (
        rms <= 2
        and error[-1] <= 2
        and att <= limits[3]
        and speed <= limits[2]
        and torque <= 1e-9
    )
    return dict(
        rms=rms,
        final=error[-1],
        peak_error=error.max(),
        attitude=att,
        speed=speed,
        accel=accel,
        torque=peak_torque,
        motor_excess=torque,
        torque_ok=torque <= 1e-9,
        speed_ok=speed <= limits[2],
        attitude_ok=att <= limits[3],
        accel_ok=accel <= 4,
        original_pass=passed,
        full_pass=passed and accel <= 4,
        P_res=a[:, 32].max(),
        H_res=a[:, 33].max(),
        energy_res=a[:, 34].max(),
        solver_res=np.nanmax(d[:, 35]) if np.isfinite(d[:, 35]).any() else np.nan,
    )
