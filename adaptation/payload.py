"""Payload identification from measured tool velocity."""

import numpy as np
from numba import njit

from model.planar import dyn


@njit(cache=True)
def update(E, F, S, z, hs, q, g, v, C0, k0):
    M, h, J, x, b = dyn(q, g, C0, k0)
    vr = J @ g
    a = q.sum()
    om = g.sum()
    U = np.array([np.cos(a), np.sin(a)])
    du = om * np.array([-U[1], U[0]])
    X = np.empty((2, 2))
    X[:, 0] = -vr
    X[:, 1] = -du
    Y = v - vr
    E += X.T @ X
    F += X.T @ Y
    S += X
    z += Y
    hs[0] += M[0] @ g
    hs[1] += x[0] * vr[1] - x[1] * vr[0]
    hs[2] += U[0] * vr[1] - U[1] * vr[0] + x[0] * du[1] - x[1] * du[0]
    hs[3] += om


@njit(cache=True)
def fit(E, F, S, z, hs, count, mr, scale, mode):
    r0 = 30 / (mr + 30)
    d0 = 0.15 * scale
    e0 = r0 * d0
    reg = np.array([0.0001 / 0.18**2, 0.0001 / 0.12**2])
    AA = E - S.T @ S / count + np.diag(reg)
    bb = F - S.T @ z / count + reg * np.array([r0, e0])
    r = r0
    e = e0
    mx = 2 / 3
    lo = -0.3 * scale
    hi = 0.55 * scale
    if mode == 1:
        cand = np.empty((4, 2))
        cand[0] = np.linalg.solve(AA, bb)
        for j in range(2):
            d = lo if j == 0 else hi
            rr = min(
                max(
                    (bb[0] + d * bb[1])
                    / (AA[0, 0] + 2 * d * AA[0, 1] + d * d * AA[1, 1]),
                    0.0,
                ),
                mx,
            )
            cand[j + 1] = np.array([rr, rr * d])
        cand[3] = np.array(
            [mx, min(max((bb[1] - AA[1, 0] * mx) / AA[1, 1], lo * mx), hi * mx)]
        )
        best = 1e100
        for j in range(4):
            y = cand[j]
            rr, ee = y
            if rr < 0 or rr > mx or ee < lo * rr - 1e-12 or (ee > hi * rr + 1e-12):
                continue
            v = y @ AA @ y - 2 * bb @ y
            if v < best:
                best = v
                r = rr
                e = ee
    elif mode == 2:
        r = min(
            max(
                (bb[0] + d0 * bb[1])
                / (AA[0, 0] + 2 * d0 * AA[0, 1] + d0 * d0 * AA[1, 1]),
                0.0,
            ),
            mx,
        )
        e = r * d0
    d = e / r if r > 1e-08 else 0.0
    mp = mr * r / (1 - r)
    R = 0.15 * scale
    V = (z - S @ np.array([r, e])) / count
    H = (
        hs[0] + mr * r * (hs[1] + d * hs[2] + d * d * hs[3]) + 0.5 * mp * R * R * hs[3]
    ) / count
    return (mp, d, R, V, H, np.linalg.eigvalsh(AA - np.diag(reg))[0])


@njit(cache=True)
def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


@njit(cache=True)
def observe(sums, normals, targets, observation, base_matrix, base_tip, robot_mass):
    q, g = observation[:4], observation[4:8]
    mass, _, jac, x, _ = dyn(q, g, base_matrix, base_tip)
    vx = jac @ g
    angle, omega = q.sum(), g.sum()
    u = np.array([np.cos(angle), np.sin(angle)])
    w = np.array([-u[1], u[0]])
    du, dw = omega * w, -omega * u
    reg = np.empty((3, 4))
    reg[0] = np.array([-vx[0], -du[0], -dw[0], 0.0])
    reg[1] = np.array([-vx[1], -du[1], -dw[1], 0.0])
    # Angular momentum uses inertia about the tool point.
    reg[2] = robot_mass * np.array(
        [
            cross(x, vx),
            cross(u, vx) + cross(x, du),
            cross(w, vx) + cross(x, dw),
            omega / robot_mass,
        ]
    )
    y = np.concatenate((observation[10:12] - vx, np.array([-mass[0] @ g])))
    for j in range(3):
        sums[j, :4] += reg[j]
        sums[j, 4] += y[j]
        normals[j] += np.outer(reg[j], reg[j])
        targets[j] += reg[j] * y[j]


@njit(cache=True)
def identify(sums, normals, targets, count, robot_mass, scale):
    # Eliminate constant COM velocity and angular momentum by centering.
    center = sums[:, :4]
    gram = normals[0] + normals[1] - center[:2].T @ center[:2] / count
    rhs = targets[0] + targets[1] - center[:2].T @ sums[:2, 4] / count
    prior_r = 30.0 / (robot_mass + 30.0)
    prior = np.array([prior_r, prior_r * 0.15 * scale, 0.0])
    ridge = np.array([0.001, 0.002, 0.002])
    estimate = np.linalg.solve(gram[:3, :3] + np.diag(ridge), rhs[:3] + ridge * prior)
    r = min(max(estimate[0], 0.005), 2.0 / 3.0)
    axial = min(max(estimate[1] / r, -0.35 * scale), 0.65 * scale)
    lateral = min(max(estimate[2] / r, -0.35 * scale), 0.35 * scale)
    mass = robot_mass * r / (1 - r)
    fit = np.array([r, r * axial, r * lateral])

    # Variation in wrist speed is required to distinguish inertia from momentum.
    p = center[2]
    moment_cov = normals[2] - np.outer(p, p) / count
    moment_rhs = targets[2] - p * sums[2, 4] / count
    prior_iz = mass * (0.15 * scale) ** 2 / 2
    shift = robot_mass * r * (axial**2 + lateral**2)
    excitation = max(0.0, moment_cov[3, 3])
    # Regularize inertia and propagate poor separation from the kinematic fit.
    j = moment_cov[3, :3]
    uncertainty = np.sqrt(
        max(0.0, j @ np.linalg.solve(gram[:3, :3] + np.diag(ridge), j))
    )
    reg = 0.018 + 0.002 * uncertainty
    verified = count >= 20 and excitation > 3 * reg
    iz = prior_iz
    if verified:
        iz = (moment_rhs[3] - j @ fit - excitation * shift + reg * prior_iz) / (
            excitation + reg
        )
        iz = min(max(iz, mass * (0.025 * scale) ** 2), mass * (0.42 * scale) ** 2)
    return mass, axial, lateral, iz, verified
