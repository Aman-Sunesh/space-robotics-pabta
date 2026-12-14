"""Planar rigid-body dynamics, robot geometry, and motor envelope."""

import numpy as np
from numba import njit


@njit(cache=True)
def coeff(m, I, w, ee):
    c = m @ w / m.sum()
    a = w - c
    C = a.T @ (m.reshape((-1, 1)) * a)
    for j in range(len(m)):
        i = min(j, len(ee) - 1)
        C[i, i] += I[j]
    return (C, ee - c, c)


@njit(cache=True)
def loaded(m, I, w, ee, mp, d, R):
    n = len(ee)
    mm = np.empty(n + 1)
    ii = np.empty(n + 1)
    ww = np.empty((n + 1, n))
    mm[:n] = m
    mm[n] = mp
    ii[:n] = I
    ii[n] = 0.5 * mp * R * R
    ww[:n] = w
    ww[n] = ee
    ww[n, n - 1] += d
    return coeff(mm, ii, ww, ee)


@njit(cache=True)
def dyn(q, g, C, k):
    a = np.cumsum(q)
    v = np.cumsum(g)
    n = len(q)
    co = np.cos(a)
    si = np.sin(a)
    M = np.zeros((n, n))
    h = np.zeros(n)
    J = np.zeros((2, n))
    x = np.zeros(2)
    bias = np.zeros(2)
    for i in range(n):
        x[0] += k[i] * co[i]
        x[1] += k[i] * si[i]
        bias[0] -= k[i] * co[i] * v[i] ** 2
        bias[1] -= k[i] * si[i] * v[i] ** 2
        for j in range(i + 1):
            J[0, j] -= k[i] * si[i]
            J[1, j] += k[i] * co[i]
        for j in range(n):
            z = C[i, j] * np.cos(a[i] - a[j])
            b = C[i, j] * np.sin(a[i] - a[j]) * v[j] ** 2
            for u in range(i + 1):
                h[u] += b
                for l in range(j + 1):
                    M[u, l] += z
    return (M, h, J, x, bias)


@njit(cache=True)
def motor(u, stall, nl):
    l = np.empty(len(u))
    h = np.empty(len(u))
    for j in range(len(u)):
        if u[j] >= 0:
            l[j] = -stall
            h[j] = stall * max(0.0, 1 - u[j] / nl)
        else:
            l[j] = -stall * max(0.0, 1 + u[j] / nl)
            h[j] = stall
    return (l, h)


def robot(n, scale, ms):
    L = 4.2 / n * scale * (1 + 0.08 * np.cos(np.arange(n) * 2))
    m = np.r_[61.2 * ms, 16.8 * ms * L / L.sum()]
    I = np.r_[26.112 * ms * scale**2, m[1:] * L**2 / 12]
    ee = np.r_[0.8 * scale, L]
    w = np.zeros((n + 1, n + 1))
    for j in range(1, n + 1):
        w[j, :j] = ee[:j]
        w[j, j] = ee[j] / 2
    return (m, I, w, ee)


@njit(cache=True)
def loaded_planar(m, inertia, w, ee, mass, axial, lateral, iz):
    # The extra coordinate rotates with the tool at a fixed quarter turn.
    n = len(ee)
    masses = np.empty(n + 1)
    masses[:n] = m
    masses[n] = mass
    positions = np.zeros((n + 1, n + 1))
    positions[:n, :n] = w
    positions[n, :n] = ee
    positions[n, n - 1] += axial
    positions[n, n] = lateral
    inertias = np.concatenate((inertia, np.array([iz])))
    matrix, tip, center = coeff(
        masses, inertias, positions, np.concatenate((ee, np.zeros(1)))
    )
    return matrix, tip, center


@njit(cache=True)
def dynamics(q, rates, matrix, tip):
    if len(tip) == len(q):
        return dyn(q, rates, matrix, tip)
    mass, bias, jac, x, x_bias = dyn(
        np.concatenate((q, np.array([np.pi / 2]))),
        np.concatenate((rates, np.zeros(1))),
        matrix,
        tip,
    )
    return mass[:4, :4].copy(), bias[:4], jac[:, :4].copy(), x, x_bias
