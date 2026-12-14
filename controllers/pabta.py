"""Budget-aware torque allocation and its projected-gradient solver."""

import numpy as np
from numba import njit

from model.planar import dyn, motor


@njit(cache=True)
def optimize(eq, target, soft, lo, hi, w, tl, th, warm, iters):
    n = len(tl)
    H = eq.T @ eq + 1e-06 * np.eye(n)
    f = eq.T @ target
    S = soft.T @ (w.reshape((-1, 1)) * soft)
    scale = 1 / np.sqrt(np.maximum(np.diag(H + S), 1e-08))
    L = float(n)
    x = np.minimum(np.maximum(warm, tl), th)
    y = x.copy()
    t = 1.0
    for it in range(iters):
        v = soft @ y
        g = H @ y - f + soft.T @ (w * (v - np.minimum(np.maximum(v, lo), hi)))
        xx = np.minimum(np.maximum(y - scale * scale * g / L, tl), th)
        tt = (1 + np.sqrt(1 + 4 * t * t)) / 2
        if np.dot(y - xx, xx - x) > 0:
            tt = 1.0
        y = xx + (t - 1) / tt * (xx - x) if tt > 1 else xx.copy()
        x = xx
        t = tt
        if it % 25 == 24:
            v = soft @ x
            g = H @ x - f + soft.T @ (w * (v - np.minimum(np.maximum(v, lo), hi)))
            res = np.max(np.abs(x - np.minimum(np.maximum(x - g, tl), th)))
            if res < 1e-06:
                break
    v = soft @ x
    g = H @ x - f + soft.T @ (w * (v - np.minimum(np.maximum(v, lo), hi)))
    res = np.max(np.abs(x - np.minimum(np.maximum(x - g, tl), th)))
    return (x, res)


@njit(cache=True)
def command(
    q, g, x, v, ref, C, k, V, H, stall, nl, ratecap, attcap, method, warm, pen, iters
):
    M, h, J, _, bias = dyn(q, g, C, k)
    a = M[0, 1:] / M[0, 0]
    R = M[1:, 1:] - np.outer(M[1:, 0], a)
    c = h[1:] - a * h[0]
    Ri = np.linalg.inv(R)
    a0 = -Ri @ c
    B = J[:, 1:] - np.outer(J[:, 0], a)
    th0 = -h[0] / M[0, 0] - a @ a0
    th = -a @ Ri * stall
    X = B @ Ri * stall
    X0 = bias - J[:, 0] * h[0] / M[0, 0] + B @ a0
    vdes = ref[2:4] - 20 * (x - ref[:2])
    target = ref[4:6] + 20 * (vdes - v) - X0
    sec = -20 * (g[0] + 60 * np.sin(q[0] / 2)) - th0
    n = len(g) - 1
    lo, hi = motor(g[1:], stall, nl)
    lo /= stall
    hi /= stall
    if method == 7:
        b = vdes - V - J[:, 0] * (H / M[0, 0])
        AA = np.empty((3, n))
        AA[:2] = B
        AA[2] = a
        bb = np.empty(3)
        bb[:2] = b
        bb[2] = H / M[0, 0] + 60 * np.sin(q[0] / 2)
        u = np.linalg.solve(AA.T @ AA + 0.0001 * np.eye(n), AA.T @ bb)
        u = np.minimum(np.maximum(u, -ratecap), ratecap)
        tau = R @ (20 * (u - g[1:])) + c
        return (np.minimum(np.maximum(tau / stall, lo), hi), 0.0)
    wgt = 1.0 if method == 1 else 0.01
    if method in (0, 3, 4, 5, 6):
        proximity = min(1.0, (abs(q[0]) + 0.1 * abs(g[0])) / attcap)
        wgt = 0.01 + 0.99 * proximity**2
    sw = np.sqrt(np.sum(X * X) / (2 * max(1e-12, th @ th))) * wgt
    eq = np.empty((3, n))
    eq[:2] = X
    eq[2] = sw * th
    t = np.empty(3)
    t[:2] = target
    t[2] = sw * sec
    normal = max(0.1, np.sqrt(np.sum(X * X) / n))
    eq /= normal
    t /= normal
    lam = 10.0
    soft = np.empty((n + 1, n))
    low = np.empty(n + 1)
    high = np.empty(n + 1)
    w = np.ones(n + 1) * pen
    soft[0] = th / (lam**2 * attcap)
    low[0] = (-2 * lam * g[0] - lam**2 * (attcap + q[0]) - th0) / (lam**2 * attcap)
    high[0] = (-2 * lam * g[0] + lam**2 * (attcap - q[0]) - th0) / (lam**2 * attcap)
    for j in range(n):
        soft[j + 1] = 0.05 * Ri[j] * stall / ratecap
        low[j + 1] = (-ratecap - g[j + 1] - 0.05 * a0[j]) / ratecap
        high[j + 1] = (ratecap - g[j + 1] - 0.05 * a0[j]) / ratecap
    if method == 6:
        w[:] = 0
    return optimize(eq, t, soft, low, high, w, lo, hi, warm, iters)
