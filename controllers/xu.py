"""Regressors and adaptation updates for the Xu torque adapters."""

import numpy as np

PAIR = np.array([[0, 1], [1, 2], [1, 3], [2, 3], [0, 2], [0, 3]])
GD = np.array([30, 30, 10, 10, 10, 10, 10, 10, 10, 10, 1.0])
GK = np.array([20, 20, 20, 20, 2, 2.0])


def pack(C):
    return np.r_[[C[i, j] for i, j in PAIR], np.cumsum(np.diag(C)[::-1])[::-1]]


def unpack(a):
    C = np.diag(np.r_[a[6:9] - a[7:10], a[9]])
    for k, (i, j) in enumerate(PAIR):
        C[i, j] = C[j, i] = a[k]
    return C


def regress(q, g):
    a = np.cumsum(q)
    w = np.cumsum(g)
    Yd = np.r_[[np.cos(a[i] - a[j]) * (w[i] + w[j]) for i, j in PAIR], g, -1.0]
    Yk = np.column_stack((np.vstack((-np.sin(a) * w, np.cos(a) * w)), np.eye(2)))
    return (Yd, Yk)


def grad_exact(a, Y, y, G, dt):
    # exact zero-order-hold gradient flow with fixed measured regressors
    L = Y * np.sqrt(G)
    v, U = np.linalg.eigh(L @ L.T)
    f = np.where(v > 1e-12, -np.expm1(-dt * v) / np.maximum(v, 1e-12), dt)
    return a - G * (Y.T @ (U @ (f * (U.T @ (Y @ a - y)))))
