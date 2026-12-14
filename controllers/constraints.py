"""Active-set solver for bounded torque projections."""

import numpy as np
from numba import njit


@njit(cache=True)
def solve_qp(hessian, target, bounds, upper):
    """Enumerate independent active sets for a strictly convex 3-variable QP."""
    unconstrained = np.linalg.solve(hessian, target)
    violation = bounds @ unconstrained - upper
    if violation.max() <= 1e-8:
        return unconstrained, True

    # A fast active-set pass handles the usual case of a few binding limits.
    inverse = np.linalg.inv(hessian)
    mapped = bounds @ inverse
    gram = mapped @ bounds.T
    active = np.empty(3, dtype=np.int64)
    size = 0
    for _ in range(12):
        if size:
            indices = active[:size]
            sub = gram[indices][:, indices]
            if np.linalg.det(sub) <= 1e-10:
                break
            multipliers = np.linalg.solve(sub, violation[indices])
            least = np.argmin(multipliers)
            if multipliers[least] < -1e-8:
                active[least] = active[size - 1]
                size -= 1
                continue
            candidate = unconstrained - multipliers @ mapped[indices]
        else:
            candidate = unconstrained
        error = bounds @ candidate - upper
        largest = np.argmax(error)
        if error[largest] <= 1e-8:
            return candidate, True
        if size == 3:
            break
        active[size] = largest
        size += 1

    # With a positive Hessian a feasible KKT point is the unique minimizer.
    for i in range(len(upper)):
        for j in range(-1, i):
            for k in range(-1, j if j >= 0 else 0):
                indices = np.array([i, j, k])
                size = 1 + (j >= 0) + (k >= 0)
                idx = indices[:size]
                sub = gram[idx][:, idx]
                if np.linalg.det(sub) <= 1e-10:
                    continue
                multipliers = np.linalg.solve(sub, violation[idx])
                if multipliers.min() < -1e-8:
                    continue
                candidate = unconstrained - multipliers @ mapped[idx]
                if (bounds @ candidate - upper).max() <= 1e-8:
                    return candidate, True
    return np.zeros(3), False
