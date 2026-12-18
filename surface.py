"""Invert local bilinear surface patches in volume space."""

import numpy as np
from scipy.spatial import cKDTree


def valid(a):
    return (np.isfinite(a) & (a >= 0)).all(axis=-1)


def project(reference, target):
    """Invert nearby bilinear patches by Gauss-Newton, using coordinates alone."""
    y, x = np.where(valid(reference))
    tree = cKDTree(reference[y, x])
    locations = np.flatnonzero(valid(target))
    result = np.full((*target.shape[:2], 3), -1000, np.float32)
    for start in range(0, len(locations), 24000):
        sel = locations[start : start + 24000]
        points = target.reshape(-1, 3)[sel]
        distance, indices = tree.query(points, k=4, workers=1)
        cy, cx = y[indices[:, 0]], x[indices[:, 0]]
        off_sheet = (abs(y[indices] - cy[:, None]) > 2) | (
            abs(x[indices] - cx[:, None]) > 2
        )
        ambiguous = (off_sheet & (distance < distance[:, :1] + 4)).any(axis=1)
        best = np.full(len(sel), np.inf)
        for dy, dx in [(0, 0), (0, -1), (-1, 0), (-1, -1)]:
            r = (cy + dy).clip(0, len(reference) - 2)
            c = (cx + dx).clip(0, reference.shape[1] - 2)
            a, b, d, e = (
                reference[r + dr, c + dc] for dr, dc in ((0, 0), (0, 1), (1, 0), (1, 1))
            )
            allowed = (
                valid(a)
                & valid(b)
                & valid(d)
                & valid(e)
                & ~ambiguous
                & (distance[:, 0] < 25)
            )
            b, d, e = b - a, d - a, e - b - d + a
            u, v = np.ones(len(sel)) * 0.5, np.ones(len(sel)) * 0.5
            for _ in range(4):
                du = b + e * v[:, None]
                dv = d + e * u[:, None]
                error = points - (
                    a + b * u[:, None] + d * v[:, None] + e * (u * v)[:, None]
                )
                aa, bb, ab, pa, pb = [
                    np.einsum("ij,ij->i", f, g)
                    for f, g in [(du, du), (dv, dv), (du, dv), (du, error), (dv, error)]
                ]
                determinant = aa * bb - ab * ab
                allowed &= determinant > 1.0e-6
                inv = 1 / np.maximum(determinant, 1.0e-6)
                u += np.clip((pa * bb - pb * ab) * inv, -1, 1)
                v += np.clip((pb * aa - pa * ab) * inv, -1, 1)
            dist = np.linalg.norm(
                points - (a + b * u[:, None] + d * v[:, None] + e * (u * v)[:, None]),
                axis=1,
            )
            use = (
                allowed
                & (u >= -0.001)
                & (v >= -0.001)
                & (u <= 1.001)
                & (v <= 1.001)
                & (dist < best)
            )
            result.reshape(-1, 3)[sel[use]] = np.stack([c + u, r + v, dist], axis=-1)[
                use
            ]
            best[use] = dist[use]
    return result
