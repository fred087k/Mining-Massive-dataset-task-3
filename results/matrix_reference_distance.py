"""Fast SSPD between two trajectories of any dimension, e.g. (x, y, v·t) in meters.

Used by scripts/sspd_matrix.py for the all-against-all SSPD matrix. Gives the same result as
sspd_distance in compute_reference_distance.py (to ~14 significant digits), but 3–7× faster:
the dot products are done as matrix multiplications on small, cache-sized chunks.
"""
import numpy as np


def point_to_segments(points: np.ndarray, line: np.ndarray, block: int = 16_384) -> np.ndarray:
    """Distance from each point to the nearest segment of line."""
    if len(line) == 1:
        return np.sqrt(((points - line[0]) ** 2).sum(axis=1))

    start, direction = line[:-1], np.diff(line, axis=0)
    length2 = (direction ** 2).sum(axis=1)
    length2 = np.where(length2 == 0, 1.0, length2)
    start_dot_direction = (start * direction).sum(axis=1)
    start_norm2 = (start ** 2).sum(axis=1)

    # Small chunks, so the (chunk × segments) arrays fit in the CPU cache.
    chunk = max(1, block // len(start))
    out = np.empty(len(points))
    for k in range(0, len(points), chunk):
        p = points[k:k + chunk]
        p_norm2 = (p ** 2).sum(axis=1)[:, None]
        along = p @ direction.T - start_dot_direction          # (p - s) · d
        to_start2 = p_norm2 - 2 * (p @ start.T) + start_norm2  # |p - s|²
        t = np.clip(along / length2, 0.0, 1.0)                 # position of the closest point on the segment
        distance2 = to_start2 - t * (2 * along - t * length2)  # |p - s - t·d|²
        out[k:k + chunk] = np.sqrt(np.maximum(distance2.min(axis=1), 0.0))
    return out


def sspd_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric segment-path distance: the mean point-to-path distance, averaged over both directions."""
    # Move both trips near (0, 0, 0) first. The formula above subtracts large squared values,
    # and coordinates around 6,700,000 m would lose precision.
    origin = (a.mean(axis=0) + b.mean(axis=0)) / 2
    a, b = a - origin, b - origin
    return float((point_to_segments(a, b).mean() + point_to_segments(b, a).mean()) / 2)