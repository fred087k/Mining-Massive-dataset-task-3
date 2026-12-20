import numpy as np
import traj_dist_rs as tdr

# def as_trajectory(t) -> np.ndarray:
#     a = np.ascontiguousarray(np.asarray(t, dtype=np.float64)[:, :2])
#     return a

# def dtw_distance(traj_1, traj_2) -> float:
#     t1 = as_trajectory(traj_1)
#     t2 = as_trajectory(traj_2)
#     return float(tdr.dtw(t1, t2, dist_type="euclidean").distance)

# def frechet_distance(traj_1, traj_2) -> float:
#     t1 = as_trajectory(traj_1)
#     t2 = as_trajectory(traj_2)
#     return float(tdr.discret_frechet(t1, t2, dist_type="euclidean").distance)

# def sspd_distance(traj_1, traj_2) -> float:
#     t1 = as_trajectory(traj_1)
#     t2 = as_trajectory(traj_2)
#     return float(tdr.sspd(t1, t2, dist_type="euclidean"))

###############################################################################
# NOTE: Reference Distances written by Claude based on the traj_dist_rs library to be able to take array of (N,3) dimensionality.

def accumulate(a: np.ndarray, b: np.ndarray, combine) -> float:
    n, m = len(a), len(b)
    prev2, prev1, curr = np.full(n + 1, np.inf), np.full(n + 1, np.inf), np.full(n + 1, np.inf)
    prev2[0] = 0.0
    
    for d in range(2, n + m + 1):
        i = np.arange(max(1, d - m), min(n, d - 1) + 1)
        j = d - i
        cost = np.sqrt(((a[i - 1] - b[j - 1]) ** 2).sum(axis=1))
        best_prev = np.minimum(np.minimum(prev1[i], prev1[i - 1]), prev2[i - 1])
        curr.fill(np.inf)
        curr[i] = combine(cost, best_prev)
        prev2, prev1, curr = prev1, curr, prev2
        
        if d == 2:
            prev2[0] = np.inf
    
    return float(prev1[n])

def dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    return accumulate(a, b, np.add) / (len(a) + len(b))

def frechet_distance(a: np.ndarray, b: np.ndarray) -> float:
    return accumulate(a, b, np.maximum)


def point_to_segments(points: np.ndarray, line: np.ndarray, block: int = 2_000_000) -> np.ndarray:
    if len(line) == 1:
        return np.sqrt(((points - line[0]) ** 2).sum(axis=1))
    
    start, seg = line[:-1], np.diff(line, axis=0)
    seg_len2 = (seg ** 2).sum(axis=1)
    seg_len2 = np.where(seg_len2 == 0, 1.0, seg_len2)
    
    chunk = max(1, block // len(seg))
    out = np.empty(len(points))
    
    for k in range(0, len(points), chunk):
        p = points[k:k + chunk, None, :]
        u = np.clip(((p - start) * seg).sum(axis=2) / seg_len2, 0.0, 1.0)
        out[k:k + chunk] = np.sqrt(((p - (start + u[..., None] * seg)) ** 2).sum(axis=2)).min(axis=1)
    
    return out

def sspd_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float((point_to_segments(a, b).mean() + point_to_segments(b, a).mean()) / 2)

