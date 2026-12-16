import numpy as np
import traj_dist_rs as tdr

def as_trajectory(t) -> np.ndarray:
    a = np.ascontiguousarray(t, dtype=np.float64)
    
    if a.ndim != 2 or a.shape[1] != len(a) == 0:
        raise ValueError("A trajectory must be a non-empty array of shape (n, 2)")
    
    return a

def dtw_distance(traj_1, traj_2) -> float:
    t1 = as_trajectory(traj_1)
    t2 = as_trajectory(traj_2)
    return float(tdr.dtw(t1, t2, dist_type="euclidean").distance)

def frechet_distance(traj_1, traj_2) -> float:
    t1 = as_trajectory(traj_1)
    t2 = as_trajectory(traj_2)
    return float(tdr.discret_frechet(t1, t2, dist_type="euclidean").distance)

def sspd_distance(traj_1, traj_2) -> float:
    t1 = as_trajectory(traj_1)
    t2 = as_trajectory(traj_2)
    return float(tdr.sspd(t1, t2, dist_type="euclidean"))