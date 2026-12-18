import numpy as np
import traj_dist_rs as tdr

def as_trajectory(t) -> np.ndarray:
    a = np.ascontiguousarray(np.asarray(t, dtype=np.float64)[:, :2])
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