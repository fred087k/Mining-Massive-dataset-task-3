import numpy as np
import traj_dist_rs as tdr

def reconstruction_error(original: np.ndarray, vector: np.ndarray) -> tuple[float, float]:
    original = np.ascontiguousarray(np.asarray(original, dtype=np.float64)[:, :2])
    rebuilt  = np.ascontiguousarray(np.asarray(vector, dtype=np.float64).reshape(-1, 3)[:, :2])
    
    mean_error = 2 * tdr.sspd(original, rebuilt, dist_type="euclidean")
    max_error = tdr.hausdorff(original, rebuilt, dist_type="euclidean")
    
    return float(mean_error), float(max_error)    