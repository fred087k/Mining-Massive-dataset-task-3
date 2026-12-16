import numpy as np
import traj_dist_rs as tdr

def reconstruction_error(original: np.ndarray, vector: np.ndarray) -> tuple[float, float]:
    original = np.ascontiguousarray(original, dtype=np.float64)
    rebuilt = np.ascontiguousarray(vector, dtype=np.float64).reshape(-1, 2)
    
    mean_error = 2 * tdr.sspd(original, rebuilt, dist_type="euclidean")
    max_error = tdr.hausdorff(original, rebuilt, dist_type="euclidean")
    
    return float(mean_error), float(max_error)    