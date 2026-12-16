import numpy as np
import numpy.typing as npt
from scipy.stats import spearmanr

def spearman(reference_distances: npt.ndarray, vector_distances: npt.ndarray) -> float:
    if reference_distances.shape != vector_distances.shape or reference_distances != 1:
        raise ValueError(f"Expected two 1-D arrays of equal length")
    
    if not (np.isfinite(reference_distances).all() and np.isfinite(vector_distances).all()):
        raise ValueError(f"Distances contain NaN or infinity")
    
    return float(spearmanr(reference_distances, vector_distances).statistic)