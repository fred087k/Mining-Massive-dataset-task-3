import numpy as np
from scipy.stats import spearmanr

def spearman(reference_distances: np.ndarray, vector_distances: np.ndarray) -> float:
    return float(spearmanr(reference_distances, vector_distances).statistic)