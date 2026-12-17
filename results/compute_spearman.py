import numpy as np
import numpy.typing as npt
from scipy.stats import spearmanr

def spearman(reference_distances: npt.ndarray, vector_distances: npt.ndarray) -> float:
    return float(spearmanr(reference_distances, vector_distances).statistic)