import numpy as np
import pyspark.ml.linalg as pyspark


def euclidean_distance(vector1 : list[float] | pyspark.SparseVector | np.ndarray, vector2 : list[float] | pyspark.SparseVector | np.ndarray, mode="") -> float:
    if mode == "grid":
        return float(np.sqrt(vector1.squared_distance(vector2)))
    return np.linalg.norm(np.asarray(vector1, dtype=np.float64) - np.asarray(vector2, dtype=np.float64))

def cosine_similarity(vector1 : list[float] | pyspark.SparseVector | np.ndarray, vector2 : list[float] | pyspark.SparseVector | np.ndarray, mode="") -> float:
    if mode == "grid":
        norms = vector1.norm(2) * vector2.norm(2)
        if norms == 0:
            raise ValueError("Cosine is undefined for zero vector")
        return float(vector1.dot(vector2) / norms)
    
    v1 = np.asarray(vector1, dtype=np.float64)
    v2 = np.asarray(vector2, dtype=np.float64)
    dot = np.dot(v1, v2)
    norms = np.linalg.norm(v1) * np.linalg.norm(v2)
    
    if norms == 0:
        raise ValueError("Cosine is undefined for zero vector")

    return float(dot / norms)

def cosine_distance(vector1 : list[float] | pyspark.SparseVector | np.ndarray, vector2 : list[float] | pyspark.SparseVector | np.ndarray, mode="") -> float:
    return 1.0 - cosine_similarity(vector1, vector2, mode)