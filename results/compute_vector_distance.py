import numpy as np
import pyspark.ml.linalg as pyspark


def euclidean_distance(vector1 : list[float] | pyspark.SparseVector, vector2 : list[float] | pyspark.SparseVector, mode= "") -> float:
    if mode == "grid":
        return vector1.squared_distance(vector2)
    return np.linalg.norm(vector1 - vector2)

def cosine_similarity(vector1 : list[float], vector2 : list[float]) -> float:
    return np.dot(vector1, vector2) / (np.linalg.norm(vector1) * np.linalg.norm(vector2))

def cosine_distance(vector1 : list[float], vector2 : list[float]) -> float:
    return 1.0 - cosine_similarity(vector1, vector2)