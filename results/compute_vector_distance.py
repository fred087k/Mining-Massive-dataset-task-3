import numpy as np

def euclidean_distance(vector1 : list[float], vector2 : list[float]) -> float:
    return np.linalg.norm(vector1 - vector2)

def cosine_similarity(vector1 : list[float], vector2 : list[float]) -> float:
    return np.dot(vector1, vector2) / (np.linalg.norm(vector1) * np.linalg.norm(vector2))

def cosine_distance(vector1 : list[float], vector2 : list[float]) -> float:
    return 1.0 - cosine_similarity(vector1, vector2)