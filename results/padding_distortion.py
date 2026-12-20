from typing import Literal

import numpy as np
import pandas as pd

from .compute_vector_distance import euclidean_distance

def padding_breakdown(points_a: np.ndarray, points_b: np.ndarray, total_points: int, padding: str) -> dict[str, float]:
    if len(points_a) > len(points_b):
        points_a, points_b = points_b, points_a
    
    n, m = len(points_a), len(points_b)
    tail = total_points - m
    
    real_squared = ((points_a - points_b[:n]) ** 2).sum(axis=0)
    if padding == "zero":
        padding_squared = (points_b[n:] ** 2).sum(axis=0)
    else:
        padding_squared = ((points_b[n:] - points_a[-1]) ** 2).sum(axis=0) + tail * (points_b[-1] - points_a[-1]) ** 2
    
    total_squared = real_squared + padding_squared
    total = total_squared.sum()
    
    return {
        "vector_distance": float(np.sqrt(total)),
        "real_distance": float(np.sqrt(real_squared.sum())),
        "padding_share": float(padding_squared.sum() / total) if total > 0 else 0.0,
        "time_share": float(total_squared[2] / total) if total > 0 else 0.0,
    }

def padding_distortion(pairs: pd.DataFrame, coords: dict[str, np.ndarray], total_points: int, padding: str) -> pd.DataFrame:
    n_a = pairs["trip_a"].map(lambda trip_id: len(coords[trip_id])).to_numpy()
    n_b = pairs["trip_b"].map(lambda trip_id: len(coords[trip_id])).to_numpy()
    
    rows = pd.DataFrame(
        [padding_breakdown(coords[a], coords[b], total_points, padding)
         for a, b in zip(pairs["trip_a"], pairs["trip_b"])],
        index=pairs.index,
    )
    
    return pd.concat([pairs.assign(n_a=n_a, n_b=n_b, length_ratio=np.maximum(n_a, n_b) / np.minimum(n_a, n_b)), rows], axis=1)