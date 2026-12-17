import numpy as np
import pandas as pd

from .compute_vector_distance import euclidean_distance

def load_trip_lengths(trips_csv) -> dict[str, str]:
    trips = pd.read_csv(trips_csv, usecols=["trip_id", "n_points"])
    return dict(zip(trips["trip_id"], trips["n_points"]))

def to_arrays(vectors: list[tuple[str, list[float | str]]]) -> dict[str, np.ndarray]:
    arrays = {trip_id: np.asarray(values, dtype=np.float64) for trip_id, values in vectors}
    return arrays

def padding_breakdown(vec_a, vec_b, n_a, n_b) -> dict[str, float]:
    n = min(n_a, n_b)
    total = euclidean_distance(vec_a, vec_b)
    real = euclidean_distance(vec_a[:3 * n], vec_b[:3 * n])
    time = euclidean_distance(vec_a[2::3], vec_b[2::3])
    
    return {
        "vector_distance": total,
        "real_distance": real,
        "padding_share": 1 - real ** 2 / total ** 2 if total > 0 else 0.0,
        "time_share": time ** 2 / total ** 2 if total > 0 else 0.0,
    }

def padding_distortion(pairs: pd.DataFrame, arrays: dict[str, np.ndarray], lengths: dict[str, int]) -> pd.DataFrame:
    n_a = pairs["trip_a"].map(lengths).to_numpy()
    n_b = pairs["trip_b"].map(lengths).to_numpy()
    
    rows = pd.DataFrame(
        [padding_breakdown(arrays[a], arrays[b], na, nb)
         for a, b, na, nb in zip(pairs["trip_a"], pairs["trip_b"], n_a, n_b)],
        index=pairs.index,
    )
    
    return pd.concat([pairs.assign(n_a=n_a, n_b=n_b, length_ratio=np.maximum(n_a, n_b) / np.minimum(n_a, n_b)), rows], axis=1)