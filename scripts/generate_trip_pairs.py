from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT = PROJECT_DIR / "csv" / "nari_trips.csv"
OUTPUT = PROJECT_DIR / "csv" / "pairs.csv"

N_PAIRS = 100000
SEED = 42

def sample_pairs(trips_ids: np.ndarray, n_pairs: int, seed: int) -> pd.DataFrame:
    n = len(trips_ids)
    
    rng = np.random.default_rng(seed)
    pairs = np.empty((0, 2), dtype=np.int64)
    while len(pairs) < n_pairs:
        first, second = rng.integers(0, n, size=(2, n_pairs))
        first, second = first[first != second], second[first != second]
        
        drawn = np.column_stack([np.minimum(first, second), np.maximum(first, second)])
        pairs = np.unique(np.vstack([pairs, drawn]), axis=0)
    
    pairs = pairs[np.sort(rng.choice(len(pairs), size=n_pairs, replace=False))]
    return pd.DataFrame({
        "pair_id": np.arange(n_pairs),
        "trip_a": trips_ids[pairs[:, 0]],
        "trip_b": trips_ids[pairs[:, 1]],
    })
    
def generate_pairs(input_path: Path = INPUT, output_path: Path = OUTPUT) -> Path:
    trips_ids = np.sort(pd.read_csv(input_path, usecols=["trip_id"])["trip_id"].astype(str).unique())
    
    pairs = sample_pairs(trips_ids, N_PAIRS, SEED)
    pairs.to_csv(output_path, index=False)
    
    return output_path