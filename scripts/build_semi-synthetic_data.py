from pathlib import Path

import numpy as np
import pandas as pd
import shapely
import traj_dist_rs as tdr
from haversine import haversine_vector

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT = PROJECT_DIR / "csv" / "nari_trips.csv"
TUNING = PROJECT_DIR / "csv" / "tuning_trip_ids.csv"
OUTPUT = PROJECT_DIR / "csv" / "semi_synthetic_trips.csv"

N_SEEDS = 100
N_VARIANTS = 10
N_CANDIDATES = 2000
SELECT_POINTS = 100
MIN_SEED_POINTS = 40

SEED = 42

M_PER_DEG = 111320

SETTINGS = (
    [("none", 0)]
    + [("remove_points", f) for f in (0.25, 0.50, 0.75)]
    + [("time_shift_h", h) for h in (1, 6, 12)]
    + [("speed", s) for s in (0.5, 2.0)]
    + [("partial_speed", ps) for ps in (0.5, 2.0)]
    + [("noise_m", m) for m in (10, 20)]
)

def remove_points(c: np.ndarray, frac: float, rng) -> np.ndarray:
    interior = np.arange(1, len(c) - 1)
    drop = rng.choice(interior, size=int(round(frac * len(interior))), replace=False)
    
    return np.delete(c, drop, axis=0)