from pathlib import Path

import numpy as np
import pandas as pd

from scripts import clean_data, build_trips
from src import projection

PROJECT_DIR = Path(__file__).resolve().parent.parent
MIN_MOVING_SPEED = 0.5 

clean_path = PROJECT_DIR / "csv" / "nari_dynamic_clean.csv"
trips_path = PROJECT_DIR / "csv" / "nari_trips.csv"

def segment_speeds(wkt: str) -> np.ndarray:
    """Speed in m/s of every segment between two consecutive points."""
    points = projection.to_xyt(wkt, speed=1.0)  
    step = np.diff(points, axis=0)
    meters = np.hypot(step[:, 0], step[:, 1])
    seconds = step[:, 2]
    
    return meters[seconds > 0] / seconds[seconds > 0]


def main() -> None:
    clean_path = clean_data.clean_data()
    trips_path = build_trips.build_trips(input_path=clean_path)
    
    trips = pd.read_csv(trips_path, usecols=["wkt"])
    speeds = np.concatenate([segment_speeds(wkt) for wkt in trips["wkt"]])
    moving_speeds = speeds[speeds > MIN_MOVING_SPEED]

    median = float(np.median(moving_speeds))
    p25, p75 = np.percentile(moving_speeds, [25, 75])

    print(f"segments: {len(speeds):,} total, {len(moving_speeds):,} moving")
    print(f"median moving speed: {median:.2f} m/s ({median / 0.514444:.1f} knots)")
    print(f"25th-75th percentile: {p25:.2f}-{p75:.2f} m/s")


if __name__ == "__main__":
    main()