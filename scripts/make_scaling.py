import argparse
import numpy as np
import pandas as pd
import shapely

from pathlib import Path
from typing import Callable
from results import compute_reference_distance, compute_vector_distance, compute_spearman
from src import time_uniform_resampling, length_resampling, h3_grid_vector, projection

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRIPS_PATH = PROJECT_DIR / "csv" / "nari_trips.csv"
PAIRS_PATH = PROJECT_DIR / "csv" / "pairs.csv"

REFERENCES = ["dtw", "frechet", "sspd"]

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--speed", type=float, required=True)
    parser.add_argument("--methods", nargs="+", choices=["time", "length", "h3"], required=True)
    parser.add_argument("--intervals", nargs="+", type=int, default=[])
    parser.add_argument("--resolutions", nargs="+", type=int, default=[])
    return parser.parse_args()

def cached_csv(path: Path, compute: Callable[[], pd.DataFrame]) -> pd.DataFrame:
    if path.exists():
        print(f"    cached: {path.name}")
        return pd.read_csv(path)
    
    print(f"    computing: {path.name}")
    table = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    
    return table

def pair_distances(pairs: pd.DataFrame, items: dict, distance: Callable, **kwargs) -> np.ndarray:
    return np.asarray([
        distance(items[a], items[b], **kwargs)
        for a, b in zip(pairs["trip_a"], pairs["trip_b"])
    ])

def load_or_compute_references(trips: pd.DataFrame, pairs: pd.DataFrame, speed: float) -> pd.DataFrame:
    make_results_file = PROJECT_DIR / "csv" / f"pair_distances_speed_{speed:g}.csv"
    if make_results_file.exists():
        print(f"    reusing references from {make_results_file.name}")
        return pd.read_csv(make_results_file)[[*pairs.columns, *REFERENCES]]
    
    return reference_distances(trips, pairs, speed)
  
def reference_distances(trips: pd.DataFrame, pairs: pd.DataFrame, speed: float) -> pd.DataFrame:
    coords = {trip_id: projection.to_xyt(wkt, speed) for trip_id, wkt in zip(trips["trip_id"], trips["wkt"])}
    return pairs.assign(
        dtw=pair_distances(pairs, coords, compute_reference_distance.dtw_distance),
        frechet=pair_distances(pairs, coords, compute_reference_distance.frechet_distance),
        sspd=pair_distances(pairs, coords, compute_reference_distance.sspd_distance),
    )
    
def vector_distances(pairs: pd.DataFrame, vectorized: list, **kwargs) -> pd.DataFrame:
    features = dict(vectorized)
    return pairs.assign(
        euclidean=pair_distances(pairs, features, compute_vector_distance.euclidean_distance, **kwargs),
        cosine=pair_distances(pairs, features, compute_vector_distance.cosine_distance, **kwargs),
    )
    
def method_distances(method: str, parameter: int, trips: pd.DataFrame, pairs: pd.DataFrame, speed: float) -> pd.DataFrame:
    if method == "time":
        vectorizer = time_uniform_resampling.Time_uniform_resampling(sampling_rate=parameter, speed=speed)
        return vector_distances(pairs, vectorizer.vectorize(trips))
    
    if method == "length":
        vectorizer = length_resampling.Length_resampling(length_intervals=parameter, speed=speed)
        return vector_distances(pairs, vectorizer.vectorize(trips))
    
    min_lng, min_lat, max_lng, max_lat = shapely.total_bounds(shapely.from_wkt(trips["wkt"].to_numpy()))
    vectorizer = h3_grid_vector.H3_grid_vector(
        resolution=parameter, minLng=min_lng, minLat=min_lat, maxLng=max_lng, maxLat=max_lat
    )
    return vector_distances(pairs, vectorizer.vectorize(trips), mode="grid")

def spearman_rows(references: pd.DataFrame, distances: pd.DataFrame, method: str, parameter: int, speed: float) -> pd.DataFrame:
    if not references[["trip_a", "trip_b"]].equals(distances[["trip_a", "trip_b"]]):
        raise ValueError("Cached distances don't match the reference pairs."
                         "Delete the csv/scaling folder and run again")
        
    rows = [
        (method, parameter, reference, metric, compute_spearman.spearman(references[reference].to_numpy(), distances[metric].to_numpy()), speed)
        for reference in REFERENCES 
        for metric in ["euclidean", "cosine"]
    ]
    
    return pd.DataFrame(rows, columns=["method", "parameter", "reference", "vector_distance", "spearman", "speed"])

def main():
    args = parse_args()
    speed_dir = PROJECT_DIR / "csv" / "scaling" / f"speed_{args.speed:g}"
    spearman_dir = speed_dir / "spearman"
    spearman_dir.mkdir(parents=True, exist_ok=True)
    
    trips = pd.read_csv(TRIPS_PATH, usecols=["trip_id", "n_points", "wkt"])
    pairs = pd.read_csv(PAIRS_PATH)
    
    print("reference distances ...")
    references = cached_csv(speed_dir / "reference.csv", lambda: load_or_compute_references(trips, pairs, args.speed))
    
    parameters = {"time": args.intervals, "length": args.intervals, "h3": args.resolutions}
    for method in args.methods:
        for parameter in parameters[method]:
            name = f"{method}_{parameter}"
            print(f"{name}")
            distances = cached_csv(
                speed_dir / f"{name}.csv",
                lambda: method_distances(method, parameter, trips, pairs, args.speed),
            )
            spearman_rows(references, distances, method, parameter, args.speed).to_csv(
                spearman_dir / f"{name}.csv", index=False
            )
    
    spearman = pd.concat(pd.read_csv(path) for path in sorted(spearman_dir.glob("*.csv")))
    spearman.to_csv(speed_dir / "spearman_all.csv", index=False)
    print(f"Written: {speed_dir / 'spearman_all.csv'}")
    
if __name__ == "__main__":
    main()