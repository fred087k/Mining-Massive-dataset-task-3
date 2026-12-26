"""Symmetric matrix of SSPD distances between all trips in nari_trips.csv, computed in parallel on their real points.

The matrix is the shared distance space for the reference-based silhouette: every method's
cluster labels are scored against the same distances.

Usage (from the repo root):
    python -m scripts.sspd_matrix --speed 4.69                            # every trip in nari_trips.csv
    python -m scripts.sspd_matrix --speed 4.69 --workers 128              # e.g. on UCloud
    python -m scripts.sspd_matrix --speed 4.69 --sample 300               # quick timing test on 300 random trips

Output, in csv/sspd_matrix/speed_<v>_trips_<m>/:
    trip_ids.csv   row and column order of the matrix
    matrix.npy     (m, m) float32 SSPD; matrix[i, j] = SSPD between trip_ids[i] and trip_ids[j]
    done.npy       which rows are finished. If a run stops, rerunning continues where it left off.
"""
import os

# One thread per worker process: the parallelism comes from the workers, not from NumPy.
# Must be set before NumPy is imported.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(variable, "1")

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from results import matrix_reference_distance
from src import projection

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRIPS_PATH = PROJECT_DIR / "csv" / "nari_trips.csv"
OUTPUT_ROOT = PROJECT_DIR / "csv" / "sspd_matrix"
SEED = 42
SAVE_EVERY = 10  # rows between saving progress to disk

# Each worker process gets its own copy of the trips' coordinates (set by init_worker).
_coords: list[np.ndarray] = []


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--speed", type=float, required=True,
                        help="time weight v in m/s; use the same v as the clustering you evaluate")
    parser.add_argument("--sample", default="all", help="'all' (default), or a number of random trips for a test run")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    return parser.parse_args()


def choose_trips(trips: pd.DataFrame, sample: str) -> np.ndarray:
    """Trip IDs from nari_trips.csv: all of them, or a reproducible random sample."""
    trip_ids = np.sort(trips.index.unique().to_numpy())
    if sample == "all":
        return trip_ids
    rng = np.random.default_rng(SEED)
    return np.sort(rng.choice(trip_ids, size=int(sample), replace=False))


def init_worker(coords: list[np.ndarray]) -> None:
    global _coords
    _coords = coords


def compute_row(i: int) -> tuple[int, np.ndarray]:
    """SSPD from trip i to every later trip (the matrix is symmetric, so j < i isn't needed)."""
    row = [matrix_reference_distance.sspd_distance(_coords[i], _coords[j]) for j in range(i + 1, len(_coords))]
    return i, np.asarray(row, dtype=np.float32)


def main() -> None:
    args = parse_args()
    trips = pd.read_csv(TRIPS_PATH, usecols=["trip_id", "wkt"]).set_index("trip_id")
    trip_ids = choose_trips(trips, args.sample)
    n = len(trip_ids)
    output_dir = OUTPUT_ROOT / f"speed_{args.speed:g}_trips_{n}"
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"trip_id": trip_ids}).to_csv(output_dir / "trip_ids.csv", index=False)

    coords = [projection.to_xyt(wkt, args.speed) for wkt in trips.loc[trip_ids, "wkt"]]

    # The matrix lives on disk (memory-mapped), so it survives a crash and doesn't need to fit in RAM.
    matrix_path, done_path = output_dir / "matrix.npy", output_dir / "done.npy"
    if matrix_path.exists() and done_path.exists():
        matrix = np.lib.format.open_memmap(matrix_path, mode="r+")
        done = np.load(done_path)
    else:
        matrix = np.lib.format.open_memmap(matrix_path, mode="w+", dtype=np.float32, shape=(n, n))
        done = np.zeros(n, dtype=bool)

    # Rough cost of each row: its trip's points × the points of all later trips.
    points = np.array([len(c) for c in coords], dtype=np.float64)
    later_points = np.cumsum(points[::-1])[::-1] - points
    cost = points * later_points
    # Most expensive rows first, so no worker is left with one huge row at the end.
    todo = [i for i in np.argsort(-cost) if not done[i]]
    total_cost, remaining_cost = cost.sum(), cost[todo].sum()
    print(f"{n:,} trips → {n * (n - 1) // 2:,} distances; {n - len(todo):,} of {n:,} rows already done")
    print(f"matrix: {matrix_path} ({n * n * 4 / 1e9:.2f} GB), workers: {args.workers}")

    start, finished_cost = time.time(), 0.0
    with Pool(args.workers, initializer=init_worker, initargs=(coords,)) as pool:
        for count, (i, row) in enumerate(pool.imap_unordered(compute_row, todo, chunksize=1), start=1):
            matrix[i, i + 1:] = row
            matrix[i + 1:, i] = row
            done[i] = True
            finished_cost += cost[i]
            if count % SAVE_EVERY == 0 or count == len(todo):
                matrix.flush()
                np.save(done_path, done)  # saved after the flush, so 'done' never claims unsaved rows
                elapsed = time.time() - start
                eta = elapsed / finished_cost * (remaining_cost - finished_cost) if finished_cost else float("nan")
                print(f"  {done.sum():,}/{n:,} rows ({100 * (1 - (remaining_cost - finished_cost) / total_cost):.1f}% "
                      f"of the work), {elapsed / 60:.1f} min elapsed, ~{eta / 60:.1f} min left")

    matrix.flush()
    np.save(done_path, done)
    print(f"Done: {matrix_path}")


if __name__ == "__main__":  # required for multiprocessing on macOS
    main()