from pathlib import Path

import numpy as np
import pandas as pd
from haversine import haversine_vector

from .clean_data import positions, shifted, speed_kn, MAX_SPEED_KN


PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT = PROJECT_DIR / "csv" / "nari_dynamic_clean.csv"
OUTPUT = PROJECT_DIR / "csv" / "nari_trips.csv"

STOP_SOG_KN = 0.5
MIN_STOP_TIME = 15 * 60
MAX_GAP_TIME = 30 * 60
SPLIT_ON_SPEED = True
MIN_TRIP_POINTS = 10
MIN_TRIP_LENGTH = 1000

COLUMNS = {"sourcemmsi": "Int64", "speedoverground": "float64", "lon": "float64", "lat": "float64", "t": "Int64"}

def mark_stops(df: pd.DataFrame) -> pd.Series:
    stopped = df["speedoverground"] < STOP_SOG_KN
    
    new_run = (stopped != stopped.shift()) | (df["sourcemmsi"] != df["sourcemmsi"].shift())
    run_id = new_run.cumsum()
    
    t = df["t"].astype("float64")
    runs = t.groupby(run_id)
    run_duration = runs.transform("max") - runs.transform("min")
    
    return stopped & (run_duration >= MIN_STOP_TIME)

def split_into_trips(df: pd.DataFrame) -> pd.DataFrame:
    stop = mark_stops(df)
    after_stop = stop.groupby(df["sourcemmsi"]).shift(1, fill_value=False)
    df = df.assign(after_stop=after_stop)
    df = df.drop(index=df.index[stop])
    
    pos = positions(df)
    current = (pos["lat"], pos["lon"], pos["t"])
    prev = shifted(pos.groupby("sourcemmsi"), 1)
    
    gap_time = current[2] - prev[2]
    too_fast = speed_kn(prev, current) > MAX_SPEED_KN
    new_trip = prev[2].isna() | df["after_stop"] | (gap_time > MAX_GAP_TIME) | (SPLIT_ON_SPEED & too_fast)
    
    trip_no = new_trip.astype(int).groupby(df["sourcemmsi"]).cumsum()
    
    step_meters = haversine_vector(np.column_stack([prev[0], prev[1]]), np.column_stack([current[0], current[1]]), unit="m")
    step_meters = np.where(new_trip, np.nan, step_meters)
    
    return df.assign(trip_no=trip_no, step_meters=step_meters).drop(columns="after_stop")

def build_linestrings(df: pd.DataFrame) -> pd.DataFrame:
    point_text = df["lon"].astype(str) + " " + df["lat"].astype(str) + " " + df["t"].astype(str)
    
    df = df.assign(point_text=point_text)
    by_trip = df.groupby(["sourcemmsi", "trip_no"], sort=False)
    
    trips = pd.DataFrame({
        "n_points": by_trip.size(),
        "t_start": by_trip["t"].min(),
        "t_end": by_trip["t"].max(),
        "length_meters": by_trip["step_meters"].sum(),
        "coordinates": by_trip["point_text"].agg(", ".join),
    }).reset_index()
    
    trips["duration"] = trips["t_end"] - trips["t_start"]
    trips["wkt"] = "LINESTRING M (" + trips["coordinates"] + ")"
    trips["trip_id"] = trips["sourcemmsi"].astype(str) + "_" + trips["trip_no"].astype(str)
    
    return trips[["trip_id", "sourcemmsi", "trip_no", "n_points", "t_start", "t_end", "duration", "length_meters", "wkt"]]

def build_trips(input_path: Path = INPUT, output_path: Path = OUTPUT) -> Path:
    print(f"Reading {input_path} ...")
    df = pd.read_csv(input_path, usecols=list(COLUMNS), dtype=COLUMNS)
    df = df.sort_values(["sourcemmsi", "t"], kind="stable")
    n_points = len(df)
    print(f"{n_points:,} points, {df['sourcemmsi'].nunique():,} vessels")
    
    df = split_into_trips(df)
    print(f"Removed {n_points - len(df):,} stop points "
          f"(SOG < {STOP_SOG_KN} kn for at least {MIN_STOP_TIME} s)")
    
    trips = build_linestrings(df)
    print(f"{len(trips):,} trips after splitting")
        
    keep = (trips["n_points"] >= MIN_TRIP_POINTS) & (trips["length_meters"] >= MIN_TRIP_LENGTH)
    dropped = keep == False
    print(f"Dropped {dropped.sum():,} trips with < {MIN_TRIP_POINTS} points or < {MIN_TRIP_LENGTH} meters "
          f"({trips[dropped]['n_points'].sum():,} points)")
    
    trips = trips[keep]
    
    trips.to_csv(output_path, index=False)
    print(f"Wrote {len(trips):,} trips from {trips['sourcemmsi'].nunique():,} vessels "
          f"({trips['n_points'].sum():,} points) to {output_path}")
    
    return output_path