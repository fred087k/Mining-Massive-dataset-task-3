import numpy as np
import pandas as pd

from haversine import haversine_vector
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT = PROJECT_DIR / "csv" / "nari_dynamic.csv"
OUTPUT = PROJECT_DIR / "csv" / "nari_dynamic_clean.csv"

COLUMNS = {
    "sourcemmsi": "Int64",
    "navigationalstatus": "Int64",
    "rateofturn": "float64",
    "speedoverground": "float64",
    "courseoverground": "float64",
    "trueheading": "Int64",
    "lon": "float64",
    "lat": "float64",
    "t": "Int64"
}

SOG_MIN, SOG_MAX = 0.0, 102.2
MAX_SPEED_KN = 65.0
MIN_PATH_M = 10000
MIN_EXTENT_M = 5000
MIN_SOG_KN = 0.5

LOOKAHEAD = 5

MS_TO_KNOTS = 1.943844

def log(step:str, before:int, after:int) -> None:
    pct = 100.0 * (before - after) / before if before else 0.0
    print(f"{step:<32} {before:>12,} -> {after:12,} (removed {before - after:,}, {pct:.2f}%)")

def speed_kn(p:tuple[pd.Series, pd.Series, pd.Series], q:tuple[pd.Series, pd.Series, pd.Series]) -> pd.Series:
    p_latlon = np.column_stack([p[0], p[1]])
    q_latlon = np.column_stack([q[0], q[1]])
    
    distance = haversine_vector(p_latlon, q_latlon, unit='m')
    
    return distance / (q[2] - p[2]) * MS_TO_KNOTS

def shifted(groups:pd.api.typing.DataFrameGroupBy, k:int) -> tuple[pd.Series, pd.Series, pd.Series]:
    s = groups[["lat", "lon", "t"]].shift(k)
    return s["lat"], s["lon"], s["t"]

def positions(df:pd.DataFrame) -> pd.DataFrame:
    return df[["sourcemmsi", "lat", "lon"]].assign(t=df["t"].astype("float64"))

def remove_spikes(df:pd.DataFrame) -> tuple[pd.DataFrame, int]:
    passes = 0
    while True:
        pos = positions(df)
        g = pos.groupby("sourcemmsi")
        
        current = tuple(df[point].to_numpy(dtype="float64") for point in ("lat", "lon", "t"))
        
        prev = shifted(g, 1)
        next_points = [shifted(g, -i) for i in range(1, LOOKAHEAD + 1)]
        
        in_bad = speed_kn(prev, current) > MAX_SPEED_KN
        out_bad = speed_kn(current, next_points[0]) > MAX_SPEED_KN
        next_ok = speed_kn(next_points[0], next_points[1]) <= MAX_SPEED_KN
        
        comes_back = np.any([speed_kn(prev, n_i) <= MAX_SPEED_KN for n_i in next_points], axis=0)
            
        no_prev = prev[2].isna()
        no_next = next_points[0][2].isna()
        
        spike = ((in_bad & comes_back) | (in_bad & out_bad) | (in_bad & no_next) | (no_prev & out_bad & next_ok))
        
        if not spike.any():
            return df, passes
        
        df = df.drop(index=df.index[spike])
        passes += 1

def remove_non_moving(df:pd.DataFrame) -> pd.DataFrame:
    pos = positions(df)
    prev = shifted(pos.groupby("sourcemmsi"), 1)
    
    pos_latlon = np.column_stack([pos["lat"], pos["lon"]])
    prev_latlon = np.column_stack([prev[0], prev[1]])
    
    step_meters = haversine_vector(prev_latlon, pos_latlon, unit='m')
    
    vessels = df.assign(step_meters=step_meters).groupby("sourcemmsi")
    
    n_points = vessels.size()
    path_meters = vessels["step_meters"].sum()
    max_sog = vessels["speedoverground"].max()
    
    lat_min = vessels["lat"].min()
    lat_max = vessels["lat"].max()
    
    lon_min = vessels["lon"].min()
    lon_max = vessels["lon"].max()
    
    extent_meters = haversine_vector(np.column_stack([lat_min, lon_min]), np.column_stack([lat_max, lon_max]), unit='m')
    
    moving = ((n_points > 1) & (path_meters >= MIN_PATH_M) & (extent_meters >= MIN_EXTENT_M) & (max_sog > MIN_SOG_KN))
    
    moving_mmsi = moving[moving].index
    
    return df[df["sourcemmsi"].isin(moving_mmsi)]
         
def clean_data(input_path: Path = INPUT, output_path: Path = OUTPUT) -> Path:
    print(f"Reading {INPUT} ...")
    df = pd.read_csv(input_path, header=0, names=list(COLUMNS), dtype=COLUMNS)
    
    n0 = len(df)
    
    # Check for valid mmsi
    df = df[df["sourcemmsi"].between(100000000, 999999999).fillna(False)]
    log("Keep valid MMSi's", n0, n1 := len(df))
    
    # Check for valid Speed Over Ground
    df = df[df["speedoverground"].between(SOG_MIN, SOG_MAX).fillna(False)]
    log("Remove invalid speeds", n1, n2 := len(df))
    
    # Check for valid positions
    valid = (df["lat"].between(-90, 90) & df["lon"].between(-180, 180) & df["t"].notna())
    df = df[valid.fillna(False)]
    log("Remove invalid positions", n2, n3 := len(df))
    
    # Remove duplicates. Keeps first appearance in list
    df = df.drop_duplicates(subset=["sourcemmsi", "t"], keep="first")
    log("Remove duplicates", n3, n4 := len(df))
    
    # Sorting before removing spikes and non-moving vessel
    df = df.sort_values(["sourcemmsi", "t"], kind="stable")
    
    # Remove spikes
    df, passes = remove_spikes(df)
    log(f"Remove spikes using: {passes} passes", n4, n5 := len(df))
    
    # Remove non-removing vessels
    df = remove_non_moving(df)
    log("Remove non-moving vessels", n5, n6 := len(df))
    
    df.to_csv(output_path, index=False)
    print(f"{'Total':<32} {n0:>12,} -> {n6:>12,} "
          f"({n6 / n0 * 100 if n0 else 0:.2f}% kept, {df['sourcemmsi'].nunique():,} vessels)")
    
    print(f"Wrote {output_path}")
    
    return output_path