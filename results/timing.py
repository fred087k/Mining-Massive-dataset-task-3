
## Allows us to access files from another folder.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os
import platform
import psutil
import getpass
import time
from scripts import clean_data, build_trips
from src import length_resampling, time_uniform_resampling, zero_padding, final_value_padding, h3_grid_vector, vectorization_interface
import pandas as pd
import argparse
import shapely

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT = PROJECT_DIR / "csv" / "nari_trips.csv"


"""
NOTE How to use:

`python timing.py` will print the messagesto your terminal with default arguments.

For better overview, redirect the stream to a new textfile.
- `python timing.py > out.txt`

It is possible to change the size of the data from the command line. 
Example:
- `python timing.py --rows 5 --intervals 8 > out.txt`

* "rows" denotes the amount of rows from nari_dynamic.csv
* "intervals" denotes the dynamic parameter of the length and time resmpling vectorizations. 

TODO: MAKE THE RESULTS AN AVERAGE OF MULTIPLE RUNS!

"""


parser = argparse.ArgumentParser()
parser.add_argument("--rows", type=int, default=4)
parser.add_argument("--intervals", type=int, default=10)
args = parser.parse_args()

def main():
    print("\n-- Welcome to the timing setup -- \n")
    print("* First, some system info:")
    system_info()
    time_trip_building()
    df = pd.read_csv(INPUT, delimiter=',') # NOTE: Consider how much of the dataset we want to time.
    df = df[:args.rows] # EXPERIMENT WITH SIZE! 
    time_vectorization(df, args.intervals) # EXPERIMENT WITH INTERVAL AMOUNT!
    
def system_info() -> None:
    print("You are:", getpass.getuser())
    print("OS:", platform.system(), platform.release())
    print("Physical cores:", psutil.cpu_count(logical=False))
    print("Logical cores (threads):", psutil.cpu_count(logical=True))
    print("CPU usage (%):", psutil.cpu_percent(interval=1))
    mem = psutil.virtual_memory()
    gb = 1024**3
    print(f"RAM total: {mem.total / gb:.2f} GB")
    print(f"RAM available: {mem.available / gb:.2f} GB")
    print(f"RAM used: {mem.used / gb:.2f} GB ({mem.percent}%)")
    print("\n *Maybe insert info from your graphic card here?* \n")
    
def time_trip_building() -> None:
    print("\n -- Data Cleaning -- \n")
    start = time.perf_counter()
    clean_data.main()
    end = time.perf_counter()
    elapsed = end - start
    print(f'-- Time taken CLEANING DATA: {elapsed:.6f} seconds --')
    print("\n -- Trip Building -- \n")
    start = time.perf_counter()
    build_trips.main()
    end = time.perf_counter()
    elapsed = end - start
    print(f'-- Time taken BUILDING TRIPS: {elapsed:.6f} seconds --')
    
def time_vectorization(df, intervals) -> None:
    print("\n -- VECTORIZAION -- \n")

    geoms = shapely.from_wkt(df['wkt'].to_numpy())
    minLng, minLat, maxLng, maxLat = shapely.total_bounds(geoms)
    resolution = 7

    vector_strategies: list[vectorization_interface.Vectorization_interface] = [
        time_uniform_resampling.Time_uniform_resampling(intervals),
        length_resampling.Length_resampling(intervals),
        zero_padding.Zero_padding(),
        final_value_padding.Final_value_padding(),
        h3_grid_vector.H3_grid_vector(resolution= resolution, minLng= minLng, minLat= minLat, maxLng= maxLng, maxLat= maxLat)
    ]

    for strategies in vector_strategies:
        start = time.perf_counter()
        vectorized = strategies.vectorize(df)
        end = time.perf_counter()
        elapsed = end - start
        print(f'* Time taken {type(strategies).__name__}: {elapsed:.6f} seconds for {df.shape[0]} rows and {df.shape[1]} columns')
        if isinstance(strategies, (zero_padding.Zero_padding, final_value_padding.Final_value_padding)):
            print(f"Largest point count from this {type(strategies).__name__}: "+ str(len(vectorized[0][1]) // 3))
        elif isinstance(strategies, (time_uniform_resampling.Time_uniform_resampling, length_resampling.Length_resampling)):
            print(f'divided into {intervals} intervals.')
        elif isinstance(strategies, h3_grid_vector.H3_grid_vector):
            print(f'with grid resolution {resolution}.')
        
    
    
def time_clustering() -> None:
    ...
def time_evaluation() -> None:
    ...









if __name__ == "__main__":
    main()








