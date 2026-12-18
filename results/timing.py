
# Allows us to access files from another folder.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os
import platform
import psutil
import getpass
import time
from scripts import clean_data, build_trips
from results import clustering
from src import length_resampling, time_uniform_resampling, zero_padding, final_value_padding, h3_grid_vector, vectorization_interface
import pandas as pd
import argparse
import shapely




PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT = PROJECT_DIR / "csv" / "nari_trips.csv"


"""
This timing tool helps time each phase of our setup. 
It returns the average seconds of #runs for each phase. 

HOW TO USE:

`python timing.py` will print the messages to your terminal with the default arguments.

For better overview, redirect the stream to a new textfile.
- `python timing.py > out.txt`

It is possible to change the size of the data from the command line. 
Example:
- `python timing.py --rows 5 --intervals 8 --runs 10 > out.txt`

CLI arguments:
"--rows" denotes the amount of rows from nari_dynamic.csv
"--intervals" denotes the dynamic parameter of the length and time resmpling vectorizations. 
"--runs" denotes how many timing experiments each phase should be based on.

Rows and intervals allows us to experiment with various scaling properties og the vectorization and clustering.
- TODO: For Patrick -- should we implement the dynamic argument based size for data cleaning and trip building?

"""

parser = argparse.ArgumentParser()
parser.add_argument("--rows", type=int, default=1000)
parser.add_argument("--intervals", type=int, default=10)
parser.add_argument("--runs", type=int, default=1)
args = parser.parse_args()


def main():
    print("\n-- Welcome to the timing setup -- \n")
    system_info()
    # clean_data = time_data_cleaning(clean_data) # FULL DATASET
    # trips = time_trip_building(args.runs, clean_data) # FULL DATASET.
    df = pd.read_csv(INPUT, delimiter=',')
    df = df[:args.rows]  # EXPERIMENT WITH SIZE OF DATASET.
    # EXPERIMENT WITH INTERVAL AMOUNT.
    vector_strategies, vectorized_data = time_vectorization(
        df, args.intervals)

    time_clustering(vector_strategies, vectorized_data)


def system_info() -> None:
    print("\n-- System info --")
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
    print("\n *Maybe insert info from your graphic card here.* \n")

# TODO -  TIL PATRICK: SKAL VI GØRE SÅLEDES DIN CLEANER OG BUILDER OGSÅ VIRKER PÅ ET VARIABLET ANTAL RÆKKER?


def time_data_cleaning() -> None:  # Skal dette også gøres med en average?
    print("\n -- Data Cleaning --")
    start = time.perf_counter()
    cleaned_data = clean_data.clean_data()  # Virker ikke mere / hedder clean_data()
    end = time.perf_counter()
    elapsed = end - start
    print(f'\n== Time taken cleaning data: {elapsed:.6f} seconds')
    return cleaned_data


def time_trip_building(clean_data) -> None:
    print("\n -- Trip Building --")
    results = []
    for _ in range(args.runs):
        start = time.perf_counter()
        # virker ikke mere / hedder build_trips() nu
        trips = build_trips.build_trips(input_path=clean_data)
        end = time.perf_counter()
        elapsed = end - start
        results.append(elapsed)
    average = sum(results) / len(results)
    print(
        f'\n== Average time taken bulding *ALL* trajetories (based on {args.runs} runs): {average:.6f} seconds')
    return trips


def time_vectorization(df, intervals) -> None:
    print("\n -- Vectorization --")

    # Arguments for the H3 vector.
    geoms = shapely.from_wkt(df['wkt'].to_numpy())
    minLng, minLat, maxLng, maxLat = shapely.total_bounds(geoms)
    resolution = 7

    vector_strategies: list[vectorization_interface.Vectorization_interface] = [
        time_uniform_resampling.Time_uniform_resampling(intervals),
        length_resampling.Length_resampling(intervals),
        zero_padding.Zero_padding(),
        final_value_padding.Final_value_padding(),
        h3_grid_vector.H3_grid_vector(
            resolution=resolution, minLng=minLng, minLat=minLat, maxLng=maxLng, maxLat=maxLat)
    ]

    vectorized_data = []
    for strategies in vector_strategies:
        results = []
        for i in range(args.runs):
            start = time.perf_counter()
            vectorized = strategies.vectorize(df)
            end = time.perf_counter()
            elapsed = end - start
            results.append(elapsed)
        
        vectorized_data.append(vectorized)
            
        average = sum(results) / len(results)
        print(
            f'== Average time taken {type(strategies).__name__}: {average:.6f} seconds for {df.shape[0]} rows based on {args.runs} runs.')
        if isinstance(strategies, (zero_padding.Zero_padding, final_value_padding.Final_value_padding)):
            print(f"Largest point count from this {type(strategies).__name__}: " + str(
                len(vectorized[0][1]) // 3))
        elif isinstance(strategies, (time_uniform_resampling.Time_uniform_resampling, length_resampling.Length_resampling)):
            print(f'divided into {intervals} intervals.')
        elif isinstance(strategies, h3_grid_vector.H3_grid_vector):
            print(f'with grid resolution {resolution}.')
    return vector_strategies, vectorized_data


def time_clustering(vector_strategies, vectorized_data) -> None:
    print("\n-- K-Means Clustering --")
    maxIterations=10
    maxK=6
    for i, strategy in enumerate(vector_strategies):
        print(type(strategy).__name__)
        
        results_prepare_data = []
        results_clustering = []
        results_inference = []
        for e in range(args.runs):  
            print("run: ", e)
            
            # PREPARING DATA
            start_prepare_data = time.perf_counter()
            training_df, test_df, scaler = clustering.prepare_data(
                vectorized_data[i],isinstance(strategy, zero_padding.Zero_padding))
            end_prepare_data = time.perf_counter()
            elapsed_prepare_data = end_prepare_data - start_prepare_data
            results_prepare_data.append(elapsed_prepare_data)
            ("Made it")
            # CLUSTERING
            start_cluster = time.perf_counter()
            trained_kmeans_model = clustering.k_means(
                training_df, scaler, maxIterations, maxK)
            end_cluster = time.perf_counter()
            elapsed_cluster = end_cluster - start_cluster
            results_clustering.append(elapsed_cluster)

            # INFERENCING
            start_inference = time.perf_counter()
            clustering.k_means_inference(test_df, trained_kmeans_model)
            end_inference = time.perf_counter()
            elapsed_inference = end_inference - start_inference
            results_inference.append(elapsed_inference)
            
        average_prepare_data = sum(results_prepare_data) / len(results_prepare_data)
        print(
            f'== Average time taken preparing data based on {type(strategy).__name__}: {average_prepare_data:.6f} seconds for {args.rows} rows based on {args.runs} runs.')

        average_clustering = sum(results_clustering) / len(results_clustering)
        print(
            f'== Average time taken clustering based on {type(strategy).__name__}: {average_clustering:.6f} seconds for {args.rows} rows based on {args.runs} runs.')

        average_inference = sum(results_inference) / len(results_inference)
        print(
            f'== Average time taken inferencing based on {type(strategy).__name__}: {average_inference:.6f} seconds for {args.rows} rows based on {args.runs} runs.')


def time_evaluation() -> None:
    ...


if __name__ == "__main__":
    main()
