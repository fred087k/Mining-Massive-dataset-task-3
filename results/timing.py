
# Allows us to access files from another folder.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gc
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
import os
from pyspark.sql import SparkSession
import joblib

os.makedirs("vectorized_outputs", exist_ok=True)

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT = PROJECT_DIR / "csv" / "nari_trips.csv"

parser = argparse.ArgumentParser()
parser.add_argument("--percentageRows", type=float, default=0.10)
parser.add_argument("--time_resampling_resolution", type=int, default=1024)
parser.add_argument("--length_resampling_resolution", type=int, default=16)
parser.add_argument("--h3Resolution", type=int, default=4)
parser.add_argument("--speed", type=float, default=4.69)
parser.add_argument("--runs", type=int, default=1)
parser.add_argument("--numPartitions", type=int, default=8)
parser.add_argument("--skipPadding", action="store_true")
args = parser.parse_args()


"""
This timing tool helps time each phase of our setup. 
It returns the average seconds of #runs for each phase. 

HOW TO USE:

`python timing.py` will print the messages to your terminal with the default arguments.

For better overview, redirect the stream to a new textfile.
- `python timing.py > out.txt`


"""

def main():
    # print("\n-- Welcome to the timing setup -- \n")
    # system_info()
    # clean_data = time_data_cleaning() # FULL DATASET
    # trips = time_trip_building(clean_data) # FULL DATASET.
    
    # ÆNDRER TIL "trips" FINAL EDITION?
    df = pd.read_csv(INPUT, delimiter=',')
    
    # Randomly chosen subset for datasize with FIXED SEED
    df = df.sample(frac=args.percentageRows, random_state=42).reset_index(drop=True)

    vector_strategies, saved_paths = time_vectorization(df)

    del df
    gc.collect()
    
    time_kmeans_clustering(vector_strategies, saved_paths)
    # time_bisecting_kmeans_clustering(vector_strategies, vectorized_data)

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
    # print("\n *Maybe insert info from your graphic card here.* \n")

def time_data_cleaning() -> None:  # Skal dette også gøres med en average?
    print("\n -- Data Cleaning --")
    start = time.perf_counter()
    cleaned_data = clean_data.clean_data() 
    end = time.perf_counter()
    elapsed = end - start
    print(f'\n== Time taken cleaning data: {elapsed:.6f} seconds')
    return cleaned_data


def time_trip_building(clean_data) -> None:
    print("\n -- Trip Building --")
    results = []
    for _ in range(args.runs):
        start = time.perf_counter()
        trips = build_trips.build_trips(input_path=clean_data)
        end = time.perf_counter()
        elapsed = end - start
        results.append(elapsed)
    average = sum(results) / len(results)
    print(
        f'\n== Average time taken bulding *ALL* trajetories (based on {args.runs} runs): {average:.6f} seconds')
    return trips


def time_vectorization(df) -> None:
    print("\n -- Vectorization --")

    # Arguments for the H3 vector.
    geoms = shapely.from_wkt(df['wkt'].to_numpy())
    minLng, minLat, maxLng, maxLat = shapely.total_bounds(geoms)

    vector_strategies: list[vectorization_interface.Vectorization_interface] = [
        time_uniform_resampling.Time_uniform_resampling(args.time_resampling_resolution, args.speed),
        length_resampling.Length_resampling(args.length_resampling_resolution, args.speed),
        h3_grid_vector.H3_grid_vector(
            resolution=args.h3Resolution, minLng=minLng, minLat=minLat, maxLng=maxLng, maxLat=maxLat)
    ]
    
    if not args.skipPadding:
        vector_strategies.extend([
            zero_padding.Zero_padding(args.speed),
            final_value_padding.Final_value_padding(args.speed)
        ])
    else:
        print("Skipping Zero_padding and Final_value_padding for this run.")
    

    saved_paths = {}

    # vectorized_data = []
    for strategies in vector_strategies:
        strategy_name = type(strategies).__name__
        is_padding = isinstance(strategies, (zero_padding.Zero_padding, final_value_padding.Final_value_padding))
        should_save = not (args.skipPadding and is_padding)
        path = f"vectorized_outputs/{strategy_name}.joblib"
        results = []
        for i in range(args.runs):
            is_first_run = (i == 0)
            if is_first_run:
                print(f"run: {i}")
                
            start = time.perf_counter()
            
            vectorized = strategies.vectorize(df)
            if i == args.runs - 1:
                joblib.dump(vectorized, path, compress=0)
                saved_paths[strategy_name] = path
                
            end = time.perf_counter()
            
            elapsed = end - start
            results.append(elapsed)
            
            if i == args.runs - 1 and should_save:
                joblib.dump(vectorized, path, compress=0)
                saved_paths[strategy_name] = path

            if is_padding and i == 0:
                if is_first_run:
                    print(f"Largest point count from {strategy_name}: {len(vectorized[0][1]) // 3}")
            
            del vectorized
            gc.collect()
        
        # vectorized_data.append(vectorized)
            
        average = sum(results) / len(results)
        print(
            f'== Average time taken {type(strategies).__name__}: {average:.6f} seconds for {df.shape[0]} rows based on {args.runs} runs.')
        if isinstance(strategies, (length_resampling.Length_resampling)):
            print(f'divided into {args.length_resampling_resolution} points.')
        if isinstance(strategies, (time_uniform_resampling.Time_uniform_resampling)):
            print(f'divided into {args.time_resampling_resolution} points.')
        elif isinstance(strategies, h3_grid_vector.H3_grid_vector):
            print(f'with grid resolution {args.h3Resolution}.')
    return vector_strategies, saved_paths


def time_kmeans_clustering(vector_strategies, saved_paths) -> None:
    print("\n-- K-Means Clustering --")
    maxIterations=100
    maxK=16 ### ARGUMENTER BASERET PÅ FORESTILLINGER OMKRING HOVRDAN TRAJECTORY DATA BURDE CLUSTER (E.G "DOMAIN FIT"); DATA INDEHOLDEREN HÅNDFULD REELE SHIPPING LANES, PORTS ETC, SOM DATA BURDE CLUSTER OMKRING UANSET HVAD.
        
    for i, strategy in enumerate(vector_strategies):
        strategy_name = type(strategy).__name__
        print(strategy_name)
        
        
        current_vectorized = joblib.load(saved_paths[strategy_name])
        
        results_prepare_data = []
        results_clustering = []
        results_inference = []
        results_silhouette = []
        for e in range(args.runs):  
            # is_first_run = (i == 0)
            # if is_first_run:
            #     print(f"run: {i}")
            
            # PREPARING DATA
            # Split data, drawn randomly with seeds up from 0 up to |runs|.
            start_prepare_data = time.perf_counter()
            training_df, test_df, scaler = clustering.prepare_data(
                current_vectorized,isinstance(strategy, zero_padding.Zero_padding), args.numPartitions, seed=e)
            end_prepare_data = time.perf_counter()
            elapsed_prepare_data = end_prepare_data - start_prepare_data
            results_prepare_data.append(elapsed_prepare_data)
            
            # CLUSTERING
            # Each kmeans run with seed (e.g if runs=3, seeds=(0,1,2)).
            start_cluster = time.perf_counter()
            trained_kmeans_model = clustering.k_means(
                training_df, scaler, maxIterations, maxK,seed=e,is_grid=isinstance(strategy, h3_grid_vector.H3_grid_vector))
            end_cluster = time.perf_counter()
            elapsed_cluster = end_cluster - start_cluster
            results_clustering.append(elapsed_cluster)

            # INFERENCING
            start_inference = time.perf_counter()
            silhouette = clustering.k_means_inference(
                test_df, trained_kmeans_model, is_grid=isinstance(strategy, h3_grid_vector.H3_grid_vector))
            end_inference = time.perf_counter()
            elapsed_inference = end_inference - start_inference
            results_inference.append(elapsed_inference)

            
            results_silhouette.append(silhouette)
            
            training_df.unpersist()
            test_df.unpersist()
            gc.collect()
            
        del current_vectorized
        gc.collect()
            
        average_prepare_data = sum(results_prepare_data) / len(results_prepare_data)
        print(
            f'== Average time taken preparing data based on {type(strategy).__name__}: {average_prepare_data:.6f} seconds for {args.percentageRows} of data based on {args.runs} runs.')

        average_clustering = sum(results_clustering) / len(results_clustering)
        print(
            f'== Average time taken clustering based on {type(strategy).__name__}: {average_clustering:.6f} seconds for {args.percentageRows} of data based on {args.runs} runs.')

        average_inference = sum(results_inference) / len(results_inference)
        print(
            f'== Average time taken inferencing based on {type(strategy).__name__}: {average_inference:.6f} seconds for {args.percentageRows} of data based on {args.runs} runs.')

        average_silhouette = sum(results_silhouette) / len(results_silhouette)
        print(f'== Average silhouette score on test data based on {strategy_name}: {average_silhouette:.6f} based on {args.runs} runs')

# def time_bisecting_kmeans_clustering(vector_strategies, vectorized_data) -> None:
#     print("\n-- Bisecting K-Means Clustering --")
#     maxIterations=10
#     maxK=6
#     for i, strategy in enumerate(vector_strategies):
#         print(type(strategy).__name__)
        
#         results_prepare_data = []
#         results_clustering = []
#         results_inference = []
#         for e in range(args.runs):  
#             print("run: ", e)
            
#             # PREPARING DATA
#             start_prepare_data = time.perf_counter()
#             training_df, test_df, scaler = clustering.prepare_data(
#                 vectorized_data[i],isinstance(strategy, zero_padding.Zero_padding),seed=i)
#             end_prepare_data = time.perf_counter()
#             elapsed_prepare_data = end_prepare_data - start_prepare_data
#             results_prepare_data.append(elapsed_prepare_data)
            
#             # CLUSTERING
#             start_cluster = time.perf_counter()
#             trained_kmeans_model = clustering.k_means(
#                 training_df, scaler, maxIterations, maxK, seed=i)
#             end_cluster = time.perf_counter()
#             elapsed_cluster = end_cluster - start_cluster
#             results_clustering.append(elapsed_cluster)

#             # INFERENCING
#             start_inference = time.perf_counter()
#             clustering.k_means_inference(test_df, trained_kmeans_model)
#             end_inference = time.perf_counter()
#             elapsed_inference = end_inference - start_inference
#             results_inference.append(elapsed_inference)
            
#         average_prepare_data = sum(results_prepare_data) / len(results_prepare_data)
#         print(
#             f'== (Bisecting K-means) Average time taken preparing data based on {type(strategy).__name__}: {average_prepare_data:.6f} seconds for {args.percentageRows} of data based on {args.runs} runs.')

#         average_clustering = sum(results_clustering) / len(results_clustering)
#         print(
#             f'== (Bisecting K-means) Average time taken clustering based on {type(strategy).__name__}: {average_clustering:.6f} seconds for {args.percentageRows} of data based on {args.runs} runs.')

#         average_inference = sum(results_inference) / len(results_inference)
#         print(
#             f'== (Bisecting K-means) Average time taken inferencing based on {type(strategy).__name__}: {average_inference:.6f} seconds for {args.percentageRows} of data based on {args.runs} runs.')


def time_evaluation() -> None:
    ...


if __name__ == "__main__":
    main()
