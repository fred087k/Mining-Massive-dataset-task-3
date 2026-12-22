import sys

from scripts import clean_data, build_trips, generate_trip_pairs
from results import compute_reference_distance, compute_spearman, compute_vector_distance, padding_distortion, reconstruction_error
from src import time_uniform_resampling, length_resampling, h3_grid_vector, zero_padding, final_value_padding, projection

import numpy as np
import pandas as pd
import shapely

import pickle

from pathlib import Path

SPEED = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
H3_RESOLUTION = int(sys.argv[2]) if len(sys.argv) > 2 else 7 
LENGHT_TIME_SAMPLING = int(sys.argv[3]) if len(sys.argv) > 3 else 10

PROJECT_DIR = Path(__file__).resolve().parent.parent
""" zero_cache = PROJECT_DIR / "csv" / "zero_vectorized.pkl" """
length_cache = PROJECT_DIR / "csv" / f"length_vectorized_speed_{SPEED:g}.pkl"
time_cache = PROJECT_DIR / "csv" / f"time_vectorized_speed_{SPEED:g}.pkl"
h3_cache = PROJECT_DIR / "csv" / f"h3_vectorized_speed_{SPEED:g}.pkl"

# NOTE: for faster testing/debugging
clean_path = PROJECT_DIR / "csv" / "nari_dynamic_clean.csv"
trips_path = PROJECT_DIR / "csv" / "nari_trips.csv"
pairs_path = PROJECT_DIR / "csv" / "pairs.csv"
pair_distances_path = PROJECT_DIR / "csv" / f"pair_distances_speed_{SPEED:g}.csv"

def main():
    # NOTE: BUILDING AND CLEANING ARE DONE IN THE median_speed.py file now. WAS NOT NECESSARY FOR EACH RUN.
    
    # 1 - BUILD AND CLEAN
    # # 1.1 clean data
    # clean_path = clean_data.clean_data()
    
    # # 1.2 build trips
    # trips_path = build_trips.build_trips(input_path=clean_path)
    
    # # 1.3 generate trip pairs
    pairs_path = generate_trip_pairs.generate_pairs(input_path=trips_path)
    
    # 2 - VECTORIZE
    
    # 2.1 Load trips
    print(f"loading trips from {trips_path}")
    trips = pd.read_csv(trips_path, usecols=["trip_id", "n_points", "wkt"])
    
    # NOTE: Fixed value. Scaled in make_scaling.py together with resolution of H3
    intervals = 10
    # 2.2 vector time-resample
    print("Vectorization using Time-Resample status: On-going")
    time_uniform_inst = time_uniform_resampling.Time_uniform_resampling(sampling_rate=intervals, speed=SPEED)
    if time_cache.exists():
        print("Cache exists: loading ...")
        time_vectorized = pickle.loads(time_cache.read_bytes())
    else:
        time_vectorized = time_uniform_inst.vectorize(trips)
        print("Writing vectors to cache ...")
        time_cache.write_bytes(pickle.dumps(time_vectorized))
    print("Vectorization using Time-Resample status: Done")
   
    # 2.3 vector length-resample
    print("Vectorization using Length-Resample status: On-going")
    length_inst = length_resampling.Length_resampling(length_intervals=intervals, speed=SPEED)
    if length_cache.exists():
        print("Cache exists: loading ...")
        length_vectorized = pickle.loads(length_cache.read_bytes())
    else:
        length_vectorized = length_inst.vectorize(trips)
        print("Writing vectors to cache ...")
        length_cache.write_bytes(pickle.dumps(length_vectorized))
    print("Vectorization using Length-Resample status: Done")
    
    # 2.4 vector zero-padding
    print("Vectorization using Zero-Padding status: On-going")
    zero_inst = zero_padding.Zero_padding(speed=SPEED)
    if not pair_distances_path.exists():
        zero_vectorized = zero_inst.vectorize(trips)
    print("Vectorization using Zero-Padding status: Done")
    
    # 2.5 vector last-value-padding
    print("Vectorization using Last-Value-Padding status: On-going")
    final_valv_inst = final_value_padding.Final_value_padding(speed=SPEED)
    if not pair_distances_path.exists():
        final_value_vectorized = final_valv_inst.vectorize(trips)
    print("Vectorization using Last-Value-Padding status: Done")

    # 2.6 vector H3
    print("Vectorization using H3 status: On-going")
    geoms = shapely.from_wkt(trips['wkt'].to_numpy())
    minLng, minLat, maxLng, maxLat = shapely.total_bounds(geoms)
    resolution = 7
    h3_inst = h3_grid_vector.H3_grid_vector(resolution=resolution, minLng=minLng, minLat=minLat, maxLng=maxLng, maxLat=maxLat)
    if h3_cache.exists():
        print("Cache exists: loading ...")
        h3_vectorized = pickle.loads(h3_cache.read_bytes())
    else:
        h3_vectorized = h3_inst.vectorize(trips)
        print("Writing vectors to cache ...")
        h3_cache.write_bytes(pickle.dumps(h3_vectorized))
    print("Vectorization using H3 status: Done")
    
    # 3 - RESULTS
    # 3.1 load pairs
    print(f"Loading pairs from {pairs_path}")
    pairs = pd.read_csv(pairs_path)
        
    # 3.2 PIPELINE FOR SPEARMAN
    coords = {
        trip_id: projection.to_xyt(w, SPEED)
        for trip_id, w in zip(trips["trip_id"], trips["wkt"])
    }
    
    # Loading data
    time_features = dict(time_vectorized)
    length_features = dict(length_vectorized)
    
    if pair_distances_path.exists():
        print(f"Pair distances exist: loading {pair_distances_path.name} ...")
        pair_distances = pd.read_csv(pair_distances_path)
        
        dtw_vector = pair_distances["dtw"].to_numpy()
        frechet_vector = pair_distances["frechet"].to_numpy()
        sspd_vector = pair_distances["sspd"].to_numpy()
        time_euclidean_vector = pair_distances["time_euclidean"].to_numpy()
        time_cosine_vector = pair_distances["time_cosine"].to_numpy()
        length_euclidean_vector = pair_distances["length_euclidean"].to_numpy()
        length_cosine_vector = pair_distances["length_cosine"].to_numpy()
        zero_euclidean_vector = pair_distances["zero_euclidean"].to_numpy()
        zero_cosine_vector = pair_distances["zero_cosine"].to_numpy()
        fv_euclidean_vector = pair_distances["final_value_euclidean"].to_numpy()
        fv_cosine_vector = pair_distances["final_value_cosine"].to_numpy()
        h3_euclidean_vector = pair_distances["h3_euclidean"].to_numpy()
        h3_cosine_vector = pair_distances["h3_cosine"].to_numpy()
        
    else: 
        # 3.2.1 compute reference distances
        print("Computing reference distances ...")
        print("DWT ...")
        dtw_vector = np.asarray([
            compute_reference_distance.dtw_distance(coords[a], coords[b])
            for a, b in zip(pairs["trip_a"], pairs["trip_b"])
        ])
        
        print("Frechet ...")
        frechet_vector = np.asarray([
            compute_reference_distance.frechet_distance(coords[a], coords[b])
            for a, b in zip(pairs["trip_a"], pairs["trip_b"])
        ])
        
        print("SSPD ...")
        sspd_vector = np.asarray([
            compute_reference_distance.sspd_distance(coords[a], coords[b])
            for a, b in zip(pairs["trip_a"], pairs["trip_b"])
        ])
        print("Reference distance calculation: Done")
        
        # 3.2.2 compute vector distances
        # 3.2.2.1 vector distance time-resample
        print("Computing vector distance for Time-Resample ...")
        print("euclidean ...")
        time_euclidean_vector = np.asarray([
            compute_vector_distance.euclidean_distance(time_features[a], time_features[b])
            for a, b in zip(pairs["trip_a"], pairs["trip_b"])
        ])
        
        print("cosine ...")
        time_cosine_vector = np.asarray([
            compute_vector_distance.cosine_distance(time_features[a], time_features[b])
            for a, b in zip(pairs["trip_a"], pairs["trip_b"])
        ])
        print("Vector distance Calculation for Time-Resample: Done")
        
        # 3.2.2.2 vector distance length-resample
        print("Computing vector distance for Length-Resample ...")
        print("euclidean ...")
        length_euclidean_vector = np.asarray([
            compute_vector_distance.euclidean_distance(length_features[a], length_features[b])
            for a, b in zip(pairs["trip_a"], pairs["trip_b"])
        ])
        
        print("cosine ...")
        length_cosine_vector = np.asarray([
            compute_vector_distance.cosine_distance(length_features[a], length_features[b])
            for a, b in zip(pairs["trip_a"], pairs["trip_b"])
        ])
        print("Vector distance Calculation for Length-Resample: Done")
        
        # 3.2.2.3 vector distance zero-padding
        n_points = dict(zip(trips["trip_id"], trips["n_points"]))
        
        print("Computing vector distance for Zero-Padding ...")
        zero_features = dict(zero_vectorized)
        zero_euclidean, zero_cosine = [], []
        for a, b in zip(pairs["trip_a"], pairs["trip_b"]):
            m = 3 * max(n_points[a], n_points[b])
            va, vb = zero_features[a][:m], zero_features[b][:m]
            zero_euclidean.append(compute_vector_distance.euclidean_distance(va, vb))
            zero_cosine.append(compute_vector_distance.cosine_distance(va, vb))
        zero_euclidean_vector, zero_cosine_vector = np.asarray(zero_euclidean), np.asarray(zero_cosine)
        print("Vector distance Calculation for Zero-Padding: Done")

        # 3.2.2.4 vector distance last-value-padding
        print("Computing vector distance for Last-Value-Padding ...")
        
        final_value_features = dict(final_value_vectorized)
        M = len(next(iter(final_value_features.values()))) // 3
        fv_euclidean, fv_cosine = [], []
        
        for a, b in zip(pairs["trip_a"], pairs["trip_b"]):
            m = max(n_points[a], n_points[b])
            tail = M -m
            va = np.asarray(final_value_features[a][:3 * m])
            vb = np.asarray(final_value_features[b][:3 * m])
            la, lb = va[-3:], vb[-3:]
            
            squared = np.sum((va - vb) ** 2) + tail * np.sum((la - lb) ** 2)
            dot = np.dot(va, vb) + tail * np.dot(la, lb)
            norm_a = np.sqrt(np.dot(va, va) + tail * np.dot(la, la))
            norm_b = np.sqrt(np.dot(vb, vb) + tail * np.dot(lb, lb))
            
            fv_euclidean.append(np.sqrt(squared))
            fv_cosine.append(1 - dot / (norm_a * norm_b))
        
        fv_euclidean_vector, fv_cosine_vector = np.asarray(fv_euclidean), np.asarray(fv_cosine)
        print("Vector distance Calculation for Last-Value-Padding: Done")

        del zero_vectorized, zero_features, final_value_vectorized, final_value_features
        
        # 3.2.2.5 vector distance h3
        print("Computing vector distance for H3 ...")
        h3_features = dict(h3_vectorized)
        print("euclidean ...")
        h3_euclidean_vector = np.asarray([
            compute_vector_distance.euclidean_distance(h3_features[a], h3_features[b], mode="grid")
            for a, b in zip(pairs["trip_a"], pairs["trip_b"])
        ])
        
        print("cosine ...")
        h3_cosine_vector = np.asarray([
            compute_vector_distance.cosine_distance(h3_features[a], h3_features[b], mode="grid")
            for a, b in zip(pairs["trip_a"], pairs["trip_b"])
        ])
        print("Vector distance Calculation for H3: Done")
        
        pair_distances = pairs.assign(
            dtw=dtw_vector, frechet=frechet_vector, sspd=sspd_vector,
            time_euclidean=time_euclidean_vector, time_cosine=time_cosine_vector,
            length_euclidean=length_euclidean_vector, length_cosine=length_cosine_vector,
            zero_euclidean=zero_euclidean_vector, zero_cosine=zero_cosine_vector,
            final_value_euclidean=fv_euclidean_vector, final_value_cosine=fv_cosine_vector,
            h3_euclidean=h3_euclidean_vector, h3_cosine=h3_cosine_vector
        )
        pair_distances.to_csv(PROJECT_DIR / "csv" / f"pair_distances_speed_{SPEED:g}.csv", index=False)  
        
    # 3.2.3 compute spearman between reference and vector distances
    # 3.2.3.1 spearman on time-resample
    print("Computing spearman for Time-Resample ...")
    # 3.2.3.1.1 DWT
    print("DWT ...")
    time_dwt_euclidean_spearman = compute_spearman.spearman(dtw_vector, time_euclidean_vector)
    time_dwt_cosine_spearman = compute_spearman.spearman(dtw_vector, time_cosine_vector)
    # 3.2.3.1.2 Frechet
    print("Frechet ...")
    time_frechet_euclidean_spearman = compute_spearman.spearman(frechet_vector, time_euclidean_vector)
    time_frechet_cosine_spearman = compute_spearman.spearman(frechet_vector, time_cosine_vector)   
    # 3.2.3.1.3 SSPD
    print("SSPD ...")
    time_sspd_euclidean_spearman = compute_spearman.spearman(sspd_vector, time_euclidean_vector)
    time_sspd_cosine_spearman = compute_spearman.spearman(sspd_vector, time_cosine_vector)

    # 3.2.3.2 spearman on length-resample
    print("Computing spearman for Length-Resample ...")
    # 3.2.3.2.1 DWT
    print("DWT ...")
    length_dwt_euclidean_spearman = compute_spearman.spearman(dtw_vector, length_euclidean_vector)
    length_dwt_cosine_spearman = compute_spearman.spearman(dtw_vector, length_cosine_vector)
    # 3.2.3.2.2 Frechet
    print("Frechet ...")
    length_frechet_euclidean_spearman = compute_spearman.spearman(frechet_vector, length_euclidean_vector)
    length_frechet_cosine_spearman = compute_spearman.spearman(frechet_vector, length_cosine_vector)   
    # 3.2.3.2.3 SSPD
    print("SSPD ...")
    length_sspd_euclidean_spearman = compute_spearman.spearman(sspd_vector, length_euclidean_vector)
    length_sspd_cosine_spearman = compute_spearman.spearman(sspd_vector, length_cosine_vector)

    # 3.2.3.3 spearman on zero-padding
    print("Computing spearman for Zero-Padding ...")
    # 3.2.3.3.1 DWT
    print("DWT ...")
    zero_dwt_euclidean_spearman = compute_spearman.spearman(dtw_vector, zero_euclidean_vector)
    zero_dwt_cosine_spearman = compute_spearman.spearman(dtw_vector, zero_cosine_vector)
    # 3.2.3.3.2 Frechet
    print("Frechet ...")
    zero_frechet_euclidean_spearman = compute_spearman.spearman(frechet_vector, zero_euclidean_vector)
    zero_frechet_cosine_spearman = compute_spearman.spearman(frechet_vector, zero_cosine_vector)   
    # 3.2.3.3.3 SSPD
    print("SSPD ...")
    zero_sspd_euclidean_spearman = compute_spearman.spearman(sspd_vector, zero_euclidean_vector)
    zero_sspd_cosine_spearman = compute_spearman.spearman(sspd_vector, zero_cosine_vector)

    # 3.2.3.4 spearman on last-value-padding
    print("Computing spearman for Last-Value-Padding ...")
    # 3.2.3.4.1 DWT
    print("DWT ...")
    fv_dwt_euclidean_spearman = compute_spearman.spearman(dtw_vector, fv_euclidean_vector)
    fv_dwt_cosine_spearman = compute_spearman.spearman(dtw_vector, fv_cosine_vector)
    # 3.2.3.4.2 Frechet
    print("Frechet ...")
    fv_frechet_euclidean_spearman = compute_spearman.spearman(frechet_vector, fv_euclidean_vector)
    fv_frechet_cosine_spearman = compute_spearman.spearman(frechet_vector, fv_cosine_vector)   
    # 3.2.3.4.3 SSPD
    print("SSPD ...")
    fv_sspd_euclidean_spearman = compute_spearman.spearman(sspd_vector, fv_euclidean_vector)
    fv_sspd_cosine_spearman = compute_spearman.spearman(sspd_vector, fv_cosine_vector)

    # 3.2.3.5 spearman on h3
    print("Computing spearman for H3 ...")
    # 3.2.3.5.1 DWT
    print("DWT ...")
    h3_dwt_euclidean_spearman = compute_spearman.spearman(dtw_vector, h3_euclidean_vector)
    h3_dwt_cosine_spearman = compute_spearman.spearman(dtw_vector, h3_cosine_vector)
    # 3.2.3.5.2 Frechet
    print("Frechet ...")
    h3_frechet_euclidean_spearman = compute_spearman.spearman(frechet_vector, h3_euclidean_vector)
    h3_frechet_cosine_spearman = compute_spearman.spearman(frechet_vector, h3_cosine_vector)   
    # 3.2.3.5.3 SSPD
    print("SSPD ...")
    h3_sspd_euclidean_spearman = compute_spearman.spearman(sspd_vector, h3_euclidean_vector)
    h3_sspd_cosine_spearman = compute_spearman.spearman(sspd_vector, h3_cosine_vector)

    spearman_results = pd.DataFrame([
        ("time", "dtw", "euclidean", time_dwt_euclidean_spearman),
        ("time", "dtw", "cosine", time_dwt_cosine_spearman),
        ("time", "frechet", "euclidean", time_frechet_euclidean_spearman),
        ("time", "frechet", "cosine", time_frechet_cosine_spearman),
        ("time", "sspd", "euclidean", time_sspd_euclidean_spearman),
        ("time", "sspd", "cosine", time_sspd_cosine_spearman),
        ("length", "dtw", "euclidean", length_dwt_euclidean_spearman),
        ("length", "dtw", "cosine", length_dwt_cosine_spearman),
        ("length", "frechet", "euclidean", length_frechet_euclidean_spearman),
        ("length", "frechet", "cosine", length_frechet_cosine_spearman),
        ("length", "sspd", "euclidean", length_sspd_euclidean_spearman),
        ("length", "sspd", "cosine", length_sspd_cosine_spearman),
        ("zero", "dtw", "euclidean", zero_dwt_euclidean_spearman),
        ("zero", "dtw", "cosine", zero_dwt_cosine_spearman),
        ("zero", "frechet", "euclidean", zero_frechet_euclidean_spearman),
        ("zero", "frechet", "cosine", zero_frechet_cosine_spearman),
        ("zero", "sspd", "euclidean", zero_sspd_euclidean_spearman),
        ("zero", "sspd", "cosine", zero_sspd_cosine_spearman),
        ("final_value", "dtw", "euclidean", fv_dwt_euclidean_spearman),
        ("final_value", "dtw", "cosine", fv_dwt_cosine_spearman),
        ("final_value", "frechet", "euclidean", fv_frechet_euclidean_spearman),
        ("final_value", "frechet", "cosine", fv_frechet_cosine_spearman),
        ("final_value", "sspd", "euclidean", fv_sspd_euclidean_spearman),
        ("final_value", "sspd", "cosine", fv_sspd_cosine_spearman),
        ("h3", "dtw", "euclidean", h3_dwt_euclidean_spearman),
        ("h3", "dtw", "cosine", h3_dwt_cosine_spearman),
        ("h3", "frechet", "euclidean", h3_frechet_euclidean_spearman),
        ("h3", "frechet", "cosine", h3_frechet_cosine_spearman),
        ("h3", "sspd", "euclidean", h3_sspd_euclidean_spearman),
        ("h3", "sspd", "cosine", h3_sspd_cosine_spearman),
    ], columns=["method", "reference", "vector_distance", "spearman"])
    
    spearman_results["speed"] = SPEED
    
    print("Writing results to csv/spearman.csv")
    spearman_results.to_csv(PROJECT_DIR / "csv" / f"spearman_speed_{SPEED:g}.csv", index=False)
    
    spearman = pd.concat(pd.read_csv(f) for f in (PROJECT_DIR / "csv").glob("spearman_speed_*.csv"))
    spearman.to_csv(PROJECT_DIR / "csv" / "spearman_total.csv", index=False)
    
    # 3.3 PIPELINE FOR RECONSTRUCTION ERROR / PADDING DISTORTION
    print("Computing reconstruction-error / paddiong-distortion for eligible strategies ...")
    # 3.3.1 compute reconstruction error for length resample
    print("reconstruction error for length resample ...")
    length_reconstruction = pd.DataFrame(
        [(trip_id, *reconstruction_error.reconstruction_error(coords[trip_id], features))
        for trip_id, features in length_features.items()], columns=["trip_id", "mean_error", "max_error"]
    )
    length_reconstruction.to_csv(PROJECT_DIR / "csv" / "reconstruction_error_length.csv", index=False)
    print("Done")
    
    # 3.3.2 compute reconstruction error for time resample
    print("reconstruction error for time resample ...")
    time_reconstruction = pd.DataFrame(
        [(trip_id, *reconstruction_error.reconstruction_error(coords[trip_id], features))
        for trip_id, features in time_features.items()], columns=["trip_id", "mean_error", "max_error"]
    )
    time_reconstruction.to_csv(PROJECT_DIR / "csv" / "reconstruction_error_time.csv", index=False)
    print("Done")
    
    # 3.3.3 compute padding distortion for zero-padding
    print("padding distortion for zero-padding ...")
    total_points = int(trips["n_points"].max())
        
    zero_distortion = padding_distortion.padding_distortion(pairs, coords, total_points, "zero")
    zero_distortion.to_csv(PROJECT_DIR / "csv" / f"padding_distortion_zero_speed_{SPEED:g}.csv", index=False)
    print("Done")
    
    # 3.3.4 compute padding distortion for last-value-padding
    print("reconstruction error for length resample ...")
    final_value_distortion = padding_distortion.padding_distortion(pairs, coords, total_points, "final_value")
    final_value_distortion.to_csv(PROJECT_DIR / "csv" / f"padding_distortion_final_value_{SPEED:g}.csv", index=False)
    print("Done")

    print("Results written to: "
          "csv/reconstruction_error_length.csv, "
          "csv/reconstruction_error_time.csv, "
          "csv/padding_distortion_zero.csv, "
          "csv/padding_distortion_final_value.csv")
    # 3.4 Clustering
    
    
    
    
if __name__ == "__main__":
    main()