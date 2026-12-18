from scripts import clean_data, build_trips, generate_trip_pairs
from results import clustering, compute_reference_distance, compute_spearman, compute_vector_distance, padding_distortion, reconstruction_error
from src import time_uniform_resampling, length_resampling, h3_grid_vector, zero_padding, final_value_padding, vectorization_interface

import numpy as np
import pandas as pd
import shapely

PROJECT_DIR = Path(__file__).resolve().parent.parent

def main():
    # 1 - BUILD AND CLEAN
    # 1.1 clean data
    clean_path = clean_data.clean_data()
    
    # 1.2 build trips
    trips_path = build_trips.build_trips(input_path=clean_path)
    
    # 1.3 generate trip pairs
    pairs_path = generate_trip_pairs.generate_pairs(input_path=trips_path)
    
    # 2 - VECTORIZE
    # 2.1 Load trips
    trips = pd.read_csv(trips_path, usecols=["trip_id", "wkt"])

    interval = 10 #NOTE maybe not fixed amount
    # 2.2 vector time-resample
    time_uniform_inst = time_uniform_resampling.Time_uniform_resampling(interval)
    time_vectorized = time_uniform_inst.vectorize(trips)
    # 2.3 vector length-resample
    length_inst = length_resampling.Length_resampling(interval)
    length_vectorized = length_inst.vectorize(trips)
    # 2.4 vector zero-padding
    zero_inst = zero_padding.Zero_padding()
    zero_vectorized = zero_inst.vectorize(trips)
    # 2.5 vector last-value-padding
    last_valv_inst = final_value_padding.Final_value_padding()
    last_value_vectorized = last_valv_inst.vectorize(trips)
    # 2.6 vector H3
    geoms = shapely.from_wkt(df['wkt'].to_numpy())
    minLng, minLat, maxLng, maxLat = shapely.total_bounds(geoms)
    resolution = 7
    h3_inst = h3_grid_vector.H3_grid_vector(resolution=resolution, minLng=minLng, minLat=minLat, maxLng=maxLng, maxLat=maxLat)
    h3_vectorized = h3_inst.vectorize(trips)
    
    # 3 - RESULTS
    # 3.1 load pairs
    pairs = pd.read_csv(pairs_path)
        
    # 3.2 PIPELINE FOR SPEARMAN
    coords = {
        trip_id: np.ascontiguousarray(np.asarray(shapely.from_wkt(w).coords)[:, :2])
        for trip_id, w in zip(trips["trip_id"], trips["wkt"])
    }
    
    # 3.2.1 compute reference distances
    dwt_vector = np.asarray([
        compute_reference_distance.dtw_distance(coords[a], coords[b])
        for a, b in zip(pairs["trip_a"], pairs["trip_b"])
    ])
    
    frechet_vector = np.asarray([
        compute_reference_distance.frechet_distance(coords[a], coords[b])
        for a, b in zip(pairs["trip_a"], pairs["trip_b"])
    ])
    
    sspd_vector = np.asarray([
        compute_reference_distance.sspd_distance(coords[a], coords[b])
        for a, b in zip(pairs["trip_a"], pairs["trip_b"])
    ])
    
    # 3.2.2 compute vector distances
    # 3.2.2.1 vector distance time-resample
    time_features = dict(time_vectorized)
    time_euclidean_vector = np.asarray([
        compute_vector_distance.euclidean_distance(time_features[a], time_features[b])
        for a, b in zip(pairs["trip_a"], pairs["trip_b"])
    ])
    
    time_cosine_vector = np.asarray([
        compute_vector_distance.cosine_distance(time_features[a], time_features[b])
        for a, b in zip(pairs["trip_a"], pairs["trip_b"])
    ])
    
    # 3.2.2.2 vector distance length-resample
    length_features = dict(length_vectorized)
    length_euclidean_vector = np.asarray([
        compute_vector_distance.euclidean_distance(length_features[a], length_features[b])
        for a, b in zip(pairs["trip_a"], pairs["trip_b"])
    ])
    
    length_cosine_vector = np.asarray([
        compute_vector_distance.cosine_distance(length_features[a], length_features[b])
        for a, b in zip(pairs["trip_a"], pairs["trip_b"])
    ])
    
    # 3.2.2.3 vector distance zero-padding
    zero_features = dict(zero_vectorized)
    zero_euclidean_vector = np.asarray([
        compute_vector_distance.euclidean_distance(zero_features[a], zero_features[b])
        for a, b in zip(pairs["trip_a"], pairs["trip_b"])
    ])
    
    zero_cosine_vector = np.asarray([
        compute_vector_distance.cosine_distance(zero_features[a], zero_features[b])
        for a, b in zip(pairs["trip_a"], pairs["trip_b"])
    ])
    
    # 3.2.2.4 vector distance last-value-padding
    last_value_features = dict(last_value_vectorized)
    lv_euclidean_vector = np.asarray([
        compute_vector_distance.euclidean_distance(last_value_features[a], last_value_features[b])
        for a, b in zip(pairs["trip_a"], pairs["trip_b"])
    ])
    
    lv_cosine_vector = np.asarray([
        compute_vector_distance.cosine_distance(last_value_features[a], last_value_features[b])
        for a, b in zip(pairs["trip_a"], pairs["trip_b"])
    ])
    
    # 3.2.2.5 vector distance h3
    h3_features = dict(h3_vectorized)
    h3_euclidean_vector = np.asarray([
        compute_vector_distance.euclidean_distance(h3_features[a], h3_features[b], mode="grid")
        for a, b in zip(pairs["trip_a"], pairs["trip_b"])
    ])
    
    h3_cosine_vector = np.asarray([
        compute_vector_distance.cosine_distance(h3_features[a], h3_features[b])
        for a, b in zip(pairs["trip_a"], pairs["trip_b"])
    ])
    
    # 3.2.3 compute spearman between reference and vector distances
    # 3.2.3.1 spearman on time-resample
    # 3.2.3.1.1 DWT
    time_dwt_euclidean_spearman = compute_spearman.spearman(dwt_vector, time_euclidean_vector)
    time_dwt_cosine_spearman = compute_spearman.spearman(dwt_vector, time_cosine_vector)
    # 3.2.3.1.2 Frechet
    time_frechet_euclidean_spearman = compute_spearman.spearman(frechet_vector, time_euclidean_vector)
    time_frechet_cosine_spearman = compute_spearman.spearman(frechet_vector, time_cosine_vector)   
    # 3.2.3.1.3 SSPD
    time_sspd_euclidean_spearman = compute_spearman.spearman(sspd_vector, time_euclidean_vector)
    time_sspd_cosine_spearman = compute_spearman.spearman(sspd_vector, time_cosine_vector)

    # 3.2.3.2 spearman on length-resample
    # 3.2.3.2.1 DWT
    length_dwt_euclidean_spearman = compute_spearman.spearman(dwt_vector, length_euclidean_vector)
    length_dwt_cosine_spearman = compute_spearman.spearman(dwt_vector, length_cosine_vector)
    # 3.2.3.2.2 Frechet
    length_frechet_euclidean_spearman = compute_spearman.spearman(frechet_vector, length_euclidean_vector)
    length_frechet_cosine_spearman = compute_spearman.spearman(frechet_vector, length_cosine_vector)   
    # 3.2.3.2.3 SSPD
    length_sspd_euclidean_spearman = compute_spearman.spearman(sspd_vector, length_euclidean_vector)
    length_sspd_cosine_spearman = compute_spearman.spearman(sspd_vector, length_cosine_vector)

    # 3.2.3.3 spearman on zero-padding
    # 3.2.3.3.1 DWT
    zero_dwt_euclidean_spearman = compute_spearman.spearman(dwt_vector, zero_euclidean_vector)
    zero_dwt_cosine_spearman = compute_spearman.spearman(dwt_vector, zero_cosine_vector)
    # 3.2.3.3.2 Frechet
    zero_frechet_euclidean_spearman = compute_spearman.spearman(frechet_vector, zero_euclidean_vector)
    zero_frechet_cosine_spearman = compute_spearman.spearman(frechet_vector, zero_cosine_vector)   
    # 3.2.3.3.3 SSPD
    zero_sspd_euclidean_spearman = compute_spearman.spearman(sspd_vector, zero_euclidean_vector)
    zero_sspd_cosine_spearman = compute_spearman.spearman(sspd_vector, zero_cosine_vector)

    # 3.2.3.4 spearman on last-value-padding
    # 3.2.3.4.1 DWT
    lv_dwt_euclidean_spearman = compute_spearman.spearman(dwt_vector, lv_euclidean_vector)
    lv_dwt_cosine_spearman = compute_spearman.spearman(dwt_vector, lv_cosine_vector)
    # 3.2.3.4.2 Frechet
    lv_frechet_euclidean_spearman = compute_spearman.spearman(frechet_vector, lv_euclidean_vector)
    lv_frechet_cosine_spearman = compute_spearman.spearman(frechet_vector, lv_cosine_vector)   
    # 3.2.3.4.3 SSPD
    lv_sspd_euclidean_spearman = compute_spearman.spearman(sspd_vector, lv_euclidean_vector)
    lv_sspd_cosine_spearman = compute_spearman.spearman(sspd_vector, lv_cosine_vector)

    # 3.2.3.5 spearman on h3
    # 3.2.3.5.1 DWT
    h3_dwt_euclidean_spearman = compute_spearman.spearman(dwt_vector, h3_euclidean_vector)
    h3_dwt_cosine_spearman = compute_spearman.spearman(dwt_vector, h3_cosine_vector)
    # 3.2.3.5.2 Frechet
    h3_frechet_euclidean_spearman = compute_spearman.spearman(frechet_vector, h3_euclidean_vector)
    h3_frechet_cosine_spearman = compute_spearman.spearman(frechet_vector, h3_cosine_vector)   
    # 3.2.3.5.3 SSPD
    h3_sspd_euclidean_spearman = compute_spearman.spearman(sspd_vector, h3_euclidean_vector)
    h3_sspd_cosine_spearman = compute_spearman.spearman(sspd_vector, h3_cosine_vector)

    spearman_results = pd.DataFrame([
        ("time", "dtw", "euclidean", time_dwt_euclidean_spearman),
        ("time", "dtw", "cosine", time_dwt_cosine_spearman),
        ("time", "frecheet", "euclidean", time_frechet_euclidean_spearman),
        ("time", "frechet", "cosine", time_frechet_cosine_spearman),
        ("time", "sspd", "euclidean", time_sspd_euclidean_spearman),
        ("time", "sspd", "cosine", time_sspd_cosine_spearman),
        ("length", "dtw", "euclidean", length_dwt_euclidean_spearman),
        ("length", "dtw", "cosine", length_dwt_cosine_spearman),
        ("length", "frecheet", "euclidean", length_frechet_euclidean_spearman),
        ("length", "frechet", "cosine", length_frechet_cosine_spearman),
        ("length", "sspd", "euclidean", length_sspd_euclidean_spearman),
        ("length", "sspd", "cosine", length_sspd_cosine_spearman),
        ("zero", "dtw", "euclidean", zero_dwt_euclidean_spearman),
        ("zero", "dtw", "cosine", zero_dwt_cosine_spearman),
        ("zero", "frecheet", "euclidean", zero_frechet_euclidean_spearman),
        ("zero", "frechet", "cosine", zero_frechet_cosine_spearman),
        ("zero", "sspd", "euclidean", zero_sspd_euclidean_spearman),
        ("zero", "sspd", "cosine", zero_sspd_cosine_spearman),
        ("last_value", "dtw", "euclidean", lv_dwt_euclidean_spearman),
        ("last_value", "dtw", "cosine", lv_dwt_cosine_spearman),
        ("last_value", "frecheet", "euclidean", lv_frechet_euclidean_spearman),
        ("last_value", "frechet", "cosine", lv_frechet_cosine_spearman),
        ("last_value", "sspd", "euclidean", lv_sspd_euclidean_spearman),
        ("last_value", "sspd", "cosine", lv_sspd_cosine_spearman),
        ("h3", "dtw", "euclidean", h3_dwt_euclidean_spearman),
        ("h3", "dtw", "cosine", h3_dwt_cosine_spearman),
        ("h3", "frecheet", "euclidean", h3_frechet_euclidean_spearman),
        ("h3", "frechet", "cosine", h3_frechet_cosine_spearman),
        ("h3", "sspd", "euclidean", h3_sspd_euclidean_spearman),
        ("h3", "sspd", "cosine", h3_sspd_cosine_spearman),
    ], columns=["method", "reference", "vector_distance", "spearman"])
    
    spearman_results.to_csv(PROJECT_DIR / "csv" / "spearman.csv", index=False)
    
    # 3.3 PIPELINE FOR RECONSTRUCTION ERROR / PADDING DISTORTION
    # 3.3.1 compute reconstruction error for length resample
    length_reconstruction = pd.DataFrame(
        [(trip_id, reconstruction_error.reconstruction_error(coords[trip_id], features))
        for trip_id, features in length_features.items()], columns=["trip_id", "mean_error", "max_error"]
    )
    length_reconstruction.to_csv(PROJECT_DIR / "csv" / "reconstruction_error_length.csv", index=False)
    
    # 3.3.2 compute reconstruction error for time resample
    time_reconstruction = pd.DataFrame(
        [(trip_id, reconstruction_error.reconstruction_error(coords[trip_id], features))
        for trip_id, features in time_features.items()], columns=["trip_id", "mean_error", "max_error"]
    )
    time_reconstruction.to_csv(PROJECT_DIR / "csv" / "reconstruction_error_time.csv", index=False)
    
    # 3.3.3 compute padding distortion for zero-padding
    trip_lengths = padding_distortion.load_trip_lengths(trips_path)
    
    zero_distortion = padding_distortion.padding_distortion(pairs, padding_distortion.to_arrays(zero_vectorized), trip_lengths)
    zero_distortion.to_csv(PROJECT_DIR / "csv" / "padding_distortion_zero.csv", index=False)
    
    # 3.3.4 compute padding distortion for last-value-padding
    last_value_distortion = padding_distortion.padding_distortion(pairs, padding_distortion.to_arrays(last_value_vectorized), trip_lengths)
    last_value_distortion.to_csv(PROJECT_DIR / "csv" / "padding_distortion_last_value.csv", index=False)

    # 3.4 Clustering
    
    
    # 3.5 Timing
    
    
    return
    
if __name__ == "__main__":
    main()