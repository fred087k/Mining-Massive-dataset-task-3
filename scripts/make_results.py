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
    # 3.2.2.1 time-resample
    time_vectorized = None
    # 3.2.2.2 length-resample
    length_vectorized = None
    # 3.2.2.3 zero-padding
    zero_vectorized = None
    # 3.2.2.4 last-value-padding
    last_value_vectorized = None
    # 3.2.2.5 h3
    h3_vectorized = None
    
    # 3 - RESULTS
    # load pairs
    trips = pd.read_csv(trips_path, usecols=["trip_id", "wkt"])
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
    # 3.2.2.1 time-resample
    time_features = dict(time_vectorized)
    # 3.2.2.2 length-resample
    # 3.2.2.3 zero-padding
    # 3.2.2.4 last-value-padding
    # 3.2.2.5 h3
    
    # 3.2.3 compute spearman between reference and vector distances
    # 3.3 PIPELINE FOR RECONSTRUCTION ERROR / PADDING DISTORTION
    # 3.3.1 compute reconstruction error for length resample
    # 3.3.2 compute reconstruction error for time resample
    # 3.3.3 compute padding distortion for zero-padding
    # 3.3.4 compute padding distortion for last-value-padding
    return
    
if __name__ == "__main__":
    main()