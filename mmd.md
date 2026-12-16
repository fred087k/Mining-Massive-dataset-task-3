SEMI FOLDER STRUCTURE
- scripts/
- results/
- figures/
- src/
- configs/

DATA PREPARATION AND TRIP BUILDING
- **[x] Patrick** Clean the data as discussed (Spark?) scripts/clean_data.py
- **[x] Patrick** Build trips based on discription scripts/build_trips.py
- **[ ] Patrick** plot trips on qgis and do visual inspection

VECTORIZATION METHODS
- **[x]** **Frederik** We need one shared interface:
    trips table -> algorithm -> list((trip_id, features))

All these implementing the same interface:
- **[x] Frederik** src/zero_padding.py
- **[x] Frederik** src/final_value_padding.py
- **[x] Lasse** src/time_uniform_resampling.py
- **[x] Lasse** src/length_resampling.py
- **[x] Frederik** src/h3_grid_vector.py

CONTROLLED VARIANTS
- Build semi-synthetic trips as discussed scripts/build_semi-synthetic_data.py

EVALUATIN AND REFERENCES
- **[ ] Patrick** resample trips to generate pairs (save pairings (trip_id))
- **[ ] Frederik** results/compute_vector_distance.py (Euclidean/Cosine)
- **[ ] Patrick** results/compute_reference_distance.py
- **[X] Patrick** results/compute_spearman.py
- **[X] Patrick** results/compute_reference_distance.py
- **[ ] Patrick** results/compute_spearman.py
- **[ ] Patrick** results/reconstruction_error.py (Fréchet between n-point polyline and original trip)
- **[ ] Patrick** results/padding_distortion.py (distance between pairs of similar length and not similar length)
- **[ ] Patrick** results/ARI_NMI.py
- **[ ] Lasse** src/clustering.py

- **[ ] Lasse** results/silhouettes.py
- **[ ] Lasse** Time each stage: trip building, vectorization, clustering, evaluation
    results/timing_"METHOD".py (opdeles per metode)

TUNING
- Before running final experiments, we commit to a tuning based an a training sample.

SCALABILITY
- Make a table with variations across:
    - data_size
    - trajectory_length
    - vector_dimension
    - cluster_count
    - temporal_shifts
    - parallel_scaling (if possible)

ANALYSIS
- scripts/make_results.py
