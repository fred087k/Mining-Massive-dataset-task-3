SEMI FOLDER STRUCTURE
- scripts/
- results/
- figures/
- src/
- configs/

DATA PREPARATION AND TRIP BUILDING
- **[X] Patrick** Clean the data as discussed (Spark?) scripts/clean_data.py
- **[X] Patrick** Build trips based on discription scripts/build_trips.py

VECTORIZATION METHODS
- **[X]** **Frederik** We need one shared interface:
    trips table -> algorithm -> list((trip_id, features))

All these implementing the same interface:
- **[X] Frederik** src/zero_padding.py
- **[X] Frederik** src/final_value_padding.py
- **[X] Lasse** src/time_uniform_resampling.py
- **[X] Lasse** src/length_resampling.py
- **[X] Frederik** src/h3_grid_vector.py

CONTROLLED VARIANTS
- **[ ] Patrick**Build semi-synthetic trips as discussed scripts/build_semi-synthetic_data.py

EVALUATIN AND REFERENCES
- **[X] Patrick** resample trips to generate pairs (save pairings (trip_id))
- **[X] Frederik** results/compute_vector_distance.py (Euclidean/Cosine)
- **[X] Patrick** results/compute_reference_distance.py
- **[X] Patrick** results/compute_spearman.py
- **[X] Patrick** results/compute_reference_distance.py
- **[X] Patrick** results/compute_spearman.py
- **[X] Patrick** results/reconstruction_error.py (Fréchet between n-point polyline and original trip)
- **[X] Patrick** results/padding_distortion.py (distance between pairs of similar length and not similar length)
- **[ ] Patrick** results/ARI_NMI.py
- **[ ] Lasse** src/clustering.py
    regular k-means DONE
    cosine kmeans DONE
    bisecting kmeans TODO???

- **[x] Lasse** results/silhouettes.py
- **[ ] Lasse** Time each stage: trip building, vectorization, clustering, evaluation
    results/timing_"METHOD".py (opdeles per metode)
    MANGLER KUN EVALUATION(?)

TUNING
- **[x] Lasse** Before running final experiments, we commit to a tuning based an a training sample.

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
