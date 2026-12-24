## Allows us to access files from another folder.
import os, sys
from pyspark import StorageLevel

proj_dir = os.path.join(sys.prefix, "Library", "share", "proj")   # Windows conda
if not os.path.exists(proj_dir):
    proj_dir = os.path.join(sys.prefix, "share", "proj")          # Linux/macOS

if os.path.exists(proj_dir):
    os.environ["PROJ_DATA"] = proj_dir
    os.environ["PROJ_LIB"] = proj_dir
    
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pyspark.ml.clustering import KMeans, BisectingKMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.sql import SparkSession
from pyspark.ml.linalg import DenseVector, SparseVector, Vectors
from pyspark.ml.feature import (
    Imputer,
    VectorAssembler,
    StandardScaler,
    Normalizer
)
from pyspark.ml import PipelineModel
from src import time_uniform_resampling, length_resampling, h3_grid_vector, zero_padding, final_value_padding, vectorization_interface
from pyspark.ml.linalg import Vectors
import pandas as pd
import matplotlib.pyplot as plt
import shapely
import argparse
import gc

"""
Implements normal k-means clusterring.

DOES NOT WORK FOR H3_VECTORIZATION.
- PROBLEM: The resulting centraoids are exactly the same positions, therefore spark sees k=1 and that is not allowed.
--- I think it is due to the extreme sparsity of the data, but unsure?
--- Have tried to fix with normalizing the data and using the cosine measure, but I don't think it helped

CLI args:
--rows
--intervals
--maxK
--maxIterations
--numPartitions


ACCESSING LOGS FOR PYSPARK MEMORY USAGE.

SPARK_HISTORY_OPTS="-Dspark.history.fs.logDirectory=/tmp/spark-events/eventlog_v2_local-1797698708762" \
/home/lasse/.local/lib/python3.14/site-packages/pyspark/sbin/start-history-server.sh



"""


PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT = PROJECT_DIR / "csv" / "nari_trips.csv"



# log_dir = os.path.abspath("tmp/spark-events")
# os.makedirs(log_dir, exist_ok=True)

# log_uri = "file://" + log_dir





# master = os.environ.get("SPARK_MASTER", "local[*]")

MEDIAN_SPEED = 4.69

def main():
    ...
    # args = parse_args()
    # # The spark ui hosted on :4040. 
    
    # df = pd.read_csv(INPUT, delimiter=',')

    # # NOTE This is for h3_grid_vector to run, ucomment when running on h3_grid, also important h3_grid runs on pyspark SparseVector
    # geoms = shapely.from_wkt(df['wkt'].to_numpy())
    # minLng, minLat, maxLng, maxLat = shapely.total_bounds(geoms)
    # resolution = 7
    
    # vector_strategies: list[vectorization_interface.Vectorization_interface] = [
    #     # time_uniform_resampling.Time_uniform_resampling(MEDIAN_SPEED,args.time_resolution),
    #     length_resampling.Length_resampling(MEDIAN_SPEED, args.length_resolution),
    #     # zero_padding.Zero_padding(MEDIAN_SPEED),
    #     # final_value_padding.Final_value_padding(MEDIAN_SPEED),
    #     # h3_grid_vector.H3_grid_vector(resolution= resolution, minLng= minLng, minLat= minLat, maxLng= maxLng, maxLat= maxLat)
    # ]
    
    # for strategy in vector_strategies:
    #     # Kmeans++
    #     vectorized_data = strategy.vectorize(df[:args.rows])
    #     is_grid = isinstance(strategy, h3_grid_vector.H3_grid_vector)
    #     training_df, test_df, scaler = prepare_data(vectorized_data, isinstance(strategy, zero_padding.Zero_padding), args.numPartitions)
    #     trained_kmeans_model = k_means(training_df, scaler, args.maxIterations, args.maxK, is_grid=is_grid)
    #     results = k_means_inference(test_df, trained_kmeans_model, is_grid=is_grid)
    #     print(f"\nK-means++ using {strategy.__class__.__name__} achieved silhoutte score on test data: {results}\n")

    #     # Bisecting k-means
    #     # vectorized_data = strategy.vectorize(df[:args.rows])
    #     # is_grid = isinstance(strategy, h3_grid_vector.H3_grid_vector)
    #     # training_df, test_df, scaler = prepare_data(vectorized_data, isinstance(strategy, zero_padding.Zero_padding))
    #     # trained_kmeans_model = bisecting_kmeans(training_df, scaler, args.maxIterations, args.maxK, is_grid=is_grid)
    #     # results = k_means_inference(test_df, trained_kmeans_model, is_grid=is_grid)
    #     # print(f"\nBisecting k-means using {strategy.__class__.__name__} achieved silhoutte score on test data: {results}\n")

def get_spark(driver_memory="16g"):
    return (
        SparkSession.builder
        .master("local[4]")
        .config("spark.driver.memory", driver_memory)
        .config("spark.driver.maxResultSize", "4g")
        .config("spark.memory.fraction", "0.6")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.shuffle.partitions", "32")
        .getOrCreate()
    )
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=1000) # size of df
    parser.add_argument("--time_resolution", type=int, default=10) # length of vectors in the resampling methods
    parser.add_argument("--length_resolution", type=int, default=6) # for the k means alg
    parser.add_argument("--maxIterations", type=int, default=50) # for the k means alg
    parser.add_argument("--numPartitions", type=int, default=32) # for the pyspark distribution of work
    return parser.parse_args()

    
def k_means_inference(test_df, trained_pipeline_model, is_grid = False, verbose=True) -> float:
    """
    Given alrady calculated centroids (trained_pipeline_model), returns the silhoutte score based on test data.
    """
    
    is_sparse = isinstance(trained_pipeline_model.stages[0], Normalizer)
    kmeans_metric = "cosine" if is_sparse and is_grid else "squaredEuclidean"
    
    # to stop crash if clusters < 2
    test_predictions = trained_pipeline_model.transform(test_df) # .cache()
    if test_predictions.select("cluster").distinct().count() < 2:
        if verbose:
            print("Warning: Test predictions collapsed into < 2 clusters. Returning silhouette = -1.0")
            print("Amount of trips in each cluster:")
        test_predictions.groupBy("cluster").count().show()
        return -1.0
    
    if verbose:
        print("Amount of trips in each cluster (inference):")
    test_predictions.groupBy("cluster").count().show()
    
    evaluator= ClusteringEvaluator(featuresCol="scaled_features", predictionCol="cluster", distanceMeasure=kmeans_metric)
    silhouette = evaluator.evaluate(test_predictions)   

    return silhouette    

# def bisecting_kmeans(training_df, scaler, maxIterations, max_k, is_grid = False):
#     """BISECTING KMEANS"""
#     is_sparse = isinstance(scaler, Normalizer)

#     if is_sparse:                                                    # If Transformer, no .fit needed
#         scaled_training_model = scaler.transform(training_df)
#     else:                                                            # If Estimator, .fit() is needed
#         scaled_model = scaler.fit(training_df)
#         scaled_training_model = scaled_model.transform(training_df) # .cache()
            
#     evaluator = ClusteringEvaluator(
#         featuresCol="scaled_features",
#         predictionCol="cluster",
#         metricName="silhouette",
#         distanceMeasure= "cosine" if is_grid else "squaredEuclidean" # Everybody except h3 vectorization should use Euclidean
#         )   
    
#     dis_metric = "cosine" if is_grid else "euclidean" # Everybody except h3 vectorization should use Euclidean
    
#     silhoutte_scores = {}
#     SSE_scores = {}
#     trained_models = {}
    
#     # Initialize k-means with optimal value of k based on training cost (SSE) and Silhoutte Score
#     for k in range(2,max_k+1):
#         kmeans = BisectingKMeans(distanceMeasure=dis_metric) \
#             .setK(k) \
#             .setSeed(1) \
#             .setMaxIter(maxIterations) \
#             .setMinDivisibleClusterSize(1.0) \
#             .setFeaturesCol("scaled_features") \
#             .setPredictionCol("cluster") \
            
#         model = kmeans.fit(scaled_training_model)
#         predictions = model.transform(scaled_training_model)
        
#         # apply on training data
#         silhoutte_scores[k] = evaluator.evaluate(predictions)
#         SSE_scores[k] = model.summary.trainingCost
#         trained_models[k] = model
        
#     k = max(silhoutte_scores,key=silhoutte_scores.get)
#     kmeans_final = trained_models[k]
        
#     print("BISECTING KMEANS: The cost of each possible k (Elbow Method):")
#     print(SSE_scores)
#     print("BISECTING KMEANS: The Silhoutte Score of each possible k:")
#     print(silhoutte_scores)
#     print(f"BISECTING KMEANS: Optimal k must be: {k}")
    
#     # print("Cluster Centers: ")
#     # for center in kmeans_final.clusterCenters():
#     #     print(center)
        
#     final_pipeline_model = PipelineModel(stages=[scaler if is_sparse else scaled_model, kmeans_final])
        
#     return final_pipeline_model

def k_means(training_df, scaler, maxIterations, max_k, seed=1, is_grid = False, verbose=True):
    """
    Tunes hyperparameters, trains based on given training data and returns calculated centroid positions in the full PipelineModel instance.
    """
    
    is_sparse = isinstance(scaler, Normalizer)

    if is_sparse:                                                    # If Transformer, no .fit needed
        scaled_training_model = scaler.transform(training_df)
    else:                                                            # If Estimator, .fit() is needed
        scaled_model = scaler.fit(training_df)
        scaled_training_model = scaled_model.transform(training_df) # .cache()
            
    evaluator = ClusteringEvaluator(
        featuresCol="scaled_features",
        predictionCol="cluster",
        metricName="silhouette",
        distanceMeasure= "cosine" if is_grid else "squaredEuclidean" # Everybody except h3 vectorization should use Euclidean
        )   
    
    dis_metric = "cosine" if is_grid else "euclidean" # Everybody except h3 vectorization should use Euclidean
    
    total_rows = scaled_training_model.count()
    min_obs_per_cluster = max(2, int(total_rows * 0.01))

    silhoutte_scores = {}   # Stores true scores for accurate plotting
    valid_k_scores = {}     # Stores only valid k's for model selection
    SSE_scores = {}
    trained_models = {}
    
    # Initialize k-means with optimal value of k based on training cost (SSE) and Silhoutte Score
    for k in range(2,max_k+1):
        kmeans = KMeans(distanceMeasure=dis_metric) \
            .setK(k) \
            .setSeed(seed) \
            .setMaxIter(maxIterations) \
            .setFeaturesCol("scaled_features") \
            .setPredictionCol("cluster") \
            .setInitMode("k-means||") \
            .setInitSteps(5) \
            .setTol(1e-4) # CHECK-HELPS SPREAD OUT CENTROIDS MORE ON LARGER DATASETS?
            
        model = kmeans.fit(scaled_training_model)
        cluster_sizes = model.summary.clusterSizes
        
        # guard against not moving cluster collapse
        if sum(size > 0 for size in cluster_sizes) < 2:
            score = float("nan")
        else:
            predictions = model.transform(scaled_training_model)
            score = evaluator.evaluate(predictions)
        
        silhoutte_scores[k]=score
        SSE_scores[k] = model.summary.trainingCost
        trained_models[k] = model
        
        # Only add to selection pool if every cluster meets the 0.005% threshold
        if len(cluster_sizes) == k and all(size >= min_obs_per_cluster for size in cluster_sizes):
            valid_k_scores[k] = score
        elif verbose:
            print(f"Skipping k={k} for selection (sizes: {cluster_sizes}, true silhouette: {score:.4f}) (min needed is {min_obs_per_cluster})")
            
    # pick the best k from valid candidates with fallback to overall best if none qualify
    if valid_k_scores:
        best_k = max(valid_k_scores, key=valid_k_scores.get)
    else:
        if verbose:
            print("Warning: No k met the 0.005% threshold. Falling back to overall highest silhouette.")
        best_k = max(silhoutte_scores, key=silhoutte_scores.get)
    
    kmeans_final = trained_models[best_k]
    
    if verbose:
        print("KMEANS||: The cost of each possible k (Elbow Method):")
        print(SSE_scores)
        print("KMEANS||: The Silhoutte Score of each possible k:")
        print(silhoutte_scores)
        print(f"KMEANS||: Optimal k must be: {best_k}")
    
    # print("Cluster Centers: ")
    # for center in kmeans_final.clusterCenters():
    #     print(center)
        
    final_pipeline_model = PipelineModel(stages=[scaler if is_sparse else scaled_model, kmeans_final])
        
    return final_pipeline_model
        
def prepare_data(vectorized_data, is_zero_pad, numPartitions, seed=1):
    """
    Recieves our vectorized data, and:
    1. transforms it into ml spark vectors and dataframe
    2. splits it into training and test sets, based on fixed seeds (0 up to |runs|-1.)
    3. prepares a z-score standardization or an l2-normalized object.
    """
    spark = get_spark()
    # print(f"Spark UI:{spark.sparkContext.uiWebUrl}")
    
    # Build data in batches as to not overload ram
    batch_size = 5000
    df = None
    for i in range(0, len(vectorized_data), batch_size):
        batch = [(name, _make_spark_vec(trip)) for name, trip in vectorized_data[i:i + batch_size]]
        batch_df = spark.createDataFrame(batch, ["name", "features"])
        df = batch_df if df is None else df.union(batch_df)
        del batch
        gc.collect()
    
    df = df.coalesce(numPartitions)
    
    sample_vec = df.select("features").na.drop().first()[0] 

    if isinstance(sample_vec, DenseVector) and not is_zero_pad:
        scaler = StandardScaler(
        inputCol="features",
        outputCol="scaled_features",
        withStd=True,
        withMean=True)
    else:
        scaler = Normalizer(
            inputCol="features",
            outputCol="scaled_features",
            p=2.0,
        )
    
    #Splitting into training and test data
    training_df, test_df = df.randomSplit([0.8, 0.2],seed=seed)
    
    training_df.persist(StorageLevel.MEMORY_AND_DISK)
    test_df.persist(StorageLevel.MEMORY_AND_DISK)
        
    return training_df, test_df, scaler

def _make_spark_vec(trip):
    if isinstance(trip, SparseVector):
        return trip
    if isinstance(trip, list):
        nonzero = [(i, v) for i, v in enumerate(trip) if v != 0]
        if len(nonzero) < len(trip) / 2:
            return Vectors.sparse(
                len(trip),
                [i for i, _ in nonzero],
                [v for _, v in nonzero])
    return Vectors.dense(trip)



# def get_silhoutte_width_score(predictionss) -> None:
#     # Evaluate clustering by computing Silhouette score
#     evaluator = ClusteringEvaluator(
#         featuresCol="scaled_features",
#         predictionCol="cluster",
#         metricName="silhouette"
#         )   
    
#     silhouette = evaluator.evaluate(predictionss)
#     print("Silhouette with squared euclidean distance = " + str(silhouette))









##### UNUSED ######
def plot_result_of_clustering(test_predictions, kmeans_model) -> None:
    """
    WORK IN PROGRESS - NOT USEFUL ATM, AS THE DATA IS MULTIDIMENSIONAL AND THE PLOT IS 2D :(
    """
    centers = kmeans_model.clusterCenters()
    
    plot_df = (
    test_predictions.select(
        "scaled_features", "cluster"
    )
    .sample(fraction=0.8, seed=42)  # Adjust fraction based on dataset size
    .limit(5000)
    .toPandas()
    )

    # Extract the first two features (index 0 and 1) for 2D plotting
    x = plot_df["scaled_features"].apply(lambda v: v[0])
    y = plot_df["scaled_features"].apply(lambda v: v[1])

    # Plot the data points and centroids
    plt.figure(figsize=(8, 6))
    plt.scatter(x, y, c=plot_df["cluster"], cmap="viridis", alpha=0.5, s=15)
    plt.scatter(
        centers[0],
        centers[1],
        c="red",
        marker=".",
        s=200,
        label="Cluster Centers",
    )

    plt.xlabel("Feature 0")
    plt.ylabel("Feature 1")
    plt.title("K-Means Clusters & Centers")
    plt.legend()
    plt.show()
    


if __name__ == "__main__":
    main()