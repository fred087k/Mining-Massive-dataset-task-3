## Allows us to access files from another folder.
import os, sys
proj_dir = os.path.join(sys.prefix, "Library", "share", "proj")   # Windows conda
if not os.path.exists(proj_dir):
    proj_dir = os.path.join(sys.prefix, "share", "proj")          # Linux/macOS

if os.path.exists(proj_dir):
    os.environ["PROJ_DATA"] = proj_dir
    os.environ["PROJ_LIB"] = proj_dir

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pyspark.ml.clustering import KMeans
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
from scipy.sparse import issparse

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


TODO: 
- Hypertune starting centroids placements?

"""


PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT = PROJECT_DIR / "csv" / "nari_trips.csv"


parser = argparse.ArgumentParser()
parser.add_argument("--rows", type=int, default=1000) # size of df
parser.add_argument("--intervals", type=int, default=10) # length of vectors in the resampling methods
parser.add_argument("--maxK", type=int, default=6) # for the k means alg
parser.add_argument("--maxIterations", type=int, default=50) # for the k means alg
parser.add_argument("--numPartitions", type=int, default=8) # for the pyspark distribution of work
args = parser.parse_args()

master = os.environ.get("SPARK_MASTER", "local[*]")
# Needs enough ressources, otherwise will crash
spark = (
    SparkSession.builder
    .appName("Clustering")
    .master(master)
    .config("spark.driver.memory", "12g")
    .config("spark.driver.maxResultSize", "4g")
    .getOrCreate()
)


def main():
    
    # The spark ui hosted on :4040. 
    print(f"Spark UI:{spark.sparkContext.uiWebUrl}")
    
    df = pd.read_csv(INPUT, delimiter=',')

    # NOTE This is for h3_grid_vector to run, ucomment when running on h3_grid, also important h3_grid runs on pyspark SparseVector
    geoms = shapely.from_wkt(df['wkt'].to_numpy())
    minLng, minLat, maxLng, maxLat = shapely.total_bounds(geoms)
    resolution = 7
    

    # NOTE When you want another vectorization strategy just uncomment it
    vector_strategies: list[vectorization_interface.Vectorization_interface] = [
        # time_uniform_resampling.Time_uniform_resampling(args.intervals),
        # length_resampling.Length_resampling(args.intervals),
        zero_padding.Zero_padding(),
        # final_value_padding.Final_value_padding(),
        
        # Does not work currently.
        # h3_grid_vector.H3_grid_vector(resolution= resolution, minLng= minLng, minLat= minLat, maxLng= maxLng, maxLat= maxLat)
    ]
    
    for strategy in vector_strategies:
        vectorized_data = strategy.vectorize(df[:args.rows])
        is_grid = isinstance(strategy, h3_grid_vector.H3_grid_vector)
        training_df, test_df, scaler = prepare_data(vectorized_data, isinstance(strategy, zero_padding.Zero_padding))
        trained_kmeans_model = k_means(training_df, scaler, args.maxIterations, args.maxK, is_grid=is_grid)
        results = k_means_inference(test_df, trained_kmeans_model, is_grid=is_grid)
        print(f"{strategy.__class__.__name__} achieved silhoutte score on test data: {results}")


def k_means_inference(test_df, trained_pipeline_model, is_grid = False) -> float:
    """
    Given alrady calculated centroids (trained_pipeline_model), returns the silhoutte score based on test data.
    """
    
    is_sparse = isinstance(trained_pipeline_model.stages[0], Normalizer)
    for i, stage in enumerate(trained_pipeline_model.stages):
        print(i, type(stage), stage)
        
    kmeans_metric = "cosine" if is_sparse and is_grid else "squaredEuclidean"
    
    test_predictions = trained_pipeline_model.transform(test_df) # .cache()
    evaluator= ClusteringEvaluator(featuresCol="scaled_features", predictionCol="cluster", distanceMeasure=kmeans_metric)
    silhouette = evaluator.evaluate(test_predictions)

    return silhouette    

def bisecting_kmeans():
    ...

def k_means(training_df, scaler, maxIterations, max_k, is_grid = False):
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
    
    silhoutte_scores = {}
    SSE_scores = {}
    trained_models = {}
    # Initialize k-means with optimal value of k based on training cost (SSE) and Silhoutte Score
    
    for k in range(2,max_k+1):
        kmeans = KMeans(distanceMeasure=dis_metric) \
            .setK(k) \
            .setSeed(1) \
            .setMaxIter(maxIterations) \
            .setFeaturesCol("scaled_features") \
            .setPredictionCol("cluster") \
            .setInitMode("k-means||") \
            .setInitSteps(2)
            
        model = kmeans.fit(scaled_training_model)
        predictions = model.transform(scaled_training_model)
        
        # apply on training data
        silhoutte_scores[k] = evaluator.evaluate(predictions)
        SSE_scores[k] = model.summary.trainingCost
        trained_models[k] = model
        
    k = max(silhoutte_scores,key=silhoutte_scores.get)
    kmeans_final = trained_models[k]
        
    print("The cost of each possible k (Elbow Method):")
    print(SSE_scores)
    print("The Silhoutte Score of each possible k:")
    print(silhoutte_scores)
    print(f"Optimal k must be: {k}")
    
    print("Cluster Centers: ")
    for center in kmeans_final.clusterCenters():
        print(center)
        
    final_pipeline_model = PipelineModel(stages=[scaler if is_sparse else scaled_model, kmeans_final])
        
    return final_pipeline_model
        
def prepare_data(vectorized_data, is_zero_pad):
    """
    Recieves our vectorized data, and:
    1. transforms it into ml spark vectors and dataframe
    2. splits it into training and test sets, NOTE: THIS IS NOT STRICTLY NECESSARY.
    3. prepares a z-score standardization or an l2-normalized object.
    """
    
    rows = [(name, _make_spark_vec(trip)) for name, trip in vectorized_data]
    
    # num_partitions = spark.sparkContext.defaultParallelism * 2 # 2x available cpu cores
    # num_partitions = 8
    
    df = spark.createDataFrame(rows, ["name", "features"]).repartition(args.numPartitions)
    
    sample_vec = df.select("features").na.drop().first()[0] ## NOTE: FIX HER FREDERIK
    
    # print(sample_vec)
    print(f"DENSE VECTOR: {isinstance(sample_vec, DenseVector)}")
    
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
    training_df, test_df = df.randomSplit(
    [0.8, 0.2],
    seed=42
    )
    
    training_df.cache()
        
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