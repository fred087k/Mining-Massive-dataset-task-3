## Allows us to access files from another folder.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    Imputer,
    VectorAssembler,
    StandardScaler
)
from src import time_uniform_resampling, length_resampling, h3_grid_vector, zero_padding, final_value_padding, vectorization_interface
from pyspark.ml.linalg import Vectors
import pandas as pd
import matplotlib.pyplot as plt
import shapely

"""

NOTE: uses euclidiean distance; however, our coordinates uses haversine vector. 
Not a problem for small distances, but can get distorted over large distances.

Dense vectors stores every value in a list, whhile sparse vectors only stores the non-zero values and their positions. 
PLEASE NOTE: IT IS NOT STRICTLY NECESSARY TO DO THE TEST/TRAIN SPLIT, AS WE ARE WORKING WITH UNSUPERVISED LEARNING. 
    HOWEVER, IT IS IMPLEMENTED HERE IF WE WANT TO USE IT. 


IDÉ TIL RAPPORT:
- Plot cluster centers på et kort (cluster center = average trip for this group)
    DETTE KRÆVER DOG, AT VÆRDIERNES SKALERING BLIVER REVERSED.
- plot nogle af de individuelle trajectories, sammen med deres average trajectory.

"""

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT = PROJECT_DIR / "csv" / "nari_trips.csv"

 # Create Spark session...?
spark = SparkSession.builder \
        .appName("MyFirstSparkApp") \
        .master("local[*]") \
        .getOrCreate()


def main():
    df = pd.read_csv(INPUT, delimiter=',')
    # NOTE: CONDENSED DATASET.

    # NOTE This is for h3_grid_vector to run, ucomment when running on h3_grid, also important h3_grid runs on pyspark SparseVector
    # geoms = shapely.from_wkt(df['wkt'].to_numpy())
    # minLng, minLat, maxLng, maxLat = shapely.total_bounds(geoms)
    # resolution = 7

    intervals = 10
    # NOTE When you want another vectorization strategy just uncomment it
    vector_strategies: list[vectorization_interface.Vectorization_interface] = [
        time_uniform_resampling.Time_uniform_resampling(intervals),
        # length_resampling.Length_resampling(intervals),
        # zero_padding.Zero_padding(),
        # final_value_padding.Final_value_padding(),
        # h3_grid_vector.H3_grid_vector(resolution= resolution, minLng= minLng, minLat= minLat, maxLng= maxLng, maxLat= maxLat)
    ]
    
    for i in vector_strategies:
        vectorized = i.vectorize(df[:1000])
        training_df, test_df, scaler = prepare_data(vectorized)
        kmeans_model, test_predictions, training_predictions = k_means_on_resampled(training_df,test_df, scaler, 3, 10)
        print("test:")
        get_silhoutte_width_score(test_predictions)
        print("training:")
        get_silhoutte_width_score(training_predictions)
    
    # NOTE: OVERVEJ AT LAV PCA FOR EN MENINGSFULD PLOT - DET NEDENSTÅEDNE BRUGER KUN TO FEATURES UD AF FX 30 (HVIS LENGTH=10).
    # plot_result_of_clustering(test_predictions, kmeans_model) 
    
    # LENGTH UNIFORM RESAMPLED
    
    # ZERO PADDING
    
    # FINAL VALUE PADDING
    
    # H3 GRID VECTOR

def k_means_on_padded():
    """
    FOR ZERO AND FINAL VALUE PADDING
    """
    ...

def k_means_on_resampled(training_df, test_df, scaler, k, maxIterations) -> function:
    """
    FOR TIME AND LENGTH RESAMPLING
    WOR IN PROGRESS - NEEDS TO FINDOPTIMAL K AUTOMATICALLY
    """
    # configure the k-means model
    # experiment with several k-values, pick one with best silhoutte score!!!!!!!!!!!!
    # what seed to use?
    kmeans = KMeans().setK(k).setSeed(2).setMaxIter(maxIterations).setFeaturesCol("scaled_features").setPredictionCol("cluster")
    
    # Pipeline
    pipeline = Pipeline(stages=[
        scaler,
        kmeans
    ])
    
    # Train pipeline
    pipeline_model = pipeline.fit(training_df)
    
    # apply on test data
    training_predictions= pipeline_model.transform(training_df)
    test_predictions = pipeline_model.transform(test_df)
    
    test_predictions.select("features","scaled_features").show(n=10, truncate=50)

    # Shows the result; extract the kmeans model from the pipeline beforehand. 
    kmeans_model = pipeline_model.stages[-1]
    centers = kmeans_model.clusterCenters()
    print("Cluster Centers: ")
    for center in centers:
        print(center)
        
    return kmeans_model, test_predictions, training_predictions
        
def prepare_data(vectorized_data):
    """
    Recieves our vectorized data, and:
    1. transforms it into ml spark vectors and dataframe
    2. splits it into training and test sets, NOTE: THIS IS NOT STRICTLY NECESSARY.
    3. prepares a z-score standardization object.
    """
    
    #make applicable for ml spark lib
    rows = [(name, Vectors.dense([value for value in trip]))
        for name, trip in vectorized_data]
    df = spark.createDataFrame(rows, ["name", "features"])
    
    df.show(n=10) # show data before standardization
    
    #Splitting into training and test data (NOT STRICTLY NECESSARY)
    training_df, test_df = df.randomSplit(
    [0.8, 0.2],
    seed=42
    )
    
    scaler = StandardScaler(
    inputCol="features",
    outputCol="scaled_features",
    withStd=True,
    withMean=True)
    
    return training_df, test_df, scaler

def get_silhoutte_width_score(predictionss) -> None:
    # Evaluate clustering by computing Silhouette score
    evaluator = ClusteringEvaluator(
        featuresCol="scaled_features",
        predictionCol="cluster",
        metricName="silhouette"
        )   
    
    silhouette = evaluator.evaluate(predictionss)
    print("Silhouette with squared euclidean distance = " + str(silhouette))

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