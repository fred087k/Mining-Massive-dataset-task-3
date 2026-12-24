from .vectorization_interface import *
import shapely as shp
import numpy as np
from pyspark.ml.linalg import SparseVector

from .projection import lon_lat_t_to_xyt

class Zero_padding():  
    ### TRYING TO MAKE IT WORK WITH SPEARMAN DATA ###
    def __init__(self, speed: float):
        self.speed = speed
    
    # Every trip is inserted into the end vector as a tuple of (Trip_id, List[x, y, (z - start time), repeated])
    # When there is no more points in the trip, the rest of the list is filled with 0 as padding
    def vectorize(self, df: pd.DataFrame) -> list[tuple[str, list[float] | SparseVector]]:
        
        max_points = int(df["n_points"].max())
        geoms = shp.from_wkt(df["wkt"].to_numpy())
        
        vector = []
        for trip_id, geom in zip(df["trip_id"], geoms):
            points = lon_lat_t_to_xyt(shp.get_coordinates(geom, include_m=True), self.speed)
            features = points.ravel().tolist()
            features += [0.0] * (3 * max_points - len(features))
            vector.append((trip_id, features))
        
        return vector