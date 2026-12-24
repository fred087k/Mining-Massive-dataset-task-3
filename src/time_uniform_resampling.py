from .vectorization_interface import *
import shapely as shp
import numpy as np
from pyspark.ml.linalg import SparseVector


from .projection import lon_lat_t_to_xyt

class Time_uniform_resampling():
    
    def __init__(self, sampling_resolution: int, speed: float):
        """
        Number of intervals to split trip into.
        """
        self.sampling_resolution = int(sampling_resolution)
        self.speed = speed
        
   
    def vectorize(self, df: pd.DataFrame) -> list[tuple[str, list[float] | SparseVector]]:
        """
        Instance variable (sampling rate) must be an integer. 

        **Approach**:
            User defines a sampling rate k to be distributed across the existing time period of the trip.

            This trip duration is then separated into k new sections.
        """
        
        vector = []
        for trip_id, wkt in zip(df["trip_id"], df["wkt"]):
            coords = shp.get_coordinates(shp.from_wkt(wkt), include_m=True)
            x, y, _ = lon_lat_t_to_xyt(coords, self.speed).transpose()
            elapsed = coords[:, 2] - coords[0, 2]
            
            new_elapsed = np.linspace(0, elapsed[-1], self.sampling_resolution)
            new_x = np.interp(new_elapsed, elapsed, x)
            new_y = np.interp(new_elapsed, elapsed, y)
            
            features = np.column_stack([new_x, new_y, self.speed * new_elapsed]).ravel().tolist()
            vector.append((trip_id, features))
        
        return vector