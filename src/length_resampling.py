from .vectorization_interface import *
import shapely as shp
import numpy as np
from haversine import haversine_vector
from geopy.distance import geodesic

from .projection import lon_lat_t_to_xyt

class Length_resampling():
    # def __init__(self, length_intervals: int):
    #     self.length_intervals = length_intervals

    ### TRYING TO MAKE IT WORK WITH SPEARMAN DATA ###
    def __init__(self, length_intervals: int, speed: float):
        self.length_intervals = length_intervals
        self.speed = speed
    
    def vectorize(self, df: pd.DataFrame) -> list[tuple[str, list[float | str]]]:
        
        vector = []
        for trip_id, wkt in zip(df["trip_id"], df["wkt"]):
            coords = shp.get_coordinates(shp.from_wkt(wkt), include_m=True)
            x, y, t = lon_lat_t_to_xyt(coords, self.speed).transpose()
            
            along = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
            
            new_along = np.linspace(0, along[-1], self.length_intervals)
            new_x = np.interp(new_along, along, x)
            new_y = np.interp(new_along, along, y)
            new_t = np.interp(new_along, along, t)
            
            features = np.column_stack([new_x, new_y, new_t]).ravel().tolist()
            vector.append((trip_id, features))
            
        return vector
    #################################################
        
        """
        Idea: Every step should cover the exact same distance based on the amount of intervals provided by the user.
        
        1. Calc distances between each point, and find the cumulative distance.
        2. Evenly distribute the cumulative distances over the full length.
        3. Interpolate the final lon, lant based on their position in the original cumulative distances.
        
        """
        vector= []
        for (_,row) in df.iterrows():
            features = []
            coords = np.asarray(shp.from_wkt(row['wkt']).coords)            
            original_positions = coords[:, :2] #(x,y) matrix
                        
            distances = haversine_vector(original_positions[1:],original_positions[:-1], unit='m')
            
            cumulative_distance = np.insert(np.cumsum(distances), 0, 0)
            full_cumulative_dist = cumulative_distance[-1]
            
            # evenly distributes into #length_intervals-1 sequences (NOTE: -1 due to endpoint=False )
            new_distances = np.linspace(
                0,
                full_cumulative_dist, 
                self.length_intervals, 
                endpoint=True 
            )
            
            # Utilizes linear (straight line) interpolation.
            # Interpolates the coordinates of the evenly spaced intervals based on the original cumulative distance.
            lon = np.interp(new_distances, cumulative_distance, coords[:, 0])
            lat = np.interp(new_distances, cumulative_distance, coords[:, 1])
            
            # Implementing relative timestamps:
            relative_timestamps=coords[:,2] - coords[:,2][0]
            
            new_times = np.interp(
                new_distances,
                cumulative_distance,
                relative_timestamps
                )
            
            for x, y, t in zip(lon, lat, new_times):
                features.extend([x, y, t])
                
            vector.append((row['trip_id'], features))
            
        return vector
            