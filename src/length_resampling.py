from vectorization_interface import *
import shapely as shp
import numpy as np
from haversine import haversine_vector
from geopy.distance import geodesic


class Length_resampling():
    def __init__(self, length_intervals: int):
        self.length_intervals = length_intervals

    
    def vectorize(self, df: pd.DataFrame) -> list[tuple[str, list[float | str]]]:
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
                        
            # Geodesic distance - shortest path across an ellipsic earth-like surface.
            # TODO: consider haversine vs geodesic
            # NOTE from Patrick: I use haversine in the cleaning and building scripts. Also it can be vectorized so it works faster than geodesic
            distances = [
                geodesic(p1[::-1], p2[::-1]).meters
                for p1, p2 in zip(original_positions[:-1], original_positions[1:])
                ]
            
            """ 
            pts = coords[:, 1::-1]
            distances = haversine_vector(pts[:-1], pts[1:], unit='m')
            """
            
            
            cumulative_distance = np.insert(np.cumsum(distances), 0, 0)
            full_cumulative_dist = cumulative_distance[-1]
            
            # evenly distributes into #length_intervals sequences
            new_distances = np.linspace(
                0,
                full_cumulative_dist, 
                self.length_intervals, 
                endpoint=False # NOTE: Why false?
            )
            # NOTE: We need to choose: Relative or Absolute time?
            
            # Utilizes linear (straight line) interpolation.
            # Interpolates the coordinates of the evenly spaced intervals based on the original cumulative distance.
            lon = np.interp(new_distances, cumulative_distance, coords[:, 0])
            lat = np.interp(new_distances, cumulative_distance, coords[:, 1])
            
            new_times = np.interp(
                new_distances,
                cumulative_distance,
                coords[:,2]
                )
            
            for x, y, t in zip(lon, lat, new_times):
                features.extend([x, y, t])
                
            vector.append((row['trip_id'], features))
            
        return vector
            