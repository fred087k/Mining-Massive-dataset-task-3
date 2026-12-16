########################Frederik stuff##################################################################
import os


proj_dir = r"C:\Users\ftc\anaconda3\envs\massiveData\Library\share\proj"
os.environ["PROJ_DATA"] = proj_dir
os.environ["PROJ_LIB"] = proj_dir
##############################################################################################################

import numpy as np
from pathlib import Path
import geopandas as gpd
import shapely as shp
import h3
from scipy import sparse
from collections import Counter
from pyspark.ml.linalg import Vectors

from .vectorization_interface import *

class H3_grid_vector: 
    ''' Maps trajectories to a H3 Grid

    Args:
        minLng: Minimum longitude of the universe
        minLat: Minimum lattitude of the universe
        maxLng: Maximum longitude of the universe
        maxLat: Maximum lattitude of the universe 
        resolution: The resolution of the h3 grids, from 0 (coarse) to 15 (finest)

    Attribues:
        resolution: The resolution of the h3 grids
        universe: All grids that the trajectories should be within
        cell_id: The id for each grid. Id's only work on this specific universe. New id's will be found for new universes.

    '''

    def __init__(self, resolution: int, minLng: float, minLat: float, maxLng: float, maxLat: float):
        self.resolution = resolution
        self.universe = H3_grid_vector.bbox_to_cells(minLng, minLat, maxLng, maxLat, self.resolution)
        self.cell_id = {c: i for i, c in enumerate(self.universe)}

    def vectorize(self, df: pd.DataFrame) -> list[tuple[str, list[float | str]]]:
        '''
        Attributes:
            df: Dataframe containing all trajectories to be vectorized
        
        Returns:
            A list of tuples containing, for each trip / trajectory, its trip_id 
            and a pyspark SparseVector representing a dictionary with an entry for each grid id in the universe 
            and how many times it has been entered by that specific trajectory

        Idea: 
            Divide the world into grids, then track a trajectory's journey by what grids it enters, and how many times

        1. Find the world the trajectories lives in and order them by cell id
        2. Split Trajectories into smaller segments
        3. Find the grids these segments have moved in, and sum by trip_id
        '''
        gdf = gpd.GeoDataFrame(df, geometry= gpd.GeoSeries.from_wkt(df['wkt']), crs="EPSG:4326")        
    
        res = []
    
        for _, row in gdf.iterrows():
            points = row["geometry"].coords
    
            counts = Counter(H3_grid_vector.trajectory_visits(points, self.resolution, self.cell_id))
    
            # data = np.fromiter(counts.values(), dtype=float)
            # idx = np.fromiter(counts.keys(), dtype=int)
    
            # dict_vector = sparse.coo_array((data, (np.zeros(len(idx)), idx)), shape=(1, len(self.cell_id))).tocsr()
            # dict_vector = sparse.coo_array((data, (idx, )), shape=(len(self.cell_id, ))) 
    
            # res.append((row["trip_id"], dict_vector)) # NOTE with scipy
            res.append((row["trip_id"], Vectors.sparse(len(self.cell_id), dict(counts)))) # NOTE with spark
    
        return res
        
    def trajectory_visits(points, resolution, cell_id):
        pathList = []
        for a, b in zip(points, points[1:]):
            ca = h3.latlng_to_cell(a[1], a[0], resolution) 
            cb = h3.latlng_to_cell(b[1], b[0], resolution)
    
            try:
                seg = h3.grid_path_cells(ca, cb) if ca != cb else [ca]
            except Exception as e:
                print(type(e).__name__, e, ca, cb)
                seg = [ca, cb]
    
            for c in seg:
                x = cell_id.get(c)
                if x is None:
                    continue
                if not pathList or pathList[-1] != x:
                    pathList.append(x)
    
        return pathList
    
    def bbox_to_cells(minLng, minLat, maxLng, maxLat, resolution):
    
        pad_km = h3.average_hexagon_edge_length(resolution, unit="km") * 2
        pad_deg = pad_km / 111.1 # NOTE this works for lattitude, but can be wrong if the longitude is further north or south 
    
        minLat -= pad_deg
        minLng -= pad_deg
        maxLat += pad_deg
        maxLng += pad_deg
    
        poly = h3.LatLngPoly( [(minLat, minLng), (maxLat, minLng), (maxLat, maxLng), (minLat, maxLng)])
    
        return sorted(h3.polygon_to_cells(poly, resolution))