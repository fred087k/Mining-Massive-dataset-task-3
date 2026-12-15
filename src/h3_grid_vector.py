########################Frederik stuff##################################################################
import os

import numpy as np
proj_dir = r"C:\Users\ftc\anaconda3\envs\massiveData\Library\share\proj"
os.environ["PROJ_DATA"] = proj_dir
os.environ["PROJ_LIB"] = proj_dir
##############################################################################################################

from pathlib import Path
import geopandas as gpd
from matplotlib import pyplot as plt
import shapely as shp
import h3

from vectorization_interface import *


##############################################################################################################
#For testing
PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT = PROJECT_DIR / "csv" / "nari_trips.csv"

def main():
    df = pd.read_csv(INPUT, delimiter=',')

    gdf = gpd.GeoDataFrame(df, geometry= gpd.GeoSeries.from_wkt(df['wkt']), crs="EPSG:4326")
    gdf.to_crs(crs='3035', inplace=True)
    res = 7

    minLng, minLat, maxLng, maxLat = gdf.total_bounds

    universe = bboxToCells(minLng, minLat, maxLng, maxLat, res)
    cell_id = {c: i for i, c in enumerate(universe)}

    res = []

    for _, row in gdf.iterrows():
        points = row["geometry"].coords
        visits = np.zeros(len(universe))

        for i in trajectory_visits(points, res, cell_id):
            visits[i] += 1

        res.append((row["trip_id"], visits))

    return res

def trajectory_visits(points, res, cell_id):
    pathList = []
    for a, b in zip(points, points[1:]):
        ca = h3.latlng_to_cell(*a, res)
        cb = h3.latlng_to_cell(*b, res)

        seg = h3.grid_path_cells() if ca !=cb else [ca]

        for c in seg:
            x = cell_id.get(c)
            if x is None:
                continue
            if not pathList or pathList[-1] != x:
                pathList.append(x)

def bbox_to_cells(minLng, minLat, maxLng, maxLat ,res):

    pad_km = h3.average_hexagon_edge_length(res, unit="km") * 2
    pad_deg = pad_km / 111.1 # NOTE this works for lattitude, but can be wrong if the longitude is further north or south 

    minLat -= pad_deg
    minLng -= pad_deg
    maxLat += pad_deg
    maxLng += pad_deg

    poly = h3.LatLngPoly( [(minLat, minLng), (maxLat, minLng), (maxLat, maxLng), (minLat, maxLng)])

    return h3.polygon_to_cells(poly, res)

    
#For testing
##############################################################################################################

# NOTE: Have we just dropped to use the H3 library?
class H3_grid_vector:    
    def __init__(self, gridX):
        self.gridX = gridX
    
    def vectorize(self, df: pd.DataFrame) -> list[tuple[str, list[float | str]]]:
        gdf = gpd.GeoDataFrame(df, geometry= gpd.GeoSeries.from_wkt(df['wkt']), crs="EPSG:4326")
        gdf.to_crs(crs='3035', inplace=True)
         
        # NOTE: This might fuck us up when we test with semi-synthetic data since it creates based on the df and that can change from batch to batch       
        tempGrid = (gdf.make_grid(self.gridX, grid_type='square', feature_type='polygons', intersect=False)).rename('geometry').reset_index()
        grid = gpd.GeoDataFrame(tempGrid, geometry='geometry', crs=gdf.crs)
        
        #Each trip is seperated into segments between two points, so to simultate if a trip has moved out and into a grid multiple times.
        gdf['segment'] = gdf.geometry.apply(H3_grid_vector.line_splitting)
        segments = gdf.explode('segment').drop(columns='geometry').rename(columns={'segment': 'geometry'})
        #Each trip has their segments numbered from 0 upwards
        segments["segment_id"] = segments.groupby(level=0).cumcount()
        segments.reset_index(drop=True, inplace=True)
        segments = gpd.GeoDataFrame(segments, geometry="geometry", crs=gdf.crs).drop(columns=["n_points", "trip_no", "length_meters"])
        
        #The grid is joined with the segments to get their intersection points
        matches = gpd.sjoin(segments, grid, how='inner', predicate="intersects") # NOTE: Do we want to use intersects? Get hits on touches
        
        #The result is grouped so to get a dataframe containing trid_id, grid index and a list of all segments inside that grid
        m = matches[["trip_id", "segment_id", "index"]].drop_duplicates().groupby(["trip_id", "index"])["segment_id"].apply(list).reset_index()
        
        d = {}
        max_size = len(grid)
        
        #Counts number of grids intersected, but removes consecutively point that remain in the same grid, as to not count it wrongfully
        for _,row in m.iterrows():
            if row["trip_id"] not in d:
                d[row["trip_id"]] = [0] * max_size
                    
            seg_list = row["segment_id"]
            for i in seg_list:
                if i-1 not in seg_list: # NOTE: Is this a potential bottleneck?
                    d[row["trip_id"]][row["index"]] += 1
                    
        return d.items()
    
    def line_splitting(line):
        coords = line.coords
        return [shp.LineString([coords[i], coords[i + 1]]) for i in range(len(coords) - 1)]

        
        
if __name__ == '__main__':
    main()