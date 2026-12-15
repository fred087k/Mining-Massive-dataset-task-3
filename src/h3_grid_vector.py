########################Frederik stuff##################################################################
import os
proj_dir = r"C:\Users\ftc\anaconda3\envs\massiveData\Library\share\proj"
os.environ["PROJ_DATA"] = proj_dir
os.environ["PROJ_LIB"] = proj_dir
##############################################################################################################

from pathlib import Path
import geopandas as gpd
from matplotlib import pyplot as plt
import shapely as shp

from vectorization_interface import *


##############################################################################################################
#For testing
PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT = PROJECT_DIR / "csv" / "nari_trips.csv"

def main():
    df = pd.read_csv(INPUT, delimiter=',')

    gdf = gpd.GeoDataFrame(df, geometry= gpd.GeoSeries.from_wkt(df['wkt']), crs="EPSG:4326")
    gdf.to_crs(crs='3035', inplace=True)
    
    gridX = 10000
    gridY = gridX
    
    tempGrid = (gdf.make_grid(gridX, grid_type='square', feature_type='polygons', intersect=False)).rename('geometry').reset_index()
    grid = gpd.GeoDataFrame(tempGrid, geometry='geometry', crs=gdf.crs)
    
    #Error i matches da et punkt for en segment får et grid point til at tælle dobbelt, 
    
    gdf['segment'] = gdf.geometry.apply(line_splitting)
    segments = gdf.explode('segment').drop(columns='geometry').rename(columns={'segment': 'geometry'})
    segments["segment_id"] = segments.groupby(level=0).cumcount()
    segments.reset_index(drop=True, inplace=True)
    segments = gpd.GeoDataFrame(segments, geometry="geometry", crs=gdf.crs).drop(columns=["n_points", "trip_no", "length_meters"])
    
    matches = gpd.sjoin(gdf, grid, how='inner', predicate="intersects")
    
    d = {}
    for _,row in matches.iterrows():
        if row['trip_id'] in d:
            if row['index'] in d[row['trip_id']]:
                d[row['trip_id']][row['index']] += 1
            else:
                d[row['trip_id']][row['index']] = 1
        else:
            d[row['trip_id']] = {row['index']: 1} 
    
    max_size = len(grid)
    vector = []
    for i in d.keys():
        feature_dict = [0]*max_size
        for j in d[i].items():
            feature_dict[j[0]] += j[1]
        vector.append((i, feature_dict))
    return vector
    
def line_splitting(line):
    coords = line.coords
    return [shp.LineString([coords[i], coords[i + 1]]) for i in range(len(coords) - 1)]
  
#For testing
##############################################################################################################

# NOTE: Have we just dropped to use the H3 library?
class H3_grid_vector:    
    def __init__(self, gridX, gridY):
        self.gridX = gridX
        self.gridY = gridY # NOTE: We never use this? should we?
    
    def vectorize(self, df: pd.DataFrame) -> list[tuple[str, list[float | str]]]:
        gdf = gpd.GeoDataFrame(df, geometry= gpd.GeoSeries.from_wkt(df['wkt']), crs="EPSG:4326")
        gdf.to_crs(crs='3035', inplace=True)
         
        # NOTE: This might fuck us up when we test with semi-synthetic data since it creates based on the df and that can change from batch to batch       
        tempGrid = (gdf.make_grid(self.gridX, grid_type='square', feature_type='polygons', intersect=False)).rename('geometry').reset_index()
        grid = gpd.GeoDataFrame(tempGrid, geometry='geometry', crs=gdf.crs)
        
        #Each trip is seperated into segments between two points, so to simultate if a trip has moved out and into a grid multiple times.
        gdf['segment'] = gdf.geometry.apply(line_splitting)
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