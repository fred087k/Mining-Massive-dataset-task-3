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
    segments = gpd.GeoDataFrame(segments, geometry="geometry", crs=gdf.crs).reset_index()
    
    print(segments.columns.tolist())
    
    # matches = gpd.sjoin(gdf, grid, how='inner', predicate="intersects")
    
    # d = {}
    # for _,row in matches.iterrows():
    #     if row['trip_id'] in d:
    #         if row['index'] in d[row['trip_id']]:
    #             d[row['trip_id']][row['index']] += 1
    #         else:
    #             d[row['trip_id']][row['index']] = 1
    #     else:
    #         d[row['trip_id']] = {row['index']: 1} 
    
    # max_size = len(grid)
    # vector = []
    # for i in d.keys():
    #     feature_dict = [0]*max_size
    #     for j in d[i].items():
    #         feature_dict[j[0]] += j[1]
    #     vector.append((i, feature_dict))

            
                
    # fig, ax = plt.subplots(figsize=(8, 8))
    # grid.plot(ax=ax, edgecolor="grey", facecolor="none", linewidth=0.5)
    # gdf.plot(ax=ax, color="red", markersize=3)
    # plt.show()
    
def line_splitting(line):
    coords = line.coords
    return [shp.LineString([coords[i], coords[i + 1]]) for i in range(len(coords) - 1)]
  
#For testing
##############################################################################################################

class H3_grid_vector:    
    def __init__(self, gridX, gridY):
        self.gridX = gridX
        self.gridY = gridY
    
    def vectorize(self, df: pd.DataFrame) -> list[tuple[str, list[int | str]]]:
        gdf = gpd.GeoDataFrame(df, geometry= gpd.GeoSeries.from_wkt(df['wkt']), crs="EPSG:4326")
        gdf.to_crs(crs='3035', inplace=True)
        
        
        tempGrid = (gdf.make_grid(self.gridX, grid_type='square', feature_type='polygons', intersect=False)).rename('geometry').reset_index()
        grid = gpd.GeoDataFrame(tempGrid, geometry='geometry', crs=gdf.crs)
        
        #Error i matches da et punkt for en segment får et grid point til at tælle dobbelt, 
        
        gdf['segment'] = gdf.geometry.apply(H3_grid_vector.line_splitting)
        segments = gdf.explode('segment').drop(columns='geometry').rename(columns={'segment': 'geometry'})
        segments = gpd.GeoDataFrame(segments, geometry="geometry", crs=gdf.crs)
        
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

        
        
if __name__ == '__main__':
    main()