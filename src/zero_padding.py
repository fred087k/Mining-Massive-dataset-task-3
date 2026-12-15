from .vectorization_interface import *
from pathlib import Path
import shapely as shp

##############################################################################################################
#For testing
PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT = PROJECT_DIR / "csv" / "nari_trips.csv"

class Zero_padding():  
    
    # Every trip is inserted into the end vector as a tuple of (Trip_id, List[x, y, (z - start time), repeated])
    # When there is no more points in the trip, the rest of the list is filled with 0 as padding
    def vectorize(self, df: pd.DataFrame) -> list[tuple[str, list[float | str]]]:
        max_size = 0
        for _, row in df.iterrows():
            if row['n_points'] > max_size:
                max_size = row["n_points"]
    
        vector = []
        for _, row in df.iterrows():
            features = []
            coords = shp.from_wkt(row['wkt']).coords
            start_time = coords[0][2]
            for (_,elem) in enumerate(coords):
                features.append(elem[0])                #Lon
                features.append(elem[1])                #Lat
                features.append(elem[2] - start_time)   #Time since start
            
            features = features + [0] * ((max_size*3)-len(features))    
            vector.append((row['trip_id'], features))
        
        return vector
