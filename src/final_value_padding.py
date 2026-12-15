########################Frederik stuff##################################################################
import os
proj_dir = r"C:\Users\ftc\anaconda3\envs\massiveData\Library\share\proj"
os.environ["PROJ_DATA"] = proj_dir
os.environ["PROJ_LIB"] = proj_dir
##############################################################################################################

from .vectorization_interface import *
import shapely as shp

class Final_value_padding():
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
            
            last_elem = features[-3:]
            features = features + last_elem * ((max_size)-(len(features)//3))    
            vector.append((row['trip_id'], features))
        
        return vector