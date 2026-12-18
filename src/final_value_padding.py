from .vectorization_interface import *
import numpy as np
import shapely as shp

class Final_value_padding():
    def vectorize(self, df: pd.DataFrame) -> list[tuple[str, list[float | str]]]:
            max_length = int(df['n_points'].max())
    
            geoms = shp.from_wkt(df["wkt"].to_numpy())
            coords, idx = shp.get_coordinates(geoms, include_m=True, return_index=True)
    
            # Finding start of trip in list
            counts = np.bincount(idx, minlength=len(geoms))
            starts = np.cumsum(counts) - counts
    
            # Setting time to start from zero in each row
            coords[:, 2] -= coords[starts, 2][idx]
    
            flattened = coords.ravel()
    
            vector = []
            #Creating the vector for each trip and padding it
            for trip_id, s, c in zip(df["trip_id"], starts, counts):
                features = flattened[s * 3: (s + c) * 3].tolist()
                last_point = features[-3:]
                features += last_point * (max_length - (len(features)//3))
                vector.append((trip_id, features))
    
            return vector