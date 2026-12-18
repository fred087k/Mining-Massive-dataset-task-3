from .vectorization_interface import *
import shapely as shp
import numpy as np


class Zero_padding():  
    
    # Every trip is inserted into the end vector as a tuple of (Trip_id, List[x, y, (z - start time), repeated])
    # When there is no more points in the trip, the rest of the list is filled with 0 as padding
    def vectorize(self, df: pd.DataFrame) -> list[tuple[str, list[float | str]]]:
        pad_length = int(df['n_points'].max()) * 3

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
            features += [0] * (pad_length - len(features))
            vector.append((trip_id, features))

        return vector