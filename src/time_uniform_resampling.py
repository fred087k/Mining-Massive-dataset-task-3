from .vectorization_interface import *
import shapely as shp
import numpy as np

def main():
    # df = pd.read_csv(INPUT, delimiter=',')
    # time_uniform_resampled = Time_uniform_resampling(600).vectorize(df.loc[:9])
    ...

from .projection import lon_lat_t_to_xyt

class Time_uniform_resampling():
    
    # def __init__(self, sampling_rate=10):
    #     """
    #     Number of intervals to split trip into.
    #     """
    #     self.sampling_rate = sampling_rate ##approach 2

    ### TRYING TO MAKE IT WORK WITH SPEARMAN DATA ###  
    def __init__(self, sampling_resolution: int, speed: float):
        self.sampling_resolution = int(sampling_resolution)
        self.speed = speed
        
   
    def vectorize(self, df: pd.DataFrame) -> list[tuple[str, list[int | str]]]:
        
        vector = []
        for trip_id, wkt in zip(df["trip_id"], df["wkt"]):
            coords = shp.get_coordinates(shp.from_wkt(wkt), include_m=True)
            x, y, _ = lon_lat_t_to_xyt(coords, self.speed).transpose()
            elapsed = coords[:, 2] - coords[0, 2]
            
            new_elapsed = np.linspace(0, elapsed[-1], self.sampling_resolution)
            new_x = np.interp(new_elapsed, elapsed, x)
            new_y = np.interp(new_elapsed, elapsed, y)
            
            features = np.column_stack([new_x, new_y, self.speed * new_elapsed]).ravel().tolist()
            vector.append((trip_id, features))
        
        return vector
    #################################################
        """
        Instance variable (sampling rate) must be an integer. 

        **Approach**:
            User defines a sampling rate k to be distributed across the existing time period of the trip.

            This trip duration is then separated into k new sections.
        """
        vector = []
        for (_,row) in df.iterrows():
                features = []
                coords = np.asarray(shp.from_wkt(row['wkt']).coords)
                original_times = coords[:, 2] - coords[0][2]
                start_time = 0
                end_time = original_times[-1] # relative timing: end_time - start_stime.
                
                # evenly distributes into k sequences
                new_times = np.linspace(
                    start_time,
                    end_time,
                    self.sampling_rate,
                    endpoint=True 
                ) 
                # NOTE: We need to choose: Relative or Absolute time?
                
                # Utilizes linear (straight line) interpolation.
                # Interpolates the coordinates of the evenly spaced intervals based on the original cumulative distance..
                lon = np.interp(new_times, original_times, coords[:, 0])
                lat = np.interp(new_times, original_times, coords[:, 1])
                
                for x, y, t in zip(lon, lat, new_times):
                    features.extend([x, y, t])

                vector.append((row['trip_id'], features)) 

        return vector 

if __name__ == "__main__":
    main()