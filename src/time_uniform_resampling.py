from .vectorization_interface import *
import shapely as shp
import numpy as np

def main():
    # df = pd.read_csv(INPUT, delimiter=',')
    # time_uniform_resampled = Time_uniform_resampling(600).vectorize(df.loc[:9])
    ...

class Time_uniform_resampling():
    """
    Currently two suggested approaches.
    APPROACH 1: Amount of N (datapoints) is kept the same, but the total duration is changed. 
    APPROACH 2: Total duration is kept, but the amount of n is changed. (THIS IS THE ONE WE DISCUSSED).
    """
    def __init__(self, time_intervals=600, sampling_rate=10):
        self.sampling_rate = sampling_rate ##approach 2
    
    def vectorize(self, df: pd.DataFrame) -> list[tuple[str, list[int | str]]]:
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
            original_times = coords[:, 2]
            start_time = 0
            end_time = coords[-1][2] - coords[0][2] # relative timing: end_time - start_stime.
            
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