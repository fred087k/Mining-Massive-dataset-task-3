from vectorization_interface import *
from pathlib import Path
import shapely as shp

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT = PROJECT_DIR / "csv" / "nari_trips.csv"

def main():
    # df = pd.read_csv(INPUT, delimiter=',')
    # time_uniform_resampled = Time_uniform_resampling(600).vectorize(df.loc[:9])
    ...


class Time_uniform_resampling():
    """
    Instance variable "time_interval" denoted in seconds.
    """
    def __init__(self, time_interval):
        self.time_interval = time_interval
    
    def vectorize(self, df: pd.DataFrame) -> list[tuple[str, list[int | str]]]:
        vector = []
        for (_,row) in df.iterrows():
            features = []
            coords = shp.from_wkt(row['wkt']).coords
            start_time = coords[0][2]
            n_points = len(coords)-1
            time_fraction = n_points / self.time_interval

            for e in range(n_points): # (x,y,t)
                features.append(coords[e][0])
                features.append(coords[e][1])
                current_fraction = time_fraction * e
                relative_timestamp = current_fraction * self.time_interval
                features.append(relative_timestamp + start_time) # NOTE: start on 0 or end on n?

            vector.append((row['trip_id'], features))

        return vector            

if __name__ == "__main__":
    main()