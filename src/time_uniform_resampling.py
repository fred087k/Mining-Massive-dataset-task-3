from vectorization_interface import *

class Time_uniform_resampling():
    def __init__(self, time_interval):
        self.time_interval = time_interval
    
    def vectorize(df: pd.DataFrame) -> list[tuple[str, list[int | str]]]:
        ...