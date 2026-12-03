from vectorization_interface import *

class Length_resampling():
    def __init__(self, length_interval):
        self.length_interval = length_interval
    
    def vectorize(df: pd.DataFrame) -> list[tuple[str, list[int | str]]]:
        ...