from vectorization_interface import *
import shapely as shp


class Length_resampling():
    def __init__(self, length_interval: int):
        self.length_interval = length_interval

    
    def vectorize(self, df: pd.DataFrame) -> list[tuple[str, list[int | str]]]:
        ...