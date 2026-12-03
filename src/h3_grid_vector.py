from vectorization_interface import *

class H3_grid_vector:
    def __init__(self, gridX, gridY):
        self.gridX = gridX
        self.gridY = gridY
    
    def vectorize(df: pd.DataFrame) -> list[tuple[str, list[int | str]]]:
        ...