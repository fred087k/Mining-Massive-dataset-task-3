from typing import Protocol
import pandas as pd
# import Spark as s

#Only checked at the caller of the functions. Individual classes dont inherit from this class

class Vectorization_interface(Protocol):
    # Return a list of tuples containing (trip_id, features)
    def vectorize(self, df: pd.DataFrame) -> list[tuple[str, list[float | s.SparseVector]]]: 
        ...

    # def vectorize(df: pd.DataFrame, ) -> list[tuple[str, list[int | str]]]: 

