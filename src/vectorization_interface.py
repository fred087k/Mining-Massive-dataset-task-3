from typing import Protocol
import pandas as pd
from pyspark.ml.linalg import SparseVector
import scipy


#Only checked at the caller of the functions. Individual classes dont inherit from this class

class Vectorization_interface(Protocol):
    # Return a list of tuples containing (trip_id, features)
    def vectorize(self, df: pd.DataFrame) -> list[tuple[str, list[float | SparseVector | scipy.sparse._csr.csr_array]]]: 
        ...

    # def vectorize(df: pd.DataFrame, ) -> list[tuple[str, list[int | str]]]: 

git commit -m "h3 didnt work before, should now. Also returns a sparsevector from scipy"