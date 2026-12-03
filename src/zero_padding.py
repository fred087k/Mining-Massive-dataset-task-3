from vectorization_interface import *

class Zero_padding():
    def vectorize(df: pd.DataFrame) -> list[tuple[str, list[int | str]]]:
        ...