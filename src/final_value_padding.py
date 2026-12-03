from vectorization_interface import *

class Final_value_padding():
    def vectorize(df: pd.DataFrame) -> list[tuple[str, list[int | str]]]:
        ...