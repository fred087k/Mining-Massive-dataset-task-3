from vectorization_interface import *
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT = PROJECT_DIR / "csv" / "nari_trips.csv"


def main():
    df = pd.read_csv(INPUT, delimiter=',')
    print(df)

class Zero_padding():
    def vectorize(df: pd.DataFrame) -> list[tuple[str, list[int | str]]]:
        ...
        

if __name__ == "__main__":
    main()