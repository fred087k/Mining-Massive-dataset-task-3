from zero_padding import *
from time_uniform_resampling import *
from length_resampling import *
import numpy as np
from vectorization_interface import *
from pathlib import Path
import shapely as shp
import csv

# NOTE: We need to define INPUT
def main():
    df = pd.read_csv(INPUT, delimiter=',')
    # test_zero_vectorized(df)
    # test_time_uniform_resampling_approach_1(df.loc[:1], 600) # approach 1
    # test_time_uniform_resampling_approach_2(df.loc[:1], 10) # approach 2
    test_length_uniform_resampling(df.loc[:1],10) 

# Jeg kan se, at der eksisterer trips med op til n_points = 44195 (manuel inspektion).
def test_zero_vectorized(df):
    zero_vectorized = Zero_padding.vectorize(df)
    print("Longest trip count from this vectorization: "+ str(len(zero_vectorized[0][1]) // 3))

    # np.savetxt('../csv/zero_padding.csv', zero_vectorized, delimiter=',', fmt='%s')

    # with open('../csv/zero_padding.csv', 'w', newline='') as f:
    #     writer = csv.writer(f)

    #     writer.writerows(
    #         (trip_id, *features)
    #         for trip_id, features in zero_vectorized
    #     )
    
def test_length_uniform_resampling(df, intervals):
    length_uniform_resampled = Length_resampling(intervals).vectorize(df)

    with open('../csv/length_uniform_TESTING.csv', 'w', newline='') as f:
        writer = csv.writer(f)

        writer.writerows(
            (trip_id, *features)
            for trip_id, features in length_uniform_resampled
        )

def test_time_uniform_resampling_approach_1(df, intervals):
    time_uniform_resampled = Time_uniform_resampling(time_intervals=intervals).vectorize1(df)

    with open('../csv/time_uniform_approach_1_TESTING.csv', 'w', newline='') as f:
        writer = csv.writer(f)

        writer.writerows(
            (trip_id, *features)
            for trip_id, features in time_uniform_resampled
        )

def test_time_uniform_resampling_approach_2(df, rate):
    """ This is the one we actually discussed """
    time_uniform_resampled = Time_uniform_resampling(sampling_rate=rate).vectorize2(df)
    with open('../csv/time_uniform_approach_2_TESTING.csv', 'w', newline='') as f:
        writer = csv.writer(f)

        writer.writerows(
            (trip_id, *features)
            for trip_id, features in time_uniform_resampled
        )


if __name__ == "__main__":
    main()