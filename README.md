# Mining-Massive-dataset-task-3
This repository contains code for different vectorization strategies for Massive data sets. 
The code is written in python.

## Dependencies
To run this code there are a few dependencies required.

### Dataset
The main dataset for this code is the _nari\_dynamic.csv_ file found in the [Heterogeneous Integrated Dataset](https://zenodo.org/records/1167595)
under section [P1] _AIS Data.zip_.

The csv file, then needs to be put into the _.\csv_ folder, after which the code should be able to locate it.

### Packages
The specific packages required to run this script can be seen below
- pandas
- geopandas
- pyspark
- numpy
- scipy
- folium
- shapely
- typing
- csv
- haversine
- pickle
- traj_dist_rs
- matplotlib
- gc
- time
- platform
- getpass
- psutil
- os
- joblib
- argparse
- pathlib

A requirement file for use in a conda environment has been listed in _requirements.txt_

## How to run program
There are two main ways to run the code. One for timing and one for getting results. These scripts use the command line arguments that created the results. When run they will automatically produce the results as CSV or txt files that can be assessed. There are also other scripts for making plots and creating a sspd matrix, however these require the *Results* run first.

It is important to note that the script is not parallized so reproducing results could take some time.

The scripts themselves should prepare the data and clean it automatically, if it is inserted into the repo under the `\csv` folder under the name `nari_dynamic.csv`.

### Timing
The timing script is the _make\_timing.sh_ file
#### Linux
```
bash make_timing.sh
```
#### Windows
On windows Git Bash is needed, but otherwise the run command is the same
```
bash make_timing.sh
```

### Results
The results script is the _run\_all.sh_ file 
#### Linux
```
bash run_all.sh
```
#### Windows
On windows Git Bash is needed, but otherwise the run command is the same
```
bash run_all.sh
```

### sspd_matrix.py
This file as described in the heading is in the folder _\scripts_. The specific instrutions to run it are in the file itself at the top. It does however require the csv file to have been cleaned and trips created. This is done in both *timing* and *results*. This code was also only on the ucloud server.

### Figures
These files were used to create the figures that are in the report.
#### padding_share.py
Is used to create the padding share table. The specifc execution command can be found in the file. Requires the *results* script run first.

#### reconstruction_scalling.py
Is used to create the reconstruction scalling plots, and computes whats missing to create them. Only requires the cleaning and creation of trips.

#### make_plots.py
Figures 1–4 for the report, made from the Spearman CSV files written by make_results and make_scaling. Run by calling the file from python, either in vscode or from repo root as
```
python -m scripts.make_plots
``` 

#### plotting_clustering.ipynb
Is a Jupyter notebook, that creates the different plots. The files used to create them were generated from these scripts but was saved locally, so filepaths may need to be changed to generate new plots instead of using already generated ones.

## Not yet done functionality
Not every aspect has been completed within the project deadline.
The files _ARI\_MMI.py_ and _build\_semi-synthetic\_data.py_ are these not completed
In _clutering.py_ the bisecting Kmeans function is not complete and fully tested. It is outcommented.