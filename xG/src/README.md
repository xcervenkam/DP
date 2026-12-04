# xG Source Code

The [analysis notebook](../xG_analysis.ipynb) sets the sample and analysis parameters. These modules handle the calculations and plots used in the notebooks.

| Module | What it does |
| --- | --- |
| [data_prep.py](data_prep.py) | Loads the CSV files, standardises names, and summarises the input data and missing values. |
| [metrics.py](metrics.py) | Checks season coverage, pairs the two rows for each match, and calculates league averages, moving averages, and team ratios. |
| [plotting.py](plotting.py) | Draws time series and plots of expected and observed values. |
| [clustering.py](clustering.py) | Standardises features, runs DBSCAN and Ward clustering, and plots and summarises the groups. |
| [config.py](config.py) | Sets league names, expected match counts, and table and plot defaults. |

The [Czech export notebook](../xG_thesis_outputs_cs.ipynb) reads the saved results from the analysis and reuses the plotting functions to create the thesis figures.
