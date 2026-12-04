# Expected Goals and Team Performance

This analysis accompanies Section 3.1 of the thesis. It uses Understat's expected goals (`xG`), expected goals against (`xGA`), and expected points (`xPts`) to compare team performance with match results.

The analysis covers five European leagues from 2014/15 to 2019/20. It compares scoring across leagues, tracks goals and `xG` over time, ranks clubs by long-term performance against expectations, and looks at Leicester City's 2015/16 title. DBSCAN and Ward clustering explore team profiles.

## Run the notebooks

Use Python 3.12 and run the notebooks from the `xG` folder. If you already have a project `.venv`, select it. To create one on Windows, run these commands from `xG` in PowerShell with Python 3.12 on your path.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install ipykernel numpy pandas matplotlib scipy scikit-learn adjustText
```

In VS Code, use the Python and Jupyter extensions. Select the kernel from `xG/.venv/Scripts/python.exe` in both notebooks and choose **Run All** in this order.

1. [xG_analysis.ipynb](xG_analysis.ipynb) loads the two CSV files, runs the analysis, and saves intermediate results in `.cache/thesis_cs/`.
2. [xG_thesis_outputs_cs.ipynb](xG_thesis_outputs_cs.ipynb) reads those results and writes the figures and tables for the thesis in Czech.

## Where to look

- [Data](data/README.md) describes the two input files and season coverage.
- [Source code](src/README.md) lists the shared Python functions.
- [Outputs](outputs/README.md) links to seven PDF figures and eight CSV tables. For a quick example, see [Leicester's points and expected points](outputs/leicester_body_xpts.pdf).
