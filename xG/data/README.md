# xG Data

The two CSV files contain Understat data from the *Extended Football Stats for European Leagues (xG)* dataset. The analysis uses the Bundesliga, Premier League, La Liga, Ligue 1, and Serie A from 2014/15 to 2019/20.

| File | One row per | Use in the analysis |
| --- | --- | --- |
| [understat.csv](understat.csv) | Team and season | Long-term attacking and defensive ratios, the Leicester case study, and team clustering |
| [understat_per_game.csv](understat_per_game.csv) | Team and match | League averages and changes in scoring over time |

The season file includes standings, goals, points, expected metrics, and pressing measures. The match file includes the kick-off time and a home or away flag. Each match has two rows, one for each team. League averages use the team rows. The time series combines the two rows for each match and keeps values on a per-team scale.

## Season coverage

The league averages use all available matches. The time series uses complete seasons. In 2019/20, the match data cover 27 to 28 games per team in Ligue 1 and 37 to 38 in Serie A. The combined series for all five leagues therefore ends in 2018/19. The La Liga series runs through 2019/20.

See the **Data and sample** section in the [analysis notebook](../xG_analysis.ipynb) for the checks, or open the [season coverage table](../outputs/tabulka_neuplna_sezona_2019_20.csv).
