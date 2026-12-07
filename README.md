# Predicting Premier League results

Final project for CS 590 (Machine Learning) at SIUE, Fall 2026, by Abin Timilsina and Oladoye Okunlola.

The notebook predicts the probability of a home win, a draw and an away win for every Premier League match before kickoff, plus a likely scoreline. It only uses free, public data. The benchmark we compare against is the bookmakers' odds.

In short, we got close to the bookmakers but did not beat them. Over six seasons that no model was trained on (2020-21 to 2025-26, 2,280 matches), our final model has a log loss of 0.985 and the bookmakers have 0.967.

![Workflow](outputs/figures/00_workflow.png)

## Results

Mean over the six test seasons. Lower log loss is better, and guessing a third for each outcome scores 1.099.

| Model | Log loss | Accuracy |
|---|---|---|
| Bookmaker odds (margin removed) | 0.967 | 54.7% |
| **Final model**: logistic regression, 47 features | **0.985** | 53.0% |
| Linear SVM, 36 features | 0.987 | 53.0% |
| Logistic regression, 36 features | 0.989 | 53.2% |
| Logistic regression on 4 Elo features only | 0.989 | 52.9% |
| Random forest, 36 features | 0.992 | 52.8% |
| XGBoost, 36 features | 0.994 | 52.9% |
| Always predict the training class shares | 1.074 | 43.1% |

![Six test seasons](outputs/figures/07_exp1_rolling.png)

What we found:

- The simple models did best. A strongly regularised logistic regression (L2, C = 0.001) beat the random forest and XGBoost. With a few thousand noisy matches, the tree models fit patterns that don't repeat the next season.
- Elo does most of the work. Four Elo features alone are within 0.001 of the full 36-feature model.
- xG helps a little and FPL data mostly doesn't. Adding ten xG features and one squad-value feature (the log ratio of the two teams' FPL squad values) is the only feature change whose 95% bootstrap interval is entirely below zero (-0.0035 against the 36-feature model). Adding six FPL features made the model worse, because squad value tracks Elo closely (correlation 0.88).
- Draws are close to random for everyone. At telling draws from non-draws, our model has an AUC of 0.53 and the bookmakers 0.56. A coin flip is 0.5.
- A pi-rating updated on xG instead of goals beat Elo by 0.0085 and was better in 5 of the 6 seasons. Inside the full model the gain drops to 0.0015, which is within the noise, so the final model still uses Elo.
- On the live 2026-27 season (140 matches up to 6 Dec 2026, models frozen before the season), the final model scores 1.0435, Elo alone 1.0406 and our midpoint model 1.0530. On the 130 of those matches that have odds, the final model and the bookmakers are level (1.0277 and 1.0273). That is still a small sample.

## What's in the repo

```
epl_match_prediction.ipynb   the whole project, run top to bottom
epl_match_prediction.html    the same notebook with outputs, for reading without running
external_data.py             downloads and caches the xG and FPL data
ratings.py                   pi-rating, Glicko-2, TrueSkill and OpenSkill for Experiment 7
R/final_figures.R            the report figures in ggplot2, drawn from outputs/tables
requirements.txt
data/raw/                    football-data.co.uk season files (E0_0001.csv = 2000-01, ...)
data/external/               cached Understat, Opta and FPL files
outputs/                     tables, figures and prediction files written by the notebook
```

`outputs/live_prediction_log.csv` holds the live predictions, each one stamped with the time it was written, before kickoff.

## Running it

You need Python 3.10 or newer. We used Python 3.14 on macOS, and the notebook also runs on Python 3.13 on Linux.

```bash
git clone https://github.com/<your-username>/epl-match-prediction.git
cd epl-match-prediction
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab epl_match_prediction.ipynb
```

Then run all cells. A full run from a fresh clone, with `DOWNLOAD = False`, took about 8 minutes on a Linux machine with Python 3.13. Everything the notebook produces goes to `outputs/`.

The settings are in the second code cell, just below the imports:

- `DOWNLOAD = True` downloads the current season's files again, so the live season is up to date. Past seasons are read from `data/`. If a download fails, the notebook prints a short message and uses the cached copy. Set it to `False` to work offline with exactly the files in this repo.
- The current season comes from today's date, and the test season defaults to the last complete one. To get the same numbers as above after July 2027, set `CURRENT_SEASON = 2026` and `DOWNLOAD = False`.
- `VALID_SEASON`, `TEST_SEASON` and `N_TEST_SEASONS` change the split.

The random seed is fixed at 42. The random forest and XGBoost results can still move slightly between machines and library versions. Between our macOS run and a Linux run, XGBoost's six-season log loss differed by about 0.0004.

The R figures are optional. Run this from the project folder after the notebook:

```bash
Rscript R/final_figures.R
```

It needs the R packages ggplot2, dplyr, tidyr, readr and scales.

## How it works

**Data.** Results, match statistics and betting odds for every Premier League match since 2000-01 come from football-data.co.uk. xG comes from Understat for 2014-15 to 2024-25. Understat stopped in 2025, so later seasons use Opta xG from FPL-Core-Insights. We put Opta on the Understat scale with a straight line fitted on 2024-25, the season both sources cover (Understat = 0.096 + 1.068 × Opta, correlation 0.915). FPL prices and minutes go back to 2016-17. For seasons before 2014-15 we fill missing xG with the training median.

**Features.** Each match is one row of 47 numbers, computed only from earlier matches:

- Elo ratings: K = 20, 60 points of home advantage, a goal-margin weight and a 20% pull back toward 1500 each summer.
- Season form, and rolling averages of goals, shots and corners over the last five matches.
- Rest days, whether the team was promoted, games played, and home or away form.
- Ten xG features: xG for and against over the last five matches and over roughly the last 40, plus goals minus xG over the last ten.
- The FPL squad-value ratio.

The bookmaker odds are never a model input. They are only a baseline, and Experiment 2 adds them once to see what they know that we don't.

**Evaluation.** We split by season, never at random. For each of the six test seasons we train a new model on all earlier seasons, tune it on the season just before the test season, and score it once. We compare models with a paired bootstrap over the test matches (2,000 resamples) and report log loss, RPS, Brier score, accuracy and AUC.

**Experiments.**

1. Which algorithm? Logistic regression, linear SVM, random forest and XGBoost, against class frequency, Elo only and the bookmakers. 1b re-tunes Elo for every season.
2. Which features matter? We add feature groups one at a time and measure permutation importance.
3. Can we predict the score? Poisson regression, Dixon-Coles, XGBoost with a Poisson objective, and XGBoost on 16 score classes. 3b adds logistic regression on the score classes and an ordered logit on goal difference.
4. The live season, predicted by frozen models with the predictions logged before kickoff.
5. Can draws be predicted as a yes or no question?
6. Do xG and FPL data help?
7. Is Elo the best rating? We compare it with the pi-rating, a pi-rating on xG, Glicko-2, TrueSkill and OpenSkill.

## Limitations

- We don't have line-ups, injuries or team news, and those are the main things the bookmakers know that we don't.
- xG after 2024-25 is rescaled Opta, which is close to Understat but not identical. FPL prices are set by the fantasy game, not by the transfer market.
- With 380 matches a season, most differences between models are inside their confidence intervals. The ones that are clear are the gap to the bookmakers, the xG and squad-value gain, the xG pi-rating against Elo, and the six FPL features making things worse.

## Data sources

- [football-data.co.uk](https://www.football-data.co.uk/englandm.php): results, match statistics and odds
- [worldfootballR_data](https://github.com/JaseZiv/worldfootballR_data): Understat shot-level xG
- [FPL-Core-Insights](https://github.com/olbauday/FPL-Core-Insights): Opta xG and match statistics from 2024-25, and current-season FPL data
- [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League): FPL prices and minutes since 2016-17

The cached copies in `data/` are there so the notebook runs offline. The data belongs to these sources, so check their terms before reusing it.

## Credits

The project started from saife245's Kaggle notebook "Football Match Prediction" and was rebuilt and extended from there. Papers we leaned on most:

- Dixon, M. J., & Coles, S. G. (1997). Modelling association football scores and inefficiencies in the football betting market. *Journal of the Royal Statistical Society: Series C*, 46(2).
- Hvattum, L. M., & Arntzen, H. (2010). Using ELO ratings for match result prediction in association football. *International Journal of Forecasting*, 26(3).
- Constantinou, A. C., & Fenton, N. E. (2013). Determining the level of ability of football teams by dynamic ratings based on the relative discrepancies in scores between adversaries. *Journal of Quantitative Analysis in Sports*, 9(1).
- Hubáček, O., Šourek, G., & Železný, F. (2019). Learning to predict soccer results from relational data with gradient boosted trees. *Machine Learning*, 108(1).
- Baboota, R., & Kaur, H. (2019). Predictive analysis and modelling football results using machine learning approach for English Premier League. *International Journal of Forecasting*, 35(2).
- Glickman, M. E. (2001). Dynamic paired comparison models with stochastic variances. *Journal of Applied Statistics*, 28(6).
- Herbrich, R., Minka, T., & Graepel, T. (2007). TrueSkill: A Bayesian skill rating system. *Advances in Neural Information Processing Systems 19*.
- Weng, R. C., & Lin, C.-J. (2011). A Bayesian approximation method for online ranking. *Journal of Machine Learning Research*, 12.
