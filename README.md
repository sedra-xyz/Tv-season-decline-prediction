# Jumping the Shark Before It Happens: Predicting Declines in TV Season Quality

**CS3072 Data Science Using Python, Fall 2026, Final Project**
Team: Sedra Massalha, Danya Alshurafa, Ahmed Hakim

## Overview

Fans say a show has "jumped the shark" when it starts to go downhill. This project asks whether that decline can be seen coming:

> To what extent can information available *before* a TV season is released predict whether that season will be rated lower than the one before it?

Each observation is one season (season 2 onward) of a popular scripted TV series. We label a season as a **decline** when its average IMDb episode rating is at least 0.2 points lower than the previous season's. We then train classification models (scikit-learn) on seasons that aired up to 2018 and test them on seasons from 2019 to 2026, so the model is always judged on seasons it has never seen.

The predictors describe only what is known before a season airs: how earlier seasons were received, the season's format and schedule, and who is in front of and behind the camera (cast, writer and director turnover). We compare the models against two simple baselines and use permutation importance and partial dependence plots to explain which signals warn of a decline.

The full write-up is the Jupyter notebook `report.ipynb`, which runs top to bottom and reproduces every number and figure in the report.

## Headline result

On the test seasons (2019–2026), the best model, gradient boosting, reaches an **F1 of 0.467** for the decline class (precision 0.349, recall 0.702, average precision 0.390). That beats both baselines: always predicting "no decline" (F1 0.00) and "predict a decline from season 3 on" (F1 0.430). Adding the behind-the-scenes predictors to the other groups raises average precision from 0.368 to 0.390. See `results/test_metrics.csv` and `results/ablation.csv`, and the report for the full discussion.

## Figures

All charts are produced by `report.ipynb` and saved in `figures/`.

### What a decline looks like
Season averages for six well-known shows; red points are seasons labelled as a decline.

![Season trajectories](figures/show_trajectories.png)

### The outcome
Rating changes, decline rate by season number, and decline rate by year (test years shaded).

![Outcome](figures/outcome.png)

### Early warning signs in the raw data
Seasons after a very highly rated season decline more often (regression to the mean).

![Regression to the mean](figures/regression_to_mean.png)

Selected predictors split by outcome, including cast departures and gaps between seasons.

![Predictors](figures/predictors.png)

### Model performance on 2019–2026 test seasons
Precision, recall and F1 for both baselines and the three models.

![Model comparison](figures/model_comparison.png)

Confusion matrix of the final model and precision-recall curves.

![Confusion matrix and precision-recall curves](figures/confusion_pr.png)

Actual decline rate by the model's risk decile: the riskiest tenth declines 45.6% of the time against 28.0% overall.

![Risk deciles](figures/risk_deciles.png)

### Does behind-the-scenes information help?
Average precision as predictor groups are added, and the series-level bootstrap of the gain.

![Ablation](figures/ablation.png)

![Bootstrap](figures/bootstrap.png)

### Which signals matter
Permutation importance and partial dependence plots for the top predictors.

![Permutation importance](figures/permutation_importance.png)

![Partial dependence](figures/pdp.png)

### More exploratory charts
- [Correlations between predictors and the outcome](figures/correlations.png)
- [Missing values, decline rate by genre, and by writer continuity](figures/missing_genre_writers.png)

## Repository structure

```
.
├── README.md                 This file: overview, how to run, codebook
├── report.ipynb              Final report (Markdown + code), runs top to bottom
├── report.html               HTML export of the executed notebook, for quick reading
├── requirements.txt          Python packages needed to run the notebook
├── data/
│   └── tv_seasons.csv        Season-level dataset (one row per season)
├── src/
│   └── build_dataset.py      Builds data/tv_seasons.csv from the raw IMDb files
├── figures/                  Charts written by the notebook (13 PNGs)
└── results/                  Tables written by the notebook
    ├── results.json          Headline numbers used in the report text
    ├── test_metrics.csv      Test-set metrics for the baselines and each model
    ├── ablation.csv          Test-set metrics as predictor groups are added
    └── permutation_importance.csv
```

## How to run

1. Install Python 3.10 or newer, then install the packages:

   ```bash
   pip install -r requirements.txt
   ```

2. Open and run the report:

   ```bash
   jupyter notebook report.ipynb
   ```

   Choose **Kernel > Restart & Run All**. The notebook reads `data/tv_seasons.csv` directly, so you do not need to download anything to reproduce the analysis. Running it regenerates everything in `figures/` and `results/`.

3. (Optional) Rebuild the dataset from scratch. Download these files from <https://datasets.imdbws.com/> into a folder called `raw/` (they are large and are not stored in this repository):
   `title.basics.tsv.gz`, `title.episode.tsv.gz`, `title.ratings.tsv.gz`, `title.crew.tsv.gz`, `title.principals.tsv.gz`. Then run:

   ```bash
   python src/build_dataset.py --raw raw/ --out data/tv_seasons.csv
   ```

   IMDb updates these files daily, so a rebuilt dataset may differ slightly from the copy in `data/`.

## Data sources

All data comes from the **IMDb Non-Commercial Datasets** (<https://developer.imdb.com/non-commercial-datasets/>), available for personal and non-commercial use. The files are joined on IMDb title IDs (`tconst`) and person IDs (`nconst`):

| IMDb file | What we use it for |
|---|---|
| `title.basics` | Series type, start year, genres, episode runtimes and air years |
| `title.episode` | Links each episode to its series, season and episode number |
| `title.ratings` | Average rating and vote count for each episode and series |
| `title.crew` | Writers and directors credited on each episode |
| `title.principals` | Main cast credited on each episode |

Only our derived season-level CSV is stored in this repository; the raw IMDb files are not redistributed. The copy in `data/` was built from the files downloaded on **12 December 2026**.

### Sample selection

- Title type `tvSeries` with at least 5,000 IMDb votes for the series.
- Scripted shows only: series tagged Talk-Show, News, Game-Show or Reality-TV are excluded, since cast and writer changes mean something different there.
- A season counts only if it has at least four rated episodes, and a series needs at least three such seasons.
- A season becomes a row only if the immediately previous season is also present, so it can be compared. Season 1 is never a row, but it is used to compute features for season 2.

### Dataset at a glance

| | Value |
|---|---|
| Rows (seasons) | 7,731 |
| Series | 1,729 |
| Seasons aired | 1952–2026 |
| Columns | 29 |
| Declining seasons (`decline` = 1) | 22.0% |
| Training set (`split` = `train`, aired up to 2018) | 5,560 seasons, 19.6% declines |
| Test set (`split` = `test`, aired 2019–2026) | 2,171 seasons, 28.0% declines |

## Outcome variable

`decline` = 1 if the season's average episode rating is at least **0.2 points lower** than the previous season's, otherwise 0. The 0.2 threshold ignores tiny changes that are likely noise. About one season in five (22.0%) is a decline, so models use class weights and are judged on precision, recall and F1 for the decline class, plus a confusion matrix.

## Codebook

One row per season. Unless noted, "last season" means the immediately preceding season of the same series, and every predictor uses only information available before the season aired.

### Identifiers and outcome

| Variable | Type | Description | Source |
|---|---|---|---|
| `series_id` | ID (string) | IMDb title ID of the series (`tconst`, e.g. `tt0903747`) | title.episode |
| `series_title` | Text | Series name | title.basics |
| `season_number` | Discrete | Season number within the series (2, 3, ...) | title.episode |
| `season_year` | Discrete | Year the season's first episode aired (earliest episode start year in the season) | title.basics |
| `split` | Categorical | `train` if `season_year` ≤ 2018, `test` if 2019–2026 | derived |
| `avg_rating` | Continuous | Mean IMDb rating of the season's episodes (1–10). **Outcome input only, never a predictor.** | title.ratings |
| `rating_change` | Continuous | `avg_rating` minus last season's average rating. **Outcome input only.** | title.ratings |
| `decline` | Binary (0/1) | **Outcome.** 1 if `rating_change` ≤ −0.2, else 0 | derived |

### Earlier reception

| Variable | Type | Description | Source |
|---|---|---|---|
| `prev_avg_rating` | Continuous | Last season's mean episode rating | title.ratings |
| `prev_rating_sd` | Continuous | Standard deviation of episode ratings within last season | title.ratings |
| `prev_trend` | Continuous | Mean rating of last season's final 3 episodes minus its first 3 | title.ratings |
| `prev_finale_gap` | Continuous | Last season's finale rating minus that season's mean rating | title.ratings |
| `prev_rating_change` | Continuous | Last season's mean rating minus the mean rating two seasons ago (missing for a series' first row) | title.ratings |

### Audience engagement

| Variable | Type | Description | Source |
|---|---|---|---|
| `prev_log_votes` | Continuous | log(1 + mean votes per episode last season). Vote counts are as of the download date, not as of when the season aired | title.ratings |
| `prev_votes_change` | Continuous | `prev_log_votes` minus the same measure two seasons ago (missing for a series' first row) | title.ratings |

### Format and schedule

| Variable | Type | Description | Source |
|---|---|---|---|
| `n_episodes` | Discrete | Number of episodes in this season | title.episode |
| `episodes_change` | Discrete | `n_episodes` minus last season's episode count | title.episode |
| `avg_runtime` | Continuous | Mean episode length in minutes; uses the series runtime when episode runtimes are missing | title.basics |
| `runtime_change` | Continuous | `avg_runtime` minus last season's mean episode length | title.basics |
| `years_since_prev` | Discrete | `season_year` minus the year last season started. 22 values are negative because of IMDb date errors; the notebook clips them at 0 | title.basics |
| `series_start_year` | Discrete | Year the series first aired | title.basics |
| `is_comedy` | Binary (0/1) | 1 if the series is tagged Comedy | title.basics |
| `is_drama` | Binary (0/1) | 1 if the series is tagged Drama | title.basics |
| `is_animation` | Binary (0/1) | 1 if the series is tagged Animation | title.basics |

Note: `season_number` (above) is also used as a predictor.

### Behind the scenes

| Variable | Type | Description | Source |
|---|---|---|---|
| `writers_returning_share` | Continuous (0–1) | Share of this season's credited writers who also wrote for last season | title.crew |
| `new_writers` | Discrete | Number of writers credited this season who were not credited in any earlier season of the series | title.crew |
| `head_writer_share` | Continuous (0–1) | Share of this season's writer-credited episodes that credit at least one season-1 head writer. Head writers are the writers credited on the most season-1 episodes: the top 2, plus anyone tied for the most, up to 3 | title.crew |
| `directors_returning_share` | Continuous (0–1) | Share of this season's credited directors who also directed last season | title.crew |
| `main_cast_lost` | Discrete | Number of last season's main cast (actors and actresses credited in at least half of its episodes) who are not credited in any episode of this season | title.principals |

### Missing values

| Variable | Missing | Why |
|---|---|---|
| `prev_rating_change`, `prev_votes_change` | 22.6% | A series' first row has no season "two seasons ago" |
| `head_writer_share` | 3.9% | No writer credits on IMDb for this season or season 1 |
| `writers_returning_share` | 3.1% | No writer credits on IMDb |
| `directors_returning_share` | 3.1% | No director credits on IMDb |
| `avg_runtime`, `runtime_change` | 0.2% | No runtime on IMDb for the episodes or the series |

All other columns are complete. The notebook explains how each gap is handled.

## Team

All three members contributed equally to the project. Work was split as follows:

| Member | Main contributions |
|---|---|
| Sedra Massalha | Data collection and dataset build (`src/build_dataset.py`), sample selection, codebook |
| Danya Alshurafa | Exploratory data analysis, outcome and predictor visualisations, handling missing data |
| Ahmed Hakim | Modelling, baselines and evaluation, interpretable ML (permutation importance, PDPs) |

All members wrote and reviewed the report sections that cover their part, and worked together on the introduction, discussion and presentations.

## License and data use

Code in this repository is for coursework. IMDb data is used under IMDb's non-commercial licence; see <https://developer.imdb.com/non-commercial-datasets/>.
