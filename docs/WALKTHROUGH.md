# Walkthrough: rebuilding the sunset project from scratch

This guide follows the order the project was built in. For every piece it
explains **what** the code does, **why** it exists, and **what changes if you
change it**. Work through it with the matching file in `src/` open next to it.

Contents

0. Set up the folder and environment
1. Choose the question and the label (the most important decision)
2. `config.py`: put every setting in one place
3. `download.py`: fetch the raw data
4. `build_dataset.py`: one row per city per day
5. `train.py`: baselines, models and a time based split
6. `evaluate.py`: metrics, uncertainty, importance and plots
7. Experiments to try, with the results already measured
8. Checklist for writing it up

---

## 0. Set up the folder and environment

```powershell
mkdir sunset-prediction
cd sunset-prediction
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install numpy pandas scikit-learn scipy matplotlib requests joblib
pip freeze > requirements-full.txt   # optional: see exact versions
```

Why a virtual environment: the project's packages stay inside `.venv/`, so
they cannot clash with other projects, and `requirements.txt` lets anyone
install the same versions. `requirements.txt` here lists only the packages the
code imports directly, with pinned versions.

Create `.gitignore` before the first commit. It excludes `.venv/`, `data/`
(anyone can re-download it) and `models/` (anyone can re-fit them). Big or
re-creatable files do not belong in git.

Folder layout:

```
src/        code, one script per step, plus __init__.py (empty)
data/raw/   downloads, never edited by hand
data/processed/  the modelling table
models/     fitted models
results/    metrics and plots (these ARE committed)
docs/       this file
```

`src/__init__.py` is an empty file. It turns `src` into a package so scripts
can write `from src import config` and are run as `python -m src.train` from
the project root. That way every path works no matter which folder you are in.

---

## 1. Choose the question and the label

The question: *given the weather at sunset, was this a good sunset?*

The hard part is the **label**. It is tempting to invent a "sunset score" from
cloud cover and humidity, then predict it from cloud cover and humidity. That
is circular: the model would just rediscover your formula, and the accuracy
would mean nothing. The label must be an independent observation of the sky.

Options checked:

| Option | Verdict |
|---|---|
| Colour statistics of webcam photos at sunset (AMOS, PhenoCam) | Good idea, but both archives were down in December 2026. |
| HPWREN wildfire cameras | Only the last 90 days are public. |
| Pierson (2016) Instagram scores | Public, daily, 10 cities, validated by hand coders. **Chosen.** |

How Pierson's label works (read the paper, it is 4 pages):

1. Count geotagged `#sunset` posts near each city each day.
2. Divide by the city mean, so New York and San Diego are on the same scale.
3. Regress the counts on weekday and sunset time, and keep the residual. That
   residual is `sunset_score`.
4. Flag the top 15 percent of each city's days as `good_sunset = 1`.

Because people react to the sky they actually see, this is a real observation,
noisy but independent of the weather data. Always write down a label's
weaknesses (see README section 5).

---

## 2. `config.py`: every setting in one place

Open `src/config.py`. It holds:

- **Paths** (`RAW_DIR`, `PROCESSED_DIR`, ...), built from `ROOT`, the project
  folder, so nothing depends on where you run from.
- **Dates** of the label file (`START_DATE`, `END_DATE`).
- **Cities**: name (must match the label file), latitude, longitude, time zone
  and nearest airport code.
- **Data source URLs and variables.**
- **Modelling settings**: the feature list, the split date and the random seed.

Why: when every script reads the same settings, you can change one value
(for example `SPLIT_DATE`) and re-run, with no risk of two scripts silently
disagreeing.

Key parameters and what changing them does:

| Parameter | Current | If you change it |
|---|---|---|
| `WEST_OFFSET_DEG` | 1.5 | Where we look for the "western horizon" clouds. 0 makes the west features copy the city ones. Much larger (5 or more) looks at clouds too far away to matter at sunset. Re-run from `download.py`. |
| `EPA_RADIUS_KM` | 50 | Bigger: more monitors, smoother but less local PM2.5. Smaller: some cities may get no monitor and missing values. |
| `VIS_MAX_GAP_MIN` | 90 | How far from sunset an airport report may be. Smaller gives more missing values. |
| `SPLIT_DATE` | 2016-04-01 | Earlier: less training data, more test data. See section 7. |
| `FEATURES` | 17 columns | Remove a group to measure what it adds (section 7). `WEATHER_FEATURES` is the same list without `yesterday_score`. |
| `N_JOBS` | 2 | CPU cores used by the random forest. Keep it low on a laptop. |

---

## 3. `download.py`: fetch the raw data

One function per source, plus a helper `fetch()` that retries on network
errors. Every function **skips files that already exist**, so re-running costs
nothing and a failed run can resume.

1. `download_labels()`: downloads Pierson's zip and copies out one CSV.
2. `download_weather()`: for each city, two calls to the Open-Meteo archive
   (one for the city, one for the west point). Important parameters:
   - `hourly`: the variables we want.
   - `daily=sunset`: Open-Meteo also returns the sunset time, so we do not have
     to compute solar geometry ourselves.
   - `timezone`: makes all times local clock time, which is what "sunset hour" means.
   - The start date is one day early, so the first day can have a 24 hour
     pressure change.
3. `download_pm25()`: two yearly EPA zip files (about 5 MB each, every PM2.5
   monitor in the US).
4. `download_visibility()`: airport reports from the Iowa Environmental
   Mesonet, also in local time. This server answers "429 Too Many Requests" if
   hit quickly, so the script waits 5 seconds between cities and `fetch()`
   retries.

`time.sleep()` calls are basic politeness to free public services.

Run it:

```powershell
python -m src.download
```

Then look at the files: open one weather JSON and one visibility CSV to see
their shape before writing code that parses them. This habit saves a lot of
debugging.

---

## 4. `build_dataset.py`: one row per city per day

The goal is a tidy table: one row = one city on one day, one column per
feature, plus the label. Functions:

**`load_labels()`** reads the CSV and renames the columns to short snake_case
names. `good_sunset` is stored as 0.0/1.0 in the file, so it is cast to int.

**`load_open_meteo()`** turns the JSON into a pandas table indexed by local
time, plus a series of sunset times by date.

**`weather_features(city)`**, the core step:

- `sunset_time.round("h")` picks the hourly row nearest to sunset (16:54 becomes
  17:00). Hourly data cannot be more precise than that.
- `pressure_change_24h`: pressure at that hour minus 24 hours earlier. Falling
  pressure means an approaching storm, rising pressure means clearing.
- `precipitation_3h`: rain summed over the 3 hours up to sunset, since one hour
  can miss a shower that just passed.
- `west_cloud_cover_*`: the same hour at the west point.

Why "at sunset" and not a daily average: a day can be cloudy at noon and clear
at 5 pm. Only the sky around sunset matters.

**`haversine_km()`** is the great-circle distance formula, used to find EPA
monitors within 50 km of each city. **`load_pm25()`** then averages all those
monitors' daily means for each date.

**`visibility_features()`** uses `pd.merge_asof(..., direction="nearest",
tolerance=90 min)`. That pairs each sunset time with the closest airport report
before *or* after it, and leaves it missing if none is within 90 minutes.
`merge_asof` needs both tables sorted by time, which is why there are `sort_values` calls.

**`main()`** joins everything to the labels with **left joins** on `(city,
date)`. A left join keeps every labelled day even if some feature is missing,
and prints missing counts so you can see it. Here 4 PM2.5 values and 91
`yesterday_score` values are missing.

**`yesterday_features()`** adds yesterday's sunset score for the same city.
It copies the label table, moves every date forward by one day, and joins it
back on `(city, date)`. So the row for 15 May receives the score of 14 May.
Why not `df.groupby("city")["sunset_score"].shift(1)`? `shift` takes the
previous *row*, and the label file has gaps (for example 22 March to 2 April).
After a gap, `shift` would silently hand 3 April the score from 21 March. The
date join instead leaves it empty, which is honest. Missing values are then
filled by the imputer (or handled by gradient boosting itself).

Is this leakage? No. Yesterday's sunset is over before today's, so the value
is known in advance. Leakage would be using *today's* score, or anything
measured after today's sunset.

```powershell
python -m src.build_dataset
```

Check the output: 1,791 rows, good sunset rate 0.151. Always sanity check
`df.describe()`: cloud cover should be 0 to 100, humidity 0 to 100, and so on.

---

## 5. `train.py`: baselines, models and a time based split

### The split

```python
is_train = df["date"] < pd.Timestamp(config.SPLIT_DATE)
```

All days before 1 April 2016 train, all later days test. Why not a random
split? Weather is autocorrelated: today looks like yesterday. With a random
split, the model sees 14 May in training and is tested on 15 May, which is
almost the same day. That can inflate the score, and it does not reflect real
use, where you only ever know the past. (Section 7 shows this with the weather-only forest: random split
AUC 0.81 versus 0.79 with the time split. With yesterday's score included, both splits give 0.84, so
the size of the inflation depends on the features. The time split is the
honest choice either way.)

Note the label file has a gap from 22 March to 2 April, so the real train end
is 21 March and the test start is 3 April.

### The models (`make_models()`)

Each entry is `(model, feature columns)`. Several are scikit-learn
**pipelines**, chains of steps fitted together:

- `SimpleImputer(strategy="median")` fills the few missing values with the
  training median. Inside a pipeline, the median is learned from training
  data only, so no test information leaks in.
- `StandardScaler()` rescales each feature to mean 0 and standard deviation 1.
  Logistic regression needs this so features in hPa and in percent are
  treated fairly. Trees do not need it.

Models:

1. `DummyClassifier(strategy="prior")` always predicts the training rate (about
   0.15). It sets the floor: AUC 0.5.
2. Logistic regression on humidity only: the strongest single feature in
   Pierson's paper. A model that cannot beat this is not worth much.
3. Logistic regression on yesterday's score only: a "persistence" baseline,
   which says today will be like yesterday. Weather forecasters always compare
   against persistence.
4. Logistic regression on everything: linear, so it can say "more low cloud is
   worse", but not "high cloud is good only if low cloud is absent".
5. Random forest, built by the helper `random_forest()` so the same settings
   are used twice: once on `WEATHER_FEATURES` (without yesterday) and once on
   all `FEATURES`. The only difference between the two is that one feature,
   so comparing them measures what yesterday adds.
   - `n_estimators=300`: more trees give more stable results with little risk.
   - `min_samples_leaf=10`: each leaf needs 10 days, which stops trees from
     memorising single days. This matters with only 1,220 training rows.
   - `max_features="sqrt"`: each split considers about 4 of the 17 features, so the
     trees differ from one another.
6. Histogram gradient boosting: trees fitted one after another, each fixing the
   previous ones' errors.
   - `max_depth=3`: small trees, which capture up to 3-way interactions.
   - `learning_rate=0.05` with `max_iter=200`: small steps, many rounds. If you
     raise the learning rate, lower the rounds, or it overfits.
   - It handles missing values itself, so it needs no imputer.

These settings were chosen once by hand, not tuned on the test set. Tuning on
the test set and then reporting the test score is a classic mistake: the score
would be optimistic.

### Walk-forward check (`walk_forward()`)

One split can be lucky. For each month from January to May, the function
trains on every earlier month and tests on that month. That gives 5 test AUCs
per model, with the future never used. The results are in
`results/walk_forward_auc.csv`.

### Saving

Test predictions go to `results/test_predictions.csv`. Models are saved with
`joblib.dump` together with their feature list, so `evaluate.py` can reload
them without refitting.

```powershell
python -m src.train
```

---

## 6. `evaluate.py`: metrics, uncertainty, importance and plots

### Metrics (`compute_metrics()`)

- **ROC AUC**: ranking quality. It is not affected by the 15 percent imbalance,
  and it answers "does the model put good days above bad days?"
- **Average precision**: area under the precision and recall curve. It is more
  sensitive to the rare positive class. Guessing gives the base rate (0.156).
- **Brier score**: mean of (probability minus outcome) squared. It checks
  whether the probabilities themselves are sensible, not just the ranking.
- **Spearman vs score**: rank correlation between predicted probability and
  the continuous `sunset_score`. It checks the model also orders the
  non-top-15-percent days sensibly.
- **Top 10 percent good rate**: of the 10 percent of days the model likes
  most, what share were good? It is the easiest number to explain to a
  non-specialist (53 percent versus a 16 percent base rate).

Accuracy is **not** used: predicting "not good" every day already scores 84
percent, so accuracy says little here.

### Uncertainty (`bootstrap_auc_ci()`)

The test set is drawn again 1,000 times with replacement, and AUC is computed
each time. The 2.5th and 97.5th percentiles form a 95 percent interval. With
89 positive test days, the interval is about plus or minus 0.04. This is why
the README calls the three full models roughly tied.

### Comparing two models fairly (`paired_auc_gain()`)

To ask "does yesterday's score help?", do not compare the two models'
separate intervals: they overlap even when one model is reliably better. Use a
**paired** bootstrap instead. Each resample scores *both* models on the *same*
days and records the difference. Day-to-day luck hits both models alike and
cancels out, so the interval of the difference is much narrower. Here the gain
is +0.052 (95 percent interval +0.030 to +0.076), saved in
`results/yesterday_gain.csv`. The interval excludes 0, so the gain is not
just noise on this test period.

### Permutation importance (`importance_table()`)

For each feature, shuffle its column in the test set (breaking its link to
the label), and measure the AUC drop. Repeat 30 times and average. It is
measured on **test** data, so it shows what helps on unseen days. Caveat: when
two features are correlated (for example `cloud_cover` and `cloud_cover_low`),
shuffling one leaves the other, so both can look less important than they are.

### Plots

- `roc_curves.png`: one curve per model. The further towards the top left, the better.
- `permutation_importance.png`: the importance table as bars, with error bars
  (standard deviation over the 30 shuffles).
- `cloud_layers.png`: good sunset rate by cloud cover bin for each layer,
  using the **training period only**, so looking at it cannot influence choices
  about the test set. This plot needs no model at all, and it is often the
  most convincing figure.

```powershell
python -m src.evaluate
```

---

## 7. Experiments to try, with the results already measured

Each of these was run once as a quick check with the random forest (test AUC
0.845 with all 17 features). Unless a paired comparison says otherwise,
differences under about 0.04 are within noise.

| Change | Test AUC | What it tells you |
|---|---|---|
| All 17 features (the default) | 0.845 | reference |
| Drop `yesterday_score` (weather only, 16 features) | 0.792 | Yesterday's sunset adds about 0.05 (the paired interval excludes 0). |
| Drop the 3 `west_` features | 0.825 | Clouds to the west seem to help, but the gap is small. |
| Cloud features only (7 columns) | 0.769 | Clouds carry most of the weather signal. |
| Drop `pm25` and `visibility_mi` | 0.841 | Neither helps on this data. |
| `min_samples_leaf=1` | 0.833 | Deeper trees memorise more, with slightly worse results. |
| `min_samples_leaf=50` | 0.833 | Very smooth trees: about the same. |
| Random 68/32 split instead of time split | 0.844 | No gain here. With weather only it gave 0.809 against 0.792, so random splits *can* flatter a model. Don't report them. |

To run one yourself, edit `FEATURES` (or the model settings in `make_models()`),
then run `python -m src.train` and `python -m src.evaluate` again.

Ideas for extensions:

- **More history**: add the score from 2 days ago, or a 3-day average. Pierson
  found the effect fades quickly, so expect little extra gain.
- **Forecasts instead of reanalysis**: Open-Meteo has a historical forecast
  API for recent years, which would make this a true forecasting test.
- **Sunset direction**: compute the sun's azimuth at sunset and place the
  "west" point along it instead of due west.
- **City effects**: add city as a one-hot feature, or test on a city the model
  never saw (group split) to check it generalises across places.

---

## 8. Checklist for writing it up

1. State the question and why the label is not circular.
2. Describe the split and why it is by time.
3. Report baselines next to the models, with confidence intervals.
4. Show one plot of the raw relationship (`cloud_layers.png`) and one of the
   model (`roc_curves.png`).
5. List limitations plainly.
6. Make the whole thing re-runnable with four commands.
