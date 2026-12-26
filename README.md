# Sunset quality prediction

Can the weather at sunset tell us whether a sunset will be vivid? This project
joins real, public observations of how good sunsets were in 10 US cities with
the weather, cloud layers and air quality at sunset time. It then trains simple
models to pick out the good sunset days, testing them only on days that come
after the training period.

**Headline result:** on April and May 2016 days the models never saw, a random
forest using the weather at sunset plus **yesterday's sunset score** separates
good sunsets from the rest with a **ROC AUC of 0.845** (95 percent bootstrap
interval 0.81 to 0.88). With weather alone it gets 0.79, and a one-feature
humidity baseline gets 0.65. Among the 10 percent of test days that the full
model ranks highest, **53 percent** were good sunsets, against a base rate of
16 percent. Yesterday's sunset is the strongest single feature. Among the
weather features, low cloud about 125 km west of the city matters most.

![ROC curves](results/roc_curves.png)

## 1. Problem

A sunset is vivid when sunlight, low on the horizon, reaches the clouds above
you and lights them up from below. Two things have to go right at once:

1. The sky to the **west** must be fairly clear near the ground, so the light
   can get through.
2. There should be some **mid or high cloud** overhead to catch that light.

Thick low cloud, rain or a grey, humid sky usually spoils it. The aim here is
to see how much of this a standard machine learning model can learn from real
data, and which weather variables it relies on.

Task: binary classification. For each city and day, predict `good_sunset`
(1 if that day's sunset was in the city's top 15 percent, 0 otherwise).

## 2. Data

Everything is public and downloaded by `src/download.py`. No account or API key
is needed.

| What | Source | Used for |
|---|---|---|
| Sunset quality labels | Pierson (2016), supplementary data ([paper](https://cs.stanford.edu/~emmap1/sunset_paper.pdf), [zip](https://cs.stanford.edu/~emmap1/sunsets/supplementary_information.zip)) | the target |
| Hourly weather (ERA5 reanalysis) | [Open-Meteo historical archive API](https://open-meteo.com/en/docs/historical-weather-api) | cloud cover by layer, humidity, dew point, temperature, pressure, wind, rain |
| Daily PM2.5 | [EPA AirData](https://aqs.epa.gov/aqsweb/airdata/download_files.html) daily files, parameter 88101 | aerosol proxy |
| Airport visibility | [Iowa Environmental Mesonet ASOS archive](https://mesonet.agron.iastate.edu/request/download.phtml) | visibility near sunset |

### The labels and why they are not circular

The labels come from Emma Pierson's 2016 Climate Informatics workshop paper,
*Detecting and Predicting Beautiful Sunsets Using Social Media Data*. She counted
geotagged Instagram posts tagged `#sunset` within 0.5 degrees of each of 10
cities every day from November 2015 to May 2016. Then she:

- divided each city's counts by its mean (so big and small cities are comparable),
- removed weekday and sunset time effects with a regression (more people post
  on a Sunday at 8 pm than on a Tuesday at 4 pm, whatever the sky looks like),
- flagged the top 15 percent of days in each city as "good sunsets".

She also checked that the score measures sunset quality. Three research
assistants compared pairs of photos and preferred the high-score day's sunset
75 to 80 percent of the time.

This label is an **observation of how people reacted to the actual sky**. It is
not computed from weather, so predicting it from weather is a real test, not a
circular one. The continuous score (`sunset_score`) is kept too, and is used as
a second check (Spearman correlation).

The final table has **1,791 city days** (about 179 per city), 15.1 percent of
which are good sunsets.

### Other label sources considered

- **AMOS (Archive of Many Outdoor Scenes)** and **PhenoCam** webcam archives
  would allow labels from sky colour in photos. Both servers were unreachable
  when this project was built (December 2026).
- **HPWREN** cameras in San Diego only offer the last 90 days to the public,
  which is too short.
- A colour score from a webcam would also measure only one camera's view. The
  Instagram score pools thousands of people across a whole city.

## 3. Method

Pipeline (each step is one script in `src/`):

1. `download.py` downloads the four sources into `data/raw/`.
2. `build_dataset.py` takes, for every city and day, the weather in the hour
   nearest to local sunset. It adds three engineered features:
   - `west_cloud_cover_low/mid/high`: cloud layers 1.5 degrees of longitude
     (about 125 km) **west** of the city, where the last sunlight passes through.
   - `pressure_change_24h`: pressure now minus 24 hours earlier (a passing front).
   - `precipitation_3h`: rain in the 3 hours up to sunset.

   It also adds daily PM2.5 (mean of EPA monitors within 50 km), the airport
   visibility report closest to sunset, and `yesterday_score`: the same city's
   sunset score on the previous calendar day. Yesterday's sunset is over
   before today's, so this uses only the past. It is joined on the date
   rather than taken from the previous row, because the label file has gaps;
   91 days whose yesterday is missing get an empty value.
3. `train.py` fits seven models with a **time based split**: train on November
   2015 to March 2016 (1,220 rows), test on April and May 2016 (571 rows). Rows
   are never shuffled across time.
4. `evaluate.py` scores the models, computes bootstrap intervals and
   permutation importance, and draws the plots.

Models, simplest first:

| Model | Why it is here |
|---|---|
| `constant` | Always predicts the base rate. Any useful model must beat it. |
| `humidity_logistic` | Logistic regression on humidity alone, the best single predictor in Pierson's paper. |
| `yesterday_logistic` | Logistic regression on yesterday's score alone: "today will be like yesterday". |
| `logistic_all` | Logistic regression on all 17 features (a linear model). |
| `random_forest_weather` | The random forest below, without yesterday's score (16 weather and air features). |
| `random_forest` | 300 trees, at least 10 rows per leaf, all 17 features. Can learn "low cloud bad, high cloud good" interactions. |
| `gradient_boosting` | scikit-learn's histogram gradient boosting, depth 3, learning rate 0.05, 200 rounds. |

The model settings are fixed by hand rather than tuned, so the test period is
never used to choose them. As an extra check, `train.py` also runs a
**walk-forward evaluation**: for each month from January to May, it trains on
all earlier months and tests on that month.

## 4. Results

Test period: 3 April to 31 May 2016, 571 city days, 89 of them good sunsets.

| Model | Test AUC | 95% CI | Avg. precision | Brier | Spearman vs score | Good rate in top 10% | Walk-forward mean AUC |
|---|---|---|---|---|---|---|---|
| Constant | 0.500 | | 0.156 | 0.132 | | 0.156 | 0.500 |
| Logistic, humidity only | 0.652 | 0.595 to 0.710 | 0.236 | 0.128 | 0.373 | 0.254 | 0.649 |
| Logistic, yesterday only | 0.761 | 0.700 to 0.814 | 0.378 | 0.122 | 0.478 | 0.448 | 0.666 |
| Logistic, all features | 0.808 | 0.758 to 0.854 | 0.394 | 0.111 | 0.580 | 0.466 | 0.799 |
| Random forest, weather only | 0.792 | 0.749 to 0.834 | 0.385 | 0.113 | 0.541 | 0.431 | 0.788 |
| **Random forest** | **0.845** | 0.808 to 0.881 | **0.475** | **0.104** | 0.596 | **0.534** | **0.808** |
| Gradient boosting | 0.813 | 0.775 to 0.852 | 0.408 | 0.112 | **0.604** | 0.448 | 0.803 |

How to read this:

- **AUC** is the chance that the model ranks a random good sunset day above a
  random ordinary day (0.5 is guessing, 1.0 is perfect).
- **Average precision** summarises the precision and recall trade-off. The
  base rate (0.156) is the "guessing" level.
- **Brier score** is the mean squared error of the predicted probabilities (lower is better).
- All multi-feature models clearly beat the baselines. The random forest is
  best on the test period, but in the walk-forward check the three
  full models average 0.80 to 0.81, so treat them as roughly equal.

### What yesterday's sunset adds

Comparing the same random forest with and without `yesterday_score` on the
same test days (a paired bootstrap, `results/yesterday_gain.csv`), the AUC
rises by **+0.052, with a 95 percent interval of +0.030 to +0.076**. So the gain
is real on this test period. Three cautions:

- **It is much smaller earlier in the season.** In the walk-forward check, the
  forest gains little in January to March (for example 0.821 to 0.823
  in January) but gains in April (0.782 to 0.818) and May (0.822 to 0.870).
  Alone, yesterday's score averages only 0.67 AUC across months, compared with
  0.76 on April and May. Spring sunsets seem to persist from day to day more
  than winter ones, or Instagram posting habits changed in spring.
- **It may partly measure the label, not the sky.** Anything that lifts posts
  for several days in a row (a holiday week, a trending hashtag) also makes
  yesterday predict today. Pierson found that the persistence is mostly a
  one-day effect, which fits weather better than slow social trends, but this
  project cannot rule the second out.
- **In practice you need yesterday's score.** A real tool would have to
  measure last night's sunset (for example from today's social media or a
  webcam) before it could use this feature.

### What the model relies on

![Permutation importance](results/permutation_importance.png)

Permutation importance shuffles one feature at a time on the test period and
measures how much the AUC drops. **Yesterday's score** comes first. Then come
**low cloud west of the city**, **high cloud overhead**, low cloud overhead and
mid cloud to the west. This matches the physical picture: a clear western
horizon plus high cloud to catch the light. Visibility adds nothing, mostly
because airport reports cap visibility at 10 miles, which is the value on most
days. PM2.5 shows a small importance, but retraining the random forest without
PM2.5 and visibility gives a test AUC of 0.841 (versus 0.845), so on this data
they do not really help. Removing the three west-of-city cloud features lowers
the AUC to 0.825. That fits the "clear western horizon" idea, though a gap this
size is within the noise of a 571 row test set. (Both numbers come from
one-off checks described in the walkthrough.)

![Good sunset rate by cloud layer](results/cloud_layers.png)

In the training period, 22 percent of days with 0 to 10 percent low cloud were
good sunsets, against 2 percent of fully overcast days. High cloud shows the
opposite pattern: the rate rises from 12 percent with no high cloud to about 21
percent with 30 to 90 percent high cloud.

## 5. Limitations

- **The label is a social media proxy.** Post counts also depend on things like
  holidays, local events and how popular Instagram was in each city. Pierson's
  hand check supports the score, but it is a noisy measure of beauty.
- **Small and old.** 7 months, 10 cities, 2015 to 2016. The test set has only
  89 good sunsets, so the AUC intervals are about plus or minus 0.04.
- **The test months differ from the training months.** Training covers winter,
  while the test covers spring. The walk-forward results suggest performance
  holds across months, but a full year was never seen.
- **Label definition uses the full period.** Pierson fitted the weekday and
  sunset time correction, and chose the top 15 percent cut-off, using all 7
  months. This leaks a little information about the test period into the
  label's *definition*. The effect should be small. The same applies to
  `yesterday_score`, which is built from that score.
- **Hindsight weather, not forecasts.** The features are ERA5 reanalysis values
  at sunset (about 25 km grid). A real forecasting tool would use weather
  forecasts made hours earlier, which have errors, so these scores are an
  upper bound on forecast skill.
- **Aerosols are only roughly measured.** Ground-level daily PM2.5 says little about
  aerosols higher in the atmosphere. Open-Meteo's air quality API returned no
  values for 2015 and 2016 when tested, so aerosol optical depth could not be
  used.
- **The "west" point is due west.** The real sunset direction moves from
  south-west in winter to north-west in late spring.
- **Not comparable to the paper's numbers.** Pierson split her data randomly,
  not by time, and used a different weather source, so her AUCs (0.72 for humidity, 0.71
  for all features) are not directly comparable to the ones here.

## 6. How to run

Needs Python 3.14 (any recent Python 3 should work). On Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.download        # 1 to 2 minutes, about 15 MB
python -m src.build_dataset   # writes data/processed/dataset.csv
python -m src.train           # about 15 seconds
python -m src.evaluate        # metrics and plots in results/
```

The steps run in order, and each reads the previous step's output. Raw data,
the processed table and fitted models are not committed; the scripts recreate
them. `results/` is committed so the numbers above can be checked.

For a line by line guide to rebuilding this project, see
[docs/WALKTHROUGH.md](docs/WALKTHROUGH.md).

## Project layout

```
sunset-prediction/
  src/
    config.py          every setting in one place
    download.py        step 1: fetch raw data
    build_dataset.py   step 2: one row per city per day
    train.py           step 3: fit models, time split, walk-forward check
    evaluate.py        step 4: metrics, importance, plots
  results/             metrics tables, predictions and plots
  docs/WALKTHROUGH.md  how to recreate the project from scratch
  requirements.txt
```

## Credits and data terms

- Labels: Emma Pierson, *Detecting and Predicting Beautiful Sunsets Using Social
  Media Data*, 6th International Workshop on Climate Informatics, 2016. The
  data is downloaded from the author's page and not redistributed here.
- Weather: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0), based on
  Copernicus ERA5 reanalysis.
- PM2.5: US EPA Air Quality System, AirData pre-generated files.
- Visibility: Iowa Environmental Mesonet, Iowa State University.
