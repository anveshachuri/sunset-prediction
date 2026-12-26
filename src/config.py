"""Settings shared by every step of the pipeline.

Everything that you might want to change (cities, dates, split date, model
settings) lives here, so the other scripts never hard code these values.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"            # downloaded files, never edited by hand
PROCESSED_DIR = ROOT / "data" / "processed"  # the modelling table we build
RESULTS_DIR = ROOT / "results"             # metrics, predictions, plots
MODELS_DIR = ROOT / "models"               # fitted models (not committed)

# ---------------------------------------------------------------------------
# Labels: Pierson (2016), "Detecting and Predicting Beautiful Sunsets Using
# Social Media Data", Climate Informatics workshop. Daily sunset quality
# scores for 10 US cities, built from counts of geotagged #sunset Instagram
# posts and checked against hand coders.
# ---------------------------------------------------------------------------
LABELS_URL = "https://cs.stanford.edu/~emmap1/sunsets/supplementary_information.zip"
LABELS_CSV_IN_ZIP = "supplementary_information/sunset_quality_scores.csv"

# First and last label dates in that file.
START_DATE = "2015-11-01"
END_DATE = "2016-05-31"

# ---------------------------------------------------------------------------
# Cities. The names match the "City" column of the label file.
#   lat, lon : city centre (Open-Meteo weather and the EPA search circle)
#   tz       : local time zone, so "sunset hour" means local clock time
#   airport  : ICAO-style station id used by the Iowa Environmental Mesonet
#              archive of airport weather reports (for visibility)
# ---------------------------------------------------------------------------
CITIES = {
    "Boston":        {"lat": 42.36, "lon": -71.06,  "tz": "America/New_York",    "airport": "BOS"},
    "Chicago":       {"lat": 41.88, "lon": -87.63,  "tz": "America/Chicago",     "airport": "MDW"},
    "Los_Angeles":   {"lat": 34.05, "lon": -118.24, "tz": "America/Los_Angeles", "airport": "LAX"},
    "Miami":         {"lat": 25.76, "lon": -80.19,  "tz": "America/New_York",    "airport": "MIA"},
    "NYC":           {"lat": 40.71, "lon": -74.01,  "tz": "America/New_York",    "airport": "LGA"},
    "Philadelphia":  {"lat": 39.95, "lon": -75.17,  "tz": "America/New_York",    "airport": "PHL"},
    "San_Diego":     {"lat": 32.72, "lon": -117.16, "tz": "America/Los_Angeles", "airport": "SAN"},
    "San_Francisco": {"lat": 37.77, "lon": -122.42, "tz": "America/Los_Angeles", "airport": "SFO"},
    "Seattle":       {"lat": 47.61, "lon": -122.33, "tz": "America/Los_Angeles", "airport": "SEA"},
    "Washington_DC": {"lat": 38.90, "lon": -77.04,  "tz": "America/New_York",    "airport": "DCA"},
}

# The sun sets in the west, so its last light crosses the sky west of the
# city. We also fetch clouds at a point this many degrees of longitude west
# (1.5 degrees is roughly 115 to 135 km at these latitudes).
WEST_OFFSET_DEG = 1.5

# ---------------------------------------------------------------------------
# Data sources (all public, no account or key needed)
# ---------------------------------------------------------------------------
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY_VARS = [
    "cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high",
    "relative_humidity_2m", "dew_point_2m", "temperature_2m",
    "surface_pressure", "wind_speed_10m", "precipitation",
]
WEST_HOURLY_VARS = ["cloud_cover_low", "cloud_cover_mid", "cloud_cover_high"]

# EPA AirData daily PM2.5 (parameter 88101), one zip per year.
EPA_URL_TEMPLATE = "https://aqs.epa.gov/aqsweb/airdata/daily_88101_{year}.zip"
EPA_YEARS = [2015, 2016]
EPA_RADIUS_KM = 50  # average all PM2.5 monitors within this distance of the city

# Iowa Environmental Mesonet ASOS archive (airport reports, visibility in miles).
IEM_ASOS_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
VIS_MAX_GAP_MIN = 90  # ignore airport reports more than 90 minutes from sunset

# ---------------------------------------------------------------------------
# Modelling
# ---------------------------------------------------------------------------
TARGET = "good_sunset"      # 1 if the day was in the city's top 15 percent
SCORE = "sunset_score"      # the continuous score behind that flag

# Model inputs. We leave out sunset_hour and the date on purpose: the label
# was already corrected for sunset time and weekday, so calendar columns
# would mostly let the model memorise the season.
FEATURES = [
    "cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high",
    "west_cloud_cover_low", "west_cloud_cover_mid", "west_cloud_cover_high",
    "relative_humidity_2m", "dew_point_2m", "temperature_2m",
    "surface_pressure", "pressure_change_24h", "wind_speed_10m",
    "precipitation_3h", "visibility_mi", "pm25",
    # Yesterday's sunset score in the same city. Not weather, but known
    # before today's sunset, and Pierson (2016) found it predictive.
    "yesterday_score",
]
# The same list without yesterday's score, to measure what that feature adds.
WEATHER_FEATURES = [f for f in FEATURES if f != "yesterday_score"]
# The simple baseline uses one feature, as in Pierson (2016).
BASELINE_FEATURE = "relative_humidity_2m"

# Time based split: train on everything before this date, test on the rest.
# Nov to Mar trains, Apr and May test. No shuffling across time.
SPLIT_DATE = "2016-04-01"

RANDOM_STATE = 42
N_JOBS = 2  # keep the laptop responsive
