"""Step 2: turn the raw downloads into one modelling table.

One row = one city on one day. Columns:
  - labels: good_sunset (0/1) and sunset_score (continuous)
  - weather at the hour nearest local sunset, at the city and at a point
    west of it
  - daily PM2.5 averaged over nearby EPA monitors
  - airport visibility from the report nearest to sunset
  - yesterday's sunset score for the same city

Output: data/processed/dataset.csv
Run from the project root:  python -m src.build_dataset
"""

import json
import zipfile

import numpy as np
import pandas as pd

from src import config


def load_labels():
    df = pd.read_csv(config.RAW_DIR / "sunset_quality_scores.csv", index_col=0)
    df = df.rename(columns={
        "Date": "date",
        "City": "city",
        "Raw Number of Posts": "n_posts",
        "Residual After Controlling for Time": config.SCORE,
        "Good Sunset": config.TARGET,
    })
    df["date"] = pd.to_datetime(df["date"])
    df[config.TARGET] = df[config.TARGET].astype(int)
    return df[["city", "date", "n_posts", config.SCORE, config.TARGET]]


def load_open_meteo(path):
    """Return (hourly table indexed by local time, daily sunset times)."""
    data = json.loads(path.read_text())
    hourly = pd.DataFrame(data["hourly"])
    hourly["time"] = pd.to_datetime(hourly["time"])
    hourly = hourly.set_index("time")
    sunset = pd.Series(pd.to_datetime(data["daily"]["sunset"]),
                       index=pd.to_datetime(data["daily"]["time"]), name="sunset_time")
    return hourly, sunset


def weather_features(city):
    hourly, sunset = load_open_meteo(config.RAW_DIR / "weather" / f"{city}_city.json")
    west, _ = load_open_meteo(config.RAW_DIR / "weather" / f"{city}_west.json")

    rows = []
    for day, sunset_time in sunset.items():
        hour = sunset_time.round("h")  # e.g. 16:54 -> 17:00
        if hour not in hourly.index:
            continue
        row = {"date": day, "sunset_hour": sunset_time.hour + sunset_time.minute / 60}
        row.update(hourly.loc[hour].to_dict())

        # Change in pressure over the last 24 hours: a fast change often
        # means a weather front is passing.
        earlier = hour - pd.Timedelta(hours=24)
        row["pressure_change_24h"] = (hourly.loc[hour, "surface_pressure"] - hourly.loc[earlier, "surface_pressure"]
                                      if earlier in hourly.index else np.nan)

        # Rain in the 3 hours up to sunset (inclusive).
        row["precipitation_3h"] = hourly.loc[hour - pd.Timedelta(hours=2):hour, "precipitation"].sum()

        for var in config.WEST_HOURLY_VARS:
            row[f"west_{var}"] = west.loc[hour, var] if hour in west.index else np.nan
        rows.append(row)

    out = pd.DataFrame(rows)
    out = out.drop(columns=["precipitation"])  # replaced by the 3 hour sum
    out["city"] = city
    return out, sunset


def haversine_km(lat1, lon1, lat2, lon2):
    """Great circle distance between points given in degrees."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def load_pm25():
    frames = []
    for year in config.EPA_YEARS:
        with zipfile.ZipFile(config.RAW_DIR / "epa" / f"daily_88101_{year}.zip") as zf:
            with zf.open(zf.namelist()[0]) as f:
                frames.append(pd.read_csv(f, usecols=["Latitude", "Longitude", "Date Local", "Arithmetic Mean"]))
    epa = pd.concat(frames, ignore_index=True)
    epa["date"] = pd.to_datetime(epa["Date Local"])

    rows = []
    for city, info in config.CITIES.items():
        dist = haversine_km(info["lat"], info["lon"], epa["Latitude"], epa["Longitude"])
        near = epa[dist <= config.EPA_RADIUS_KM]
        daily = near.groupby("date")["Arithmetic Mean"].mean().rename("pm25").reset_index()
        daily["city"] = city
        rows.append(daily)
    return pd.concat(rows, ignore_index=True)


def visibility_features(city, sunset):
    obs = pd.read_csv(config.RAW_DIR / "visibility" / f"{city}.csv")
    obs["valid"] = pd.to_datetime(obs["valid"])
    obs["visibility_mi"] = pd.to_numeric(obs["vsby"], errors="coerce")  # "M" means missing
    obs = obs.dropna(subset=["visibility_mi"]).sort_values("valid")

    targets = pd.DataFrame({"date": sunset.index, "sunset_time": sunset.values}).sort_values("sunset_time")
    # For each sunset, take the airport report closest in time (either side).
    merged = pd.merge_asof(targets, obs[["valid", "visibility_mi"]],
                           left_on="sunset_time", right_on="valid",
                           direction="nearest",
                           tolerance=pd.Timedelta(minutes=config.VIS_MAX_GAP_MIN))
    merged["city"] = city
    return merged[["city", "date", "visibility_mi"]]


def yesterday_features(labels):
    """Yesterday's sunset score for the same city.

    We shift the date forward by one day and join on (city, date), rather than
    using .shift(1) on the rows. The label file has gaps (for example 22 March
    to 2 April 2016), and .shift(1) would silently use a day from a week
    earlier. With the join, a day whose yesterday is missing gets NaN.
    Yesterday's sunset is already over by today's sunset, so this uses only
    the past.
    """
    prev = labels[["city", "date", config.SCORE]].copy()
    prev["date"] = prev["date"] + pd.Timedelta(days=1)
    return prev.rename(columns={config.SCORE: "yesterday_score"})


def main():
    labels = load_labels()

    weather_frames, vis_frames = [], []
    for city in config.CITIES:
        weather, sunset = weather_features(city)
        weather_frames.append(weather)
        vis_frames.append(visibility_features(city, sunset))
    weather = pd.concat(weather_frames, ignore_index=True)
    visibility = pd.concat(vis_frames, ignore_index=True)
    pm25 = load_pm25()

    df = (labels
          .merge(weather, on=["city", "date"], how="left")
          .merge(pm25, on=["city", "date"], how="left")
          .merge(visibility, on=["city", "date"], how="left")
          .merge(yesterday_features(labels), on=["city", "date"], how="left")
          .sort_values(["date", "city"])
          .reset_index(drop=True))

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = config.PROCESSED_DIR / "dataset.csv"
    df.to_csv(out, index=False)

    print(f"wrote {out} with {len(df)} rows and {df.shape[1]} columns")
    print(f"good sunset rate: {df[config.TARGET].mean():.3f}")
    print("missing values per column (only columns with any):")
    missing = df.isna().sum()
    print(missing[missing > 0].to_string() if missing.any() else "  none")


if __name__ == "__main__":
    main()
