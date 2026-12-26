"""Step 1: download every raw file the project needs into data/raw/.

Sources (all public, no account or API key):
  1. Sunset quality labels (Pierson 2016 supplementary zip).
  2. Hourly weather at each city and at a point west of it (Open-Meteo
     historical archive, which serves the ERA5 reanalysis).
  3. Daily PM2.5 from EPA AirData, as the aerosol measure.
  4. Airport visibility reports from the Iowa Environmental Mesonet.

Files that already exist are skipped, so the script is safe to re-run.
Run from the project root:  python -m src.download
"""

import json
import time
import zipfile
from datetime import date, timedelta

import requests

from src import config


def fetch(url, params=None, timeout=120):
    """GET a URL, retrying a few times on network hiccups."""
    for attempt in range(4):
        try:
            response = requests.get(url, params=params, timeout=timeout)
            response.raise_for_status()
            return response
        except requests.RequestException as err:
            if attempt == 3:
                raise
            print(f"    retry after error: {err}")
            time.sleep(5 * (attempt + 1))


def download_labels():
    out_csv = config.RAW_DIR / "sunset_quality_scores.csv"
    if out_csv.exists():
        print("labels: already downloaded")
        return
    print("labels: downloading Pierson (2016) supplementary zip")
    zip_path = config.RAW_DIR / "supplementary_information.zip"
    zip_path.write_bytes(fetch(config.LABELS_URL).content)
    with zipfile.ZipFile(zip_path) as zf:
        out_csv.write_bytes(zf.read(config.LABELS_CSV_IN_ZIP))


def download_weather():
    # Start one day early so we can compute a 24 hour pressure change.
    start = (date.fromisoformat(config.START_DATE) - timedelta(days=1)).isoformat()
    for city, info in config.CITIES.items():
        points = {
            "city": (info["lat"], info["lon"], config.HOURLY_VARS),
            "west": (info["lat"], info["lon"] - config.WEST_OFFSET_DEG, config.WEST_HOURLY_VARS),
        }
        for kind, (lat, lon, variables) in points.items():
            out = config.RAW_DIR / "weather" / f"{city}_{kind}.json"
            if out.exists():
                continue
            print(f"weather: {city} ({kind})")
            params = {
                "latitude": lat,
                "longitude": lon,
                "start_date": start,
                "end_date": config.END_DATE,
                "hourly": ",".join(variables),
                "daily": "sunset",
                "timezone": info["tz"],  # times come back in local clock time
            }
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(fetch(config.OPEN_METEO_ARCHIVE_URL, params).json()))
            time.sleep(1)  # be polite to a free service


def download_pm25():
    for year in config.EPA_YEARS:
        out = config.RAW_DIR / "epa" / f"daily_88101_{year}.zip"
        if out.exists():
            continue
        print(f"pm2.5: EPA AirData {year} (about 5 MB)")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(fetch(config.EPA_URL_TEMPLATE.format(year=year)).content)


def download_visibility():
    start = date.fromisoformat(config.START_DATE)
    end = date.fromisoformat(config.END_DATE) + timedelta(days=1)
    for city, info in config.CITIES.items():
        out = config.RAW_DIR / "visibility" / f"{city}.csv"
        if out.exists():
            continue
        print(f"visibility: {info['airport']} for {city}")
        params = {
            "station": info["airport"],
            "data": "vsby",
            "year1": start.year, "month1": start.month, "day1": start.day,
            "year2": end.year, "month2": end.month, "day2": end.day,
            "tz": info["tz"],  # report times in local clock time
            "format": "onlycomma",
            "latlon": "no",
            "missing": "M",
            "report_type": 3,  # routine hourly reports
        }
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(fetch(config.IEM_ASOS_URL, params).text)
        time.sleep(5)  # this service rate limits fast repeated requests


def main():
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    download_labels()
    download_weather()
    download_pm25()
    download_visibility()
    print("done: raw files are in", config.RAW_DIR)


if __name__ == "__main__":
    main()
