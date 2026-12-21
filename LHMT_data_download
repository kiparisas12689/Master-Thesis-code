import json
import time
from pathlib import Path
from datetime import date, timedelta

import requests
import pandas as pd
from tqdm import tqdm

BASE_URL = "https://api.meteo.lt/v1"

# Start date for ALL stations
START_DATE = date(2016, 10, 1)

# Main output directory
OUTPUT_DIR = Path("lhmt_data")

# Raw data directory
RAW_DIR = OUTPUT_DIR / "raw"

# Logs directory
LOG_DIR = OUTPUT_DIR / "logs"

RAW_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

# HTTP SESSION

session = requests.Session()

session.headers.update({
    "User-Agent": "LHMT-data-research/1.0"
})

def api_get(url, max_retries=5):

    """
    GET request with retry cycles.
    """

    for attempt in range(max_retries):

        try:

            response = session.get(
                url,
                timeout=60
            )

            if response.status_code == 429:

                wait_time = 60

                print(
                    f"\n429 Too Many Requests."
                    f" Laukiama {wait_time} s..."
                )

                time.sleep(wait_time)

                continue

            response.raise_for_status()

            return response.json()

        except requests.RequestException as e:

            wait_time = 5 * (attempt + 1)

            print(
                f"\nRequest error: {e}. Laukiama {wait_time} s..."
            )

            time.sleep(wait_time)

    raise RuntimeError(
        f"Nepavyko gauti duomenų po {max_retries} bandymų:\n{url}"
    )

print("\nGaunamas stočių sąrašas iš LHMT API.\n")

stations_url = f"{BASE_URL}/stations"

stations = api_get(stations_url)

print(f"Rasta stočių: {len(stations)}")
print("\nSTOTYS:")

for station in stations:

    print(
        f"{station['code']:25s} "
        f"{station['name']}"
    )

# DOWNLOAD ONE DAY FOR ONE STATION

def download_day(station_code, day):

    date_string = day.strftime("%Y-%m-%d")

    url = f"{BASE_URL}/stations/{station_code}/observations/{date_string}"

    try:

        response = session.get(
            url,
            timeout=60
        )

        if response.status_code == 404:

            return None, "not_found"

        if response.status_code == 429:

            print(
                f"\n429 Too Many Requests "
                f"for {station_code} "
                f"{date_string}"
            )

            print("Laukiama 60 sekundžių.")

            time.sleep(60)

            return download_day(
                station_code,
                day
            )

        if response.status_code >= 500:

            return None, "server_error"

        response.raise_for_status()


        return response.json(), "success"

    except requests.RequestException as e:

        print(f"\nKlaida: {station_code}{date_string}: {e}")

        return None, "request_error"


# DOWNLOAD ONE STATION

def download_station(station, start_date):

    station_code = station["code"]
    station_name = station["name"]

    print(f"STOTIS: {station_name}")

    print(f"Kodas: {station_code}")

    # Create station-specific folder

    station_raw_dir = (RAW_DIR / station_code)

    station_raw_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # station observation range

    range_url = f"{BASE_URL}/stations/{station_code}/observations"

    try:

        range_info = api_get(range_url)

    except Exception as e:

        print(
            f"Nepavyko gauti "
            f"{station_code} intervalo: {e}"
        )

        return {
            "station": station_code,
            "status": "range_error",
            "downloaded": 0,
            "skipped": 0,
            "failed": 0
        }

    start_datetime = pd.to_datetime(
        range_info["observationsDataRange"]["startTimeUtc"],
        utc=True
    )


    end_datetime = pd.to_datetime(
        range_info["observationsDataRange"]["endTimeUtc"],
        utc=True
    )

    available_start_date = (start_datetime.date())
    available_end_date = (end_datetime.date())
    first_date = max(start_date, available_start_date)

    # Only download complete days

    if end_datetime.hour < 23:

        last_complete_date = (available_end_date - timedelta(days=1))

    else:

        last_complete_date = (available_end_date)

    # Create date list

    dates = []

    current_date = first_date

    while current_date <= last_complete_date:

        dates.append(current_date)
        current_date += timedelta(days=1)

    print(
        f"Duomenų intervalas: "
        f"{first_date} → "
        f"{last_complete_date}"
    )

    print(f"Dienų skaičius: {len(dates)}")

    # Counts

    downloaded = 0
    skipped = 0
    failed = 0

    for day in tqdm(
        dates,
        desc=station_code
    ):

        date_string = (
            day.strftime("%Y-%m-%d")
        )

        output_file = (
            station_raw_dir
            / f"{date_string}.json"
        )

        if output_file.exists():

            skipped += 1

            continue

        data, status = download_day(
            station_code,
            day
        )

        if status == "not_found":
            failed += 1

            continue

        if data is None:
            failed += 1

            continue

        with open(
            output_file,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                data,
                f,
                ensure_ascii=False,
                indent=2
            )

        downloaded += 1
        time.sleep(0.5)

    # STATION SUMMARY

    print("\nStoties rezultatas:")

    print(f"Atsisiųsta: {downloaded}")

    print(f"Jau buvo: {skipped}")

    print(f"Nepavyko: {failed}")

    return {
        "station": station_code,
        "station_name": station_name,
        "available_start": str(available_start_date),
        "available_end": str(available_end_date),
        "requested_start": str(first_date),
        "requested_end": str(last_complete_date),
        "downloaded": downloaded,
        "skipped": skipped,
        "failed": failed,
        "status": "completed"
    }

# DOWNLOAD ALL STATIONS

results = []

print("PRASIDEDA VISŲ LHMT STOČIŲ DUOMENŲ ATSISIUNTIMAS")

for station in stations:

    try:

        result = download_station(station, START_DATE)
        results.append(result)

    except Exception as e:

        print(f"\nKritinė klaida su {station['code']}: {e}")

        results.append({
            "station": station["code"],
            "station_name": station["name"],
            "status": "critical_error",
            "error": str(e)
        })

# DOWNLOAD SUMMARY

results_df = pd.DataFrame(results)

summary_file = (LOG_DIR / "download_summary.csv")

results_df.to_csv(summary_file, index=False, encoding="utf-8-sig")

print("SIUNTIMAS BAIGTAS")
print(f"Stočių: {len(stations)}")
print(f"Pradinė data: {START_DATE}")
print(f"Rezultatų failas: \n{summary_file.resolve()}")
print(f"\nRaw duomenų katalogas:\n{RAW_DIR.resolve()}")
print("\n")
print("Duomenys išsaugoti atskiruose kataloguose pagal stoties kodą.")
