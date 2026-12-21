
# visų 27 stočių ERA5 reanalizės parsiuntimas į diską.

from pathlib import Path
import time
import json
import urllib.request
import urllib.error
import pandas as pd

BASE_DIR = Path(r"D:\Pycharm projektai\magistras_duomenys\lhmt_data")
ERA5_CACHE_DIR = BASE_DIR / "era5_cache"
ERA5_CACHE_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = "2016-10-01"
END_DATE = "2026-09-30"

TARGET_27_STATIONS = {
    "akmene": {"lat": 56.2464, "lon": 22.7508},
    "alytus": {"lat": 54.3964, "lon": 24.0514},
    "birzai": {"lat": 56.1933, "lon": 24.7744},
    "dotnuva": {"lat": 55.3958, "lon": 23.8647},
    "dukstas": {"lat": 55.5178, "lon": 26.3158},
    "kaunas": {"lat": 54.8839, "lon": 23.8358},
    "klaipeda": {"lat": 55.7314, "lon": 21.0825},
    "kybartai": {"lat": 54.6331, "lon": 22.7597},
    "laukuva": {"lat": 55.6089, "lon": 22.2394},
    "lazdijai": {"lat": 54.2333, "lon": 23.5147},
    "marijampole": {"lat": 54.5594, "lon": 23.3544},
    "mazeikiai": {"lat": 56.3114, "lon": 22.3389},
    "nida": {"lat": 55.3022, "lon": 20.9983},
    "panevezys": {"lat": 55.7347, "lon": 24.4108},
    "raseiniai": {"lat": 55.3622, "lon": 23.1289},
    "rokiskis": {"lat": 55.9622, "lon": 25.5847},
    "seduva": {"lat": 55.7489, "lon": 23.7661},
    "siauliai": {"lat": 55.9422, "lon": 23.3158},
    "silute": {"lat": 55.3522, "lon": 21.4839},
    "svencionys": {"lat": 55.1331, "lon": 26.1589},
    "taurage": {"lat": 55.2417, "lon": 22.2792},
    "telsiai": {"lat": 55.9914, "lon": 22.2567},
    "ukmerge": {"lat": 55.2464, "lon": 24.7597},
    "utena": {"lat": 55.5139, "lon": 25.5986},
    "varena": {"lat": 54.2189, "lon": 24.5689},
    "vezaiciai": {"lat": 55.7119, "lon": 21.4789},
    "vilnius": {"lat": 54.6258, "lon": 25.1069}
}

def fetch_single_era5(st_key, lat, lon):
    cache_file = ERA5_CACHE_DIR / f"era5_{st_key}.csv"
    if cache_file.exists() and cache_file.stat().st_size > 1000:
        print(f"  [JAU YRA DISKE] {st_key:<12} -> Praleidžiama.")
        return True

    url = (
        f"https://archive-api.open-meteo.com/v1/era5?"
        f"latitude={lat:.4f}&longitude={lon:.4f}&"
        f"start_date={START_DATE}&end_date={END_DATE}&"
        f"daily=temperature_2m_mean,precipitation_sum,snowfall_sum,"
        f"wind_speed_10m_mean,wind_speed_10m_max,wind_direction_10m_dominant,"
        f"relative_humidity_2m_mean,surface_pressure_mean,cloud_cover_mean&"
        f"timezone=UTC"
    )
    headers = {"User-Agent": "ThesisERA5Downloader/2.0"}

    for attempt in range(1, 8):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            df_era5 = pd.DataFrame(data.get("daily", {}))
            if df_era5.empty:
                return False

            df_era5["time"] = pd.to_datetime(df_era5["time"]).dt.strftime("%Y-%m-%d")
            res = df_era5.rename(columns={
                "time": "date",
                "temperature_2m_mean": "Temperature",
                "precipitation_sum": "Precipitation",
                "wind_speed_10m_mean": "Wind Speed",
                "wind_speed_10m_max": "Wind Gust",
                "wind_direction_10m_dominant": "Wind Direction",
                "relative_humidity_2m_mean": "Relative Humidity",
                "surface_pressure_mean": "Sea Level Pressure",
                "cloud_cover_mean": "Cloud Cover",
                "snowfall_sum": "Snow Depth"
            })
            res.to_csv(cache_file, index=False, encoding="utf-8-sig")
            print(f"  [PARSIŲSTA IR IŠSAUGOTA] {st_key:<12} (3,652 d.)")
            return True

        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait_sec = attempt * 35  # 35s, 70s, 105s...
                print(f"    [429 Rate Limit stotyje {st_key}] Pauzė {wait_sec} s... (bandymas {attempt}/7)")
                time.sleep(wait_sec)
            else:
                print(f"    [Klaida {e.code} stotyje {st_key}]: {e.reason}")
                time.sleep(5)
        except Exception as exc:
            print(f"    [Tinklo klaida]: {exc}")
            time.sleep(5)

    return False

def main():
    print("=" * 70)
    print("ERA5 REANALIZĖS DUOMENŲ PARSIUNTIMAS Į DISKĄ (27 STOTYS)")
    print("=" * 70)

    total = len(TARGET_27_STATIONS)
    for idx, (st_key, info) in enumerate(TARGET_27_STATIONS.items(), 1):
        print(f"[{idx}/{total}] Tikrinama: {st_key.upper()}...")
        success = fetch_single_era5(st_key, info["lat"], info["lon"])
        if not success:
            print(f"[DĖMESIO] Nepavyko parsiųsti {st_key}!")
        time.sleep(3.0)  # Saugi 3 sek. pauzė tarp stočių

    # Patikra, kiek failų turime
    saved_files = list(ERA5_CACHE_DIR.glob("era5_*.csv"))
    print(f"VISO PARSIŲSTA IR IŠSAUGOTA: {len(saved_files)} iš {total} stočių")
    print(f"Failai saugomi aplanke: {ERA5_CACHE_DIR}")

if __name__ == "__main__":
    main()
