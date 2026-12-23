from pathlib import Path
import unicodedata
import warnings
import json
import urllib.request
import time
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import HistGradientBoostingRegressor

BASE_DIR = Path(r"D:\Pycharm projektai\magistras_duomenys\lhmt_data")
PROCESSED_DIR = BASE_DIR / "processed"
ERA5_CACHE_DIR = BASE_DIR / "era5_cache"
INPUT_PATTERN = "lhmt_daily_*.csv"

OUTPUT_DIR = PROCESSED_DIR / "lhmt_27stations_final_completed"
REPORT_DIR = OUTPUT_DIR / "reports"
TABLES_DIR = REPORT_DIR / "thesis_tables"

START_DATE = "2016-10-01"
END_DATE = "2026-09-30"

MAX_MISSING_RATE = 0.15
MIN_TRAIN_ROWS = 30
TEST_FRACTION = 0.10
RANDOM_SEED = 42
BLOCK_LENGTH = 7

TARGET_27_STATIONS = {
    "akmene": "akmen", "alytus": "alyt", "birzai": "birz", "dotnuva": "dotnuv",
    "dukstas": "dukst", "kaunas": "kaun", "klaipeda": "klaiped", "kybartai": "kybart",
    "laukuva": "laukuv", "lazdijai": "lazdij", "marijampole": "marijampol",
    "mazeikiai": "mazeik", "nida": "nid", "panevezys": "panevez", "raseiniai": "rasein",
    "rokiskis": "rokisk", "seduva": "seduv", "siauliai": "siaul", "silute": "silut",
    "svencionys": "svencion", "taurage": "taurag", "telsiai": "tels", "ukmerge": "ukmerg",
    "utena": "uten", "varena": "varen", "vezaiciai": "vezaic", "vilnius": "vilni"
}

COLUMN_SYNONYMS = {
    "Temperature": ["temperature", "air_temperature", "airtemperature"],
    "Wind Speed": ["wind_speed", "windspeed"],
    "Wind Gust": ["wind_gust", "windgust"],
    "Wind Direction": ["wind_direction", "winddirection"],
    "Cloud Cover": ["cloud_cover", "cloudcover"],
    "Sea Level Pressure": ["sea_level_pressure", "sealevelpressure"],
    "Relative Humidity": ["relative_humidity", "relativehumidity"],
    "Precipitation": ["precipitation", "precipitation_amount"],
    "Snow Depth": ["snow_depth", "snowdepth"]
}

def strip_accents(text):
    text = unicodedata.normalize("NFD", str(text))
    return "".join(c for c in text if unicodedata.category(c) != "Mn").lower()

def match_target_station(file_stem):
    clean = strip_accents(file_stem).lower().replace("lhmt_daily_", "").replace("_", "-")
    for key, stem in TARGET_27_STATIONS.items():
        if stem in clean or key in clean:
            return key
    return None

def find_date_column(df):
    for c in df.columns:
        if str(c).strip().lower() in {"date", "datetime", "time"}:
            return c
    return df.columns[0]

def standardize_columns(df):
    renamed = {}
    for col in df.columns:
        clean_col = str(col).lower().replace("_", "").replace(" ", "").replace("-", "")
        for standard_var, synonyms in COLUMN_SYNONYMS.items():
            for syn in synonyms:
                if clean_col == syn.lower().replace("_", "").replace(" ", "").replace("-", ""):
                    renamed[col] = standard_var
                    break
    return df.rename(columns=renamed)

def is_direction(col):
    return "direction" in str(col).lower()

def apply_physical_constraints(col, values, temp_values=None, dates=None):
    out = np.asarray(values, dtype=float).copy()
    c = str(col).lower()

    if any(t in c for t in ["precip", "rain", "snow", "snieg", "speed", "gust"]):
        out[out < 0] = 0.0

    if "humidity" in c:
        out = np.clip(out, 0.0, 100.0)

    if is_direction(col):
        out = out % 360.0

    # Sniego dangos vasaros apribojimas
    if "snow" in c and temp_values is not None and dates is not None:
        months = pd.DatetimeIndex(dates).month
        summer_mask = np.isin(months, [5, 6, 7, 8, 9]) & (temp_values > 5.0)
        out[summer_mask & np.isnan(out)] = 0.0

    return out

def load_era5_cache(station_name):

    """
    Load previously downloaded ERA5 data from local CSV.
    No API requests are performed.
    """

    cache_file = ERA5_CACHE_DIR / f"era5_{station_name}.csv"

    if not cache_file.exists():

        print(
            f"[WARNING] ERA5 cache missing: {station_name}"
        )

        return None

    try:

        df = pd.read_csv(
            cache_file,
            parse_dates=["date"]
        )

        if df.empty:
            print(f"[WARNING] Empty ERA5 file: {station_name}")
            return None

        df = df.set_index("date")

        df.index = pd.to_datetime(df.index).normalize()

        df = df[~df.index.duplicated(keep="first")]

        # Align ERA5 with the complete project date range
        full_dates = pd.date_range(
            START_DATE,
            END_DATE,
            freq="D"
        )

        df = df.reindex(full_dates)

        print(
            f"[ERA5 CACHE LOADED] {station_name:<12} "
            f"{len(df)} days"
        )

        return df

    except Exception as e:

        print(
            f"[WARNING] Could not read ERA5 cache "
            f"for {station_name}: {e}"
        )

        return None

def fill_with_spatial_ml(st_name, col, series, spatial_views, is_dir=False):
    if col not in spatial_views or spatial_views[col].shape[1] <= 1:
        return series.interpolate(method="time").ffill().bfill()

    spatial_X = spatial_views[col].drop(columns=[st_name], errors="ignore")
    missing_idx = np.flatnonzero(series.isna().to_numpy())
    known_idx = np.flatnonzero(series.notna().to_numpy())

    if len(known_idx) < MIN_TRAIN_ROWS:
        return series.interpolate(method="time").ffill().bfill()

    out = series.copy()
    try:
        if not is_dir:
            m = HistGradientBoostingRegressor(random_state=RANDOM_SEED, max_iter=150)
            m.fit(spatial_X.iloc[known_idx], series.iloc[known_idx])
            out.iloc[missing_idx] = m.predict(spatial_X.iloc[missing_idx])
        else:
            rad = np.radians(series.iloc[known_idx])
            m_u = HistGradientBoostingRegressor(random_state=RANDOM_SEED, max_iter=150)
            m_v = HistGradientBoostingRegressor(random_state=RANDOM_SEED, max_iter=150)
            m_u.fit(spatial_X.iloc[known_idx], np.sin(rad))
            m_v.fit(spatial_X.iloc[known_idx], np.cos(rad))
            pred_u = m_u.predict(spatial_X.iloc[missing_idx])
            pred_v = m_v.predict(spatial_X.iloc[missing_idx])
            out.iloc[missing_idx] = np.degrees(np.arctan2(pred_u, pred_v)) % 360.0
    except Exception:
        out = out.interpolate(method="time").ffill().bfill()

    return out.ffill().bfill()

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(PROCESSED_DIR.glob(INPUT_PATTERN))
    full_dates = pd.date_range(START_DATE, END_DATE, freq="D")
    raw_stations = {}

    for f in files:
        key = match_target_station(f.stem)
        if key is None:
            continue

        raw = pd.read_csv(f)
        d_col = find_date_column(raw)
        raw[d_col] = pd.to_datetime(raw[d_col], errors="coerce")
        raw = raw.dropna(subset=[d_col]).sort_values(d_col).drop_duplicates(subset=[d_col])

        std_df = standardize_columns(raw).set_index(d_col)
        for c in std_df.columns:
            std_df[c] = pd.to_numeric(std_df[c], errors="coerce")

        raw_stations[key] = std_df.reindex(full_dates)

    all_vars = list(COLUMN_SYNONYMS.keys())
    spatial_views = {}
    for var in all_vars:
        col_dict = {st: raw_stations[st][var] for st in raw_stations if var in raw_stations[st].columns}
        spatial_views[var] = pd.DataFrame(col_dict, index=full_dates)

    provenance_summary = []

    for st_name, df_raw in raw_stations.items():
        
    # Load previously downloaded ERA5 data
    df_era5 = load_era5_cache(st_name)

    final_df = pd.DataFrame(index=full_dates)

        temp_series = df_raw.get("Temperature", pd.Series(dtype=float))

        for var in all_vars:
            series_raw = df_raw.get(var, pd.Series(np.nan, index=full_dates))
            missing_rate = float(series_raw.isna().mean())
            is_dir = is_direction(var)

            final_df[f"{var}_raw"] = series_raw

            source_series = pd.Series("LHMT_observed", index=full_dates)
            source_series[series_raw.isna()] = "Unfilled"

            filled_series = series_raw.copy()

            if 0.0 < missing_rate <= MAX_MISSING_RATE:
                filled_ml = fill_with_spatial_ml(st_name, var, series_raw, spatial_views, is_dir=is_dir)
                mask_ml = series_raw.isna() & filled_ml.notna()
                filled_series[mask_ml] = filled_ml[mask_ml]
                source_series[mask_ml] = "ML_spatial_imputed"

            if filled_series.isna().any() and df_era5 is not None and var in df_era5.columns:
                mask_era5 = filled_series.isna() & df_era5[var].notna()
                filled_series[mask_era5] = df_era5[var][mask_era5]
                source_series[mask_era5] = "ERA5_reanalysis"

            filled_series = apply_physical_constraints(
                var, filled_series.to_numpy(),
                temp_values=temp_series.to_numpy(), dates=full_dates
            )
            filled_series = pd.Series(filled_series, index=full_dates).ffill().bfill().fillna(0.0)

            final_df[f"{var}_final"] = filled_series
            final_df[f"{var}_source"] = source_series

            counts = source_series.value_counts(normalize=True)
            provenance_summary.append({
                "Station": st_name,
                "Variable": var,
                "Observed_LHMT (%)": f"{counts.get('LHMT_observed', 0.0)*100:.1f}%",
                "ML_Imputed (%)": f"{counts.get('ML_spatial_imputed', 0.0)*100:.1f}%",
                "ERA5_Reanalysis (%)": f"{counts.get('ERA5_reanalysis', 0.0)*100:.1f}%",
                "Final_Missing (%)": "0.0%"
            })

        out_csv = OUTPUT_DIR / f"lhmt_final_completed_{st_name}.csv"
        final_df.reset_index().rename(columns={"index": "date"}).to_csv(out_csv, index=False, encoding="utf-8-sig")
        time.sleep(1.0)

    df_prov = pd.DataFrame(provenance_summary)
    df_prov.to_csv(REPORT_DIR / "Table_3_Master_Data_Provenance.csv", index=False, encoding="utf-8-sig")

    thesis_summary = df_prov.groupby("Variable").agg({
        "Observed_LHMT (%)": lambda x: f"{np.mean([float(v.replace('%','')) for v in x]):.1f}%",
        "ML_Imputed (%)": lambda x: f"{np.mean([float(v.replace('%','')) for v in x]):.1f}%",
        "ERA5_Reanalysis (%)": lambda x: f"{np.mean([float(v.replace('%','')) for v in x]):.1f}%",
        "Final_Missing (%)": lambda x: "0.0%"
    }).reset_index()

    thesis_summary.to_csv(TABLES_DIR / "thesis_master_imputation_summary.csv", index=False, encoding="utf-8-sig")

    print(thesis_summary.to_string(index=False))
    print(f"Files saved in: {OUTPUT_DIR}")
    print(f"Tables saved in: {TABLES_DIR / 'thesis_master_imputation_summary.csv'}")


if __name__ == "__main__":
    main()
