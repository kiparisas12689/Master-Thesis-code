import json
import time
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import mapping

import openeo

# Change the year with each download.
YEAR = 2026

BUFFER_KM = 5

# Sentinel-5P variables
BANDS = [
    "NO2",
    "CO",
    "SO2",
    "O3",
    "HCHO",
    "CH4",
    "AER_AI_340_380",
    "CLOUD_FRACTION",
]

# LHMT API
LHMT_API = "https://api.meteo.lt/v1"

# Initial project directory
BASE_DIR = Path(__file__).resolve().parent

# Sentinel-5P directories
S5P_DIR = BASE_DIR / "sentinel5p_data"
TEMP_DIR = S5P_DIR / "temp"
RESULTS_DIR = S5P_DIR / "results"

TEMP_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Bendri failai
MAPPING_FILE = TEMP_DIR / "feature_index_mapping.csv"
GEOJSON_FILE = TEMP_DIR / "lhmt_station_buffers_5km.geojson"

# Metų datos
START_DATE = f"{YEAR}-01-01"
END_DATE = f"2026-10-01"

# Vienerių metų galutinis failas
OUTPUT_FILE = RESULTS_DIR / f"Sentinel5P_{YEAR}_station_daily.csv"


print("SENTINEL-5P DATA DOWNLOAD")

print(f"Year:       {YEAR}")
print(f"Data range: {START_DATE} -> {END_DATE}")
print(f"Buffer:     {BUFFER_KM} km")
print(f"Variables:  {', '.join(BANDS)}")
print(f"Output:    {OUTPUT_FILE}")

if OUTPUT_FILE.exists():
    print()
    print("!!! This year's file already exists !!!")
    print(f"File: {OUTPUT_FILE}")
    raise SystemExit

print("1/7 Getting all LHMT stations.")

response = requests.get(
    f"{LHMT_API}/stations",
    timeout=60
)
response.raise_for_status()

stations = response.json()

print(f"Stations found: {len(stations)}")

print("2/7 Creating 5 km buffers around the stations.")

station_rows = []

for station in stations:

    code = station["code"]
    name = station["name"]
    latitude = station["coordinates"]["latitude"]
    longitude = station["coordinates"]["longitude"]

    station_rows.append({
        "station": code,
        "station_name": name,
        "latitude": latitude,
        "longitude": longitude,
    })

stations_df = pd.DataFrame(station_rows)

# Initial coordinates
points = gpd.GeoDataFrame(
    stations_df,
    geometry=gpd.points_from_xy(
        stations_df["longitude"],
        stations_df["latitude"]
    ),
    crs="EPSG:4326"
)

points_3346 = points.to_crs("EPSG:3346")

# 5 km buffer
buffers_3346 = points_3346.copy()
buffers_3346["geometry"] = buffers_3346.geometry.buffer(
    BUFFER_KM * 1000
)

# Back to WGS84
buffers = buffers_3346.to_crs("EPSG:4326")

print("3/7 feature_index creation.")

mapping_df = buffers[
    [
        "station",
        "station_name",
        "latitude",
        "longitude"
    ]
].copy()

mapping_df["feature_index"] = range(len(mapping_df))

mapping_df.to_csv(
    MAPPING_FILE,
    index=False,
    encoding="utf-8-sig"
)

print(f"Saved: {MAPPING_FILE}")

print("4/7 Creating GeoJSON.")

features = []

for idx, row in buffers.iterrows():

    feature = {
        "type": "Feature",
        "properties": {
            "feature_index": int(idx),
            "station": row["station"],
            "station_name": row["station_name"],
        },
        "geometry": mapping(row.geometry)
    }

    features.append(feature)

geojson_data = {
    "type": "FeatureCollection",
    "features": features
}

with open(
    GEOJSON_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        geojson_data,
        f,
        ensure_ascii=False
    )

print(f"Saved: {GEOJSON_FILE}")

print("5/7 Bound creation.")

minx, miny, maxx, maxy = buffers.total_bounds

spatial_extent = {
    "west": float(minx),
    "south": float(miny),
    "east": float(maxx),
    "north": float(maxy),
    "crs": "EPSG:4326"
}

print("Spatial extent:")
print(spatial_extent)

print("6/7 Setting date range.")

date_range = pd.date_range(
    start=START_DATE,
    end=END_DATE,
    freq="D"
)

intervals = []
labels = []

for i in range(len(date_range) - 1):

    start = date_range[i].strftime("%Y-%m-%d")
    end = date_range[i + 1].strftime("%Y-%m-%d")

    intervals.append([
        start,
        end
    ])

    labels.append(start)

print(f"Daily intervals: {len(intervals)}")

print("Connecting to Copernicus Data Space openEO.")

connection = openeo.connect(
    "https://openeo.dataspace.copernicus.eu"
)

connection.authenticate_oidc()

print("Connected.")

print("Loading Sentinel-5P variables.")

cubes = []

for band in BANDS:

    print(f"  -> {band}")

    cube = connection.load_collection(
        "SENTINEL_5P_L2",

        temporal_extent=[
            START_DATE,
            END_DATE
        ],

        spatial_extent=spatial_extent,

        bands=[band]
    )

    cubes.append(cube)

print("Connecting all variables into one cube.")

cube = cubes[0]

for other_cube in cubes[1:]:

    cube = cube.merge_cubes(
        other_cube
    )

print()
print("Daily mean aggregation.")

cube = cube.aggregate_temporal(
    intervals=intervals,
    labels=labels,
    reducer="mean"
)

cube = cube.aggregate_spatial(
    geometries=geojson_data,
    reducer="mean"
)


print(f"Creating {YEAR} year CDSE BATCH JOB")

print("CDSE data is being processed.")

job = cube.create_job(
    title=f"Sentinel-5P {YEAR} LHMT 5km",

    description=(
        f"Daily Sentinel-5P air quality values for {YEAR}, "
        f"aggregated over 5 km buffers around LHMT stations. "
        f"Bands: {', '.join(BANDS)}"
    ),

    out_format="CSV"
)

print()
print(f"Job created: {job.job_id}")
print()

MAX_START_RETRIES = 10

for attempt in range(1, MAX_START_RETRIES + 1):

    try:

        print(
            f"Trying to create the job"
            f"({attempt}/{MAX_START_RETRIES})."
        )

        job.start_and_wait(
            max_poll_interval=60,
            connection_retry_interval=30,
            show_error_logs=True,
            require_success=True
        )

        print("Job successfully finished.")
        break

    except Exception as e:

        error_text = str(e)

        print(f"Job creation error: {error_text}")

        if "429" in error_text or "Too Many Requests" in error_text:

            wait_seconds = min(
                60 * attempt,
                300
            )

            print(
                f"CDSE gave back 429. "
                f"Waiting {wait_seconds} sec."
            )

            time.sleep(wait_seconds)

            continue

        raise

else:

    raise RuntimeError(
        f"Unable to start job after {MAX_START_RETRIES} bandymų."
    )

print("Downloading Job results.")

results = job.get_results()

print("Results gathered from CDSE.")

results.download_file(
    target=str(OUTPUT_FILE)
)

print(f"Result is saved in:")
print(OUTPUT_FILE)

print(f"Result: {OUTPUT_FILE}")

print("CSV is being processed.")

df = pd.read_csv(OUTPUT_FILE)

time_candidates = [
    "date",
    "t",
    "time",
    "datetime"
]

time_column = None

for column in time_candidates:
    if column in df.columns:
        time_column = column
        break

if time_column is None:

    raise RuntimeError()

df["date"] = pd.to_datetime(
    df[time_column],
    utc=True,
    errors="coerce"
).dt.strftime("%Y-%m-%d")

df["feature_index"] = pd.to_numeric(
    df["feature_index"],
    errors="coerce"
)

mapping_df = pd.read_csv(
    MAPPING_FILE
)

mapping_df["feature_index"] = pd.to_numeric(
    mapping_df["feature_index"],
    errors="coerce"
)

df = df.merge(
    mapping_df,
    on="feature_index",
    how="left"
)

df["_date_check"] = pd.to_datetime(
    df["date"],
    errors="coerce"
)

start_date_check = pd.Timestamp(START_DATE)

end_date_check = pd.Timestamp(END_DATE)

df = df[
    (df["_date_check"] >= start_date_check)
    &
    (df["_date_check"] < end_date_check)
].copy()

df.drop(
    columns=["_date_check"],
    inplace=True
)

preferred_columns = [
    "station",
    "station_name",
    "latitude",
    "longitude",
    "feature_index",
    "date",
    "NO2",
    "CO",
    "SO2",
    "O3",
    "HCHO",
    "CH4",
    "AER_AI_340_380",
    "CLOUD_FRACTION",
]

existing_columns = [
    column
    for column in preferred_columns
    if column in df.columns
]

df = df[existing_columns]

df = df.sort_values(
    [
        "station",
        "date"
    ]
).reset_index(drop=True)

df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print(f"Year:             {YEAR}")
print(f"Stations:            {df['station'].nunique()}")
print(f"Dates:             {df['date'].nunique()}")
print(f"Rows:             {len(df):,}")
print(f"Columns:         {len(df.columns)}")

print("Variables:")

for band in BANDS:

    if band in df.columns:

        missing = df[band].isna().sum()
        total = len(df)

        percentage = (
            missing / total * 100
            if total > 0
            else 0
        )

        print(
            f"  {band:20s} "
            f"NaN: {missing:,} "
            f"({percentage:.2f} %)"
        )

print(f"Saved:")
print(OUTPUT_FILE)
