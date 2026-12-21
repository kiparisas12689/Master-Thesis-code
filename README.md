# Master-Thesis-code
This repository includes the Python and R code necessary to obtain the results of the Master Thesis "Weather forecasting by making use of Machine Learning methods".

Here, it will be explained in what sequential order all operations must be run and what are the results of each one.

## Data extraction and pre-processing

### 1. Lithuanian Hydrometeorological Service (LHMT) data (LHMT_data_download.py file)

The script downloads all 51 Lithuanian stations required for the final project from the Lithuanian Hydrometeorological Service (LMHT) data archive API (URL = https://api.meteo.lt/) and saves the data in JSON format, while also providing a summary in CSV format. This is the main data that we will be working with.

### 2. ERA5 (ECMWF Reanalysis v5) data (download_ERA5.py file)

This script downloaded the ERA5 reanalysis data, which was used to impute missing values in the main LHMT dataset. If a variable or station had more than 15% missing values, ECMWF ERA5 reanalysis data was used to substitute and replace the missing blocks, ensuring a clean baseline.

### 3. Sentinel-5P data extraction (download_sentinel5p.py)
This script downloads the raw atmospheric trace gas observations obtained from the Copernicus Sentinel-5P mission via the TROPOspheric Monitoring Instrument (TROPOMI) through Google Earth Engine.

### 4. CAMS data (.py)
Because Sentinel-5P contains substantial observational gaps, data from the Copernicus Atmosphere Monitoring Service (CAMS) European Regional Air Quality reanalysis were integrated. This data was later used to train a Machine Learning calibration model (HistGradientBoostingRegressor), mapping CAMS surface concentrations ($\mu\text{g/m}^3$) into Sentinel-5P column space ($\text{mol/m}^2$).

Specifically, four machine learning and statistical methods (One-Dimensional Time Interpolation, Inverse Distance Weighting, Spatial Histogram-Based Gradient Boosting, and a Combined Spatiotemporal model) were evaluated to impute short-to-moderate missing values. 

## Model training and evaluation

### 5. Station-level baseline and statistical models (`sarimax_var_pipeline.py`)
Executes station-level training for linear parametric benchmarks across all 27 individual stations. It implements **SARIMAX** (using dynamic Fourier annual harmonics and weekly seasonal components) and **VARX** (bivariate vector autoregression for temperature and precipitation driven by exogenous weather and air quality predictors) using rolling-origin evaluations.

### 6. Machine learning and deep learning pipelines (`modelling.py`)
Trains and optimizes the core predictive models using a chronological 80/20 train-test split (with test data starting from September 30, 2024, to include the extreme 2026 winter freeze). 
* **Random Forest (RF) & XGBoost:** Tabular tree ensembles trained on engineered lags ($1\text{--}7$), rolling means, pressure tendencies, and spatial anomalies under pooled configurations (`B_pooled`, `C_pooled_spatial`). XGBoost utilizes Tweedie loss objectives for precipitation.
* **LSTM & LSTM with Self-Attention:** Deep sequence models trained on 7-day lookback tensors using PyTorch under Automatic Mixed Precision (AMP) on CUDA GPU.

### 7. Exploratory Data Analysis and Diagnostics (R Scripts)
Executes post-processing diagnostics, generating publication-grade visualization outputs saved in `eda_outputs/`:
* Spatial IDW heatzone maps across Lithuania's 60 municipal borders.
* Interannual temperature warming trends and monthly anomaly climate stripes.
* Seasonal regimes, wind roses (coastal vs. inland), Spearman rank correlation matrices, and Autocorrelation/Partial Autocorrelation (ACF/PACF) lag profiles.
* Multi-model diagnostic plots (Time-series forecast windows, cumulative precipitation sums, Q-Q quantile evaluation plots, and classification confusion matrices).
