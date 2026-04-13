import os
import openpyxl
from openpyxl import load_workbook
from openpyxl.styles import PatternFill
import pandas as pd
import re
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.cm as cm
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import FormatStrFormatter
import matplotlib.dates as mdates
import numpy as np
from sklearn.linear_model import LinearRegression
from scipy.stats import theilslopes
from scipy.stats import gaussian_kde
from scipy.interpolate import Rbf
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.interpolate import griddata
from cartopy.io.shapereader import Reader
from cartopy.feature import ShapelyFeature
import shapely.vectorized
import zipfile


# Function to extract year, month from filename
def extract_date_from_filename(filename):
    '''
    # Extract the date from the filename

    Parameters
    --------------
    filename: filename of the postprocessed data. These are in the structure/format "STN_YYYYMM_SF" or "STN_YYYYMM_HD" using the data inventory, where:

            STN is the three digit station number,
            YYYY is the year
            MM is the month,
            SF represents Standard Format
            HD represents a hand drawn form / or photocopied form of the standard format

    Returns
    -------------- 
    year, month : Year (YYYY), Month (MM)
    
    '''

    match = re.search(r'_(\d{4})(\d{2})_', filename)
    if match:
        year = int(match.group(1))
        month = int(match.group(2))
        return year, month
    return None, None


def is_highlighted_green(cell, color):
    ''' Checks if a cell is highlighted 'GREEN' during the earlier post processing steps that symbolizes that this data was confirmed 

    Parameters
    --------------   
    cell: coordinates of cell to check
    color: highlighted color

    Returns
    -------------- 
    boolean: 1 (True) if the cell is highlighted with GREEN (i.e. confirmed in Quality Control)

    '''

    fill = cell.fill.start_color
    if isinstance(fill, openpyxl.styles.colors.Color):
        return fill.rgb == color
    return False


def dms_to_decimal(dms_str):
    """
    Convert a DMS (Degrees, Minutes, Seconds) string to decimal degrees.

    This function takes a string representing geographic coordinates in the 
    Degrees-Minutes-Seconds (DMS) format and converts it to a decimal degrees 
    representation. It accounts for directional indicators (N, S, E, W) 
    to determine the sign of the decimal value.

    Parameters
    ----------
    dms_str : str
        The DMS string to be converted. The expected format includes an optional 
        direction (N/S/E/W), followed by degrees (°) and minutes ("), e.g., "N 45°30".

    Returns
    -------
    float
        The converted decimal degrees value, rounded to four decimal places. Returns
        NaN if the input is not a valid DMS string.

    Raises
    ------
    ValueError
        If the input string does not match the expected DMS format.

    
    For example:
    --------
    dms_to_decimal("N 45°30") to 45.5000
    """

    if not isinstance(dms_str, str):
        # Return NaN if the input is not a valid string
        return np.nan
    
    # Check if there is a direction (N/S/E/W)
    match = re.match(r'([NSWE])?\s*(\d+)°(\d+)', dms_str)
    if not match:
        raise ValueError(f"Invalid DMS format: {dms_str}")
    
    direction, degrees, minutes = match.groups()
    decimal = int(degrees) + int(minutes) / 60
    
    # Make the decimal negative for S and W directions if direction is specified
    if direction in ['S', 'W']:
        decimal = -decimal
    
    return round(decimal, 4)

def load_station_metadata(file_path, sheet_name='Stations'):
    """
    Load station metadata from an Excel file and convert geographic coordinates to decimal degrees.

    This function reads station metadata from a specified Excel file and processes it to standardize
    column names, trim whitespace, and convert latitude and longitude values from Degrees-Minutes-Seconds 
    (DMS) format to decimal degrees. It returns a cleaned DataFrame with essential station details.

    Parameters
    ----------
    file_path : str
        The file path to the Excel file containing the station metadata.
    sheet_name : str, optional
        The name of the Excel sheet to read. Defaults to 'Stations'.

    Returns
    -------
    pandas.DataFrame
        A DataFrame containing cleaned and processed station metadata with the following columns:
        - 'ID': Unique identifier for each station (station no.).
        - 'name': Station name.
        - 'latitude': Latitude in decimal degrees.
        - 'longitude': Longitude in decimal degrees.
        - 'altitude': Altitude in meters.
    """
    df = pd.read_excel(file_path, sheet_name=sheet_name)

    df = df.rename(columns={
        'Station': 'name',
        'ID': 'ID',
        'Latitude': 'latitude',
        'Longitude': 'longitude',
        'Altitude': 'altitude'
    })
    
    # Trim whitespace from IDs and ensure they're all strings
    df['ID'] = df['ID'].astype(str).str.strip().str.zfill(3)

    # Convert latitude and longitude to decimal degrees using dms_to_decimal
    df['latitude'] = df['latitude'].apply(dms_to_decimal)
    df['longitude'] = df['longitude'].apply(dms_to_decimal)
    
    return df[['ID', 'name', 'latitude', 'longitude', 'altitude']]




def analyze_temperature_trends_with_linear_regression(df, output_folder_path, station, station_name):
    """
    Analyzes and plots temperature trends over time using linear regression.

    Parameters
    ----------
    output_folder_path : str
        Path where the processed temperature dataset is stored.
    station : str
        Unique station identifier.

    Returns
    -------
    trend_slopes : dict
        Slopes of the temperature trends for Max, Min, and Avg temperatures.
    """

    # Add combined date and numeric year
    df["Date"] = pd.to_datetime(df[["Year", "Month", "Day"]], errors="coerce")
    df["Year_Num"] = df["Year"].astype(int)

    plt.figure(figsize=(12, 6))
    colors = {"Max_Temperature": "red", "Min_Temperature": "blue", "Avg_Temperature": "orange"}
    trend_colors = {"Max_Temperature": "darkred", "Min_Temperature": "darkblue", "Avg_Temperature": "darkorange"}

    models = {}
    trend_slopes = {}

    for temp_type in ["Max_Temperature", "Min_Temperature", "Avg_Temperature"]:
        df_temp = df.dropna(subset=[temp_type]).copy()
        if df_temp.empty:
            print(f"[Warning] No valid {temp_type} data at station {station}. Skipping.")
            continue

        if df_temp["Year_Num"].nunique() < 2:
            print(f"[Warning] Not enough variation in year data for {temp_type} at station {station}. Skipping.")
            continue

        X = df_temp["Year_Num"].values.reshape(-1, 1)
        y = df_temp[temp_type].values

        model = LinearRegression().fit(X, y)
        pred = model.predict(X)
        models[temp_type] = model
        trend_slopes[temp_type] = model.coef_[0]

        # Plot original data
        plt.scatter(df_temp["Date"], y, color=colors[temp_type], alpha=0.5, s=10, label=f"{temp_type.replace('_', ' ')}")
        plt.plot(df_temp["Date"], pred, color=trend_colors[temp_type], linewidth=2, label=f"{temp_type.replace('_', ' ')} Linear")

        # Annotate slope
        last_date = df_temp["Date"].iloc[-1]
        last_temp = pred[-1]
        if np.isfinite(last_temp) and pd.notnull(last_date):
            plt.text(last_date, last_temp, f"{model.coef_[0]:.2f}°C/yr", 
                     fontsize=10, color=trend_colors[temp_type], fontweight='bold')

    if not models:
        print(f"[Error] No valid data for regression at station {station}. Skipping plot.")
        return None

    plt.xlabel("Year")
    plt.ylabel("Temperature (°C)")
    plt.title(f"Temperature Trends at Station: {station_name} - using Linear Regression")
    plt.legend()
    plt.grid(True)

    os.makedirs(output_folder_path, exist_ok=True)
    trend_plot_path = os.path.join(output_folder_path, f"temperature_trend_plot_{station}_using_linear_regression.jpg")
    plt.savefig(trend_plot_path, format="jpg", dpi=300)
    print(f"Figure saved at: {trend_plot_path}")
    plt.close()

    return trend_slopes



# def analyze_temperature_trends_with_theilsen(df, output_folder_path, station, station_name):
#     df["Date"] = pd.to_datetime(df[["Year", "Month", "Day"]], errors="coerce")
#     df["Year_Num"] = df["Year"].astype(int)

#     plt.figure(figsize=(12, 6))
#     colors = {"Max_Temperature": "red", "Min_Temperature": "blue", "Avg_Temperature": "orange"}
#     trend_colors = {"Max_Temperature": "darkred", "Min_Temperature": "darkblue", "Avg_Temperature": "darkorange"}

#     trend_slopes = {}

#     for temp_type in ["Max_Temperature", "Min_Temperature", "Avg_Temperature"]:
#         df_temp = df.dropna(subset=[temp_type]).copy()

#         if df_temp.empty:
#             print(f"[Warning] No valid {temp_type} data at station {station}. Skipping.")
#             continue

#         if df_temp["Year_Num"].nunique() < 2:
#             print(f"[Warning] Not enough variation in year data for {temp_type} at station {station}. Skipping.")
#             continue

#         x = df_temp["Year_Num"].values
#         y = df_temp[temp_type].values

#         # Linear Regression
#         model = LinearRegression().fit(x.reshape(-1, 1), y)
#         linear_pred = model.predict(x.reshape(-1, 1))
#         # linear_slope = model.coef_[0]
#         linear_slope = model.coef_[0] * 10  # <-- converted to °C/decade

#         # Theil–Sen Estimator
#         # theil_slope, intercept, _, _ = theilslopes(y, x, 0.95)
#         # theil_pred = intercept + theil_slope * x
#         theil_slope, intercept, _, _ = theilslopes(y, x, 0.95)
#         theil_slope *= 10  # <-- converted to °C/decade
#         theil_pred = intercept + (theil_slope / 10) * x  # <-- divide by 10 to plot on year axis


#         # Use consistent keys matching your final trend_df
#         key_map = {
#             "Max_Temperature": "trend_max_temperature",
#             "Min_Temperature": "trend_min_temperature",
#             "Avg_Temperature": "trend_avg_temperature"
#         }

#         trend_slopes[key_map[temp_type]] = {
#             "linear_slope": linear_slope,
#             "theil_slope": theil_slope
#         }

#         plt.scatter(df_temp["Date"], y, color=colors[temp_type], alpha=0.4, s=10, label=f"{temp_type.replace('_', ' ')}")
#         plt.plot(df_temp["Date"], theil_pred, color=trend_colors[temp_type], linewidth=2, label=f"{temp_type.replace('_', ' ')} Theil–Sen")

#         plt.text(df_temp["Date"].iloc[-1] - pd.Timedelta(days=500),
#                  theil_pred[-1],
#                  f"{theil_slope:.2f}°C/decade",
#                  fontsize=9,
#                  color=trend_colors[temp_type],
#                  fontweight='bold',
#                  bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=trend_colors[temp_type], alpha=0.6))

#     plt.xlabel("Year")
#     plt.ylabel("Temperature (°C)")
#     plt.title(f"Temperature Trends at Station: {station_name} - using Theil–Sen Estimator")
#     plt.legend()
#     plt.grid(True)

#     os.makedirs(output_folder_path, exist_ok=True)
#     plot_path = os.path.join(output_folder_path, f"temperature_trend_{station}_using_theilsen.jpg")
#     plt.savefig(plot_path, dpi=300)
#     print(f"Theil–Sen trend plot saved at: {plot_path}")
#     plt.close()

#     # === Compute TXx (annual max of daily max temp) and TNn (annual min of daily min temp) ===
#     extreme_trends = {}

#     # TXx
#     if "Max_Temperature" in df.columns:
#         txx_df = df.dropna(subset=["Max_Temperature"])
#         txx_annual = txx_df.groupby("Year_Num")["Max_Temperature"].max().dropna()
#         if txx_annual.index.nunique() >= 2:
#             x = txx_annual.index.values
#             y = txx_annual.values
#             theil_slope, _, _, _ = theilslopes(y, x, 0.95)
#             extreme_trends["trend_TXx"] = theil_slope * 10  # <-- °C/decade
#         else:
#             print(f"[Warning] Not enough years for TXx trend at {station}")
#             extreme_trends["trend_TXx"] = np.nan

#     # TNn
#     if "Min_Temperature" in df.columns:
#         tnn_df = df.dropna(subset=["Min_Temperature"])
#         tnn_annual = tnn_df.groupby("Year_Num")["Min_Temperature"].min().dropna()
#         if tnn_annual.index.nunique() >= 2:
#             x = tnn_annual.index.values
#             y = tnn_annual.values
#             theil_slope, _, _, _ = theilslopes(y, x, 0.95)
#             extreme_trends["trend_TNn"] = theil_slope * 10  # <-- °C/decade
#         else:
#             print(f"[Warning] Not enough years for TNn trend at {station}")
#             extreme_trends["trend_TNn"] = np.nan

#     # Merge into the main trend_slopes dict
#     trend_slopes.update(extreme_trends)

#     return trend_slopes

def max_internal_gap_in_years(date_series):
    """Calculate the largest gap in years between consecutive data years."""
    years = sorted(date_series.dt.year.unique())
    if len(years) < 2:
        return 0
    return max(np.diff(years))


def analyze_temperature_trends_with_theilsen(df, output_folder_path, station, station_name):
    df["Date"] = pd.to_datetime(df[["Year", "Month", "Day"]], errors="coerce")

    plt.figure(figsize=(12, 8))
    colors = {"Max_Temperature": "red", "Min_Temperature": "blue", "Avg_Temperature": "orange"}
    trend_colors = {"Max_Temperature": "darkred", "Min_Temperature": "darkblue", "Avg_Temperature": "darkorange"}

    trend_slopes = {}

    for temp_type in ["Max_Temperature", "Min_Temperature", "Avg_Temperature"]:
        df_temp = df.dropna(subset=[temp_type]).copy()

        if df_temp.empty:
            print(f"[Warning] No valid {temp_type} data at station {station}. Skipping.")
            continue

        if df_temp["Date"].dt.year.nunique() < 2:
            print(f"[Warning] Not enough variation in year data for {temp_type} at station {station}. Skipping.")
            continue
        
        # Calculate number of years of data
        start_year = df_temp["Date"].dt.year.min()
        end_year = df_temp["Date"].dt.year.max()
        years_span = end_year - start_year + 1

        # Check for large gaps, ans skip those stations with significantly large data gaps as they can distort the Theil–Sen trend estimates.
        gap_years = max_internal_gap_in_years(df_temp["Date"])
        if gap_years > 10: # Here we conservatively chose a decade (10 year) gap as the minimum allowable internal data gap for a station
            print(f"[INFO] Skipping {temp_type} at station {station} due to large data gap: {gap_years} years")
            continue
            
        # Prepare variables for regression
        x_days = (df_temp["Date"] - df_temp["Date"].min()).dt.days.values
        y = df_temp[temp_type].values

        # Linear Regression (for optional plotting)
        x_years = df_temp["Date"].dt.year.values
        model = LinearRegression().fit(x_years.reshape(-1, 1), y)
        linear_slope = model.coef_[0] * 10  # °C/decade

        # Theil–Sen Estimator on daily scale
        theil_slope, intercept, _, _ = theilslopes(y, x_days, 0.95)
        theil_slope_decade = theil_slope * 365.25 * 10
        theil_pred = intercept + theil_slope * x_days

        # Record trend
        key_map = {
            "Max_Temperature": "trend_max_temperature",
            "Min_Temperature": "trend_min_temperature",
            "Avg_Temperature": "trend_avg_temperature"
        }
        trend_slopes[key_map[temp_type]] = {
            "linear_slope": linear_slope,
            "theil_slope": theil_slope_decade,
            "data_years_span": years_span,
            "gap_years": gap_years
        }

        # Plotting
        plt.scatter(df_temp["Date"], y, color=colors[temp_type], alpha=0.4, s=10, label=f"{temp_type.replace('_', ' ')}")
        plt.plot(df_temp["Date"], theil_pred, color=trend_colors[temp_type], linewidth=2, label=f"{temp_type.replace('_', ' ')} Theil–Sen")
        plt.text(df_temp["Date"].iloc[-1] - pd.Timedelta(days=3650),
                 theil_pred[-1],
                 f"{theil_slope_decade:.2f}°C/decade",
                 fontsize=12,
                 color=trend_colors[temp_type],
                 fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=trend_colors[temp_type], alpha=0.9))

    plt.xlabel("Year", fontsize = 23)
    plt.ylabel("Temperature (°C)", fontsize = 23)
    plt.title(f"Temperature Trends at Station: {station_name} – using Theil–Sen Estimator")
    plt.legend(loc="upper center",bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=23, frameon=True)
    # Tick label fontsize
    plt.xticks(fontsize=23)
    plt.yticks(fontsize=23)
    plt.grid(True)

    os.makedirs(output_folder_path, exist_ok=True)
    plot_path = os.path.join(output_folder_path, f"temperature_trend_{station}_using_theilsen.jpg")
    plt.savefig(plot_path, dpi=300)
    print(f"[INFO] Theil–Sen trend plot saved at: {plot_path}")
    plt.close()

    # === Compute TXx and TNn ===
    extreme_trends = {}

    if "Max_Temperature" in df.columns:
        txx_df = df.dropna(subset=["Max_Temperature"]).copy()
        txx_df["Year_Num"] = txx_df["Date"].dt.year
        txx_annual = txx_df.groupby("Year_Num")["Max_Temperature"].max()

        # Check for gap
        txx_gap_years = max_internal_gap_in_years(txx_df["Date"])

        if txx_annual.index.nunique() >= 2 and txx_gap_years <= 10:
            x = txx_annual.index.values
            y = txx_annual.values
            theil_slope, _, _, _ = theilslopes(y, x, 0.95)
            extreme_trends["trend_TXx"] = theil_slope * 10
            txx_years_span = x.max() - x.min() + 1  # span in years
            extreme_trends["years_span_TXx"] = txx_years_span
            extreme_trends["gap_years_TXx"] = txx_gap_years
        else:
            extreme_trends["trend_TXx"] = np.nan
            extreme_trends["years_span_TXx"] = 0
            extreme_trends["gap_years_TXx"] = txx_gap_years

    if "Min_Temperature" in df.columns:
        tnn_df = df.dropna(subset=["Min_Temperature"]).copy()
        tnn_df["Year_Num"] = tnn_df["Date"].dt.year
        tnn_annual = tnn_df.groupby("Year_Num")["Min_Temperature"].min()

        # Check for gap
        tnn_gap_years  = max_internal_gap_in_years(tnn_df["Date"])

        if tnn_annual.index.nunique() >= 2 and tnn_gap_years <= 10:
            x = tnn_annual.index.values
            y = tnn_annual.values
            theil_slope, _, _, _ = theilslopes(y, x, 0.95)
            extreme_trends["trend_TNn"] = theil_slope * 10
            tnn_years_span = x.max() - x.min() + 1 # span in years
            extreme_trends["years_span_TNn"] = tnn_years_span
            extreme_trends["gap_years_TNn"] = tnn_gap_years

        else:
            extreme_trends["trend_TNn"] = np.nan
            extreme_trends["years_span_TNn"] = 0
            extreme_trends["gap_years_TNn"] = tnn_gap_years

    trend_slopes.update(extreme_trends)
    return trend_slopes


def compute_theilsen_for_window(df: pd.DataFrame,
                                 var: str,
                                 start_year: int | None,
                                 end_year: int | None,
                                 max_gap_years: int = 10,
                                 min_years_required: int = 25):
    """
    Compute Theil–Sen slope for `var` over a (start_year, end_year) window.
    Returns dict with slope/diagnostics or NaNs if invalid.
    """
    out = {
        "theil_slope": np.nan,
        "linear_slope": np.nan,
        "years_span": 0,
        "gap_years": np.nan
    }

    if var not in df.columns:
        return out

    d = df.dropna(subset=[var]).copy()
    if d.empty:
        return out

    # Date filter
    if start_year is not None:
        d = d[d["Date"].dt.year >= start_year]
    if end_year is not None:
        d = d[d["Date"].dt.year <= end_year]

    if d.empty or d["Date"].dt.year.nunique() < 2:
        return out

    # span & gap checks
    start = int(d["Date"].dt.year.min())
    end   = int(d["Date"].dt.year.max())
    years_span = end - start + 1
    gap_years = max_internal_gap_in_years(d["Date"])

    out["years_span"] = years_span
    out["gap_years"]  = gap_years

    if years_span < min_years_required or (gap_years is not None and gap_years > max_gap_years):
        return out

    # X/Y for Theil–Sen (daily axis for robustness)
    x_days = (d["Date"] - d["Date"].min()).dt.days.values
    y = d[var].values

    # Linear slope (optional)
    x_years = d["Date"].dt.year.values
    try:
        model = LinearRegression().fit(x_years.reshape(-1, 1), y)
        out["linear_slope"] = float(model.coef_[0]) * 10.0   # °C/decade
    except Exception:
        pass

    # Theil–Sen
    try:
        ts_slope, intercept, _, _ = theilslopes(y, x_days, 0.95)
        out["theil_slope"] = float(ts_slope * 365.25 * 10.0)  # °C/decade
    except Exception:
        pass

    return out

def analyze_temperature_trends_with_theilsen_for_specific_period(
        df: pd.DataFrame,
        output_folder_path: str,
        station: str,
        station_name: str,
        station_info: dict,
        periods: dict = None):
    """
    Compute trends for full record AND for a common window (e.g., 1961–1990).
    `periods` maps a suffix -> (start_year, end_year).
    Example: {"": (None,None), "_p1961_1900": (1961,1900)}
    """
    if periods is None:
        periods = {"": (None, None), "_p1961_1990": (1961, 1990)}

    df = df.copy()
    df["Date"] = pd.to_datetime(df[["Year", "Month", "Day"]], errors="coerce")

    vars3 = ["Max_Temperature", "Min_Temperature", "Avg_Temperature"]
    colors = {"Max_Temperature": "red", "Min_Temperature": "blue", "Avg_Temperature": "orange"}
    trend_colors = {"Max_Temperature": "darkred", "Min_Temperature": "darkblue", "Avg_Temperature": "darkorange"}

    results = {
        "station_id": station,
        "station_name": station_name,
        "lat": station_info["latitude"],
        "lon": station_info["longitude"],
    }

    # ---- plot (full period) like before (optional) ----
    plt.figure(figsize=(12, 6))
    for temp_type in vars3:
        d = df.dropna(subset=[temp_type]).copy()
        if d.empty or d["Date"].dt.year.nunique() < 2:
            continue

        x_days = (d["Date"] - d["Date"].min()).dt.days.values
        y = d[temp_type].values
        plt.scatter(d["Date"], y, color=colors[temp_type], alpha=0.4, s=10,
                    label=temp_type.replace("_", " "))

        try:
            ts_slope, intercept, _, _ = theilslopes(y, x_days, 0.95)
            yhat = intercept + ts_slope * x_days
            plt.plot(d["Date"], yhat, color=trend_colors[temp_type], linewidth=2,
                     label=f"{temp_type.replace('_',' ')} Theil–Sen")
        except Exception:
            pass

    plt.xlabel("Year"); plt.ylabel("Temperature (°C)")
    plt.title(f"{station_name} – Theil–Sen (full record)")
    plt.grid(True); plt.legend()
    os.makedirs(output_folder_path, exist_ok=True)
    plt.savefig(os.path.join(output_folder_path, f"temperature_trend_{station}_theilsen_full.jpg"), dpi=300)
    plt.close()

    # ---- compute trends for each requested period ----
    for suffix, (y0, y1) in periods.items():
        for temp_type in vars3:
            key_base = temp_type.lower()  # e.g., 'max_temperature'
            stat = compute_theilsen_for_window(df, temp_type, y0, y1)
            # slopes
            results[f"trend_{key_base}{suffix}"] = stat["theil_slope"]
            results[f"linear_{key_base}{suffix}"] = stat["linear_slope"]
            # diagnostics
            results[f"years_span_{key_base}{suffix}"] = stat["years_span"]
            results[f"gap_years_{key_base}{suffix}"]  = stat["gap_years"]


    return results


def analyze_precipitation_trend_theilsen(df, output_folder_path, station, station_name):
    if "Precipitation" not in df.columns:
        print(f"'Precipitation' column not found in the file.")
        return None

    df["Date"] = pd.to_datetime(df[["Year", "Month", "Day"]], errors="coerce")
    df["Year_Num"] = df["Year"].astype(int)
    df_clean = df.dropna(subset=["Precipitation"])

    if df_clean.empty or df_clean["Year_Num"].nunique() < 2:
        print(f"[Warning] Not enough valid or varied data for station {station}.")
        return None

    x = df_clean["Year_Num"].values
    y = df_clean["Precipitation"].values

    theil_slope, intercept, _, _ = theilslopes(y, x, 0.95)
    theil_pred = intercept + theil_slope * x

    plt.figure(figsize=(12, 6))
    plt.scatter(df_clean["Date"], y, alpha=0.3, s=10, color="dodgerblue", label="Daily Precipitation")
    plt.plot(df_clean["Date"], theil_pred, color="navy", linewidth=2, label="Theil–Sen Trend")

    plt.title(f"Precipitation Trends at Station: {station_name} - using Theil–Sen Estimator")
    plt.xlabel("Year")
    plt.ylabel("Precipitation (mm)")
    plt.legend()
    plt.grid(True)

    last_date = df_clean["Date"].iloc[-1]
    last_predicted = theil_pred[-1]
    plt.text(last_date, last_predicted, f"{theil_slope:.2f} mm/yr", fontsize=10, color="navy", fontweight="bold")

    os.makedirs(output_folder_path, exist_ok=True)
    plot_path = os.path.join(output_folder_path, f"precipitation_trend_theilsen_{station}.jpg")
    plt.savefig(plot_path, dpi=300)
    print(f"Precipitation trend plot saved at: {plot_path}")
    plt.close()

    return theil_slope




def analyze_monthly_precipitation_trend_theilsen(df, output_folder_path, station, station_name):
    if "Precipitation" not in df.columns:
        print(f"'Precipitation' column not found in the file.")
        return None

    df["Date"] = pd.to_datetime(df[["Year", "Month", "Day"]], errors="coerce")
    df_clean = df.dropna(subset=["Precipitation"])

    if df_clean.empty:
        print(f"No valid precipitation data at station {station}.")
        return None

    df_clean = df_clean.copy()
    df_clean["YearMonth"] = df_clean["Date"].dt.to_period("M")
    monthly_avg = df_clean.groupby("YearMonth")["Precipitation"].mean().reset_index()
    monthly_avg["Date"] = monthly_avg["YearMonth"].dt.to_timestamp()
    monthly_avg["Year_Fraction"] = monthly_avg["Date"].dt.year + (monthly_avg["Date"].dt.month - 1) / 12.0

    if monthly_avg["Year_Fraction"].nunique() < 2:
        print(f"[Warning] Not enough monthly data variation for station {station}.")
        return None

    x = monthly_avg["Year_Fraction"].values
    y = monthly_avg["Precipitation"].values

    theil_slope, intercept, _, _ = theilslopes(y, x, 0.95)
    theil_pred = intercept + theil_slope * x

    plt.figure(figsize=(12, 6))
    plt.scatter(monthly_avg["Date"], y, alpha=0.4, s=15, color="skyblue", label="Monthly Avg Precipitation")
    plt.plot(monthly_avg["Date"], theil_pred, color="navy", linewidth=2, label="Theil–Sen Trend")

    plt.title(f"Precipitation Trends at Station: {station_name} - using Theil–Sen Estimator")
    plt.xlabel("Year")
    plt.ylabel("Monthly Avg Precipitation (mm)")
    plt.legend()
    plt.grid(True)

    last_date = monthly_avg["Date"].iloc[-1]
    last_predicted = theil_pred[-1]
    plt.text(last_date, last_predicted, f"{theil_slope:.2f} mm/yr", fontsize=10, color="navy", fontweight="bold")

    os.makedirs(output_folder_path, exist_ok=True)
    plot_path = os.path.join(output_folder_path, f"monthly_precipitation_trend_theilsen_{station}.jpg")
    plt.savefig(plot_path, dpi=300)
    print(f" Monthly precipitation trend plot saved at: {plot_path}")
    plt.close()

    return theil_slope


def plot_monthly_mean_temperatures(df, output_folder_path, station, station_name):

    df["Date"] = pd.to_datetime(df[["Year", "Month", "Day"]], errors="coerce")

    # Resample monthly means
    df = df.set_index("Date")
    monthly_max = df["Max_Temperature"].resample("M").mean()
    monthly_min = df["Min_Temperature"].resample("M").mean()
    monthly_avg = df["Avg_Temperature"].resample("M").mean()

    plt.figure(figsize=(12, 6))
    plt.plot(monthly_max.index, monthly_max.values, color="red", linewidth=1.5, label="Monthly Max Temp")
    plt.plot(monthly_min.index, monthly_min.values, color="blue", linewidth=1.5, label="Monthly Min Temp")
    plt.plot(monthly_avg.index, monthly_avg.values, color="orange", linewidth=1.5, label="Monthly Mean Temp")

    plt.title(f"Monthly Mean Temperatures at {station_name}")
    plt.xlabel("Year")
    plt.ylabel("Temperature (°C)")
    plt.grid(True)
    plt.legend()
    
    os.makedirs(output_folder_path, exist_ok=True)
    plot_path = os.path.join(output_folder_path, f"monthly_mean_temperatures_{station}.jpg")
    plt.savefig(plot_path, dpi=300)
    print(f"Monthly mean temperature plot saved at: {plot_path}")
    plt.close()


def plot_monthly_precipitation(df, output_folder_path, station, station_name):
    df["Date"] = pd.to_datetime(df[["Year", "Month", "Day"]], errors="coerce")
    df = df.dropna(subset=["Precipitation"])

    # Resample to monthly sum
    monthly_precip = df.set_index("Date")["Precipitation"].resample("M").sum()

    plt.figure(figsize=(12, 6))
    plt.plot(monthly_precip.index, monthly_precip.values, color="dodgerblue", linewidth=1.5, label="Monthly Precipitation")

    plt.title(f"Monthly Precipitation at {station_name}")
    plt.xlabel("Year")
    plt.ylabel("Precipitation (mm)")
    plt.grid(True)
    plt.legend()
    
    os.makedirs(output_folder_path, exist_ok=True)
    plot_path = os.path.join(output_folder_path, f"monthly_precipitation_{station}.jpg")
    plt.savefig(plot_path, dpi=300)
    print(f"Monthly precipitation plot saved at: {plot_path}")
    plt.close()









# def plot_temperature_extremes_three_panel(df, output_folder_path, station, station_name):


#     df["Date"] = pd.to_datetime(df[["Year", "Month", "Day"]], errors="coerce")
#     df["Year_Num"] = df["Date"].dt.year
#     # df = df[(df["Year_Num"] >= 1900) & (df["Year_Num"] <= 2022)]

#     if station == "Regional":
#         df = df[(df["Year_Num"] >= 1960) & (df["Year_Num"] <= 1990)]
    
#     else:
#         df = df[(df["Year_Num"] >= 1900) & (df["Year_Num"] <= 2020)]

#     variables = {
#         "Tx": "Max_Temperature",
#         "Tn": "Min_Temperature",
#         "Tavg": "Avg_Temperature"
#     }

#     periods = {
#         "1900–1910": {"color": "lightskyblue", "range": (1900, 1910)},       
#         "1910–1920": {"color": "royalblue", "range": (1910, 1920)},       
#         "1920–1930": {"color": "forestgreen", "range": (1920, 1930)},    
#         "1930–1940": {"color": "darkolivegreen", "range": (1930, 1940)},    
#         "1940–1950": {"color": "olive", "range": (1940, 1950)}, 
#         "1950–1960": {"color": "gold", "range": (1950, 1960)},
#         "1960–1970": {"color": "darkorange", "range": (1960, 1970)},
#         "1970–1980": {"color": "red", "range": (1970, 1980)},
#         "1980–1990": {"color": "firebrick", "range": (1980, 1990)},
#         "1990–2000": {"color": "purple", "range": (1990, 2000)},
#         "2000–2010": {"color": "mediumorchid", "range": (2000, 2010)},
#         "2010–2020": {"color": "darkviolet", "range": (2010, 2020)}
#     }

#     bins = [0, 1, 2.5, 5, 95, 97.5, 99, 100]
#     bin_labels = ['<1%', '1–2.5%', '2.5–5%', '95–97.5%', '97.5–99%', '>99%']
#     bin_midpoints = [0.5, 1.75, 3.75, 96.25, 98.25, 99.5]
#     x_shifted = list(range(6))

#     fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

#     for ax_idx, (ax, (var_name, temp_column)) in enumerate(zip(axes, variables.items())):
#         df_valid = df.dropna(subset=[temp_column])
#         if df_valid.empty:
#             ax.set_visible(False)
#             print(f"[Warning] No valid {temp_column} data at station {station_name}. Skipping.")
#             continue

#         thresholds = np.percentile(df_valid[temp_column], bins)
#         results = {}

#         for label, period in periods.items():
#             df_period = df_valid[
#                 (df_valid["Year_Num"] >= period["range"][0]) &
#                 (df_valid["Year_Num"] < period["range"][1])
#             ]

#             if df_period.empty:
#                 continue

#             # Count how many *years* in the decade have data
#             valid_years_with_data = df_period.groupby("Year_Num")[temp_column].apply(lambda x: x.notna().sum() > 0).sum()
#             if valid_years_with_data < 5: # ensures only decades with at least 5 years of valid data are included in the results
#                 print(f"[Info] Skipping {label} for {var_name} due to insufficient valid years ({valid_years_with_data}/10).")
#                 continue

#             total_years = period["range"][1] - period["range"][0]
#             counts = []

#             for i in [0, 1, 2, 4, 5, 6]:
#                 mask = (df_period[temp_column] > thresholds[i]) & (df_period[temp_column] <= thresholds[i + 1])
#                 avg_days = mask.sum() / total_years
#                 counts.append(avg_days)

#             results[label] = counts


#         # Plot lines
#         # for label, values in results.items():
#         #     color = periods[label]["color"]
#         #     ax.plot(x_shifted, values, label=label, color=color, marker='o', linewidth=1)
#         #     ax.fill_between(x_shifted, values, alpha=0.4, color=color)


#         for label, values in results.items():
#             color = periods[label]["color"]

#             # Cold side (bins 0, 1, 2 → x = 0, 1, 2)
#             ax.plot(x_shifted[:3], values[:3], label=label, color=color, marker='o', linewidth=1)
#             ax.fill_between(x_shifted[:3], values[:3], alpha=0.4, color=color)

#             # Hot side (bins 3, 4, 5 → x = 3, 4, 5)
#             ax.plot(x_shifted[3:], values[3:], color=color, marker='o', linewidth=1)
#             ax.fill_between(x_shifted[3:], values[3:], alpha=0.4, color=color)

#         # Plot filled "mask" for the skipped central bin (3: 2.5–5% and 95–97.5%)
#         # ax.axvspan(2, 3, color='lightgray', alpha=1.0, zorder=0)
#         # ax.axvspan(2, 3, color='white', alpha=1.0, zorder=10) # white opaque version

#         ax.set_title(var_name)
#         ax.set_xticks(x_shifted)
#         ax.set_xticklabels(bin_labels, rotation=45)
#         ax.axvline(2.5, color='k', linestyle='--', linewidth=1)
#         ax.yaxis.set_major_locator(MaxNLocator(integer=True))
#         ax.grid(False) # Remove internal grid lines

#         # Add cold/hot day text inside each panel
#         if ax_idx == 0 or ax_idx == 2:
#             ax.text(0.1, 0.5, "cold days", fontsize=9, transform=ax.transAxes)
#             ax.text(0.8, 0.5, "hot days", fontsize=9, transform=ax.transAxes)
        
#         if ax_idx == 1:
#             ax.text(0.1, 0.5, "cold nights", fontsize=9, transform=ax.transAxes)
#             ax.text(0.8, 0.5, "warm nights", fontsize=9, transform=ax.transAxes)
        

#         # Add 99th percentile value top-right
#         val_99th = thresholds[6]  # from bins
#         ax.text(0.98, 0.95, f"99th: {val_99th:.1f} °C", fontsize=9, ha='right', transform=ax.transAxes)

#         if ax_idx == 0:
#             ax.set_ylabel("Number of days per year")
#             ax.legend(loc='upper left', fontsize=8, frameon=False)

#         if ax_idx == 1:
#             ax.set_xlabel("Percentiles")

#     fig.suptitle(f"Extreme Temperature Percentile Days – {station_name}", fontsize=14, y=1.05)
#     fig.tight_layout()

#     os.makedirs(output_folder_path, exist_ok=True)
#     plot_path = os.path.join(output_folder_path, f"extreme_percentiles_{station}.jpg")
#     plt.savefig(plot_path, dpi=300, bbox_inches='tight')
#     plt.close()
#     print(f"3-panel percentile extremes plot saved at: {plot_path}")




def plot_temperature_extremes_three_panel(df, output_folder_path, station, station_name):


    df["Date"] = pd.to_datetime(df[["Year", "Month", "Day"]], errors="coerce")
    df["Year_Num"] = df["Date"].dt.year
    # df = df[(df["Year_Num"] >= 1900) & (df["Year_Num"] <= 2022)]

    if station == "Regional":
        df = df[(df["Year_Num"] >= 1961) & (df["Year_Num"] <= 1990)]
    
    else:
        df = df[(df["Year_Num"] >= 1901) & (df["Year_Num"] <= 2020)]

    variables = {
        "Tx": "Max_Temperature",
        "Tn": "Min_Temperature",
        "Tavg": "Avg_Temperature"
    }

    periods = {
        "1901–1910": {"color": "lightskyblue", "range": (1901, 1910)},
        "1911–1920": {"color": "royalblue", "range": (1911, 1920)},
        "1921–1930": {"color": "forestgreen", "range": (1921, 1930)},
        "1931–1940": {"color": "darkolivegreen", "range": (1931, 1940)},
        "1941–1950": {"color": "olive", "range": (1941, 1950)},
        "1951–1960": {"color": "gold", "range": (1951, 1960)},
        "1961–1970": {"color": "darkorange", "range": (1961, 1970)},
        "1971–1980": {"color": "red", "range": (1971, 1980)},
        "1981–1990": {"color": "firebrick", "range": (1981, 1990)},
        "1991–2000": {"color": "purple", "range": (1991, 2000)},
        "2001–2010": {"color": "mediumorchid", "range": (2001, 2010)},
        "2011–2020": {"color": "darkviolet", "range": (2011, 2020)},
    }

    bins = [0, 1, 2.5, 5, 95, 97.5, 99, 100]
    bin_labels = ['<1%', '1–2.5%', '2.5–5%', '95–97.5%', '97.5–99%', '>99%']
    bin_midpoints = [0.5, 1.75, 3.75, 96.25, 98.25, 99.5]
    x_shifted = list(range(6))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

    for ax_idx, (ax, (var_name, temp_column)) in enumerate(zip(axes, variables.items())):
        df_valid = df.dropna(subset=[temp_column])
        if df_valid.empty:
            ax.set_visible(False)
            print(f"[Warning] No valid {temp_column} data at station {station_name}. Skipping.")
            continue

        thresholds = np.percentile(df_valid[temp_column], bins)
        results = {}

        for label, period in periods.items():
            df_period = df_valid[
                (df_valid["Year_Num"] >= period["range"][0]) &
                (df_valid["Year_Num"] <= period["range"][1])
            ]

            if df_period.empty:
                continue

            # Count how many *years* in the decade have data
            valid_years_with_data = df_period.groupby("Year_Num")[temp_column].apply(lambda x: x.notna().sum() > 0).sum()
            if valid_years_with_data < 5: # ensures only decades with at least 5 years of valid data are included in the results
                print(f"[Info] Skipping {label} for {var_name} due to insufficient valid years ({valid_years_with_data}/10).")
                continue

            # total_years = period["range"][1] - period["range"][0]
            denom_years = int(valid_years_with_data)  # years that actually have any data
            counts = []

            for i in [0, 1, 2, 4, 5, 6]:
                # mask = (df_period[temp_column] > thresholds[i]) & (df_period[temp_column] <= thresholds[i + 1])
                # avg_days = mask.sum() / total_years
                if i == 0:
                    mask = (df_period[temp_column] <= thresholds[i+1])  # include very lowest values
                elif i == 6:
                    mask = (df_period[temp_column] > thresholds[i])     # include very highest values
                else:
                    mask = (df_period[temp_column] > thresholds[i]) & (df_period[temp_column] <= thresholds[i+1])
                avg_days = mask.sum() / max(denom_years, 1)
                counts.append(avg_days)

            results[label] = counts


        # Plot lines
        # for label, values in results.items():
        #     color = periods[label]["color"]
        #     ax.plot(x_shifted, values, label=label, color=color, marker='o', linewidth=1)
        #     ax.fill_between(x_shifted, values, alpha=0.4, color=color)


        for label, values in results.items():
            color = periods[label]["color"]

            # Cold side (bins 0, 1, 2 → x = 0, 1, 2)
            ax.plot(x_shifted[:3], values[:3], label=label, color=color, marker='o', linewidth=1)
            ax.fill_between(x_shifted[:3], values[:3], alpha=0.4, color=color)

            # Hot side (bins 3, 4, 5 → x = 3, 4, 5)
            ax.plot(x_shifted[3:], values[3:], color=color, marker='o', linewidth=1)
            ax.fill_between(x_shifted[3:], values[3:], alpha=0.4, color=color)

        # Plot filled "mask" for the skipped central bin (3: 2.5–5% and 95–97.5%)
        # ax.axvspan(2, 3, color='lightgray', alpha=1.0, zorder=0)
        # ax.axvspan(2, 3, color='white', alpha=1.0, zorder=10) # white opaque version

        ax.set_title(var_name, fontsize = 18)
        ax.set_xticks(x_shifted)
        ax.set_xticklabels(bin_labels, rotation=45)
        ax.axvline(2.5, color='k', linestyle='--', linewidth=1)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        # Adjust tick label font size
        ax.tick_params(axis='x', labelsize=18)  # Set font size for x-axis tick labels
        ax.tick_params(axis='y', labelsize=18)  # Set font size for y-axis tick labels
        ax.grid(False) # Remove internal grid lines

        # Add cold/hot day text inside each panel
        if ax_idx == 0 or ax_idx == 2:
            ax.text(0.1, 0.5, "cold days", fontsize=12, transform=ax.transAxes)
            ax.text(0.8, 0.5, "hot days", fontsize=12, transform=ax.transAxes)
        
        if ax_idx == 1:
            ax.text(0.1, 0.5, "cold nights", fontsize=12, transform=ax.transAxes)
            ax.text(0.8, 0.5, "warm nights", fontsize=12, transform=ax.transAxes)
        

        # Add 95th percentile value top-right
        val_95th = thresholds[4]  # from bins
        ax.text(0.98, 0.95, f"95th: {val_95th:.1f} °C", fontsize=12, ha='right', transform=ax.transAxes)

        # # Add 99th percentile value top-right
        # val_99th = thresholds[6]  # from bins
        # ax.text(0.98, 0.95, f"99th: {val_99th:.1f} °C", fontsize=9, ha='right', transform=ax.transAxes)

        if ax_idx == 0:
            if station == "Regional":
                ax.set_ylabel("Total station-days per year", fontsize = 18)
            else:
                ax.set_ylabel("Number of days per year", fontsize= 18)
            ax.legend(loc='upper left', fontsize=12, frameon=False)

        if ax_idx == 1:
            ax.set_xlabel("Percentiles", fontsize = 18)

    fig.suptitle(f"Extreme Temperature Percentile Days – {station_name}", fontsize=14, y=1.05)
    fig.tight_layout()

    os.makedirs(output_folder_path, exist_ok=True)
    plot_path = os.path.join(output_folder_path, f"extreme_percentiles_95th{station}.jpg")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"3-panel percentile extremes plot saved at: {plot_path}")



def plot_temperature_extremes_three_panel_regional(
    station_dfs, output_folder_path, station_name="All Stations Combined",
    min_years_in_decade=5, normalize_by_valid_years=True, period_window=(1961, 1990)):

    if not station_dfs:
        print("[Info] No station data provided for regional plot.")
        return

    # Helper: ensure Date + Year_Num exist
    def _prep(st_df: pd.DataFrame) -> pd.DataFrame:
        s = st_df.copy()
        if "Date" in s.columns:
            s["Date"] = pd.to_datetime(s["Date"], errors="coerce")
        else:
            s["Date"] = pd.to_datetime(s[["Year", "Month", "Day"]], errors="coerce")
        s["Year_Num"] = s["Date"].dt.year
        return s

    # Prepare all station dfs + a concatenated view for labeling/threshold text only
    prepped = [_prep(d) for d in station_dfs]
    combined = pd.concat(prepped, ignore_index=True)

    # Apply regional time window to the combined view (for display text)
    start_y, end_y = period_window
    combined = combined[(combined["Year_Num"] >= start_y) & (combined["Year_Num"] <= end_y)]

    variables = {"Tx": "Max_Temperature", "Tn": "Min_Temperature", "Tavg": "Avg_Temperature"}

    periods = {
        "1961–1970": {"color": "darkorange", "range": (1961, 1970)},
        "1971–1980": {"color": "red", "range": (1971, 1980)},
        "1981–1990": {"color": "firebrick", "range": (1981, 1990)}
    }

    # Percentile edges (skip middle 5–95%)
    bins = [0, 1, 2.5, 5, 95, 97.5, 99, 100]
    bin_labels = ['<1%', '1–2.5%', '2.5–5%', '95–97.5%', '97.5–99%', '>99%']
    x_idx = list(range(6))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), sharey=True)
    
    panel_labels = ["a)", "b)", "c)"]

    for ax_idx, (ax, (var_name, col)) in enumerate(zip(axes, variables.items())):
        # For 99th label text only (uses combined in-window data)
        df_var_all = combined.dropna(subset=[col])
        if df_var_all.empty:
            ax.set_visible(False)
            print(f"[Info] Regional – {var_name}: no data in window {start_y}-{end_y}.")
            continue
        overall_thresholds = np.percentile(df_var_all[col], bins)

        results = {}
        for label, p in periods.items():
            p_start, p_end = p["range"]
            per_station_vals = []

            for s in prepped:
                s_valid_full = s.dropna(subset=[col])
                if s_valid_full.empty:
                    continue

                # Station-specific thresholds from the FULL record of that station
                st_thresholds = np.percentile(s_valid_full[col].values, bins)

                # Decade slice within that station
                sd = s[(s["Year_Num"] >= p_start) & (s["Year_Num"] <= p_end)].dropna(subset=[col])
                if sd.empty:
                    continue

                # Require a minimum number of years with any data in that decade
                n_valid_years = int(sd.groupby("Year_Num")[col].apply(lambda x: x.notna().sum() > 0).sum())
                if n_valid_years < min_years_in_decade:
                    continue

                denom = n_valid_years if normalize_by_valid_years else (p_end - p_start + 1)

                vals = []
                for i in [0, 1, 2, 4, 5, 6]:
                    # m = (sd[col] > st_thresholds[i]) & (sd[col] <= st_thresholds[i + 1])
                    
                    if i == 0:
                        m = (sd[col] <= st_thresholds[i+1])       # include very lowest values
                    elif i == 6:
                        m = (sd[col] > st_thresholds[i])          # include very highest values
                    else:
                        m = (sd[col] > st_thresholds[i]) & (sd[col] <= st_thresholds[i+1])
                    vals.append(m.sum() / denom)

                per_station_vals.append(np.array(vals, dtype=float))

            if per_station_vals:
                # results[label] = np.nanmean(np.stack(per_station_vals, axis=0), axis=0).tolist()
                results[label] = np.nanmedian(np.stack(per_station_vals, axis=0), axis=0).tolist()  # For robustness to a few noisy stations, we use median instead of mean
                print(f"[Info] {var_name} – {label}: averaged over {len(per_station_vals)} stations.")
            else:
                # No line for this decade if no stations meet criterion
                pass

        # Plot
        for label, values in results.items():
            color = periods[label]["color"]
            ax.plot(x_idx[:3], values[:3], label=label, color=color, marker='o', linewidth=1)
            ax.fill_between(x_idx[:3], values[:3], alpha=0.4, color=color)
            ax.plot(x_idx[3:], values[3:], color=color, marker='o', linewidth=1)
            ax.fill_between(x_idx[3:], values[3:], alpha=0.4, color=color)

        # NEW: add a), b), c) on the left of each panel
        ax.text(
            0.0, 1.01,                 # a bit left and above the axes
            panel_labels[ax_idx],
            transform=ax.transAxes,
            fontsize=18,
            ha='right', va='bottom'
        )

        ax.text(0.98, 0.92, f"95th: {overall_thresholds[4]:.1f} °C", fontsize=16,
                ha='right', transform=ax.transAxes)

        ax.set_title(var_name, fontsize = 18)
        ax.set_xticks(x_idx)
        ax.set_xticklabels(bin_labels, rotation=45)
        ax.axvline(2.5, color='k', linestyle='--', linewidth=1)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        # tick label font sizes – still big, but a bit more balanced
        ax.tick_params(axis='x', labelsize=18)
        ax.grid(False)

        if ax_idx == 0:
            ax.set_ylabel("Average number of days per year \n (across stations)", fontsize = 18)
            ax.tick_params(axis='y', labelsize=18)
            ax.legend(loc='upper left', fontsize=12, frameon=False)
        if ax_idx == 1:
            ax.set_xlabel("Percentiles", fontsize = 18)

        # Panel annotations
        # cold / hot labels
        if ax_idx == 0:
            ax.text(0.05, 0.6, "cold days", fontsize=16, transform=ax.transAxes)
            ax.text(0.7, 0.6, "hot days", fontsize=16, transform=ax.transAxes)
        if ax_idx == 2:
            ax.text(0.05, 0.6, "cold days", fontsize=16, transform=ax.transAxes)
            ax.text(0.7, 0.6, "hot days", fontsize=16, transform=ax.transAxes)
        if ax_idx == 1:
            ax.text(0.05, 0.6, "cold nights", fontsize=16, transform=ax.transAxes)
            ax.text(0.7, 0.6, "warm nights", fontsize=16, transform=ax.transAxes)

    # fig.suptitle(f"Extreme Temperature Percentile Days – {station_name}", fontsize=14, y=1.05)
    fig.tight_layout()

    os.makedirs(output_folder_path, exist_ok=True)
    plot_path = os.path.join(output_folder_path, f"extreme_percentiles_averaged_over_region_95th.jpg")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"3-panel percentile extremes (Regional) saved at: {plot_path}")



# def plot_full_period_trend_distribution_three_panel(df, output_folder_path, station, station_name, n_bootstrap=2):

#     print("Bootstrap...")
#     df["Date"] = pd.to_datetime(df[["Year", "Month", "Day"]], errors="coerce")
#     df["Year_Num"] = df["Date"].dt.year

#     if station == "Regional":
#         df = df[(df["Year_Num"] >= 1960) & (df["Year_Num"] <= 1990)]
    
#     else:
#         df = df[(df["Year_Num"] >= 1900) & (df["Year_Num"] <= 2020)]

#     variables = {
#         "Tx": "Max_Temperature",
#         "Tn": "Min_Temperature",
#         "Tavg": "Avg_Temperature"
#     }

#     fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

#     for ax, (label, column) in zip(axes, variables.items()):
#         df_var = df.dropna(subset=[column])
#         if df_var["Year_Num"].nunique() < 2:
#             ax.set_visible(False)
#             print(f"[Warning] Not enough data for {column} at {station_name}")
#             continue

#         x = df_var["Year_Num"].values
#         y = df_var[column].values

#         # Observed trend
#         obs_slope, _, _, _ = theilslopes(y, x)

#         # # Only use data from 2000 to 2010 for the observed trend
#         # df_recent = df_var[(df_var["Year_Num"] >= 2000)]
#         # x_recent = df_recent["Year_Num"].values
#         # y_recent = df_recent[column].values

#         # if len(x_recent) < 2 or len(np.unique(x_recent)) < 2:
#         #     obs_slope = np.nan
#         #     print(f"[WARNING] Not enough recent data (2000-to-date) for {column}.")
#         # else:
#         #     obs_slope, _, _, _ = theilslopes(y_recent, x_recent)

#         # Bootstrapping
#         bootstrap_slopes = []
#         for _ in range(n_bootstrap):
#             sample = df_var.sample(frac=1, replace=True)
#             x_boot = sample["Year_Num"].values
#             y_boot = sample[column].values
#             if len(np.unique(x_boot)) < 2:
#                 continue
#             slope, _, _, _ = theilslopes(y_boot, x_boot)
#             bootstrap_slopes.append(slope)

#         bootstrap_slopes = np.array(bootstrap_slopes)
#         perc5 = np.percentile(bootstrap_slopes, 5)
#         perc95 = np.percentile(bootstrap_slopes, 95)

#         # Plot
#         # bins = np.linspace(min(bootstrap_slopes.min(), obs_slope) - 0.2,
#         #                    max(bootstrap_slopes.max(), obs_slope) + 0.2, 40)

#         margin = (bootstrap_slopes.max() - bootstrap_slopes.min()) * 0.2  # small buffer
#         bin_min = bootstrap_slopes.min() - margin
#         bin_max = bootstrap_slopes.max() + margin
#         bins = np.linspace(bin_min, bin_max, 60)

#         ax.hist(bootstrap_slopes, bins=bins, color='lightgray', edgecolor='k', alpha=1.0)

#         # ax.axvline(obs_slope, color='crimson', linestyle='--', linewidth=1.5,
#         #            label=f"Recent trend = {obs_slope:.2f} °C/year")
#         if not np.isnan(obs_slope):
#             ax.axvline(obs_slope, color='crimson', linestyle='--', linewidth=1.5,
#                     label=f"Obs. trend = {obs_slope:.2f} °C/year")

#         ax.hlines(y=ax.get_ylim()[1] * 0.8, xmin=perc5, xmax=perc95, color='k', linewidth=2)
#         ax.text((perc5 + perc95) / 2, ax.get_ylim()[1] * 0.85,
#                 f"5th–95th%: [{perc5:.2f}, {perc95:.2f}]", fontsize=9, ha='center')

#         ax.set_title(label, fontsize=12)
#         ax.set_xlabel("Trend (°C per year)")
#         ax.grid(False)
#         ax.legend(loc='upper right', fontsize=8, frameon=False)

#     axes[0].set_ylabel("Frequency")
#     fig.suptitle(f"Full-period Trend Distributions – {station_name}", fontsize=14, y=1.05)
#     fig.tight_layout(rect=[0, 0, 1, 0.95])

#     os.makedirs(output_folder_path, exist_ok=True)
#     save_path = os.path.join(output_folder_path, f"full_period_trend_distribution_{station}.jpg")
#     plt.savefig(save_path, dpi=300, bbox_inches='tight')
#     plt.close()
#     print(f"Full-period 3-panel trend distribution plot saved at: {save_path}")


def plot_full_period_trend_distribution_three_panel(df, output_folder_path, station, station_name,
                                                    n_bootstrap=2, min_years=25, max_gap=10):

    print("Bootstrap...")
    df["Date"] = pd.to_datetime(df[["Year", "Month", "Day"]], errors="coerce")
    df["Year_Num"] = df["Date"].dt.year

    # Time period restriction
    if station == "Regional":
        df = df[(df["Year_Num"] >= 1961) & (df["Year_Num"] <= 1990)]
    else:
        df = df[(df["Year_Num"] >= 1901) & (df["Year_Num"] <= 2020)]

    variables = {
        "Tx": "Max_Temperature",
        "Tn": "Min_Temperature",
        "Tavg": "Avg_Temperature"
    }

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

    for ax, (label, column) in zip(axes, variables.items()):
        df_var = df.dropna(subset=[column]).copy()

        # ---- Inclusion criteria ----
        unique_years = sorted(df_var["Year_Num"].unique())
        if len(unique_years) < min_years:
            ax.set_visible(False)
            print(f"[Warning] {station_name} – {label}: Skipped (only {len(unique_years)} years of data).")
            continue

        # Check max gap between consecutive years
        year_gaps = np.diff(unique_years)
        if np.any(year_gaps > max_gap):
            ax.set_visible(False)
            print(f"[Warning] {station_name} – {label}: Skipped (gap > {max_gap} years).")
            continue

        if df_var["Year_Num"].nunique() < 2:
            ax.set_visible(False)
            print(f"[Warning] Not enough unique years for {column} at {station_name}")
            continue

        # ---- Observed trend ----
        x = df_var["Year_Num"].values
        y = df_var[column].values
        obs_slope, _, _, _ = theilslopes(y, x)

        # ---- Bootstrapping ----
        bootstrap_slopes = []
        for _ in range(n_bootstrap):
            sample = df_var.sample(frac=1, replace=True)
            x_boot = sample["Year_Num"].values
            y_boot = sample[column].values
            if len(np.unique(x_boot)) < 2:
                continue
            slope, _, _, _ = theilslopes(y_boot, x_boot)
            bootstrap_slopes.append(slope)

        if not bootstrap_slopes:
            ax.set_visible(False)
            print(f"[Warning] No bootstrap results for {column} at {station_name}")
            continue

        bootstrap_slopes = np.array(bootstrap_slopes)
        perc5 = np.percentile(bootstrap_slopes, 5)
        perc95 = np.percentile(bootstrap_slopes, 95)

        # ---- Plot ----
        margin = (bootstrap_slopes.max() - bootstrap_slopes.min()) * 0.2
        bin_min = bootstrap_slopes.min() - margin
        bin_max = bootstrap_slopes.max() + margin
        bins = np.linspace(bin_min, bin_max, 60)

        ax.hist(bootstrap_slopes, bins=bins, color='lightgray', edgecolor='k', alpha=1.0)
        if not np.isnan(obs_slope):
            ax.axvline(obs_slope, color='crimson', linestyle='--', linewidth=1.5,
                       label=f"Obs. trend = {obs_slope:.2f} °C/year")

        ax.hlines(y=ax.get_ylim()[1] * 0.8, xmin=perc5, xmax=perc95, color='k', linewidth=2)
        ax.text((perc5 + perc95) / 2, ax.get_ylim()[1] * 0.85,
                f"5th–95th%: [{perc5:.2f}, {perc95:.2f}]", fontsize=9, ha='center')

        ax.set_title(label, fontsize=12)
        ax.set_xlabel("Trend (°C per year)")
        ax.grid(False)
        ax.legend(loc='upper right', fontsize=8, frameon=False)

    axes[0].set_ylabel("Frequency")
    fig.suptitle(f"Full-period Trend Distributions – {station_name}", fontsize=14, y=1.05)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    os.makedirs(output_folder_path, exist_ok=True)
    save_path = os.path.join(output_folder_path, f"full_period_trend_distribution_{station}.jpg")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Full-period 3-panel trend distribution plot saved at: {save_path}")



def plot_temperature_distribution_shift_by_decade(df, output_folder_path, station, station_name):

    df["Date"] = pd.to_datetime(df[["Year", "Month", "Day"]], errors="coerce")
    df["Year_Num"] = df["Date"].dt.year

    if station == "Regional":
        df = df[(df["Year_Num"] >= 1961) & (df["Year_Num"] <= 1990)]
    
    else:
        df = df[(df["Year_Num"] >= 1901) & (df["Year_Num"] <= 2020)]

    variables = {
        "Tx": "Max_Temperature",
        "Tn": "Min_Temperature",
        "Tavg": "Avg_Temperature"
    }

    periods = {
        "1901–1910": {"color": "lightskyblue", "range": (1901, 1910)},
        "1911–1920": {"color": "royalblue", "range": (1911, 1920)},
        "1921–1930": {"color": "forestgreen", "range": (1921, 1930)},
        "1931–1940": {"color": "darkolivegreen", "range": (1931, 1940)},
        "1941–1950": {"color": "olive", "range": (1941, 1950)},
        "1951–1960": {"color": "gold", "range": (1951, 1960)},
        "1961–1970": {"color": "darkorange", "range": (1961, 1970)},
        "1971–1980": {"color": "red", "range": (1971, 1980)},
        "1981–1990": {"color": "firebrick", "range": (1981, 1990)},
        "1991–2000": {"color": "purple", "range": (1991, 2000)},
        "2001–2010": {"color": "mediumorchid", "range": (2001, 2010)},
        "2011–2020": {"color": "darkviolet", "range": (2011, 2020)},
    }

    panel_labels = ["a)", "b)", "c)"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

    # for ax, (label, column) in zip(axes, variables.items()):
    for idx, (ax, (label, column)) in enumerate(zip(axes, variables.items())):

        # NEW: add a), b), c) on the left of each panel
        ax.text(
            0.0, 1.01,                 # a bit left and above the axes
            panel_labels[idx],
            transform=ax.transAxes,
            fontsize=18,
            ha='right', va='bottom'
        )
        
        df_var = df.dropna(subset=[column])
        all_data = []

        sorted_periods = dict(sorted(periods.items(), key=lambda x: x[1]["range"][0]))
        for i, (decade, props) in enumerate(sorted_periods.items()):
        # for decade, props in periods.items():
        
            df_decade = df_var[
                (df_var["Year_Num"] >= props["range"][0]) & 
                (df_var["Year_Num"] <= props["range"][1])
            ]
            if df_decade.empty:
                continue
            
            # Check how many *unique years* in the decade have data
            valid_years = df_decade.groupby("Year_Num")[column].apply(lambda x: x.notna().sum() > 0)
            if valid_years.sum() < 5:
                print(f"[Info] Skipping KDE for {label} — only {valid_years.sum()} valid years.")
                continue

            # values = df_decade[column].values
            values = df_decade[column].dropna().values
            if len(values) < 2:
                print(f"[WARNING] Skipping KDE for {label} in {decade} due to insufficient data.")
                continue  # Skip this decade

            
            # Plotting KDE
            # Estimate and plot KDE (smooth curve)
            density = gaussian_kde(values)
            xs = np.linspace(values.min(), values.max(), 300)
            ys = density(xs)
            
            ax.plot(xs, ys, color=props["color"], label=decade, linewidth=2, alpha=0.9, zorder=i)
            ax.fill_between(xs, ys, color=props["color"], alpha=0.2, zorder=i)

            # # Plotting histograms
            # ax.hist(values, bins=30, density=True, alpha=0.4,
            #         color=props["color"], label=decade, zorder=i)

            # Add 95th percentile vertical line
            perc95 = np.percentile(values, 95)
            ax.axvline(perc95, linestyle='--', color=props["color"], linewidth=1)

            # # Add 99th percentile vertical line
            # perc99 = np.percentile(values, 99)
            # ax.axvline(perc99, linestyle='--', color=props["color"], linewidth=1)

        ax.set_title(label, fontsize=18)
        ax.set_xlabel("Temperature (°C)", fontsize = 18)
        if ax == axes[0]:
            ax.set_ylabel("Density", fontsize = 18)
            ax.tick_params(axis='y', labelsize=18)  # Set font size for y-axis tick labels
        ax.grid(False)
        ax.legend(loc='upper left', fontsize=15, frameon=False)
        # Adjust tick label font size
        ax.tick_params(axis='x', labelsize=18)  # Set font size for x-axis tick labels
    
    fig.suptitle(f"Shift in Temperature Distributions by Decade – {station_name}", fontsize=14, y=1.05)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    os.makedirs(output_folder_path, exist_ok=True)
    save_path = os.path.join(output_folder_path, f"temperature_distribution_shift_by_decade_95th_{station}.jpg")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Temperature distribution shift plot saved at: {save_path}")


def plot_temperature_distribution_boxplots_by_decade(df, output_folder_path, station, station_name):
    """
    Plot shifts in temperature distributions by decade using horizontal boxplots.
    Each panel shows one variable (Tx, Tn, Tavg) and each decade is a box,
    stacked from older (top) to more recent (bottom).
    Whiskers are set to the 5th and 95th percentiles, so the upper whisker
    corresponds to the 95th percentile.
    """

    # --- Prepare date & year information (same as your original function) ---
    df = df.copy()
    df["Date"] = pd.to_datetime(df[["Year", "Month", "Day"]], errors="coerce")
    df["Year_Num"] = df["Date"].dt.year

    if station == "Regional":
        df = df[(df["Year_Num"] >= 1961) & (df["Year_Num"] <= 1990)]
    else:
        df = df[(df["Year_Num"] >= 1901) & (df["Year_Num"] <= 2020)]

    variables = {
        "Tx": "Max_Temperature",
        "Tn": "Min_Temperature",
        "Tavg": "Avg_Temperature"
    }

    periods = {
        "1901–1910": {"color": "lightskyblue",  "range": (1901, 1910)},
        "1911–1920": {"color": "royalblue",     "range": (1911, 1920)},
        "1921–1930": {"color": "forestgreen",   "range": (1921, 1930)},
        "1931–1940": {"color": "darkolivegreen","range": (1931, 1940)},
        "1941–1950": {"color": "olive",         "range": (1941, 1950)},
        "1951–1960": {"color": "gold",          "range": (1951, 1960)},
        "1961–1970": {"color": "darkorange",    "range": (1961, 1970)},
        "1971–1980": {"color": "red",           "range": (1971, 1980)},
        "1981–1990": {"color": "firebrick",     "range": (1981, 1990)},
        "1991–2000": {"color": "purple",        "range": (1991, 2000)},
        "2001–2010": {"color": "mediumorchid",  "range": (2001, 2010)},
        "2011–2020": {"color": "darkviolet",    "range": (2011, 2020)},
    }

    # Sort periods from oldest to newest
    sorted_periods = dict(sorted(periods.items(), key=lambda x: x[1]["range"][0]))

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharex=False, sharey=True)

    for ax, (label, column) in zip(axes, variables.items()):
        df_var = df.dropna(subset=[column])

        box_data = []      # list of arrays with values per decade
        decade_labels = [] # list of decade strings
        box_colors = []    # list of colors per decade

        for decade, props in sorted_periods.items():
            start, end = props["range"]

            df_decade = df_var[
                (df_var["Year_Num"] >= start) &
                (df_var["Year_Num"] <= end)
            ]
            if df_decade.empty:
                continue

            # Require at least 5 unique years with data in that decade
            valid_years = df_decade.groupby("Year_Num")[column].apply(lambda x: x.notna().sum() > 0)
            if valid_years.sum() < 5:
                print(f"[Info] Skipping boxplot for {label} — only {valid_years.sum()} valid years in {decade}.")
                continue

            values = df_decade[column].dropna().values
            if len(values) < 2:
                print(f"[WARNING] Skipping boxplot for {label} in {decade} due to insufficient data.")
                continue

            box_data.append(values)
            decade_labels.append(decade)
            box_colors.append(props["color"])

        if not box_data:
            ax.set_title(label + " (no sufficient data)", fontsize=12)
            ax.axis("off")
            continue

        # --- Create horizontal boxplots ---
        # whis=[5, 95] => lower whisker = 5th percentile, upper whisker = 95th percentile
        bp = ax.boxplot(
            box_data,
            vert=False,
            labels=decade_labels,
            whis=[5, 95],
            patch_artist=True,
            showfliers=False  # hide outliers to keep focus on IQR & whiskers
        )

        # Color each box according to the decade color
        for patch, color in zip(bp["boxes"], box_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.5)

        # Color median lines to stand out
        for median in bp["medians"]:
            median.set_linewidth(2)

        # Oldest decade on top, newest at bottom
        ax.invert_yaxis()

        ax.set_title(label, fontsize=12)
        ax.set_xlabel("Temperature (°C)")
        if ax == axes[0]:
            ax.set_ylabel("Decade")
        else:
            ax.set_ylabel("")

        ax.grid(axis="x", linestyle=":", alpha=0.4)

    fig.suptitle(f"Shift in Temperature Distributions by Decade (Boxplots) – {station_name}",
                 fontsize=14, y=1.02)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    os.makedirs(output_folder_path, exist_ok=True)
    save_path = os.path.join(output_folder_path, f"temperature_distribution_boxplots_by_decade_95th_{station}.jpg")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Temperature distribution boxplot shift plot saved at: {save_path}")


def plot_temperature_distribution_shift_by_decade_regional(station_dfs, output_folder_path, station_name="All Stations Combined", period_window=(1961, 1990),
    min_years_required=30,           # full-record filter per station
    max_gap_years=5,                # full-record max internal gap (years)
    min_valid_years_per_decade=5     # per-decade inclusion per station
):


    if not station_dfs:
        print("[Info] No station data provided for regional plot.")
        return

    # --- one tiny helper ----------------------------------------------------
    def _prep(df):
        s = df.copy()
        if "Date" in s.columns:
            s["Date"] = pd.to_datetime(s["Date"], errors="coerce")
        else:
            s["Date"] = pd.to_datetime(s[["Year", "Month", "Day"]], errors="coerce")
        s["Year_Num"] = s["Date"].dt.year
        return s

    # Apply the period window ONCE up front
    start_y, end_y = period_window
    prepped = []
    for d in station_dfs:
        s = _prep(d)
        s = s[(s["Year_Num"] >= start_y) & (s["Year_Num"] <= end_y)]
        prepped.append(s)

    # Variables and decades inside the window
    variables = {"Tx": "Max_Temperature", "Tn": "Min_Temperature", "Tavg": "Avg_Temperature"}
    decades = list(range(start_y, end_y + 1, 10))   # e.g., 1961, 1971, 1981
    palette = ["darkorange", "red", "firebrick"]  # short, simple

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

    final_station_ids = set()  # in order to count the total stations used in the final analysis

    for ax, (label, col) in zip(axes, variables.items()):
        # ---- station-level eligibility over the full (windowed) record ----
        allowed = []
        for s in prepped:
            sv = s.dropna(subset=[col])
            if sv.empty:
                continue
            yrs = sv["Year_Num"].dropna().astype(int).sort_values().unique()
            if len(yrs) == 0:
                continue
            years_span = yrs.max() - yrs.min() + 1
            max_internal_gap = int(np.max(np.diff(yrs) - 1)) if len(yrs) > 1 else 0
            if (years_span >= min_years_required) and (max_internal_gap < max_gap_years):
                allowed.append(s)

        if not allowed:
            ax.text(0.5, 0.5, "No eligible stations", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(label); ax.set_xlabel("Temperature (°C)")
            if ax is axes[0]: ax.set_ylabel("Density")
            continue

        # Consistent x-range per variable
        all_vals = pd.concat([a[[col]].dropna() for a in allowed], ignore_index=True)[col].values
        if len(all_vals) < 2:
            ax.text(0.5, 0.5, "Insufficient data", ha="center", va="center", transform=ax.transAxes)
            continue
        xs = np.linspace(all_vals.min(), all_vals.max(), 300)

        # ---- per-decade KDEs (equal-weight stations) ----------------------
        for j, d0 in enumerate(decades):
            d1 = d0 + 10
            color = palette[j % len(palette)]
            station_curves, station_p95 = [], []

            for s in allowed:
                sd = s[(s["Year_Num"] >= d0) & (s["Year_Num"] <= d1)].dropna(subset=[col])
                if sd.empty:
                    continue
                n_valid_years = int(sd.groupby("Year_Num")[col].apply(lambda x: x.notna().sum() > 0).sum())
                if n_valid_years < min_valid_years_per_decade:
                    continue
                vals = sd[col].dropna().values
                if len(vals) < 2:
                    continue
                try:
                    kde = gaussian_kde(vals)
                    station_curves.append(kde(xs))
                    station_p95.append(np.percentile(vals, 95))
                    final_station_ids.add(id(s))
                except Exception:
                    continue

            if not station_curves:
                continue

            ys = np.mean(np.vstack(station_curves), axis=0)    # equal-weight stations
            ax.plot(xs, ys, color=color, label=f"{d0}–{d1}", linewidth=2, alpha=0.9)
            ax.fill_between(xs, ys, color=color, alpha=0.2)
            if station_p95:
                ax.axvline(np.median(station_p95), linestyle='--', color=color, linewidth=1)

        ax.set_title(label); ax.set_xlabel("Temperature (°C)")
        if ax is axes[0]: ax.set_ylabel("Density")
        ax.grid(False); ax.legend(loc='upper left', fontsize=8, frameon=False)

    fig.suptitle(f"Shift in Temperature Distributions by Decade – {station_name} ({len(final_station_ids)} stations)", fontsize=14, y=1.05)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    os.makedirs(output_folder_path, exist_ok=True)
    outp = os.path.join(output_folder_path, "temperature_distribution_shift_by_decade_regional_95th_cleaned.jpg")
    plt.savefig(outp, dpi=300, bbox_inches='tight'); plt.close()
    print(f"Temperature distribution shift plot for whole region saved at: {outp}")



def convert_to_sef_with_metadata(
    df, station_info, temp_column, temp_type, source="Institut National pour l'Etude et la Recherche Agronomiques",
    link="", stat="point", units="C", observer="", hour=0
):
    """
    Convert a DataFrame containing temperature data into the Station Exchange Format (SEF, .tsv) using station metadata.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame with 'Year', 'Month', 'Day', and the temperature column (`temp_column`).
    station_info : dict or Series
        Station metadata with keys: ID, name, latitude, longitude, altitude.
    temp_column : str
        Column name in `df` containing the temperature data.
    temp_type : str
        Type of temperature variable for SEF 'Vbl' field (e.g., "Tx", "Td").
    hour : int
        Hour of observation (e.g., 6 for 6 AM). Defaults to 0.
    source : str, optional
        Source of the data.
    link : str, optional
        URL link to data source.
    stat : str, optional
        Statistical type (e.g., 'point').
    units : str, optional
        Units of measurement, e.g., 'C' or 'mm'.
    observer : str, optional
        Observer or software metadata.

    Returns
    -------
    tuple
        - sef_headers: dict
        - sef_df: pandas.DataFrame (SEF-compliant data rows)
    """

    sef_headers = {
        "SEF": "1.0.0",
        "ID": station_info['ID'],
        "Name": station_info['name'],
        "Lat": station_info['latitude'],
        "Lon": station_info['longitude'],
        "Alt": station_info['altitude'],
        "Source": source,
        "Link": link,
        "Vbl": temp_type,
        "Stat": stat,
        "Units": units,
        "Meta": f"Observer={observer}  | QC software = MeteoSaver v1.0 | Note = Transcription done using MeteoSaver v1.0 (https://github.com/VUB-HYDR/MeteoSaver) developed by Derrick Muheki at the Department of Water and Climate, Vrije Universiteit Brussel"
    }

    sef_df = pd.DataFrame({
        "Year": df["Year"],
        "Month": df["Month"],
        "Day": df["Day"],
        "Hour": [hour] * len(df),
        "Minute": [0] * len(df),
        "Period": [0] * len(df),
        "Value": df[temp_column].fillna("NaN"),
        "Meta": [""] * len(df)
    })

    sef_column_order = ["Year", "Month", "Day", "Hour", "Minute", "Period", "Value", "Meta"]
    sef_df = sef_df[sef_column_order]

    return sef_headers, sef_df



# def integrate_extra_data_if_available(merged_df, station, extra_data_directory):
#     station_folder = os.path.join(extra_data_directory, f"{int(station):03d}")
#     if not os.path.isdir(station_folder):
#         print(f"[INFO] No extra data folder for station {station}")
#         return merged_df

#     # Look for the INERA Excel file
#     excel_files = [f for f in os.listdir(station_folder) if f.endswith('.xlsx')]
#     if not excel_files:
#         print(f"[INFO] No Excel file found in folder: {station_folder}")
#         return merged_df

#     file_path = os.path.join(station_folder, excel_files[0])
#     extra_df = pd.read_excel(file_path, engine='openpyxl')

#     if extra_df.empty:
#         return merged_df

#     # Clean column names and extract dates
#     extra_df = extra_df.rename(columns=lambda x: str(x).strip())
#     for col in ['Year', 'Month', 'Day']:
#         extra_df[col] = pd.to_datetime(extra_df[[col]].astype(str).agg('-'.join, axis=1), errors='coerce').dt.strftime('%Y-%m-%d')
#     extra_df[['Year', 'Month', 'Day']] = extra_df['Year'].str.split('-', expand=True).astype(int)
#     extra_df['Date'] = pd.to_datetime(extra_df[['Year', 'Month', 'Day']], errors='coerce')

#     # Ensure merged_df has a Date column
#     if 'Date' not in merged_df.columns:
#         merged_df['Date'] = pd.to_datetime(merged_df[['Year', 'Month', 'Day']], errors='coerce')

#     # Define relevant columns to update or add
#     variables_to_update = ['Max_Temperature', 'Min_Temperature', 'Avg_Temperature', 'Precipitation']
#     if 'Source' not in merged_df.columns:
#         merged_df['Source'] = 'Original'

#     for _, row in extra_df.iterrows():
#         date = row['Date']
#         if pd.isna(date):
#             continue

#         matched_indices = merged_df.index[merged_df['Date'] == date].tolist()

#         if matched_indices:
#             for idx in matched_indices:
#                 for var in variables_to_update:
#                     if var in merged_df.columns:
#                         current_val = merged_df.at[idx, var]
#                         is_missing = pd.isna(current_val) or str(current_val).strip().lower() == 'nan'
#                         if is_missing and not pd.isna(row.get(var)):
#                             merged_df.at[idx, var] = row[var]
#                             merged_df.at[idx, 'Source'] = 'Extra'
#         else:
#             # Add this row as a new record
#             new_row = {
#                 'Year': row['Year'],
#                 'Month': row['Month'],
#                 'Day': row['Day'],
#                 'Date': row['Date'],
#                 'Source': 'Extra'
#             }
#             for var in variables_to_update:
#                 new_row[var] = row.get(var, np.nan)
#             merged_df = pd.concat([merged_df, pd.DataFrame([new_row])], ignore_index=True)

#     merged_df = merged_df.sort_values(by='Date').reset_index(drop=True)
#     print(f"[INFO] Integrated extra data for station {station}: {merged_df['Source'].value_counts().to_dict()}")
#     return merged_df


def integrate_extra_data_if_available(merged_df, station, extra_data_directory, overwrite_existing=True):
    station_folder = os.path.join(extra_data_directory, f"{int(station):03d}")
    if not os.path.isdir(station_folder):
        print(f"[INFO] No extra data folder for station {station}")
        return merged_df

    # Look for the INERA Excel file
    excel_files = [f for f in os.listdir(station_folder) if f.endswith('.xlsx')]
    if not excel_files:
        print(f"[INFO] No Excel file found in folder: {station_folder}")
        return merged_df

    file_path = os.path.join(station_folder, excel_files[0])
    extra_df = pd.read_excel(file_path, engine='openpyxl')
    if extra_df.empty:
        return merged_df

    # Clean column names and extract dates (kept as in your original)
    extra_df = extra_df.rename(columns=lambda x: str(x).strip())
    for col in ['Year', 'Month', 'Day']:
        extra_df[col] = pd.to_datetime(extra_df[[col]].astype(str).agg('-'.join, axis=1), errors='coerce').dt.strftime('%Y-%m-%d')
    extra_df[['Year', 'Month', 'Day']] = extra_df['Year'].str.split('-', expand=True).astype(int)
    extra_df['Date'] = pd.to_datetime(extra_df[['Year', 'Month', 'Day']], errors='coerce')

    # Ensure merged_df has a Date column
    if 'Date' not in merged_df.columns:
        merged_df['Date'] = pd.to_datetime(merged_df[['Year', 'Month', 'Day']], errors='coerce')

    # Define relevant columns to update or add
    variables_to_update = ['Max_Temperature', 'Min_Temperature', 'Avg_Temperature', 'Precipitation']
    if 'Source' not in merged_df.columns:
        merged_df['Source'] = 'Original'

    for _, row in extra_df.iterrows():
        date = row['Date']
        if pd.isna(date):
            continue

        matched_indices = merged_df.index[merged_df['Date'] == date].tolist()

        if matched_indices:
            for idx in matched_indices:
                updated_any = False
                for var in variables_to_update:
                    if var in merged_df.columns:
                        extra_val = row.get(var)
                        if pd.isna(extra_val):
                            continue
                        if overwrite_existing:
                            # overwrite regardless of current content
                            if not pd.isna(extra_val) and (pd.isna(merged_df.at[idx, var]) or merged_df.at[idx, var] != extra_val):
                                merged_df.at[idx, var] = extra_val
                                updated_any = True
                        else:
                            # original behavior: only fill if missing/'NaN'
                            current_val = merged_df.at[idx, var]
                            is_missing = pd.isna(current_val) or str(current_val).strip().lower() == 'nan'
                            if is_missing and not pd.isna(extra_val):
                                merged_df.at[idx, var] = extra_val
                                updated_any = True
                if updated_any:
                    merged_df.at[idx, 'Source'] = 'Extra'
        else:
            # Add this row as a new record
            new_row = {
                'Year': row['Year'],
                'Month': row['Month'],
                'Day': row['Day'],
                'Date': row['Date'],
                'Source': 'Extra'
            }
            for var in variables_to_update:
                new_row[var] = row.get(var, np.nan)
            merged_df = pd.concat([merged_df, pd.DataFrame([new_row])], ignore_index=True)

    merged_df = merged_df.sort_values(by='Date').reset_index(drop=True)
    print(f"[INFO] Integrated extra data for station {station} (overwrite_existing={overwrite_existing}): {merged_df['Source'].value_counts().to_dict()}")
    return merged_df


def load_extra_inera_df(extra_data_directory: str, station: str) -> pd.DataFrame:
    """
    Load and standardize the 'Already digitized by INERA' Excel for a station.
    Returns columns: ['Year','Month','Day','Date','Max_Temperature','Min_Temperature','Avg_Temperature','Precipitation'] (where available),
    all numeric where applicable.
    """
    station_folder = os.path.join(extra_data_directory, f"{int(station):03d}")
    if not os.path.isdir(station_folder):
        print(f"[INFO] No extra data folder for station {station}")
        return pd.DataFrame()

    excel_files = [f for f in os.listdir(station_folder) if f.endswith('.xlsx')]
    if not excel_files:
        print(f"[INFO] No Excel file found in folder: {station_folder}")
        return pd.DataFrame()

    file_path = os.path.join(station_folder, excel_files[0])
    extra_df = pd.read_excel(file_path, engine='openpyxl')
    if extra_df.empty:
        return pd.DataFrame()

    # Normalize columns
    extra_df = extra_df.rename(columns=lambda x: str(x).strip())
    # Handle date parts robustly
    # Expect 'Year','Month','Day' exist (per your note about INERA format)
    # Try to decompose a Date column if present
    for col in ['Year', 'Month', 'Day']:
        extra_df[col] = pd.to_datetime(extra_df[[col]].astype(str).agg('-'.join, axis=1), errors='coerce').dt.strftime('%Y-%m-%d')
    extra_df[['Year', 'Month', 'Day']] = extra_df['Year'].str.split('-', expand=True).astype(int)
    extra_df['Date'] = pd.to_datetime(extra_df[['Year', 'Month', 'Day']], errors='coerce')

    # Keep only relevant columns if present
    keep = ['Year','Month','Day','Date',
            'Max_Temperature','Min_Temperature','Avg_Temperature','Precipitation']
    for k in keep:
        if k not in extra_df.columns:
            extra_df[k] = np.nan

    # Numeric coercion
    for v in ['Max_Temperature','Min_Temperature','Avg_Temperature','Precipitation']:
        extra_df[v] = pd.to_numeric(extra_df[v], errors='coerce')

    extra_df = extra_df.dropna(subset=['Date']).copy()
    return extra_df[keep].reset_index(drop=True)


# replace common string-NaNs then coerce to numbers
def _coerce_numeric(df):
    df = df.replace({'NaN': np.nan, 'nan': np.nan, '': np.nan, 'NULL': np.nan})
    val_cols = [c for c in df.columns if c not in ['Year','Month','Day']]
    for c in val_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    # also make sure Year/Month/Day are ints (for clean joins)
    for c in ['Year','Month','Day']:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce').astype('Int64')
    return df


# def validate_confirmed_vs_extra(
#     merged_df_pre_extra: pd.DataFrame,
#     extra_df: pd.DataFrame,
#     station: str,
#     output_folder_path: str,
#     uncertainty_margin: float = 0.2,
#     variables: list = ['Max_Temperature','Min_Temperature','Avg_Temperature']) -> dict:
#     """
#     Compare CONFIRMED (green) values in merged_df_pre_extra to INERA extra_df on the same dates.
#     Computes per-variable and overall:
#       - n_compared (count where both sides have data and the left is confirmed/green)
#       - n_within (abs diff <= margin)
#       - accuracy %
#       - MAE
#     Saves:
#       - a text report: validation_report_station_<station>.txt
#       - a CSV of mismatches (optional, handy for auditing)
#     Returns a dict with the metrics.
#     """
#     if extra_df.empty:
#         print(f"[INFO] Validation skipped (no extra data) for station {station}.")
#         return {}

#     # Only use Year/Month/Day + vars; treat any non-NaN in merged_df_pre_extra as confirmed/green.
#     results = {}
#     overall_compared = 0
#     overall_within   = 0
#     overall_abs_errs = []

#     # Build inner join on exact date parts
#     left_cols = ['Year','Month','Day'] + variables
#     right_cols = ['Year','Month','Day'] + variables
#     left = merged_df_pre_extra[left_cols].copy()
#     right = extra_df[right_cols].copy()

#     # Inner join on Y/M/D
#     comp = pd.merge(left, right, on=['Year','Month','Day'], suffixes=('_green','_extra'))

#     # Optional: a table of mismatches for inspection
#     mismatches_rows = []

#     for var in variables:
#         lg = f"{var}_green"
#         re = f"{var}_extra"

#         # Only rows where green (confirmed) is non-NaN and extra is non-NaN
#         sub = comp[[ 'Year','Month','Day', lg, re ]].dropna(subset=[lg, re]).copy()
#         n_compared = len(sub)
#         if n_compared == 0:
#             # no overlap for this variable
#             res = dict(n_compared=0, n_within=0, accuracy_pct=0.0, mae=0.0)
#             results[var] = res
#             continue

#         diffs = (sub[lg] - sub[re]).abs()
#         n_within = int((diffs <= (uncertainty_margin+0.01)).sum())  # We add the 0.01 to include values within the uncertainty less than 0.21 such as 0.200001 (floats) (that can be flagged as incorrectly transcribed yet within the uncertainly margin) 
#         mae = float(diffs.mean())

#         results[var] = dict(
#             n_compared=int(n_compared),
#             n_within=int(n_within),
#             accuracy_pct=(n_within / n_compared) * 100.0,
#             mae=mae
#         )

#         # For overall
#         overall_compared += n_compared
#         overall_within   += n_within
#         overall_abs_errs.extend(list(diffs.values))

#         # Collect mismatches (outside margin) for auditing
#         bad_mask = diffs > (uncertainty_margin+0.01)
#         if bad_mask.any():
#             bad = sub.loc[bad_mask].copy()
#             bad['Variable'] = var
#             bad['AbsDiff']  = diffs[bad_mask].values
#             mismatches_rows.append(bad[['Year','Month','Day','Variable',lg,re,'AbsDiff']])

#     # Overall summary
#     overall_mae = float(np.mean(overall_abs_errs)) if overall_abs_errs else 0.0
#     overall_acc = (overall_within / overall_compared * 100.0) if overall_compared else 0.0

#     results['OVERALL'] = dict(
#         n_compared=int(overall_compared),
#         n_within=int(overall_within),
#         accuracy_pct=overall_acc,
#         mae=overall_mae
#     )

#     # Write text report
#     os.makedirs(output_folder_path, exist_ok=True)
#     report_path = os.path.join(output_folder_path, f"validation_report_station_{station}.txt")
#     with open(report_path, 'w', encoding='utf-8') as f:
#         f.write(f"Validation report (confirmed greens vs INERA extra)\n")
#         f.write(f"Station: {station}\n")
#         f.write(f"Uncertainty margin: ±{uncertainty_margin}\n")
#         f.write(f"Variables compared: {', '.join(variables)}\n\n")
#         for var in variables:
#             r = results.get(var, {})
#             f.write(f"[{var}]\n")
#             f.write(f"  Compared:   {r.get('n_compared',0)}\n")
#             f.write(f"  Within ±m:  {r.get('n_within',0)}\n")
#             f.write(f"  Accuracy:   {r.get('accuracy_pct',0.0):.2f}%\n")
#             f.write(f"  MAE:        {r.get('mae',0.0):.3f}\n\n")
#         ro = results['OVERALL']
#         f.write("==== OVERALL ====\n")
#         f.write(f"Compared:   {ro['n_compared']}\n")
#         f.write(f"Within ±m:  {ro['n_within']}\n")
#         f.write(f"Accuracy:   {ro['accuracy_pct']:.2f}%\n")
#         f.write(f"MAE:        {ro['mae']:.3f}\n")

#     # Optional: save mismatches
#     if mismatches_rows:
#         mismatches_df = pd.concat(mismatches_rows, ignore_index=True)
#         mm_path = os.path.join(output_folder_path, f"validation_mismatches_station_{station}.csv")
#         mismatches_df.to_csv(mm_path, index=False)

#     print(f"[INFO] Wrote validation report: {report_path}")

    
#     # -------- plotting (dots = merged_df confirmed; line+band = extra_df) --------
#     # Color styling (close to your example)
#     color_map = {
#         'Max_Temperature': {'line': 'red', 'dots': 'red', 'label': 'Max'},
#         'Avg_Temperature': {'line': 'orange', 'dots':'orange', 'label': 'Avg'},
#         'Min_Temperature': {'line': 'blue', 'dots': 'blue', 'label': 'Min'},
#     }

#     # Build tidy series per source for plotting
#     left_plot  = left[['Date'] + variables].copy()
#     right_plot = right[['Date'] + variables].copy()
#     for v in variables:
#         left_plot[v]  = pd.to_numeric(left_plot[v],  errors='coerce')
#         right_plot[v] = pd.to_numeric(right_plot[v], errors='coerce')

#     fig, ax = plt.subplots(figsize=(12, 7))
#     ax.set_title(f"Daily Max, Min, and Avg Temperatures at station {station}")

#     # Plot extra_df as line + uncertainty band
#     for v in variables:
#         cfg = color_map.get(v, {'line':'#666', 'dots':'#333', 'label':v}) # the ', {'line':'#666', 'dots':'#333', 'label':v}' is the fallback case incase the variable isnt one of the three temp. ones
#         r = right_plot[['Date', v]].dropna().sort_values('Date')
#         if not r.empty:
#             # ax.plot(r['Date'], r[v], linewidth=2.2, alpha=0.8, color=cfg['line'], label=f"{cfg['label']} (INERA)")
#             # band: ± uncertainty_margin
#             ax.fill_between(r['Date'], r[v]-uncertainty_margin, r[v]+uncertainty_margin,
#                             alpha=0.20, color=cfg['line'], label=f"{cfg['label']} (Manually transcribed)")

#     # Overlay merged_df confirmed (dots)
#     for v in variables:
#         cfg = color_map.get(v, {'line':'#666', 'dots':'#333', 'label':v}) # the ', {'line':'#666', 'dots':'#333', 'label':v}' is the fallback case incase the variable isnt one of the three temp. ones
#         l = left_plot[['Date', v]].dropna().sort_values('Date')
#         if not l.empty:
#             ax.scatter(l['Date'], l[v], s=22, color=cfg['dots'], alpha=0.9,
#                        label=f"{cfg['label']} (Automatically transcribed)")

#     ax.set_xlabel("Date")
#     ax.set_ylabel("Temperature (°C)")
#     # ax.legend(ncol=2, frameon=False)
#     # Accuracy box (overall)
#     txt = f"Accuracy Percentage: {overall_acc:.1f}%\nMean Absolute Error: {overall_mae:.1f}"
#     ax.text(0.98, 0.04, txt, transform=ax.transAxes, ha='right', va='bottom',
#             bbox=dict(boxstyle="round,pad=0.4", facecolor="#ffbf69", edgecolor="#d99a00", alpha=0.9))

#     plot_path = os.path.join(output_folder_path, f"validation_plot_station_{station}.png")
#     fig.tight_layout()
#     fig.savefig(plot_path, dpi=200)
#     plt.close(fig)


#     return results



def validate_confirmed_vs_extra(
    merged_df_pre_extra: pd.DataFrame,
    extra_df: pd.DataFrame,
    station: str,
    output_folder_path: str,
    uncertainty_margin: float = 0.2,
    variables: list = ['Max_Temperature','Min_Temperature','Avg_Temperature'],
    allow_one_day_sway: bool = True,
) -> dict:
    """
    Compare CONFIRMED (green) values in merged_df_pre_extra to INERA extra_df.
    'Accurate' means:
      - abs(green - INERA_same_day) <= margin, OR
      - (if allow_one_day_sway) abs(green - INERA_{prev/next_day}) <= margin.

    Returns per-variable and overall:
      - n_compared
      - n_within_same (same-day matches)
      - n_within_swayed (±1 day matches)
      - n_within (sum of above)
      - accuracy_pct (n_within / n_compared * 100)
      - swayed_pct_of_accurate (n_within_swayed / n_within * 100)
      - mae (mean absolute error vs same-day only; unchanged)
    Saves a text report and a mismatches CSV.
    """
    if extra_df.empty:
        print(f"[INFO] Validation skipped (no extra data) for station {station}.")
        return {}

    # Ensure both left (merged_df_pre_extra) and right (extra_df) have a proper datetime column
    left = merged_df_pre_extra.copy()
    right = extra_df.copy()

    # Create Date columns from Year, Month, Day (since they don't exist)
    left['Date'] = pd.to_datetime(
        left[['Year', 'Month', 'Day']], errors='coerce'
    )
    right['Date'] = pd.to_datetime(
        right[['Year', 'Month', 'Day']], errors='coerce'
    )

    # Keep only needed columns
    left_cols  = ['Year', 'Month', 'Day', 'Date'] + variables
    right_cols = ['Year', 'Month', 'Day', 'Date'] + variables
    left  = left[left_cols].copy()
    right = right[right_cols].copy()

    # Inner join on exact Y/M/D for same-day comparisons & MAE
    comp = pd.merge(
        left, right,
        on=['Year', 'Month', 'Day'],
        suffixes=('_green', '_extra')
    )

    # results = {}
    # overall_compared      = 0
    # overall_within_same   = 0
    # overall_within_swayed = 0
    # overall_abs_errs      = []

    # # For ±1 day lookup, build fast dictionaries per variable: {date -> value}
    # right_maps = {
    #     v: right[['Date', v]].dropna().set_index('Date')[v].to_dict()
    #     for v in variables
    # }

    # mismatches_rows = []
    # eps = 0.01  # to cushion float quirks

    # for var in variables:
    #     lg = f"{var}_green"
    #     re = f"{var}_extra"

    #     # Same-day overlap rows
    #     sub = comp[['Date_green','Date_extra', 'Year','Month','Day', lg, re]].rename(
    #         columns={'Date_green':'Date'}
    #     ).dropna(subset=[lg, re]).copy()

    #     # If there is no same-day overlap, we still want to try checking ±1 day:
    #     # So we build a left-only view (confirmed rows with any date), then join same-day if present.
    #     left_confirmed = left[['Date','Year','Month','Day', var]].dropna(subset=[var]).copy()
    #     left_confirmed = left_confirmed.rename(columns={var: lg})

    #     # Track classifications
    #     n_compared = 0
    #     n_within_same = 0
    #     n_within_swayed = 0
    #     abs_errs_same_day = []

    #     # For quick same-day check, map Date -> INERA value (same-day)
    #     right_same_map = right_maps[var]  # {date: value}

    #     # Iterate each confirmed green row and classify
    #     for _, row in left_confirmed.iterrows():
    #         d = row['Date']
    #         g = row[lg]
    #         if pd.isna(d) or pd.isna(g):
    #             continue

    #         # same-day value in INERA?
    #         r_same = right_same_map.get(d)
    #         matched_same = False
    #         matched_sway = False

    #         if r_same is None:
    #             # Not comparable (no same-day INERA) -> skip from denominator & mismatches
    #             continue

    #         # comparable -> count in denominator
    #         n_compared += 1

    #         # same-day diff (used for MAE)
    #         diff = abs(g - r_same)
    #         abs_errs_same_day.append(diff)

    #         if diff <= (uncertainty_margin + eps):
    #             matched_same = True
    #             n_within_same += 1
    #         else:
    #             # only if same-day exists but is outside margin, try ±1-day
    #             if allow_one_day_sway:
    #                 prev_d = d - pd.Timedelta(days=1)
    #                 next_d = d + pd.Timedelta(days=1)
    #                 r_prev = right_same_map.get(prev_d)
    #                 r_next = right_same_map.get(next_d)

    #                 if r_prev is not None and abs(g - r_prev) <= (uncertainty_margin + eps):
    #                     matched_sway = True
    #                 elif r_next is not None and abs(g - r_next) <= (uncertainty_margin + eps):
    #                     matched_sway = True

    #                 if matched_sway:
    #                     n_within_swayed += 1

    #          # true mismatches (only among comparable rows)
    #         if (not matched_same) and (not matched_sway):
    #             r_prev = right_same_map.get(d - pd.Timedelta(days=1))
    #             r_next = right_same_map.get(d + pd.Timedelta(days=1))
    #             rec = {
    #                 'Year': row['Year'],
    #                 'Month': row['Month'],
    #                 'Day': row['Day'],
    #                 'Variable': var,
    #                 lg: g,
    #                 re: r_same,
    #                 'INERA_prev': r_prev if r_prev is not None else np.nan,
    #                 'INERA_next': r_next if r_next is not None else np.nan,
    #                 'AbsDiff_same': diff,
    #             }
    #             mismatches_rows.append(pd.DataFrame([rec]))


    #     # Summaries for this variable
    #     n_within = n_within_same + n_within_swayed
    #     acc_pct  = (n_within / n_compared * 100.0) if n_compared else 0.0
    #     swayed_pct = ((n_within_swayed / n_within) * 100.0) if n_within else 0.0
    #     mae = float(np.mean(abs_errs_same_day)) if abs_errs_same_day else 0.0

    #     results[var] = dict(
    #         n_compared=int(n_compared),
    #         n_within_same=int(n_within_same),
    #         n_within_swayed=int(n_within_swayed),
    #         n_within=int(n_within),
    #         accuracy_pct=acc_pct,
    #         swayed_pct_of_accurate=swayed_pct,
    #         mae=mae
    #     )

    #     # Overall totals
    #     overall_compared      += n_compared
    #     overall_within_same   += n_within_same
    #     overall_within_swayed += n_within_swayed
    #     overall_abs_errs.extend(abs_errs_same_day)

    # # Overall summary
    # overall_within = overall_within_same + overall_within_swayed
    # overall_mae = float(np.mean(overall_abs_errs)) if overall_abs_errs else 0.0
    # overall_acc = (overall_within / overall_compared * 100.0) if overall_compared else 0.0
    # overall_swayed_pct = ((overall_within_swayed / overall_within) * 100.0) if overall_within else 0.0

    # results['OVERALL'] = dict(
    #     n_compared=int(overall_compared),
    #     n_within_same=int(overall_within_same),
    #     n_within_swayed=int(overall_within_swayed),
    #     n_within=int(overall_within),
    #     accuracy_pct=overall_acc,
    #     swayed_pct_of_accurate=overall_swayed_pct,
    #     mae=overall_mae
    # )

    # # Write text report
    # os.makedirs(output_folder_path, exist_ok=True)
    # report_path = os.path.join(output_folder_path, f"validation_report_station_{station}.txt")
    # with open(report_path, 'w', encoding='utf-8') as f:
    #     f.write(f"Validation report (confirmed greens vs INERA extra)\n")
    #     f.write(f"Station: {station}\n")
    #     f.write(f"Uncertainty margin: ±{uncertainty_margin}\n")
    #     f.write(f"One-day sway allowed: {allow_one_day_sway}\n")
    #     f.write(f"Variables compared: {', '.join(variables)}\n\n")
    #     for var in variables:
    #         r = results.get(var, {})
    #         f.write(f"[{var}]\n")
    #         f.write(f"  Compared:                 {r.get('n_compared',0)}\n")
    #         f.write(f"  Accurate (same-day):      {r.get('n_within_same',0)}\n")
    #         f.write(f"  Accurate (±1-day swayed): {r.get('n_within_swayed',0)}\n")
    #         f.write(f"  Accurate (total):         {r.get('n_within',0)}\n")
    #         f.write(f"  Accuracy:                 {r.get('accuracy_pct',0.0):.2f}%\n")
    #         f.write(f"  % of accurate, swayed:      {r.get('swayed_pct_of_accurate',0.0):.2f}%\n")
    #         f.write(f"  MAE (same-day only):      {r.get('mae',0.0):.3f}\n\n")
    #     ro = results['OVERALL']
    #     f.write("==== OVERALL ====\n")
    #     f.write(f"Compared:                 {ro['n_compared']}\n")
    #     f.write(f"Accurate (same-day):      {ro['n_within_same']}\n")
    #     f.write(f"Accurate (±1-day swayed): {ro['n_within_swayed']}\n")
    #     f.write(f"Accurate (total):         {ro['n_within']}\n")
    #     f.write(f"Accuracy:                 {ro['accuracy_pct']:.2f}%\n")
    #     f.write(f"Of accurate, swayed:      {ro['swayed_pct_of_accurate']:.2f}%\n")
    #     f.write(f"MAE (same-day only):      {ro['mae']:.3f}\n")

    # # Save mismatches (neither same-day nor ±1-day within margin)
    # if mismatches_rows:
    #     mismatches_df = pd.concat(mismatches_rows, ignore_index=True)
    #     mm_path = os.path.join(output_folder_path, f"validation_mismatches_station_{station}.csv")
    #     mismatches_df.to_csv(mm_path, index=False)

    # print(f"[INFO] Wrote validation report: {report_path}")

    # # -------- plotting (dots = merged_df confirmed; band = INERA ± margin) --------
    # color_map = {
    #     'Max_Temperature': {'line': 'red',    'dots': 'red',    'label': 'Max'},
    #     'Avg_Temperature': {'line': 'orange', 'dots':'orange', 'label': 'Avg'},
    #     'Min_Temperature': {'line': 'blue',   'dots': 'blue',   'label': 'Min'},
    #     # 'Precipitation' intentionally not plotted
    # }

    # # Exclude precipitation from plotting (still counted in validation above)
    # plot_vars = [v for v in variables if v != 'Precipitation']

    # # Build plotting frames safely from originals
    # left_plot  = merged_df_pre_extra[['Year','Month','Day'] + [v for v in plot_vars if v in merged_df_pre_extra.columns]].copy()
    # right_plot = extra_df[['Year','Month','Day'] + [v for v in plot_vars if v in extra_df.columns]].copy()

    # left_plot['Date']  = pd.to_datetime(left_plot[['Year','Month','Day']], errors='coerce')
    # right_plot['Date'] = pd.to_datetime(right_plot[['Year','Month','Day']], errors='coerce')

    # left_plot  = left_plot[['Date'] + [v for v in plot_vars if v in left_plot.columns]]
    # right_plot = right_plot[['Date'] + [v for v in plot_vars if v in right_plot.columns]]

    # # numeric
    # for v in plot_vars:
    #     if v in left_plot.columns:  left_plot[v]  = pd.to_numeric(left_plot[v],  errors='coerce')
    #     if v in right_plot.columns: right_plot[v] = pd.to_numeric(right_plot[v], errors='coerce')

    # fig, ax = plt.subplots(figsize=(12, 7))
    # ax.set_title(f"Daily values at station {station} (band = INERA ± margin)")

    # xmins, xmaxs = [], []

    # for v in plot_vars:
    #     if v not in left_plot.columns or v not in right_plot.columns:
    #         continue

    #     cfg = color_map.get(v, {'line':'#666', 'dots':'#333', 'label':v})

    #     lv = left_plot[['Date', v]].dropna().sort_values('Date')
    #     rv = right_plot[['Date', v]].dropna().sort_values('Date')
    #     if lv.empty or rv.empty:
    #         continue

    #     # overlap window
    #     dmin = max(lv['Date'].min(), rv['Date'].min())
    #     dmax = min(lv['Date'].max(), rv['Date'].max())
    #     if pd.isna(dmin) or pd.isna(dmax) or dmin >= dmax:
    #         continue

    #     lvw = lv[(lv['Date'] >= dmin) & (lv['Date'] <= dmax)]
    #     rvw = rv[(rv['Date'] >= dmin) & (rv['Date'] <= dmax)]
    #     if lvw.empty or rvw.empty:
    #         continue

    #     # INERA band
    #     ax.fill_between(
    #         rvw['Date'], rvw[v] - uncertainty_margin, rvw[v] + uncertainty_margin,
    #         alpha=0.20, color=cfg['line'], label=f"{cfg['label']} (INERA margin)"
    #     )
    #     # Confirmed dots
    #     ax.scatter(
    #         lvw['Date'], lvw[v], s=22, color=cfg['dots'], alpha=0.9,
    #         label=f"{cfg['label']} (Confirmed)"
    #     )

    #     xmins.append(dmin); xmaxs.append(dmax)

    # # apply union of per-var windows as x-limits (or compute a single global overlap if you prefer)
    # if xmins and xmaxs:
    #     ax.set_xlim(min(xmins), max(xmaxs))

    # ax.set_xlabel("Date")
    # ax.set_ylabel("Temperature (°C)")
    # txt = (f"Accuracy (same-day and swayed ±1-day): {overall_acc:.1f}%\n"
    #     f"% Swayed (±1-day): {overall_swayed_pct:.1f}%\n"
    #     f"MAE (same-day): {overall_mae:.2f}")
    # ax.text(0.98, 0.04, txt, transform=ax.transAxes, ha='right', va='bottom',
    #         bbox=dict(boxstyle="round,pad=0.4", facecolor="#ffbf69", edgecolor="#d99a00", alpha=0.9))

    # plot_path = os.path.join(output_folder_path, f"validation_plot_station_{station}.png")
    # fig.tight_layout()
    # fig.savefig(plot_path, dpi=200)
    # plt.close(fig)

    results = {}
    overall_abs_errs = []  # temperature-only overall
    overall_compared = overall_within_same = overall_within_swayed = 0

    # split variables into temps vs precipitation (single var expected)
    precip_var = None
    temp_vars = []
    for v in variables:
        if v.lower().startswith('precip'):
            precip_var = v
        else:
            temp_vars.append(v)

    # For ±1 day lookup, build fast dictionaries per variable: {date -> value}
    right_maps = {
        v: right[['Date', v]].dropna().set_index('Date')[v].to_dict()
        for v in variables
    }
    
    mismatches_rows = []
    eps = 0.01  # to cushion float quirks

    # helper to compute metrics for a single variable (temps or precip)
    def _compute_one_var(var: str):
        lg = f"{var}_green"
        re = f"{var}_extra"

        # Left (confirmed) rows for this var
        left_confirmed = left[['Date','Year','Month','Day', var]].dropna(subset=[var]).copy()
        left_confirmed = left_confirmed.rename(columns={var: lg})

        # Map Date -> INERA same-day
        right_same_map = right_maps[var]  # {date: value}

        n_compared = n_within_same = n_within_swayed = 0
        abs_errs_same_day = []

        for _, row in left_confirmed.iterrows():
            d = row['Date']
            g = row[lg]
            if pd.isna(d) or pd.isna(g):
                continue

            r_same = right_same_map.get(d)
            matched_same = matched_sway = False

            if r_same is None:
                # no same-day INERA -> not comparable
                continue

            # comparable
            n_compared += 1
            diff = abs(g - r_same)
            abs_errs_same_day.append(diff)

            if diff <= (uncertainty_margin + eps):
                matched_same = True
                n_within_same += 1
            else:
                if allow_one_day_sway:
                    prev_d = d - pd.Timedelta(days=1)
                    next_d = d + pd.Timedelta(days=1)
                    r_prev = right_same_map.get(prev_d)
                    r_next = right_same_map.get(next_d)
                    if (r_prev is not None and abs(g - r_prev) <= (uncertainty_margin + eps)) or \
                       (r_next is not None and abs(g - r_next) <= (uncertainty_margin + eps)):
                        matched_sway = True
                        n_within_swayed += 1

            # log mismatches (comparable but neither same-day nor swayed)
            if (not matched_same) and (not matched_sway):
                r_prev = right_same_map.get(d - pd.Timedelta(days=1))
                r_next = right_same_map.get(d + pd.Timedelta(days=1))
                rec = {
                    'Year': row['Year'],
                    'Month': row['Month'],
                    'Day': row['Day'],
                    'Variable': var,
                    lg: g,
                    re: r_same,
                    'INERA_prev': r_prev if r_prev is not None else np.nan,
                    'INERA_next': r_next if r_next is not None else np.nan,
                    'AbsDiff_same': diff,
                }
                mismatches_rows.append(pd.DataFrame([rec]))

        n_within = n_within_same + n_within_swayed
        acc_pct = (n_within / n_compared * 100.0) if n_compared else 0.0
        swayed_pct = ((n_within_swayed / n_within) * 100.0) if n_within else 0.0
        mae = float(np.mean(abs_errs_same_day)) if abs_errs_same_day else 0.0

        return dict(
            n_compared=int(n_compared),
            n_within_same=int(n_within_same),
            n_within_swayed=int(n_within_swayed),
            n_within=int(n_within),
            accuracy_pct=acc_pct,
            swayed_pct_of_accurate=swayed_pct,
            mae=mae
        ), abs_errs_same_day

    # -------- temperature loop (Max/Min/Avg only) --------
    for var in temp_vars:
        r, abs_errs = _compute_one_var(var)
        results[var] = r

        overall_compared      += r['n_compared']
        overall_within_same   += r['n_within_same']
        overall_within_swayed += r['n_within_swayed']
        overall_abs_errs.extend(abs_errs)

    overall_within = overall_within_same + overall_within_swayed
    overall_mae = float(np.mean(overall_abs_errs)) if overall_abs_errs else 0.0
    overall_acc = (overall_within / overall_compared * 100.0) if overall_compared else 0.0
    overall_swayed_pct = ((overall_within_swayed / overall_within) * 100.0) if overall_within else 0.0

    results['OVERALL_TEMPERATURES'] = dict(
        n_compared=int(overall_compared),
        n_within_same=int(overall_within_same),
        n_within_swayed=int(overall_within_swayed),
        n_within=int(overall_within),
        accuracy_pct=overall_acc,
        swayed_pct_of_accurate=overall_swayed_pct,
        mae=overall_mae
    )

    # -------- precipitation loop (separate) --------
    if precip_var is not None:
        rp, _ = _compute_one_var(precip_var)
        results[precip_var] = rp
        results['OVERALL_PRECIPITATION'] = rp  # same numbers; single-var overall

    # -------------------- REPORT --------------------
    os.makedirs(output_folder_path, exist_ok=True)
    report_path = os.path.join(output_folder_path, f"validation_report_station_{station}.txt")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"Validation report (confirmed greens vs INERA extra)\n")
        f.write(f"Station: {station}\n")
        f.write(f"Uncertainty margin: ±{uncertainty_margin}\n")
        f.write(f"One-day sway allowed: {allow_one_day_sway}\n")
        f.write(f"Temperature variables compared: {', '.join(temp_vars) if temp_vars else '(none)'}\n")
        if precip_var is not None:
            f.write(f"Precipitation variable handled separately: {precip_var}\n")
        f.write("\n")

        # per-temperature variable
        for var in temp_vars:
            r = results.get(var, {})
            f.write(f"[{var}]\n")
            f.write(f"  Compared:                 {r.get('n_compared',0)}\n")
            f.write(f"  Accurate (same-day):      {r.get('n_within_same',0)}\n")
            f.write(f"  Accurate (±1-day swayed): {r.get('n_within_swayed',0)}\n")
            f.write(f"  Accurate (total):         {r.get('n_within',0)}\n")
            f.write(f"  Accuracy:                 {r.get('accuracy_pct',0.0):.2f}%\n")
            f.write(f"  % of accurate, swayed:    {r.get('swayed_pct_of_accurate',0.0):.2f}%\n")
            f.write(f"  MAE (same-day only):      {r.get('mae',0.0):.3f}\n\n")

        # temperature overall
        ro = results['OVERALL_TEMPERATURES']
        f.write("==== OVERALL TEMPERATURES ====\n")
        f.write(f"Compared:                 {ro['n_compared']}\n")
        f.write(f"Accurate (same-day):      {ro['n_within_same']}\n")
        f.write(f"Accurate (±1-day swayed): {ro['n_within_swayed']}\n")
        f.write(f"Accurate (total):         {ro['n_within']}\n")
        f.write(f"Accuracy:                 {ro['accuracy_pct']:.2f}%\n")
        f.write(f"Of accurate, swayed:      {ro['swayed_pct_of_accurate']:.2f}%\n")
        f.write(f"MAE (same-day only):      {ro['mae']:.3f}\n\n")

        # precipitation (separate section)
        if precip_var is not None:
            rp = results[precip_var]
            f.write(f"[{precip_var}]\n")
            f.write(f"  Compared:                 {rp.get('n_compared',0)}\n")
            f.write(f"  Accurate (same-day):      {rp.get('n_within_same',0)}\n")
            f.write(f"  Accurate (±1-day swayed): {rp.get('n_within_swayed',0)}\n")
            f.write(f"  Accurate (total):         {rp.get('n_within',0)}\n")
            f.write(f"  Accuracy:                 {rp.get('accuracy_pct',0.0):.2f}%\n")
            f.write(f"  % of accurate, swayed:    {rp.get('swayed_pct_of_accurate',0.0):.2f}%\n")
            f.write(f"  MAE (same-day only):      {rp.get('mae',0.0):.3f}\n\n")

            f.write("==== OVERALL PRECIPITATION ====\n")
            f.write(f"Compared:                 {rp.get('n_compared',0)}\n")
            f.write(f"Accurate (same-day):      {rp.get('n_within_same',0)}\n")
            f.write(f"Accurate (±1-day swayed): {rp.get('n_within_swayed',0)}\n")
            f.write(f"Accurate (total):         {rp.get('n_within',0)}\n")
            f.write(f"Accuracy:                 {rp.get('accuracy_pct',0.0):.2f}%\n")
            f.write(f"Of accurate, swayed:      {rp.get('swayed_pct_of_accurate',0.0):.2f}%\n")
            f.write(f"MAE (same-day only):      {rp.get('mae',0.0):.3f}\n")

    # Save mismatches (neither same-day nor ±1-day within margin)
    if mismatches_rows:
        mismatches_df = pd.concat(mismatches_rows, ignore_index=True)
        mm_path = os.path.join(output_folder_path, f"validation_mismatches_station_{station}.csv")
        mismatches_df.to_csv(mm_path, index=False)

    print(f"[INFO] Wrote validation report: {report_path}")

    # -------- plotting (temps only; precipitation intentionally excluded) --------
    color_map = {
        'Max_Temperature': {'line': 'red',    'dots': 'red',    'label': 'Max'},
        'Avg_Temperature': {'line': 'orange', 'dots':'orange',  'label': 'Avg'},
        'Min_Temperature': {'line': 'blue',   'dots': 'blue',   'label': 'Min'},
    }
    plot_vars = [v for v in temp_vars]  # temps only

    left_plot  = merged_df_pre_extra[['Year','Month','Day'] + [v for v in plot_vars if v in merged_df_pre_extra.columns]].copy()
    right_plot = extra_df[['Year','Month','Day'] + [v for v in plot_vars if v in extra_df.columns]].copy()

    left_plot['Date']  = pd.to_datetime(left_plot[['Year','Month','Day']], errors='coerce')
    right_plot['Date'] = pd.to_datetime(right_plot[['Year','Month','Day']], errors='coerce')

    left_plot  = left_plot[['Date'] + [v for v in plot_vars if v in left_plot.columns]]
    right_plot = right_plot[['Date'] + [v for v in plot_vars if v in right_plot.columns]]

    for v in plot_vars:
        if v in left_plot.columns:  left_plot[v]  = pd.to_numeric(left_plot[v],  errors='coerce')
        if v in right_plot.columns: right_plot[v] = pd.to_numeric(right_plot[v], errors='coerce')

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_title(f"Daily values at station {station} (band = INERA ± margin)")

    xmins, xmaxs = [], []
    for v in plot_vars:
        if v not in left_plot.columns or v not in right_plot.columns:
            continue

        cfg = color_map.get(v, {'line':'#666', 'dots':'#333', 'label':v})

        lv = left_plot[['Date', v]].dropna().sort_values('Date')
        rv = right_plot[['Date', v]].dropna().sort_values('Date')
        if lv.empty or rv.empty:
            continue

        dmin = max(lv['Date'].min(), rv['Date'].min())
        dmax = min(lv['Date'].max(), rv['Date'].max())
        if pd.isna(dmin) or pd.isna(dmax) or dmin >= dmax:
            continue

        lvw = lv[(lv['Date'] >= dmin) & (lv['Date'] <= dmax)]
        rvw = rv[(rv['Date'] >= dmin) & (rv['Date'] <= dmax)]
        if lvw.empty or rvw.empty:
            continue

        # INERA band
        # ax.fill_between(
        #     rvw['Date'], rvw[v] - uncertainty_margin, rvw[v] + uncertainty_margin,
        #     alpha=0.20, color=cfg['line'], label=f"{cfg['label']} (INERA margin)"
        # )
        # Drop rows where variable or date is missing
        rvw_valid = rvw[['Date', v]].dropna(subset=[v])

        # Split into continuous segments where the gap between dates > threshold (e.g., 10 days)
        gap_threshold = pd.Timedelta(days=10)
        segments = []
        start_idx = 0
        for i in range(1, len(rvw_valid)):
            if rvw_valid['Date'].iloc[i] - rvw_valid['Date'].iloc[i-1] > gap_threshold:
                segments.append(rvw_valid.iloc[start_idx:i])
                start_idx = i
        segments.append(rvw_valid.iloc[start_idx:])  # last segment

        # Now fill_between only for each continuous segment
        for seg in segments:
            ax.fill_between(
                seg['Date'],
                seg[v] - uncertainty_margin,
                seg[v] + uncertainty_margin,
                alpha=0.20, color=cfg['line'], label=f"{cfg['label']} (INERA margin)"
            )


        # Confirmed transcribed data (as dots)
        ax.scatter(
            lvw['Date'], lvw[v], s=15, color=cfg['dots'], alpha=0.9,
            label=f"{cfg['label']} (Confirmed)"
        )

        xmins.append(dmin); xmaxs.append(dmax)

    if xmins and xmaxs:
        ax.set_xlim(min(xmins), max(xmaxs))

    ax.set_xlabel("Date")
    ax.set_ylabel("Temperature (°C)")

    ro_temp = results['OVERALL_TEMPERATURES']
    txt = (f"Accuracy (same-day & ±1-day): {ro_temp['accuracy_pct']:.1f}%\n"
           f"% Swayed (±1-day): {ro_temp['swayed_pct_of_accurate']:.1f}%\n"
           f"MAE (same-day): {ro_temp['mae']:.2f}")
    ax.text(0.98, 0.04, txt, transform=ax.transAxes, ha='right', va='bottom',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#ffbf69', edgecolor='#d99a00', alpha=0.9))

    plot_path = os.path.join(output_folder_path, f"validation_plot_temperatures_station_{station}.png")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)


    # -------- precipitation figure (INERA = bars, merged = dots) --------
    precip_var = "Precipitation"
    if (precip_var in merged_df_pre_extra.columns) and (precip_var in extra_df.columns):

        lp = merged_df_pre_extra[['Year','Month','Day', precip_var]].copy()
        rp = extra_df[['Year','Month','Day', precip_var]].copy()

        # Build dates & coerce to numeric
        lp['Date'] = pd.to_datetime(lp[['Year','Month','Day']], errors='coerce')
        rp['Date'] = pd.to_datetime(rp[['Year','Month','Day']], errors='coerce')
        lp = lp[['Date', precip_var]].dropna(subset=['Date'])
        rp = rp[['Date', precip_var]].dropna(subset=['Date'])

        lp[precip_var] = pd.to_numeric(lp[precip_var], errors='coerce')
        rp[precip_var] = pd.to_numeric(rp[precip_var], errors='coerce')
        lp = lp.dropna(subset=[precip_var]).sort_values('Date')
        rp = rp.dropna(subset=[precip_var]).sort_values('Date')

        if not lp.empty and not rp.empty:
            # Overlap
            dmin = max(lp['Date'].min(), rp['Date'].min())
            dmax = min(lp['Date'].max(), rp['Date'].max())
            if pd.notna(dmin) and pd.notna(dmax) and dmin < dmax:
                lpw = lp[(lp['Date'] >= dmin) & (lp['Date'] <= dmax)]
                rpw = rp[(rp['Date'] >= dmin) & (rp['Date'] <= dmax)]

                if not lpw.empty and not rpw.empty:
    
                    fig2, ax2 = plt.subplots(figsize=(12, 6.5))
                    ax2.set_title(f"Daily precipitation at station {station}\n(Manually transcribed by INERA bars vs Automatically Transcribed dots)")

                    # INERA as bars — width ~ 1 day on a date axis
                    x_num = mdates.date2num(rpw['Date'])
                    ax2.bar(x_num, rpw[precip_var], width=0.85, align='center',
                            alpha=0.35, color='b', edgecolor='none', label="INERA (bar)")
                    ax2.xaxis_date()

                    # Confirmed transcribed (dots)
                    ax2.scatter(lpw['Date'], lpw[precip_var], color='m', s=12, alpha=0.9,
                                label="Confirmed (dots)")

                    ax2.set_xlim(dmin, dmax)
                    ax2.set_xlabel("Date")
                    ax2.set_ylabel("Precipitation (mm/day)")
                    ax2.legend(loc='upper left')

                    # (optional) summary box if you computed precip metrics
                    if 'OVERALL_PRECIPITATION' in results:
                        ro_prec = results['OVERALL_PRECIPITATION']
                        txt = (f"Accuracy (same-day & ±1-day): {ro_prec['accuracy_pct']:.1f}%\n"
                                f"% Swayed (±1-day): {ro_prec['swayed_pct_of_accurate']:.1f}%\n"
                                f"MAE (same-day): {ro_prec['mae']:.2f} mm")
                        ax2.text(0.98, 0.04, txt, transform=ax2.transAxes, ha='right', va='bottom',
                                bbox=dict(boxstyle='round,pad=0.4', facecolor='#ffbf69',
                                        edgecolor='#d99a00', alpha=0.9))

                    plot_path2 = os.path.join(output_folder_path, f"validation_bar_plot_precipitation_station_{station}.png")
                    fig2.tight_layout()
                    fig2.savefig(plot_path2, dpi=200)
                    plt.close(fig2)


    # # ---------- SAME-DAY 1:1 SCATTER: INERA (x) vs Confirmed (y) ----------
    # # We'll only use same-day comparable pairs 
    # scatter_vars = [v for v in ['Max_Temperature','Avg_Temperature','Min_Temperature'] if v in variables]

    # reg_stats = {}  # to optionally append to the text report

    # if scatter_vars:
    #     fig_sc, axes = plt.subplots(1, len(scatter_vars), figsize=(4.6*len(scatter_vars), 4.2), constrained_layout=True)
    #     if len(scatter_vars) == 1:
    #         axes = [axes]

    #     for ax, v in zip(axes, scatter_vars):
    #         lg = f"{v}_green"    # y
    #         re = f"{v}_extra"    # x
    #         if lg not in comp.columns or re not in comp.columns:
    #             ax.axis('off'); continue

    #         pairs = comp[[re, lg]].apply(pd.to_numeric, errors='coerce').dropna()
    #         n = len(pairs)
    #         if n < 3:
    #             ax.text(0.5, 0.5, "Insufficient pairs", ha="center", va="center", transform=ax.transAxes)
    #             ax.set_axis_off()
    #             reg_stats[v] = dict(n=n, slope=np.nan, intercept=np.nan, r2=np.nan, mae=np.nan, rmse=np.nan)
    #             continue

    #         x = pairs[re].values
    #         y = pairs[lg].values

    #         # OLS fit: y = a + b x
    #         b, a = np.polyfit(x, y, 1)                 # slope, intercept
    #         yhat = a + b * x
    #         sse = np.sum((y - yhat)**2)
    #         sst = np.sum((y - y.mean())**2)
    #         r2  = 1 - sse/sst if sst > 0 else np.nan

    #         mae  = float(np.mean(np.abs(y - x)))       # direct agreement metric (y vs x)
    #         rmse = float(np.sqrt(np.mean((y - x)**2))) # optional alternative

    #         reg_stats[v] = dict(n=n, slope=b, intercept=a, r2=r2, mae=mae, rmse=rmse)

    #         # Plot points
    #         cfg = color_map.get(v, {'dots':'#333', 'label': v})
    #         ax.scatter(x, y, s=12, alpha=0.75, color=cfg['dots'])

    #         # 1:1 line
    #         xmin, xmax = np.nanmin(x), np.nanmax(x)
    #         span = xmax - xmin if np.isfinite(xmax - xmin) else 1.0
    #         xs = np.linspace(xmin - 0.02*span, xmax + 0.02*span, 100)
    #         ax.plot(xs, xs, ls='--', lw=1.0, color='#666', label='1:1')

    #         # OLS line
    #         ax.plot(xs, a + b*xs, lw=1.6, color=cfg['dots'], label=f"OLS: y = {a:.2f} + {b:.2f}x")

    #         ax.set_title(cfg.get('label', v))
    #         ax.set_xlabel("INERA (extra)")
    #         ax.set_ylabel("Confirmed (transcribed)")

    #         # Metrics box (R² + MAE shown; comment/uncomment RMSE line if desired)
    #         ax.text(0.98, 0.02,
    #                 f"R² = {r2:.3f}\nMAE = {mae:.2f}\nRMSE = {rmse:.2f}",
    #                 transform=ax.transAxes, ha='right', va='bottom',
    #                 bbox=dict(boxstyle="round,pad=0.35", facecolor="#ffbf69", edgecolor="#d99a00", alpha=0.9))

    #         # Equal-ish aspect so departures from 1:1 are visually honest
    #         try:
    #             ax.set_aspect('equal', adjustable='datalim')
    #         except Exception:
    #             pass

    #     # De-duped legend (optional)
    #     handles, labels = axes[0].get_legend_handles_labels()
    #     if handles:
    #         uniq = dict(zip(labels, handles))
    #         axes[0].legend(uniq.values(), uniq.keys(), frameon=False, loc='upper left')

    #     sc_path = os.path.join(output_folder_path, f"validation_scatter_station_{station}.png")
    #     fig_sc.suptitle(f"Same-day 1:1: INERA vs Confirmed — Station {station}")
    #     fig_sc.savefig(sc_path, dpi=220)
    #     plt.close(fig_sc)
    

    # ---------- PRECIPITATION: SAME-DAY 1:1 SCATTER (single panel) ----------
    reg_stats_precip = None  # to optionally append to the text report
    if 'Precipitation' in variables:
        pv = 'Precipitation'
        lg = f"{pv}_green"   # y: confirmed
        re = f"{pv}_extra"   # x: INERA

        if (re in comp.columns) and (lg in comp.columns):
            pairs_p = comp[[re, lg]].apply(pd.to_numeric, errors='coerce').dropna()

            # keep only physically-sensible range; you can relax/remove if needed
            pairs_p = pairs_p[(pairs_p[re] >= 0) & (pairs_p[lg] >= 0)]

            n_all = len(pairs_p)
            if n_all >= 3:
                x = pairs_p[re].values
                y = pairs_p[lg].values

                # OLS fit on ALL same-day pairs
                b_all, a_all = np.polyfit(x, y, 1)     # slope, intercept
                yhat_all = a_all + b_all * x
                sse_all = np.sum((y - yhat_all)**2)
                sst_all = np.sum((y - y.mean())**2)
                r2_all  = 1 - sse_all/sst_all if sst_all > 0 else np.nan

                mae_all  = float(np.mean(np.abs(y - x)))
                rmse_all = float(np.sqrt(np.mean((y - x)**2)))

                # Optional: compute stats on "wet days" only (at least one > 0)
                wet_mask = (x > 0) | (y > 0)
                n_wet = int(np.sum(wet_mask))
                if n_wet >= 3:
                    xw, yw = x[wet_mask], y[wet_mask]
                    b_w, a_w = np.polyfit(xw, yw, 1)
                    yhat_w = a_w + b_w * xw
                    sse_w = np.sum((yw - yhat_w)**2)
                    sst_w = np.sum((yw - yw.mean())**2)
                    r2_w  = 1 - sse_w/sst_w if sst_w > 0 else np.nan
                    mae_w  = float(np.mean(np.abs(yw - xw)))
                    rmse_w = float(np.sqrt(np.mean((yw - xw)**2)))
                else:
                    b_w = a_w = r2_w = mae_w = rmse_w = np.nan

                reg_stats_precip = dict(
                    n_all=n_all, slope_all=b_all, intercept_all=a_all, r2_all=r2_all,
                    mae_all=mae_all, rmse_all=rmse_all,
                    n_wet=n_wet, slope_wet=b_w, intercept_wet=a_w, r2_wet=r2_w,
                    mae_wet=mae_w, rmse_wet=rmse_w
                )

                # ---- plot (single panel) ----
                figp, axp = plt.subplots(1, 1, figsize=(5.2, 4.6), constrained_layout=True)
                axp.scatter(x, y, s=10, alpha=0.75)  # default color

                # 1:1 line
                xmin, xmax = np.nanmin(x), np.nanmax(x)
                span = xmax - xmin if np.isfinite(xmax - xmin) else 1.0
                xs = np.linspace(xmin - 0.02*span, xmax + 0.02*span, 100)
                axp.plot(xs, xs, ls='--', lw=1.0, color='#666', label='1:1')

                # # OLS (all pairs)
                # axp.plot(xs, a_all + b_all*xs, lw=1.6, label=f"OLS (all): y = {a_all:.2f} + {b_all:.2f}x")

                # # Optional: OLS (wet days) line if available
                # if n_wet >= 3 and np.isfinite(b_w) and np.isfinite(a_w):
                #     axp.plot(xs, a_w + b_w*xs, lw=1.2, linestyle=':', label="OLS (wet days)")

                axp.set_title("Precipitation")
                axp.set_xlabel("Manually transcribed (INERA) [mm]")
                axp.set_ylabel("Automatically transcribed [mm]")

                # Metrics box (show ALL-pairs by default)
                axp.text(0.98, 0.02,
                         f"All pairs (n={n_all})\n"
                         f"R² = {r2_all:.3f}\nMAE = {mae_all:.2f}",
                         transform=axp.transAxes, ha='right', va='bottom',
                         bbox=dict(boxstyle="round,pad=0.35", facecolor="#ffbf69", edgecolor="#d99a00", alpha=0.9))

                # Equal-ish aspect for honest departures
                try:
                    axp.set_aspect('equal', adjustable='datalim')
                except Exception:
                    pass

                axp.legend(frameon=False, loc='upper left')

                scp_path = os.path.join(output_folder_path, f"validation_scatter_precip_station_{station}.png")
                figp.suptitle(f"Same-day 1:1: INERA vs Confirmed — Precipitation — Station {station}")
                figp.savefig(scp_path, dpi=220)
                plt.close(figp)

                # if reg_stats_precip is not None:
                #     rs = reg_stats_precip
                #     f.write("---- PRECIPITATION 1:1 REGRESSION (same-day) ----\n")
                #     f.write(f"All pairs: n={rs['n_all']}, slope={rs['slope_all']:.3f}, intercept={rs['intercept_all']:.3f}, "
                #             f"R²={rs['r2_all']:.3f}, MAE={rs['mae_all']:.3f}, RMSE={rs['rmse_all']:.3f}\n")
                #     f.write(f"Wet days (x>0 or y>0): n={rs['n_wet']}, slope={rs['slope_wet']:.3f}, intercept={rs['intercept_wet']:.3f}, "
                #             f"R²={rs['r2_wet']:.3f}, MAE={rs['mae_wet']:.3f}, RMSE={rs['rmse_wet']:.3f}\n\n")


            else:
                # not enough pairs — still produce an empty hint figure (optional)
                figp, axp = plt.subplots(1, 1, figsize=(5.2, 4.6), constrained_layout=True)
                axp.text(0.5, 0.5, "Insufficient pairs", ha="center", va="center", transform=axp.transAxes)
                axp.set_axis_off()
                scp_path = os.path.join(output_folder_path, f"validation_scatter_precip_station_{station}.png")
                figp.suptitle(f"Same-day 1:1: INERA vs Confirmed — Precipitation — Station {station}")
                figp.savefig(scp_path, dpi=220)
                plt.close(figp)

            


    return results




# Function to update training data with QA/QC cleaned transcribed and integrated data files
def _day_to_excel_row(day: int) -> int | None:
    # Your sheet layout: 1..46 with specific rows skipped
    SKIP = {1,2,3,9,10,16,17,23,24,30,31,37,38,45,46}  #Original rows with headers, and pentad totals and averages 
    valid_rows = [r for r in range(1, 47) if r not in SKIP]  # length = 31
    if pd.isna(day):
        return None
    day = int(day)
    if 1 <= day <= len(valid_rows):
        return valid_rows[day-1]
    return None


def to_label_no_round(v, decimal_places):
    if pd.isna(v):
        return None
    s = str(v)
    
    if '.' in s:
        whole, frac = s.split('.', 1)
    else:
        whole, frac = s, ''
    # pad/truncate to exactly `decimal_places`
    frac = (frac + '0' * decimal_places)[:decimal_places]
    out = whole + frac
    # if your OCR whitelist is digits-only, drop the minus:
    # out = out.lstrip('-')
    return out


def data_formatting(input_folder_path, output_folder_path,transient_transcription_output_folder_path, metadata_file_path, formatted_already_digitized_data_dir, station, date_column,
                    header_rows, multi_day_totals, multi_day_averages, excluded_rows,
                    additional_excluded_rows, final_totals_rows, uncertainty_margin, max_temperature_threshold, min_temperature_threshold, decimal_places):

    # Define your manually assigned column indices (based on Excel structure)
    max_temp_column_idx = 4   # 'D'
    min_temp_column_idx = 5   # 'E'
    avg_temp_column_idx = 6   # 'F'
    precip_column_idx   = 11  # 'K'
    dry06_column_idx    = 12  # 'L'
    wet06_column_idx    = 13  # 'M'
    dry15_column_idx    = 17  # 'Q'
    wet15_column_idx    = 18  # 'R'
    dry18_column_idx    = 22  # 'V'
    wet18_column_idx    = 23  # 'W'

    column_metadata = {
    "Max_Temperature": {"col": max_temp_column_idx, "vbl": "Tx", "hour": 6, "units": "C", "stat": "maximum"},
    "Min_Temperature": {"col": min_temp_column_idx, "vbl": "Tn", "hour": 6, "units": "C", "stat": "minimum"},
    "Avg_Temperature": {"col": avg_temp_column_idx, "vbl": "Ta", "hour": 6, "units": "C", "stat": "mean"},
    "Precipitation":   {"col": precip_column_idx,    "vbl": "rr", "hour": 6, "units": "mm", "stat": "sum"},
    "Dry_bulb_temp_06h00":  {"col": dry06_column_idx,     "vbl": "ta", "hour": 6, "units": "C", "stat": "point"},
    "Dry_bulb_temp_15h00":  {"col": dry15_column_idx,     "vbl": "ta", "hour": 15, "units": "C", "stat": "point"},
    "Dry_bulb_temp_18h00":  {"col": dry18_column_idx,     "vbl": "ta", "hour": 18, "units": "C", "stat": "point"},
    "Wet_bulb_temp_06h00":  {"col": wet06_column_idx,     "vbl": "tb", "hour": 6, "units": "C", "stat": "point"},
    "Wet_bulb_temp_15h00":  {"col": wet15_column_idx,     "vbl": "tb", "hour": 15, "units": "C", "stat": "point"},
    "Wet_bulb_temp_18h00":  {"col": wet18_column_idx,     "vbl": "tb", "hour": 18, "units": "C", "stat": "point"},
        }   ## Check https://datarescue.climate.copernicus.eu/variablenames for other variable names


    # Load station metadata
    station_metadata = load_station_metadata(metadata_file_path)
    station = str(station)
    station_metadata['ID'] = station_metadata['ID'].astype(str).str.strip().str.zfill(3)

    # Filter and extract station info
    station_info_df = station_metadata[station_metadata['ID'] == station]
    if station_info_df.empty:
        raise ValueError(f"No metadata found for station ID {station}")

    station_info = station_info_df.iloc[0]  # This is a Series, used in SEF headers
    station_name = station_info['name']  # Used for plot titles

    # Adjust excluded rows
    if multi_day_totals and not multi_day_averages:
        pass
    elif multi_day_totals and multi_day_averages:
        excluded_rows += additional_excluded_rows
    elif not multi_day_totals:
        excluded_rows = final_totals_rows

    # Convert column letter (e.g. 'B') to column index (1-based)
    date_column_idx = ord(date_column.upper()) - ord('A') + 1

    # Dictionary to store data for each variable
    data_by_variable = {var: [] for var in column_metadata}

    # # Loop through Excel files
    # green_cell_counter = {var: 0 for var in column_metadata} # Count all the confirmed transcibed values by MeteoSaver

    for filename in os.listdir(input_folder_path):
        if filename.endswith(".xlsx"):
            year, month = extract_date_from_filename(filename)
            if year and month:
                file_path = os.path.join(input_folder_path, filename)
                wb = openpyxl.load_workbook(file_path)
                ws = wb.active

                for row_num in range(header_rows + 1, ws.max_row + 1):
                    if row_num in excluded_rows:
                        continue
                    
                    day_cell = ws.cell(row=row_num, column=date_column_idx)
                    if not day_cell.value:
                        continue
                    day = int(day_cell.value)

                    for var_name, meta in column_metadata.items():
                        col = meta["col"]
                        cell = ws.cell(row=row_num, column=col)
                        if is_highlighted_green(cell, 'FF6DCD57'):
                            # green_cell_counter[var_name] += 1
                            val = cell.value
                        else:
                            val = 'NaN'
                        data_by_variable[var_name].append([year, month, day, val])

    # Create merged DataFrame from collected data
    merged_df = pd.DataFrame()
    for key in data_by_variable:
        df_key = pd.DataFrame(data_by_variable[key], columns=["Year", "Month", "Day", key])
        if merged_df.empty:
            merged_df = df_key
        else:
            merged_df = pd.merge(merged_df, df_key, on=["Year", "Month", "Day"], how="outer")

    # Create full date range to ensure all days are present
    years_months = merged_df[["Year", "Month"]].drop_duplicates()
    full_dates = []
    for _, row in years_months.iterrows():
        y, m = row["Year"], row["Month"]
        for d in range(1, pd.Period(f'{y}-{m}').days_in_month + 1):
            full_dates.append([y, m, d])
    complete_df = pd.DataFrame(full_dates, columns=["Year", "Month", "Day"])
    merged_df = pd.merge(complete_df, merged_df, on=["Year", "Month", "Day"], how="left")
    merged_df = merged_df.sort_values(["Year", "Month", "Day"])

    # Convert values to numeric
    for col in merged_df.columns:
        if col not in ["Year", "Month", "Day"]:
            merged_df[col] = pd.to_numeric(merged_df[col], errors='coerce')

    # Detect outliers for temperature variables only (not precipitation or dry/wet bulb temperatures) in automatically transcribed data
    temp_vars = ["Max_Temperature", "Min_Temperature", "Avg_Temperature", "Dry_bulb_temp_06h00", "Dry_bulb_temp_15h00", "Dry_bulb_temp_18h00", "Wet_bulb_temp_06h00", "Wet_bulb_temp_15h00", "Wet_bulb_temp_18h00"]
    for column in temp_vars:
        if column not in merged_df.columns:
            continue
        
        # First, remove extreme physically implausible values using the set maximum and minimum thresholds for the region
        merged_df.loc[(merged_df[column] > max_temperature_threshold) | (merged_df[column] < min_temperature_threshold), column] = np.nan

        std = merged_df[column].std()
        mean = merged_df[column].mean()
        merged_df[f"{column}_Flag"] = ""

        
        if column in ["Max_Temperature", "Min_Temperature", "Avg_Temperature"]:
            # # Condition 1: value > 2 standard deviations
            # for i in range(len(merged_df)):
            #     if abs(merged_df.loc[i, column] - mean) > 2 * std:
            #         merged_df.loc[i, column] = np.nan
            #         merged_df.loc[i, f"{column}_Flag"] = "Condition 1" # Flag as Condition 1 (current value as an outlier)

            # ---- Monthly mean/std climatology (across all years) ----
            monthly_stats = (
                merged_df.groupby("Month")[column]
                .agg(["mean", "std"])
                .rename(columns={"mean": "m_mean", "std": "m_std"})
            )

            # Choose strictness: 3.0 is standard & safer (99.9th percentile); 2 is stricter (97.7th percentile),; 1.65 is the strictest (95th percentile)
            k_sigma = 1.65 # 95th percentile for stricter outlier detection for transcribed data

            # Condition 1: value deviates more than k_sigma * monthly std from monthly mean
            for i in range(len(merged_df)):
                val = merged_df.loc[i, column]
                m   = merged_df.loc[i, "Month"]

                if pd.isna(val) or pd.isna(m):
                    continue

                mean_m = monthly_stats.loc[m, "m_mean"]
                std_m  = monthly_stats.loc[m, "m_std"]

                # If too few data in that month (std NaN/0), skip filtering
                if pd.isna(std_m) or std_m == 0:
                    continue

                if abs(val - mean_m) > k_sigma * std_m:
                    merged_df.loc[i, column] = np.nan
                    merged_df.loc[i, f"{column}_Flag"] = "Condition 1"

            # # Condition 2: sharp spike flip-flop
            # merged_df['std_diff'] = (merged_df[column] - mean) / std
            # for i in range(1, len(merged_df) - 1):
            #     prev_sd = merged_df.loc[i - 1, 'std_diff'] if not pd.isna(merged_df.loc[i - 1, 'std_diff']) else 0
            #     curr_sd = merged_df.loc[i, 'std_diff']
            #     next_sd = merged_df.loc[i + 1, 'std_diff'] if not pd.isna(merged_df.loc[i + 1, 'std_diff']) else 0
            #     if not pd.isna(curr_sd) and (
            #         (prev_sd < -4 and curr_sd > 4 and next_sd < -4) or
            #         (prev_sd > 4 and curr_sd < -4 and next_sd > 4)
            #     ):
            #         merged_df.loc[i, column] = np.nan
            #         merged_df.loc[i, f"{column}_Flag"] = "Condition 2" # Flag as Condition 2 (current value as an outlier)
            # merged_df.drop(columns=['std_diff'], inplace=True)


    # Detect outliers for precipitation in automatically transcribed data
    if 'Precipitation' in merged_df.columns:
        merged_df['Precipitation_Flag'] = ""

        # Filter out implausibly high precipitation values (e.g., above 150 mm/day)
        precip_threshold = 150  # You can adjust this based on regional context
        merged_df.loc[merged_df['Precipitation'] > precip_threshold, 'Precipitation_Flag'] = "Condition 1"
        merged_df.loc[merged_df['Precipitation'] > precip_threshold, 'Precipitation'] = np.nan

    # Count all the confirmed transcibed values by MeteoSaver (After the last QA/QC check: Outlier detection)
    vars_to_count = [v for v in column_metadata.keys() if v in merged_df.columns]
    green_cell_counter = {v: int(merged_df[v].notna().sum()) for v in vars_to_count}

    ## INTERMEDIATE VALIDATION STEP -> QA/QC CHECKED AUTOMATICALLY TRANSCRIBED DATA VERSUS QA/QC CHECKED MANUALLY TRANSCRIBED DATA
    # keep a copy where non-NaNs are *exactly* your confirmed green cells. This will be used later for validation of transcription
    merged_df_pre_extra = merged_df.copy()

    # First load extra INERA data (already available manually transcribed data) df for validation
    extra_df_clean = load_extra_inera_df(formatted_already_digitized_data_dir, station)

    ## Similarly, first detect outliers in INERA manually transcribed data
    # Detect outliers for temperature variables only 
    temp_vars = ["Max_Temperature", "Min_Temperature", "Avg_Temperature"]
    for column in temp_vars:
        if column not in extra_df_clean.columns:
            continue
        
        # First, remove extreme physically implausible values using the set maximum and minimum thresholds for the region
        extra_df_clean.loc[(extra_df_clean[column] > max_temperature_threshold) | (extra_df_clean[column] < min_temperature_threshold), column] = np.nan

        std = extra_df_clean[column].std()
        mean = extra_df_clean[column].mean()
        extra_df_clean[f"{column}_Flag_extra_data"] = ""

        # # Condition 1: value > 3 standard deviations
        # for i in range(len(extra_df_clean)):
        #     if abs(extra_df_clean.loc[i, column] - mean) > 3 * std:
        #         extra_df_clean.loc[i, column] = np.nan
        #         extra_df_clean.loc[i, f"{column}_Flag_extra_data"] = "Condition 1" # Flag as Condition 1 (current value as an outlier)
        

        # ---- Monthly mean/std climatology (across all years) ----
        monthly_stats = (
            extra_df_clean.groupby("Month")[column]
            .agg(["mean", "std"])
            .rename(columns={"mean": "m_mean", "std": "m_std"})
        )

        # Choose strictness: 3.0 is standard & safer (99.9th percentile); 2 is stricter (97.7th percentile),; 1.65 is the strictest (95th percentile) 
        k_sigma =  2.32 # 99th percentile

        # Condition 1: value > k_sigma * monthly std away from monthly mean
        for i in range(len(extra_df_clean)):
            val = extra_df_clean.loc[i, column]
            m   = extra_df_clean.loc[i, "Month"]

            if pd.isna(val) or pd.isna(m):
                continue

            mean_m = monthly_stats.loc[m, "m_mean"]
            std_m  = monthly_stats.loc[m, "m_std"]

            # Skip months with too few points
            if pd.isna(std_m) or std_m == 0:
                continue

            if abs(val - mean_m) > k_sigma * std_m:
                extra_df_clean.loc[i, column] = np.nan
                extra_df_clean.loc[i, f"{column}_Flag"] = "Condition 1"


        # Condition 2: sharp spike flip-flop
        extra_df_clean['std_diff'] = (extra_df_clean[column] - mean) / std
        for i in range(1, len(extra_df_clean) - 1):
            prev_sd = extra_df_clean.loc[i - 1, 'std_diff'] if not pd.isna(extra_df_clean.loc[i - 1, 'std_diff']) else 0
            curr_sd = extra_df_clean.loc[i, 'std_diff']
            next_sd = extra_df_clean.loc[i + 1, 'std_diff'] if not pd.isna(extra_df_clean.loc[i + 1, 'std_diff']) else 0
            if not pd.isna(curr_sd) and (
                (prev_sd < -4 and curr_sd > 4 and next_sd < -4) or
                (prev_sd > 4 and curr_sd < -4 and next_sd > 4)
            ):
                extra_df_clean.loc[i, column] = np.nan
                extra_df_clean.loc[i, f"{column}_Flag_extra_data"] = "Condition 2" # Flag as Condition 2 (current value as an outlier)
        extra_df_clean.drop(columns=['std_diff'], inplace=True)


    # Detect outliers for precipitation in automatically transcribed data
    if 'Precipitation' in extra_df_clean.columns:
        extra_df_clean['Precipitation_Flag_extra_data'] = ""

        # Filter out implausibly high precipitation values (e.g., above 150 mm/day)
        precip_threshold = 150  # You can adjust this based on regional context
        extra_df_clean.loc[extra_df_clean['Precipitation'] > precip_threshold, 'Precipitation_Flag_extra_data'] = "Condition 1"
        extra_df_clean.loc[extra_df_clean['Precipitation'] > precip_threshold, 'Precipitation'] = np.nan

    # --- Make numeric copies ONLY for validation ---
    merged_df_pre_extra_num = merged_df_pre_extra.copy()
    extra_df_num            = extra_df_clean.copy()

    merged_df_pre_extra_num = _coerce_numeric(merged_df_pre_extra_num)
    extra_df_num            = _coerce_numeric(extra_df_num)

    # === VALIDATION: compare confirmed green cells vs INERA extra on same dates ===
    validation_metrics = validate_confirmed_vs_extra(merged_df_pre_extra=merged_df_pre_extra_num, extra_df=extra_df_num,
        station=station,
        output_folder_path=output_folder_path,
        uncertainty_margin=uncertainty_margin,  # e.g., 0.2 °C
        variables=['Max_Temperature','Min_Temperature','Avg_Temperature', 'Precipitation'],
        allow_one_day_sway = True)


    # === Optional: Integrate Extra INERA Data === (this fills missing values if present in the extra data and also overwrites where data was already present in extra data)
    merged_df = integrate_extra_data_if_available(merged_df, station, formatted_already_digitized_data_dir, overwrite_existing=True)

    # Convert values to numeric
    for col in merged_df.columns:
        if col not in ["Year", "Month", "Day"]:
            merged_df[col] = pd.to_numeric(merged_df[col], errors='coerce')

    # RECHECK AFTER MERGING: Detect outliers for temperature variables only (not precipitation)
    temp_vars = ["Max_Temperature", "Min_Temperature", "Avg_Temperature"]
    for column in temp_vars:
        if column not in merged_df.columns:
            continue
        
        # First, remove extreme physically implausible values using the set maximum and minimum thresholds for the region
        merged_df.loc[(merged_df[column] > max_temperature_threshold) | (merged_df[column] < min_temperature_threshold), column] = np.nan

        std = merged_df[column].std()
        mean = merged_df[column].mean()
        merged_df[f"{column}_Flag"] = ""

        # # Condition 1: value > 3 standard deviations
        # for i in range(len(merged_df)):
        #     if abs(merged_df.loc[i, column] - mean) > 3 * std:
        #         merged_df.loc[i, column] = np.nan
        #         merged_df.loc[i, f"{column}_Flag"] = "Condition 1" # Flag as Condition 1 (current value as an outlier)

        # ---- Monthly mean/std climatology (across all years) ----
        monthly_stats = (
            merged_df.groupby("Month")[column]
            .agg(["mean", "std"])
            .rename(columns={"mean": "m_mean", "std": "m_std"})
        )

        k_sigma = 2.32 # 99th percentile

        # Condition 1: value > k_sigma * monthly std away from monthly mean
        for i in range(len(merged_df)):
            val = merged_df.loc[i, column]
            m   = merged_df.loc[i, "Month"]

            if pd.isna(val) or pd.isna(m):
                continue

            mean_m = monthly_stats.loc[m, "m_mean"]
            std_m  = monthly_stats.loc[m, "m_std"]

            # Skip months with too few points
            if pd.isna(std_m) or std_m == 0:
                continue

            if abs(val - mean_m) > k_sigma * std_m:
                merged_df.loc[i, column] = np.nan
                merged_df.loc[i, f"{column}_Flag"] = "Condition 1"


        # Condition 2: sharp spike flip-flop
        merged_df['std_diff'] = (merged_df[column] - mean) / std
        for i in range(1, len(merged_df) - 1):
            prev_sd = merged_df.loc[i - 1, 'std_diff'] if not pd.isna(merged_df.loc[i - 1, 'std_diff']) else 0
            curr_sd = merged_df.loc[i, 'std_diff']
            next_sd = merged_df.loc[i + 1, 'std_diff'] if not pd.isna(merged_df.loc[i + 1, 'std_diff']) else 0
            if not pd.isna(curr_sd) and (
                (prev_sd < -4 and curr_sd > 4 and next_sd < -4) or
                (prev_sd > 4 and curr_sd < -4 and next_sd > 4)
            ):
                merged_df.loc[i, column] = np.nan
                merged_df.loc[i, f"{column}_Flag"] = "Condition 2" # Flag as Condition 2 (current value as an outlier)
        merged_df.drop(columns=['std_diff'], inplace=True)


    # RECHECK AFTER MERGING: Detect outliers for precipitation
    if 'Precipitation' in merged_df.columns:
        merged_df['Precipitation_Flag'] = ""

        # Filter out implausibly high precipitation values (e.g., above 150 mm/day)
        precip_threshold = 150  # You can adjust this based on regional context
        merged_df.loc[merged_df['Precipitation'] > precip_threshold, 'Precipitation_Flag'] = "Condition 1"
        merged_df.loc[merged_df['Precipitation'] > precip_threshold, 'Precipitation'] = np.nan

    
    # Map your variables to Excel column letters
    VAR_COL_LETTER = {
        'Max_Temperature': 'D',
        'Min_Temperature': 'E',
        'Avg_Temperature': 'F',
        'Precipitation':   'K',
    }

    # find the station's clipped-cells zip inside input_folder_path
    station3 = f"{int(station):03d}"
    zip_candidates = [f for f in os.listdir(transient_transcription_output_folder_path) if f.endswith('_clipped_cells.zip')]
    zip_name = next((z for z in zip_candidates if z.startswith(f"{station3}_")), (zip_candidates[0] if zip_candidates else f"{station3}_clipped_cells.zip"))
    zip_path = os.path.join(transient_transcription_output_folder_path, zip_name)

    # Build replacement dict: { "104_196001_SF.JPG_D11.txt": "218" , ... }
    replacements = {}

    # We want values straight from the integrated frame
    for (yy, mm), df_month in merged_df.groupby(['Year', 'Month']):
        try:
            yy_i, mm_i = int(yy), int(mm)
        except Exception:
            continue
        month_filename = f"{station3}_{yy_i:04d}{mm_i:02d}_SF.JPG"

        for _, r in df_month.iterrows():
            excel_row = _day_to_excel_row(r.get('Day'))
            if excel_row is None:
                continue
            for var, col_letter in VAR_COL_LETTER.items():
                if var not in df_month.columns:
                    continue
                v = r.get(var)
                if pd.isna(v):
                    continue

                # Make a label string like your earlier ROI labels: remove decimal dot
                # (e.g., 21.3 -> "213"; 25.0 -> "250")
                label_txt = to_label_no_round(v, decimal_places=decimal_places)  # 25 -> "250"
                if label_txt is None:
                    continue
                fname = f"{month_filename}_{col_letter}{excel_row}.txt"
                replacements[fname] = label_txt

    if not replacements:
        print(f"[INFO] No INERA labels to write for station {station}.")
    else:
        # Write a fresh zip with replaced/added .txt entries
        tmp_path = zip_path + ".tmp"
        if os.path.exists(zip_path):
            with zipfile.ZipFile(zip_path, 'r') as zin, \
                zipfile.ZipFile(tmp_path, 'w', compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zout:
                existing = {info.filename for info in zin.infolist()}
                # copy original entries except those we will replace
                for info in zin.infolist():
                    if info.filename in replacements:
                        continue
                    zout.writestr(info, zin.read(info.filename))
                # add replacements
                for name, content in replacements.items():
                    zout.writestr(name, content)
            os.replace(tmp_path, zip_path)
        else:
            # if zip didn't exist, create it with just the labels
            with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED, allowZip64=True) as z:
                for name, content in replacements.items():
                    z.writestr(name, content)

        print(f"[INFO] Updated {os.path.basename(zip_path)} with {len(replacements)} INERA ground-truth .txt labels.")


    # Update data_by_variable with cleaned values
    for var in data_by_variable:
        if var in merged_df.columns:
            records = merged_df[["Year", "Month", "Day", var]].values.tolist()
            cleaned = [[int(y), int(m), int(d), v if not pd.isna(v) else "NaN"]
                    for y, m, d, v in records]
            data_by_variable[var] = cleaned

    
    # Count the total number of transcribed values (both automatically and manually transcribed) for all the variables
    total_value_counter = {}

    for var in data_by_variable:
        values = merged_df[var] if var in merged_df.columns else pd.Series(dtype=float)

        # Count valid non-NaN values
        total_value_counter[var] = values.notna().sum()


    # Export to SEF per variable
    for var_name, records in data_by_variable.items():
        if not records:
            continue

        df = pd.DataFrame(records, columns=["Year", "Month", "Day", "Value"])
        meta = column_metadata[var_name]

        sef_headers, sef_df = convert_to_sef_with_metadata(
        df=df,
        station_info=station_info,
        temp_column="Value",
        temp_type=meta["vbl"],
        hour=meta["hour"],
        units=meta["units"],
        stat=meta["stat"])

        sef_file = os.path.join(output_folder_path, f"SEF_station_{station}_{var_name}.tsv")
        with open(sef_file, 'w') as f:
            for hkey, hval in sef_headers.items():
                f.write(f"{hkey}\t{hval}\n")
            sef_df.to_csv(f, sep='\t', index=False) # Write the main SEF data with tab separation and include the header row for data columns


    # Save all cleaned variables as Excel files
    for var_name in data_by_variable:
        df_var = pd.DataFrame(data_by_variable[var_name], columns=["Year", "Month", "Day", var_name])
        df_var.to_excel(os.path.join(output_folder_path, f"{var_name}_timeseries.xlsx"), index=False)

    # Add Date column
    merged_df['Date'] = pd.to_datetime(merged_df[['Year', 'Month', 'Day']])

    #***PLOTTING***
    # === Plot 1: Combined Temp + Precip ===
    plot_df = merged_df.set_index('Date')[['Max_Temperature', 'Min_Temperature', 'Avg_Temperature', 'Precipitation']]
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_df['Max_Temperature'].plot(ax=ax, label='Max Temp', color='red')
    ax.fill_between(plot_df.index, plot_df['Max_Temperature'] - uncertainty_margin, plot_df['Max_Temperature'] + uncertainty_margin, color='red', alpha=0.2)
    plot_df['Min_Temperature'].plot(ax=ax, label='Min Temp', color='blue')
    ax.fill_between(plot_df.index, plot_df['Min_Temperature'] - uncertainty_margin, plot_df['Min_Temperature'] + uncertainty_margin, color='blue', alpha=0.2)
    plot_df['Avg_Temperature'].plot(ax=ax, label='Avg Temp', color='orange')
    ax.fill_between(plot_df.index, plot_df['Avg_Temperature'] - uncertainty_margin, plot_df['Avg_Temperature'] + uncertainty_margin, color='orange', alpha=0.2)
    ax_precip = ax.twinx()
    ax_precip.scatter(plot_df.index, plot_df['Precipitation'], marker='x', color='cornflowerblue', label='Precipitation', alpha=0.7)
    ax.set_title(f"Temperature & Precipitation at Station: {station_name}")
    ax.set_ylabel("Temperature (°C)")
    ax_precip.set_ylabel("Precipitation (mm)")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax_precip.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder_path, f"combined_temperature_and_precipitation_plot.jpg"))
    # plt.show()
    plt.close()

    # === Plot 2: Only Temperature ===
    fig, ax = plt.subplots(figsize=(10, 6))
    for col, color in zip(['Max_Temperature', 'Min_Temperature', 'Avg_Temperature'], ['red', 'blue', 'orange']):
        ax.plot(merged_df['Date'], merged_df[col], label=col.replace("_", " "), color=color)
        ax.fill_between(merged_df['Date'], merged_df[col] - uncertainty_margin, merged_df[col] + uncertainty_margin, alpha=0.2, color=color)
    ax.set_title(f"Temperature Time Series at Station: {station_name}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Temperature (°C)")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder_path, f"temperature_plot_station_{station}.jpg"))
    # plt.show()
    plt.close()

    # === Plot 3.1: Precipitation ===
    precip = merged_df[merged_df['Precipitation'] >= 0]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(precip['Date'], precip['Precipitation'], color='cornflowerblue', marker='x', alpha=0.7)
    ax.set_title(f"Precipitation at Station: {station_name}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Precipitation (mm)")
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder_path, f"precipitation_plot_station_{station}.jpg"))
    # plt.show()
    plt.close()


    # === Plot 3.2: Precipitation Trends (Raw Daily Values with Mean & 95% Confidence Band) ===
    if 'Precipitation' in merged_df.columns:
        merged_df['DayOfYear'] = merged_df['Date'].dt.dayofyear
        merged_df['Year_Num'] = merged_df['Year'].astype(int)
        cmap = plt.cm.get_cmap("Blues", merged_df['Year_Num'].nunique())
        year_to_color = dict(zip(sorted(merged_df['Year_Num'].unique()), [cmap(i) for i in range(cmap.N)]))

        fig, ax = plt.subplots(figsize=(12, 6))

        # Plot daily precipitation per year
        for year in sorted(merged_df['Year_Num'].unique()):
            df_year = merged_df[merged_df['Year_Num'] == year]
            ax.scatter(df_year['DayOfYear'], df_year['Precipitation'], label=str(year),
                       color=year_to_color[year], s=5, alpha=0.4)

        # Compute mean and 95% CI per day of year
        mean_by_day = merged_df.groupby('DayOfYear')['Precipitation'].mean()
        lower = merged_df.groupby('DayOfYear')['Precipitation'].quantile(0.025)
        upper = merged_df.groupby('DayOfYear')['Precipitation'].quantile(0.975)

        # Plot mean line and 95% confidence interval band
        ax.plot(mean_by_day.index, mean_by_day.values, color='black', linewidth=2, label='Daily Mean')
        ax.fill_between(mean_by_day.index, lower.values, upper.values, color='gray', alpha=0.3, label='95% CI')

        # Add formatting
        ax.set_xticks([1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335])
        ax.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                            'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
        ax.set_title(f"Daily Precipitation Trends at Station: {station_name}")
        ax.set_xlabel("Month")
        ax.set_ylabel("Precipitation (mm)")
        ax.grid(True)
        # ax.legend(loc='upper left', fontsize=8, ncol=2)
        plt.tight_layout()
        plt.savefig(os.path.join(output_folder_path, f"daily_precipitation_trends_station_{station}.jpg"))
        plt.close()
    
    # # === Plot 3.3: Precipitation Anomalies (vs. Long-Term Mean) ===
    # if 'Precipitation' in merged_df.columns:
    #     df_anomaly = merged_df.copy()
    #     df_anomaly['Date'] = pd.to_datetime(df_anomaly[['Year', 'Month', 'Day']], errors='coerce')
    #     df_anomaly = df_anomaly.dropna(subset=['Date', 'Precipitation'])

    #     df_anomaly['DayOfYear'] = df_anomaly['Date'].dt.dayofyear
    #     df_anomaly['Precipitation'] = pd.to_numeric(df_anomaly['Precipitation'], errors='coerce')

    #     long_term_mean = df_anomaly.groupby('DayOfYear')['Precipitation'].mean()
    #     df_anomaly['Anomaly'] = df_anomaly['Precipitation'] - df_anomaly['DayOfYear'].map(long_term_mean)

    #     valid_years = df_anomaly.groupby('Year')['Precipitation'].count()
    #     valid_years = valid_years[valid_years > 30].index  # Only keep years with >30 days of data

    #     years = sorted(valid_years)
    #     if len(years) == 0:
    #         print(f"[WARNING] No valid years with sufficient precipitation data at station {station}. Skipping anomaly plot.")
    #     else:
    #         norm = plt.Normalize(min(years), max(years))  # Normalize over valid year range
    #         cmap_func = plt.cm.get_cmap('Blues')
    #         year_to_color = {year: cmap_func(norm(year)) for year in years}

    #         fig, ax = plt.subplots(figsize=(14, 6))
    #         for year in years:
    #             yearly_data = df_anomaly[df_anomaly['Year'] == year]
    #             ax.plot(yearly_data['DayOfYear'], yearly_data['Anomaly'], color=year_to_color[year], alpha=0.9)
    #             last_day = yearly_data['DayOfYear'].max()
    #             last_anomaly = yearly_data[yearly_data['DayOfYear'] == last_day]['Anomaly'].values[0]
    #             ax.text(last_day + 1, last_anomaly, str(year), color=year_to_color[year], fontsize=8, va='center')

    #         ax.axhline(0, color='black', linewidth=1)
    #         ax.set_xticks([1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335])
    #         ax.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
    #                             'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    #         ax.set_title(f"Daily Precipitation Anomalies Compared to Long-term Average – {station_name}")
    #         ax.set_xlabel("Month")
    #         ax.set_ylabel("Precipitation Anomaly (mm)")
    #         ax.grid(True)
    #         plt.tight_layout()
    #         plt.savefig(os.path.join(output_folder_path, f"precipitation_anomalies_station_{station}.jpg"))
    #         plt.close()



    # === Plot 3.3: Precipitation Anomalies (vs. Long-Term Mean) ===
    if 'Precipitation' in merged_df.columns:
        df_anomaly = merged_df.copy()
        df_anomaly['Date'] = pd.to_datetime(df_anomaly[['Year', 'Month', 'Day']], errors='coerce')
        df_anomaly['Precipitation'] = pd.to_numeric(df_anomaly['Precipitation'], errors='coerce')
        df_anomaly = df_anomaly.dropna(subset=['Date', 'Precipitation'])

        df_anomaly['DayOfYear'] = df_anomaly['Date'].dt.dayofyear
        long_term_mean = df_anomaly.groupby('DayOfYear')['Precipitation'].mean()
        df_anomaly['Anomaly'] = df_anomaly['Precipitation'] - df_anomaly['DayOfYear'].map(long_term_mean)

        valid_years = df_anomaly.groupby('Year')['Precipitation'].count()
        valid_years = valid_years[valid_years > 30].index
        years = sorted(valid_years)

        if len(years) == 0:
            print(f"[WARNING] No valid years with sufficient precipitation data at station {station}. Skipping anomaly plot.")
        else:
            # Define decades and colormap
            decades = {
                "1951–1960": (1951, 1960),
                "1961–1970": (1961, 1970),
                "1971–1980": (1971, 1980),
                "1981–1990": (1981, 1990),
                "1991–2000": (1991, 2000),
                "2001–2010": (2001, 2010),
                "2011–2022": (2011, 2022)
            }

            cmap = plt.cm.get_cmap('Blues', len(decades))  # Use 'Blues' and split into len(decades) shades
            plotted_decades = {}

            fig, ax = plt.subplots(figsize=(14, 6))

            for idx, (label, (start, end)) in enumerate(decades.items()):
                decade_years = [y for y in years if start <= y <= end]
                if not decade_years:
                    continue

                color = cmap(idx)
                plotted_decades[label] = color

                for year in decade_years:
                    yearly_data = df_anomaly[df_anomaly['Year'] == year]
                    ax.plot(yearly_data['DayOfYear'], yearly_data['Anomaly'], color=color, alpha=0.9)

            ax.axhline(0, color='black', linewidth=1)
            ax.set_xticks([1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335])
            ax.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                                'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
            ax.set_title(f"Daily Precipitation Anomalies Compared to Long-term Average – {station_name}")
            ax.set_xlabel("Month")
            ax.set_ylabel("Precipitation Anomaly (mm)")

            # Add decade legend
            legend_handles = [plt.Line2D([0], [0], color=c, label=d, linewidth=3)
                            for d, c in plotted_decades.items()]
            ax.legend(handles=legend_handles, title="Decades", loc="upper left", fontsize=8)

            ax.grid(True)
            plt.tight_layout()
            plt.savefig(os.path.join(output_folder_path, f"precipitation_anomalies_station_{station}.jpg"))
            plt.close()


    # # === Plot 4: Yearly Temperature Trends with 5-day Rolling Average ===
    # for column in ["Max_Temperature", "Min_Temperature", "Avg_Temperature"]:
    #     cmap = {'Max_Temperature': 'Reds', 'Min_Temperature': 'Blues', 'Avg_Temperature': 'Oranges'}[column]
    #     num_years = merged_df['Year'].nunique()
    #     colors = [plt.cm.get_cmap(cmap, num_years)(i) for i in range(num_years)]
    #     year_to_color = dict(zip(sorted(merged_df['Year'].unique()), colors))

    #     fig, ax = plt.subplots(figsize=(12, 6))
    #     for year in sorted(merged_df['Year'].unique()):
    #         df_year = merged_df[merged_df['Year'] == year].copy()
    #         df_year[f'{column}_5day'] = df_year[column].rolling(window=5, min_periods=1).mean()
    #         ax.plot(df_year['Date'].dt.dayofyear, df_year[f'{column}_5day'], label=str(year), color=year_to_color[year])
    #         ax.text(df_year['Date'].dt.dayofyear.iloc[-1], df_year[f'{column}_5day'].iloc[-1], str(year),
    #                 fontsize=8, ha='left', color=year_to_color[year])
    #     ax.set_xticks([1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335])
    #     ax.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    #     ax.set_title(f"{column.replace('_', ' ')} (5-day rolling) Trends at Station: {station_name}")
    #     ax.set_xlabel("Month")
    #     ax.set_ylabel(f"{column.replace('_', ' ')} (°C)")
    #     ax.legend(loc="upper left", fontsize=8, ncol=3)
    #     ax.grid(True)
    #     plt.tight_layout()
    #     plt.savefig(os.path.join(output_folder_path, f"{column}_trends_5day_station_{station}.jpg"))
    #     # plt.show()
    #     plt.close()

    # # === Plot 4: Yearly Temperature Trends with 14-day Rolling Average ===
    # for column in ["Max_Temperature", "Min_Temperature", "Avg_Temperature"]:
    #     cmap = {'Max_Temperature': 'Reds', 'Min_Temperature': 'Blues', 'Avg_Temperature': 'Oranges'}[column]
    #     # Convert the column to numeric (coerce string "NaN" or other junk to actual np.nan)
    #     merged_df[column] = pd.to_numeric(merged_df[column], errors='coerce')

    #     # Now filter only years with actual data
    #     valid_years = sorted(merged_df.dropna(subset=[column])['Year'].unique())

    #     if len(valid_years) == 0:
    #         print(f"[WARNING] No valid years with {column} data at station {station}. Skipping plot.")
    #         continue  # Skip to next column

    #     num_years = len(valid_years)
    #     norm = plt.Normalize(min(valid_years), max(valid_years))  # Normalize over valid years
    #     cmap_func = plt.cm.get_cmap(cmap)
    #     year_to_color = {year: cmap_func(norm(year)) for year in valid_years}

    #     fig, ax = plt.subplots(figsize=(12, 6))
    #     for year in valid_years:
    #         df_year = merged_df[merged_df['Year'] == year].copy()
    #         df_year[f'{column}_5day'] = df_year[column].rolling(window=14, min_periods=1).mean()
    #         ax.plot(df_year['Date'].dt.dayofyear, df_year[f'{column}_5day'], label=str(year), color=year_to_color[year])
    #         ax.text(df_year['Date'].dt.dayofyear.iloc[-1], df_year[f'{column}_5day'].iloc[-1], str(year),
    #                 fontsize=8, ha='left', color=year_to_color[year])
        
    #     y_min, y_max = ax.get_ylim()
    #     padding = (y_max - y_min) * 0.2
    #     ax.set_ylim(y_min - padding, y_max + padding)
        
    #     ax.set_xticks([1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335])
    #     ax.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    #     ax.set_title(f"{column.replace('_', ' ')} (14-day rolling) Trends at Station: {station_name}")
    #     ax.set_xlabel("Month")
    #     ax.set_ylabel(f"{column.replace('_', ' ')} (°C)")
    #     # ax.legend(loc="upper left", fontsize=8, ncol=3)
    #     ax.grid(True)
    #     plt.tight_layout()
    #     plt.savefig(os.path.join(output_folder_path, f"{column}_trends_14day_station_{station}.jpg"))
    #     # plt.show()
    #     plt.close()

    # === Plot 4: Yearly Temperature Trends with 14-day Rolling Average (One color per decade) ===
    decade_colormaps = {
        "Max_Temperature": "hot_r",   # reversed autumn
        "Avg_Temperature": "autumn_r",   # reversed summer
        "Min_Temperature": "cool"      # reversed cool
    }

    decades = {
        "1951–1960": (1951, 1960),
        "1961–1970": (1961, 1970),
        "1971–1980": (1971, 1980),
        "1981–1990": (1981, 1990),
        "1991–2000": (1991, 2000),
        "2001–2010": (2001, 2010),
        "2011–2022": (2011, 2022)
    }

    for column in ["Max_Temperature", "Min_Temperature", "Avg_Temperature"]:
        cmap_name = decade_colormaps[column]
        merged_df[column] = pd.to_numeric(merged_df[column], errors='coerce')
        valid_years = sorted(merged_df.dropna(subset=[column])['Year'].unique())

        if len(valid_years) == 0:
            print(f"[WARNING] No valid years with {column} data at station {station}. Skipping plot.")
            continue

        fig, ax = plt.subplots(figsize=(12, 6))

        # Use decade-specific colormap and normalize across N decades
        cmap = plt.cm.get_cmap(cmap_name, len(decades))
        plotted_decades = {}

        for idx, (label, (start, end)) in enumerate(decades.items()):
            df_decade = merged_df[(merged_df["Year"] >= start) & (merged_df["Year"] <= end)]
            decade_years = sorted(df_decade.dropna(subset=[column])['Year'].unique())

            if not decade_years:
                continue

            decade_color = cmap(idx)  # Same color for all years in this decade
            plotted_decades[label] = decade_color

            for year in decade_years:
                df_year = df_decade[df_decade['Year'] == year].copy()
                df_year[f'{column}_14day'] = df_year[column].rolling(window=14, min_periods=1).mean()
                ax.plot(df_year['Date'].dt.dayofyear, df_year[f'{column}_14day'], color=decade_color, alpha=0.9, linewidth=1)

        # Final formatting
        y_min, y_max = ax.get_ylim()
        padding = (y_max - y_min) * 0.2
        ax.set_ylim(y_min - padding, y_max + padding)

        ax.set_xticks([1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335])
        ax.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                            'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])

        ax.set_title(f"{column.replace('_', ' ')} (14-day rolling) Trends at Station: {station_name}")
        ax.set_xlabel("Month")
        ax.set_ylabel(f"{column.replace('_', ' ')} (°C)")

        # Add legend (one entry per decade)
        legend_handles = [plt.Line2D([0], [0], color=color, label=decade, linewidth=3)
                        for decade, color in plotted_decades.items()]
        ax.legend(handles=legend_handles, title="Decades", loc="upper left", fontsize=8)

        ax.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(output_folder_path, f"{column}_trends_14day_station_{station}.jpg"))
        plt.close()



    # === Plot 5: Dry and Wet Bulb Plots ===
    plot_sets = {
        "Dry bulb temperatures": ["Dry_bulb_temp_06h00", "Dry_bulb_temp_15h00", "Dry_bulb_temp_18h00"],
        "Wet bulb temperatures": ["Wet_bulb_temp_06h00", "Wet_bulb_temp_15h00", "Wet_bulb_temp_18h00"],
    }

    for title, columns in plot_sets.items():
        fig, ax = plt.subplots(figsize=(10, 6))
        for col in columns:
            if col in merged_df.columns:
                merged_df[col] = pd.to_numeric(merged_df[col], errors='coerce')
                ax.plot(merged_df['Date'], merged_df[col], label=col.replace('_', ' '))
        ax.set_title(f"{title} at Station: {station_name}")
        ax.set_xlabel("Date")
        ax.set_ylabel("Temperature (°C)")
        ax.legend()
        ax.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(output_folder_path, f"{title.replace(' ', '_').lower()}_plot_station_{station}.jpg"))
        # plt.show()
        plt.close()
    

    

    # Save the cleaned full dataset (needed for trend analysis)
    trend_excel_path = os.path.join(output_folder_path, f"Daily_temperature_and_precipitation_station_{station}.xlsx")
    merged_df.to_excel(trend_excel_path, index=False, sheet_name="Data")

    # Only apply yellow highlight if 'Source' column exists
    if 'Source' in merged_df.columns:
        # Reload the file with openpyxl to apply formatting
        wb = load_workbook(trend_excel_path)
        ws = wb["Data"]

        yellow_fill = PatternFill(start_color="FFFF00", end_color="FFFF00", fill_type="solid")
        
        header_row = [cell.value for cell in ws[1]]
        if "Source" in header_row:
            source_col_idx = header_row.index("Source") + 1  # 1-based

            for row in range(2, ws.max_row + 1):
                if ws.cell(row=row, column=source_col_idx).value == "Extra":
                    for col in range(1, ws.max_column + 1):
                        ws.cell(row=row, column=col).fill = yellow_fill

            wb.save(trend_excel_path)
            wb.close()
    


    # === Plot 6: Timeseries and Trend lines with slope annotation ===
    df_for_trends = merged_df.copy()

    # 6.1 Mean monthly timeseries
    timeseries_monthly_mean_temperatures =plot_monthly_mean_temperatures(df_for_trends, output_folder_path, station, station_name)
    timeseries_monthly_mean_precipitation = plot_monthly_precipitation(df_for_trends, output_folder_path, station, station_name)

    # Analyze and plot temperature trends
    # 6.2: Linear Regression
    temperature_trend_slopes_with_linear_regression = analyze_temperature_trends_with_linear_regression(df_for_trends, output_folder_path, station, station_name)
    # 6.3: Theil-Sen Estimator
    temperature_trend_slopes_with_theilsen = analyze_temperature_trends_with_theilsen(df_for_trends, output_folder_path, station, station_name)
    # Theil-Sen Estimator for a specific period
    period_suffix = "_p1961_1990"
    temperature_trend_slopes_with_theilsen_for_a_specific_period = analyze_temperature_trends_with_theilsen_for_specific_period(df_for_trends, output_folder_path, station, station_name, station_info, periods = None)
    
    # 6.4 Precipitation_trends
    precipitation_trend_slopes_with_theilsen = analyze_monthly_precipitation_trend_theilsen(df_for_trends, output_folder_path, station, station_name)


    # Scaling the distributions
    # 6.5 Frequency of hot and cold extremes over time
    frequency_of_extremes_over_time = plot_temperature_extremes_three_panel(df_for_trends, output_folder_path, station, station_name)
    # 6.6 Shift in trend distribution
    # shift_in_trend_distribution = plot_full_period_trend_distribution_three_panel(df_for_trends, output_folder_path, station, station_name)
    
    shift_in_temperature_distribution = plot_temperature_distribution_shift_by_decade(df_for_trends, output_folder_path, station, station_name)

    box_plot_temperature_distribution = plot_temperature_distribution_boxplots_by_decade(df_for_trends, output_folder_path, station, station_name)

    # To return dictionary with station information and theilsen slopes per temperature type for the particular station per year
    return {
    "station_id": station,
    "station_name": station_info["name"],
    "lat": station_info["latitude"],
    "lon": station_info["longitude"],
    "trend_max_temperature": temperature_trend_slopes_with_theilsen.get("trend_max_temperature", {}).get("theil_slope"),
    "trend_min_temperature": temperature_trend_slopes_with_theilsen.get("trend_min_temperature", {}).get("theil_slope"),
    "trend_avg_temperature": temperature_trend_slopes_with_theilsen.get("trend_avg_temperature", {}).get("theil_slope"),
    "trend_TXx": temperature_trend_slopes_with_theilsen.get("trend_TXx"),
    "trend_TNn": temperature_trend_slopes_with_theilsen.get("trend_TNn"),
    "years_span_max": temperature_trend_slopes_with_theilsen.get("trend_max_temperature", {}).get("data_years_span"),
    "years_span_min": temperature_trend_slopes_with_theilsen.get("trend_min_temperature", {}).get("data_years_span"),
    "years_span_avg": temperature_trend_slopes_with_theilsen.get("trend_avg_temperature", {}).get("data_years_span"),
    "years_span_TXx": temperature_trend_slopes_with_theilsen.get("years_span_TXx"),
    "years_span_TNn": temperature_trend_slopes_with_theilsen.get("years_span_TNn"),
    f"trend_max_temperature{period_suffix}": temperature_trend_slopes_with_theilsen_for_a_specific_period.get(f"trend_max_temperature{period_suffix}"),
    f"trend_min_temperature{period_suffix}": temperature_trend_slopes_with_theilsen_for_a_specific_period.get(f"trend_min_temperature{period_suffix}"),
    f"trend_avg_temperature{period_suffix}": temperature_trend_slopes_with_theilsen_for_a_specific_period.get(f"trend_avg_temperature{period_suffix}"),
    "data": df_for_trends,
    "green_cell_count": green_cell_counter,
    "total_value_count": total_value_counter,
    "gap_years_max": temperature_trend_slopes_with_theilsen.get("trend_max_temperature", {}).get("gap_years"),
    "gap_years_min": temperature_trend_slopes_with_theilsen.get("trend_min_temperature", {}).get("gap_years"),
    "gap_years_avg": temperature_trend_slopes_with_theilsen.get("trend_avg_temperature", {}).get("gap_years"),
    "gap_years_TXx": temperature_trend_slopes_with_theilsen.get("gap_years_TXx"),
    "gap_years_TNn": temperature_trend_slopes_with_theilsen.get("gap_years_TNn")}






def data_formatting_INERA_data_only_available_in_transcribed_format(formatted_already_digitized_data_dir_station, station, output_folder_path, metadata_file_path,
                    uncertainty_margin, max_temperature_threshold, min_temperature_threshold):

    # Look for the INERA Excel file
    excel_files = [f for f in os.listdir(formatted_already_digitized_data_dir_station) if f.endswith('.xlsx')]
    if not excel_files:
        print(f"[INFO] No Excel file found in folder: {formatted_already_digitized_data_dir_station}")
        return None

    file_path = os.path.join(formatted_already_digitized_data_dir_station, excel_files[0])
    df = pd.read_excel(file_path, engine='openpyxl')

    if df.empty:
        return None

    # Clean column names and extract dates
    df = df.rename(columns=lambda x: str(x).strip())

    # Convert Excel full date cells (formatted to look like Year, Month, Day) to real integers
    df['Year'] = pd.to_datetime(df['Year'], errors='coerce').dt.year
    df['Month'] = pd.to_datetime(df['Month'], errors='coerce').dt.month
    df['Day'] = pd.to_datetime(df['Day'], errors='coerce').dt.day

    # Now combine and construct the final Date
    df['Date'] = pd.to_datetime(df[['Year', 'Month', 'Day']], errors='coerce')

    # Optional: drop bad rows
    df = df.dropna(subset=['Date'])

    # for col in ['Year', 'Month', 'Day']:
    #     df[col] = pd.to_datetime(df[[col]].astype(str).agg('-'.join, axis=1), errors='coerce').dt.strftime('%Y-%m-%d')
    # df[['Year', 'Month', 'Day']] = df['Year'].str.split('-', expand=True).astype(int)
    # df['Date'] = pd.to_datetime(df[['Year', 'Month', 'Day']], errors='coerce')
    
    # # Combine and parse date
    # df['Date'] = pd.to_datetime(df[['Year', 'Month', 'Day']].astype(str).agg('-'.join, axis=1), errors='coerce')

    # # Extract clean Year, Month, Day (optional, but useful)
    # df['Year'] = df['Date'].dt.year
    # df['Month'] = df['Date'].dt.month
    # df['Day'] = df['Date'].dt.day


    # Define your manually assigned column indices (based on Excel structure)
    max_temp_column_idx = 4   # 'D'
    min_temp_column_idx = 5   # 'E'
    avg_temp_column_idx = 6   # 'F'
    precip_column_idx   = 11  # 'K'
    dry06_column_idx    = 12  # 'L'
    wet06_column_idx    = 13  # 'M'
    dry15_column_idx    = 17  # 'Q'
    wet15_column_idx    = 18  # 'R'
    dry18_column_idx    = 22  # 'V'
    wet18_column_idx    = 23  # 'W'

    column_metadata = {
    "Max_Temperature": {"col": max_temp_column_idx, "vbl": "Tx", "hour": 6, "units": "C", "stat": "maximum"},
    "Min_Temperature": {"col": min_temp_column_idx, "vbl": "Tn", "hour": 6, "units": "C", "stat": "minimum"},
    "Avg_Temperature": {"col": avg_temp_column_idx, "vbl": "Ta", "hour": 6, "units": "C", "stat": "mean"},
    "Precipitation":   {"col": precip_column_idx,    "vbl": "rr", "hour": 6, "units": "mm", "stat": "sum"},
    "Dry_bulb_temp_06h00":  {"col": dry06_column_idx,     "vbl": "ta", "hour": 6, "units": "C", "stat": "point"},
    "Dry_bulb_temp_15h00":  {"col": dry15_column_idx,     "vbl": "ta", "hour": 15, "units": "C", "stat": "point"},
    "Dry_bulb_temp_18h00":  {"col": dry18_column_idx,     "vbl": "ta", "hour": 18, "units": "C", "stat": "point"},
    "Wet_bulb_temp_06h00":  {"col": wet06_column_idx,     "vbl": "tb", "hour": 6, "units": "C", "stat": "point"},
    "Wet_bulb_temp_15h00":  {"col": wet15_column_idx,     "vbl": "tb", "hour": 15, "units": "C", "stat": "point"},
    "Wet_bulb_temp_18h00":  {"col": wet18_column_idx,     "vbl": "tb", "hour": 18, "units": "C", "stat": "point"},
        }   ## Check https://datarescue.climate.copernicus.eu/variablenames for other variable names


    # Load station metadata
    station_metadata = load_station_metadata(metadata_file_path)
    station = str(station)
    station_metadata['ID'] = station_metadata['ID'].astype(str).str.strip().str.zfill(3)

    # Filter and extract station info
    station_info_df = station_metadata[station_metadata['ID'] == station]
    if station_info_df.empty:
        raise ValueError(f"No metadata found for station ID {station}")

    station_info = station_info_df.iloc[0]  # This is a Series, used in SEF headers
    station_name = station_info['name']  # Used for plot titles

    # Dictionary to store data for each variable
    data_by_variable = {var: [] for var in column_metadata}

    # Loop through Excel files
    green_cell_counter = {var: 0 for var in column_metadata} # In this case, all values were already transcibed so there are no green cells, however we keep this entry to mirror the output (returns) of the main data formatting function

    # Convert values to numeric
    for col in df.columns:
        if col not in ["Year", "Month", "Day"]:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Detect outliers for temperature variables only (not precipitation)
    temp_vars = ["Max_Temperature", "Min_Temperature", "Avg_Temperature", "Dry_bulb_temp_06h00", "Dry_bulb_temp_15h00", "Dry_bulb_temp_18h00", "Wet_bulb_temp_06h00", "Wet_bulb_temp_15h00", "Wet_bulb_temp_18h00"]
    for column in temp_vars:
        if column not in df.columns:
            continue
        
        # First, remove extreme physically implausible values using the set maximum and minimum thresholds for the region
        df.loc[(df[column] > max_temperature_threshold) | (df[column] < min_temperature_threshold), column] = np.nan

        std = df[column].std()
        mean = df[column].mean()
        df[f"{column}_Flag"] = ""

        # # Condition 1: value > 3 standard deviations
        # for i in range(len(df)):
        #     if abs(df.loc[i, column] - mean) > 3 * std:
        #         df.loc[i, column] = np.nan
        #         df.loc[i, f"{column}_Flag"] = "Condition 1" # Flag as Condition 1 (current value as an outlier)

        # ---- Monthly mean/std climatology (across all years) ----
        monthly_stats = (
            df.groupby("Month")[column]
            .agg(["mean", "std"])
            .rename(columns={"mean": "m_mean", "std": "m_std"})
        )

        # Choose strictness: 3.0 is standard & safer (99.9th percentile); 2 is stricter (97.7th percentile),; 1.65 is the strictest (95th percentile) 
        k_sigma =  2.32 # 99th percentile

        # Condition 1: value > k_sigma * monthly std away from monthly mean
        for i in range(len(df)):
            val = df.loc[i, column]
            m   = df.loc[i, "Month"]

            if pd.isna(val) or pd.isna(m):
                continue

            mean_m = monthly_stats.loc[m, "m_mean"]
            std_m  = monthly_stats.loc[m, "m_std"]

            # Skip months with too few points
            if pd.isna(std_m) or std_m == 0:
                continue

            if abs(val - mean_m) > k_sigma * std_m:
                df.loc[i, column] = np.nan
                df.loc[i, f"{column}_Flag"] = "Condition 1"


        # Condition 2: sharp spike flip-flop
        df['std_diff'] = (df[column] - mean) / std
        for i in range(1, len(df) - 1):
            prev_sd = df.loc[i - 1, 'std_diff'] if not pd.isna(df.loc[i - 1, 'std_diff']) else 0
            curr_sd = df.loc[i, 'std_diff']
            next_sd = df.loc[i + 1, 'std_diff'] if not pd.isna(df.loc[i + 1, 'std_diff']) else 0
            if not pd.isna(curr_sd) and (
                (prev_sd < -4 and curr_sd > 4 and next_sd < -4) or
                (prev_sd > 4 and curr_sd < -4 and next_sd > 4)
            ):
                df.loc[i, column] = np.nan
                df.loc[i, f"{column}_Flag"] = "Condition 2" # Flag as Condition 2 (current value as an outlier)
        df.drop(columns=['std_diff'], inplace=True)


    # Detect outliers for precipitation
    if 'Precipitation' in df.columns:
        df['Precipitation_Flag'] = ""

        # Filter out implausibly high precipitation values (e.g., above 150 mm/day)
        precip_threshold = 150  # You can adjust this based on regional context
        df.loc[df['Precipitation'] > precip_threshold, 'Precipitation_Flag'] = "Condition 1"
        df.loc[df['Precipitation'] > precip_threshold, 'Precipitation'] = np.nan

    
    # Ensure Year, Month, Day are int types for list conversion
    df = df.dropna(subset=['Year', 'Month', 'Day'])
    df["Year"] = df["Year"].astype(int)
    df["Month"] = df["Month"].astype(int)
    df["Day"] = df["Day"].astype(int)
        
    # Update data_by_variable with cleaned values
    for var in data_by_variable:
        if var in df.columns:
            records = df[["Year", "Month", "Day", var]].values.tolist()
            cleaned = [[int(y), int(m), int(d), v if not pd.isna(v) else "NaN"]
                    for y, m, d, v in records]
            data_by_variable[var] = cleaned

    # Count the total number of transcribed values (both automatically and manually transcribed) for all the variables
    total_value_counter = {}

    for var in data_by_variable:
        values = df[var] if var in df.columns else pd.Series(dtype=float)

        # Count valid non-NaN values
        total_value_counter[var] = values.notna().sum()

    # Export to SEF per variable
    for var_name, records in data_by_variable.items():
        if not records:
            continue

        sef_df_temp = pd.DataFrame(records, columns=["Year", "Month", "Day", "Value"])
        meta = column_metadata[var_name]

        sef_headers, sef_df = convert_to_sef_with_metadata(
        df=sef_df_temp,
        station_info=station_info,
        temp_column="Value",
        temp_type=meta["vbl"],
        hour=meta["hour"],
        units=meta["units"],
        stat=meta["stat"])

        sef_file = os.path.join(output_folder_path, f"SEF_station_{station}_{var_name}.tsv")
        with open(sef_file, 'w') as f:
            for hkey, hval in sef_headers.items():
                f.write(f"{hkey}\t{hval}\n")
            sef_df.to_csv(f, sep='\t', index=False) # Write the main SEF data with tab separation and include the header row for data columns


    # Save all cleaned variables as Excel files
    for var_name in data_by_variable:
        df_var = pd.DataFrame(data_by_variable[var_name], columns=["Year", "Month", "Day", var_name])
        df_var.to_excel(os.path.join(output_folder_path, f"{var_name}_timeseries.xlsx"), index=False)

    # Add Date column
    df['Date'] = pd.to_datetime(df[['Year', 'Month', 'Day']])

    #***PLOTTING***
    # === Plot 1: Combined Temp + Precip ===
    plot_df = df.set_index('Date')[['Max_Temperature', 'Min_Temperature', 'Avg_Temperature', 'Precipitation']]
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_df['Max_Temperature'].plot(ax=ax, label='Max Temp', color='red')
    ax.fill_between(plot_df.index, plot_df['Max_Temperature'] - uncertainty_margin, plot_df['Max_Temperature'] + uncertainty_margin, color='red', alpha=0.2)
    plot_df['Min_Temperature'].plot(ax=ax, label='Min Temp', color='blue')
    ax.fill_between(plot_df.index, plot_df['Min_Temperature'] - uncertainty_margin, plot_df['Min_Temperature'] + uncertainty_margin, color='blue', alpha=0.2)
    plot_df['Avg_Temperature'].plot(ax=ax, label='Avg Temp', color='orange')
    ax.fill_between(plot_df.index, plot_df['Avg_Temperature'] - uncertainty_margin, plot_df['Avg_Temperature'] + uncertainty_margin, color='orange', alpha=0.2)
    ax_precip = ax.twinx()
    ax_precip.scatter(plot_df.index, plot_df['Precipitation'], marker='x', color='cornflowerblue', label='Precipitation', alpha=0.7)
    ax.set_title(f"Temperature & Precipitation at Station: {station_name}")
    ax.set_ylabel("Temperature (°C)")
    ax_precip.set_ylabel("Precipitation (mm)")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax_precip.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder_path, f"combined_temperature_and_precipitation_plot.jpg"))
    # plt.show()
    plt.close()

    # === Plot 2: Only Temperature ===
    fig, ax = plt.subplots(figsize=(10, 6))
    for col, color in zip(['Max_Temperature', 'Min_Temperature', 'Avg_Temperature'], ['red', 'blue', 'orange']):
        ax.plot(df['Date'], df[col], label=col.replace("_", " "), color=color)
        ax.fill_between(df['Date'], df[col] - uncertainty_margin, df[col] + uncertainty_margin, alpha=0.2, color=color)
    ax.set_title(f"Temperature Time Series at Station: {station_name}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Temperature (°C)")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder_path, f"temperature_plot_station_{station}.jpg"))
    # plt.show()
    plt.close()

    # === Plot 3.1: Precipitation ===
    precip = df[df['Precipitation'] >= 0]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(precip['Date'], precip['Precipitation'], color='cornflowerblue', marker='x', alpha=0.7)
    ax.set_title(f"Precipitation at Station: {station_name}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Precipitation (mm)")
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder_path, f"precipitation_plot_station_{station}.jpg"))
    # plt.show()
    plt.close()


    # === Plot 3.2: Precipitation Trends (Raw Daily Values with Mean & 95% Confidence Band) ===
    if 'Precipitation' in df.columns:
        df['DayOfYear'] = df['Date'].dt.dayofyear
        df['Year_Num'] = df['Year'].astype(int)
        cmap = plt.cm.get_cmap("Blues", df['Year_Num'].nunique())
        year_to_color = dict(zip(sorted(df['Year_Num'].unique()), [cmap(i) for i in range(cmap.N)]))

        fig, ax = plt.subplots(figsize=(12, 6))

        # Plot daily precipitation per year
        for year in sorted(df['Year_Num'].unique()):
            df_year = df[df['Year_Num'] == year]
            ax.scatter(df_year['DayOfYear'], df_year['Precipitation'], label=str(year),
                       color=year_to_color[year], s=5, alpha=0.4)

        # Compute mean and 95% CI per day of year
        mean_by_day = df.groupby('DayOfYear')['Precipitation'].mean()
        lower = df.groupby('DayOfYear')['Precipitation'].quantile(0.025)
        upper = df.groupby('DayOfYear')['Precipitation'].quantile(0.975)

        # Plot mean line and 95% confidence interval band
        ax.plot(mean_by_day.index, mean_by_day.values, color='black', linewidth=2, label='Daily Mean')
        ax.fill_between(mean_by_day.index, lower.values, upper.values, color='gray', alpha=0.3, label='95% CI')

        # Add formatting
        ax.set_xticks([1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335])
        ax.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                            'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
        ax.set_title(f"Daily Precipitation Trends at Station: {station_name}")
        ax.set_xlabel("Month")
        ax.set_ylabel("Precipitation (mm)")
        ax.grid(True)
        # ax.legend(loc='upper left', fontsize=8, ncol=2)
        plt.tight_layout()
        plt.savefig(os.path.join(output_folder_path, f"daily_precipitation_trends_station_{station}.jpg"))
        plt.close()
    

    # === Plot 3.3: Precipitation Anomalies (vs. Long-Term Mean) ===
    if 'Precipitation' in df.columns:
        df_anomaly = df.copy()
        df_anomaly['Date'] = pd.to_datetime(df_anomaly[['Year', 'Month', 'Day']], errors='coerce')
        df_anomaly['Precipitation'] = pd.to_numeric(df_anomaly['Precipitation'], errors='coerce')
        df_anomaly = df_anomaly.dropna(subset=['Date', 'Precipitation'])

        df_anomaly['DayOfYear'] = df_anomaly['Date'].dt.dayofyear
        long_term_mean = df_anomaly.groupby('DayOfYear')['Precipitation'].mean()
        df_anomaly['Anomaly'] = df_anomaly['Precipitation'] - df_anomaly['DayOfYear'].map(long_term_mean)

        valid_years = df_anomaly.groupby('Year')['Precipitation'].count()
        valid_years = valid_years[valid_years > 30].index
        years = sorted(valid_years)

        if len(years) == 0:
            print(f"[WARNING] No valid years with sufficient precipitation data at station {station}. Skipping anomaly plot.")
        else:
            # Define decades and colormap
            decades = {
                "1951–1960": (1951, 1960),
                "1961–1970": (1961, 1970),
                "1971–1980": (1971, 1980),
                "1981–1990": (1981, 1990),
                "1991–2000": (1991, 2000),
                "2001–2010": (2001, 2010),
                "2011–2022": (2011, 2022)
            }

            cmap = plt.cm.get_cmap('Blues', len(decades))  # Use 'Blues' and split into len(decades) shades
            plotted_decades = {}

            fig, ax = plt.subplots(figsize=(14, 6))

            for idx, (label, (start, end)) in enumerate(decades.items()):
                decade_years = [y for y in years if start <= y <= end]
                if not decade_years:
                    continue

                color = cmap(idx)
                plotted_decades[label] = color

                for year in decade_years:
                    yearly_data = df_anomaly[df_anomaly['Year'] == year]
                    ax.plot(yearly_data['DayOfYear'], yearly_data['Anomaly'], color=color, alpha=0.9)

            ax.axhline(0, color='black', linewidth=1)
            ax.set_xticks([1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335])
            ax.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                                'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
            ax.set_title(f"Daily Precipitation Anomalies Compared to Long-term Average – {station_name}")
            ax.set_xlabel("Month")
            ax.set_ylabel("Precipitation Anomaly (mm)")

            # Add decade legend
            legend_handles = [plt.Line2D([0], [0], color=c, label=d, linewidth=3)
                            for d, c in plotted_decades.items()]
            ax.legend(handles=legend_handles, title="Decades", loc="upper left", fontsize=8)

            ax.grid(True)
            plt.tight_layout()
            plt.savefig(os.path.join(output_folder_path, f"precipitation_anomalies_station_{station}.jpg"))
            plt.close()


    # === Plot 4: Yearly Temperature Trends with 14-day Rolling Average (One color per decade) ===
    decade_colormaps = {
        "Max_Temperature": "hot_r",   # reversed autumn
        "Avg_Temperature": "autumn_r",   # reversed summer
        "Min_Temperature": "cool"      # reversed cool
    }

    decades = {
        "1951–1960": (1951, 1960),
        "1961–1970": (1961, 1970),
        "1971–1980": (1971, 1980),
        "1981–1990": (1981, 1990),
        "1991–2000": (1991, 2000),
        "2001–2010": (2001, 2010),
        "2011–2022": (2011, 2022)
    }

    for column in ["Max_Temperature", "Min_Temperature", "Avg_Temperature"]:
        cmap_name = decade_colormaps[column]
        df[column] = pd.to_numeric(df[column], errors='coerce')
        valid_years = sorted(df.dropna(subset=[column])['Year'].unique())

        if len(valid_years) == 0:
            print(f"[WARNING] No valid years with {column} data at station {station}. Skipping plot.")
            continue

        fig, ax = plt.subplots(figsize=(12, 6))

        # Use decade-specific colormap and normalize across N decades
        cmap = plt.cm.get_cmap(cmap_name, len(decades))
        plotted_decades = {}

        for idx, (label, (start, end)) in enumerate(decades.items()):
            df_decade = df[(df["Year"] >= start) & (df["Year"] <= end)]
            decade_years = sorted(df_decade.dropna(subset=[column])['Year'].unique())

            if not decade_years:
                continue

            decade_color = cmap(idx)  # Same color for all years in this decade
            plotted_decades[label] = decade_color

            for year in decade_years:
                df_year = df_decade[df_decade['Year'] == year].copy()
                df_year[f'{column}_14day'] = df_year[column].rolling(window=14, min_periods=1).mean()
                ax.plot(df_year['Date'].dt.dayofyear, df_year[f'{column}_14day'], color=decade_color, alpha=0.9, linewidth=1)

        # Final formatting
        y_min, y_max = ax.get_ylim()
        padding = (y_max - y_min) * 0.2
        ax.set_ylim(y_min - padding, y_max + padding)

        ax.set_xticks([1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335])
        ax.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                            'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])

        ax.set_title(f"{column.replace('_', ' ')} (14-day rolling) Trends at Station: {station_name}")
        ax.set_xlabel("Month")
        ax.set_ylabel(f"{column.replace('_', ' ')} (°C)")

        # Add legend (one entry per decade)
        legend_handles = [plt.Line2D([0], [0], color=color, label=decade, linewidth=3)
                        for decade, color in plotted_decades.items()]
        ax.legend(handles=legend_handles, title="Decades", loc="upper left", fontsize=8)

        ax.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(output_folder_path, f"{column}_trends_14day_station_{station}.jpg"))
        plt.close()



    # === Plot 5: Dry and Wet Bulb Plots ===
    plot_sets = {
        "Dry bulb temperatures": ["Dry_bulb_temp_06h00", "Dry_bulb_temp_15h00", "Dry_bulb_temp_18h00"],
        "Wet bulb temperatures": ["Wet_bulb_temp_06h00", "Wet_bulb_temp_15h00", "Wet_bulb_temp_18h00"],
    }

    for title, columns in plot_sets.items():
        fig, ax = plt.subplots(figsize=(10, 6))
        for col in columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                ax.plot(df['Date'], df[col], label=col.replace('_', ' '))
        ax.set_title(f"{title} at Station: {station_name}")
        ax.set_xlabel("Date")
        ax.set_ylabel("Temperature (°C)")
        ax.legend()
        ax.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(output_folder_path, f"{title.replace(' ', '_').lower()}_plot_station_{station}.jpg"))
        # plt.show()
        plt.close()
    

    

    # Save the cleaned full dataset (needed for trend analysis)
    trend_excel_path = os.path.join(output_folder_path, f"Daily_temperature_and_precipitation_station_{station}.xlsx")
    df.to_excel(trend_excel_path, index=False, sheet_name="Data")

    
    # === Plot 6: Timeseries and Trend lines with slope annotation ===
    df_for_trends = df.copy()

    # 6.1 Mean monthly timeseries
    timeseries_monthly_mean_temperatures =plot_monthly_mean_temperatures(df_for_trends, output_folder_path, station, station_name)
    timeseries_monthly_mean_precipitation = plot_monthly_precipitation(df_for_trends, output_folder_path, station, station_name)

    # Analyze and plot temperature trends
    # 6.2: Linear Regression
    temperature_trend_slopes_with_linear_regression = analyze_temperature_trends_with_linear_regression(df_for_trends, output_folder_path, station, station_name)
    # 6.3: Theil-Sen Estimator
    temperature_trend_slopes_with_theilsen = analyze_temperature_trends_with_theilsen(df_for_trends, output_folder_path, station, station_name)
    # Theil-Sen Estimator for a specific period
    period_suffix = "_p1961_1990"
    temperature_trend_slopes_with_theilsen_for_a_specific_period = analyze_temperature_trends_with_theilsen_for_specific_period(df_for_trends, output_folder_path, station, station_name, station_info, periods = None)

    # 6.4 Precipitation_trends
    precipitation_trend_slopes_with_theilsen = analyze_monthly_precipitation_trend_theilsen(df_for_trends, output_folder_path, station, station_name)


    # Scaling the distributions
    # 6.5 Frequency of hot and cold extremes over time
    frequency_of_extremes_over_time = plot_temperature_extremes_three_panel(df_for_trends, output_folder_path, station, station_name)
    # 6.6 Shift in trend distribution
    # shift_in_trend_distribution = plot_full_period_trend_distribution_three_panel(df_for_trends, output_folder_path, station, station_name)
    
    shift_in_temperature_distribution = plot_temperature_distribution_shift_by_decade(df_for_trends, output_folder_path, station, station_name)

    box_plot_temperature_distribution = plot_temperature_distribution_boxplots_by_decade(df_for_trends, output_folder_path, station, station_name)


    # To return dictionary with station information and theilsen slopes per temperature type for the particular station per year
    return {
    "station_id": station,
    "station_name": station_info["name"],
    "lat": station_info["latitude"],
    "lon": station_info["longitude"],
    "trend_max_temperature": temperature_trend_slopes_with_theilsen.get("trend_max_temperature", {}).get("theil_slope"),
    "trend_min_temperature": temperature_trend_slopes_with_theilsen.get("trend_min_temperature", {}).get("theil_slope"),
    "trend_avg_temperature": temperature_trend_slopes_with_theilsen.get("trend_avg_temperature", {}).get("theil_slope"),
    "trend_TXx": temperature_trend_slopes_with_theilsen.get("trend_TXx"),
    "trend_TNn": temperature_trend_slopes_with_theilsen.get("trend_TNn"),
    "years_span_max": temperature_trend_slopes_with_theilsen.get("trend_max_temperature", {}).get("data_years_span"),
    "years_span_min": temperature_trend_slopes_with_theilsen.get("trend_min_temperature", {}).get("data_years_span"),
    "years_span_avg": temperature_trend_slopes_with_theilsen.get("trend_avg_temperature", {}).get("data_years_span"),
    "years_span_TXx": temperature_trend_slopes_with_theilsen.get("years_span_TXx"),
    "years_span_TNn": temperature_trend_slopes_with_theilsen.get("years_span_TNn"),
    f"trend_max_temperature{period_suffix}": temperature_trend_slopes_with_theilsen_for_a_specific_period.get(f"trend_max_temperature{period_suffix}"),
    f"trend_min_temperature{period_suffix}": temperature_trend_slopes_with_theilsen_for_a_specific_period.get(f"trend_min_temperature{period_suffix}"),
    f"trend_avg_temperature{period_suffix}": temperature_trend_slopes_with_theilsen_for_a_specific_period.get(f"trend_avg_temperature{period_suffix}"),
    "data": df_for_trends,
    "green_cell_count": green_cell_counter,
    "total_value_count": total_value_counter,
    "gap_years_max": temperature_trend_slopes_with_theilsen.get("trend_max_temperature", {}).get("gap_years"),
    "gap_years_min": temperature_trend_slopes_with_theilsen.get("trend_min_temperature", {}).get("gap_years"),
    "gap_years_avg": temperature_trend_slopes_with_theilsen.get("trend_avg_temperature", {}).get("gap_years"),
    "gap_years_TXx": temperature_trend_slopes_with_theilsen.get("gap_years_TXx"),
    "gap_years_TNn": temperature_trend_slopes_with_theilsen.get("gap_years_TNn")}






# def plot_trend_interpolation_map(trend_df, region_shapefile_path, output_folder_path):
#     """
#     Plot interpolated warming trends (Tx, Tn, Tavg) using Cartopy with DRC shapefile.

#     Parameters
#     ----------
#     trend_df : pd.DataFrame
#         DataFrame with columns: ['station_id', 'station_name', 'lat', 'lon', 'trend_tx', 'trend_tn', 'trend_tavg']
#     drc_shapefile_path : str
#         Path to the shapefile of the DRC border.
#     output_folder_path : str
#         Directory to save the output figure.
#     """
#     os.makedirs(output_folder_path, exist_ok=True)

#     variables = {
#         'trend_tx': 'Max Temperature Trend (°C/yr)',
#         'trend_tn': 'Min Temperature Trend (°C/yr)',
#         'trend_tavg': 'Avg Temperature Trend (°C/yr)'
#     }

#     fig, axes = plt.subplots(1, 3, figsize=(18, 6), subplot_kw={'projection': ccrs.PlateCarree()})

#     for ax, (var_key, title) in zip(axes, variables.items()):
#         ax.set_title(title)
#         ax.set_extent([12, 32, -14, 6], crs=ccrs.PlateCarree())
#         ax.add_feature(cfeature.BORDERS, linestyle=':')
#         ax.add_feature(cfeature.COASTLINE)
#         ax.add_feature(cfeature.LAND, edgecolor='black', facecolor='lightgray')
#         ax.add_feature(cfeature.LAKES, edgecolor='black', facecolor='none')
#         ax.add_feature(cfeature.RIVERS)

#         # Add DRC shapefile
#         region_shape = ShapelyFeature(Reader(region_shapefile_path).geometries(),
#                                    ccrs.PlateCarree(), edgecolor='black', facecolor='none', linewidth=1.2)
#         ax.add_feature(region_shape)

#         # Extract valid data
#         subset = trend_df.dropna(subset=[var_key])
#         lons = subset["lon"].values
#         lats = subset["lat"].values
#         values = subset[var_key].values

#         # Grid interpolation
#         xi = np.linspace(lons.min(), lons.max(), 100)
#         yi = np.linspace(lats.min(), lats.max(), 100)
#         xi, yi = np.meshgrid(xi, yi)
#         zi = griddata((lons, lats), values, (xi, yi), method='cubic')

#         # Contour plot
#         contour = ax.contourf(xi, yi, zi, cmap='plasma', transform=ccrs.PlateCarree(), levels=20)
#         plt.colorbar(contour, ax=ax, orientation='vertical', shrink=0.8)

#         # Add station locations
#         ax.scatter(lons, lats, color='black', edgecolors='white', s=40, label='Stations')

#     plt.tight_layout()
#     save_path = os.path.join(output_folder_path, "spatial_trend_interpolation.jpg")
#     plt.savefig(save_path, dpi=300)
#     plt.close()
#     print(f"[INFO] Interpolated trend map saved at: {save_path}")




# def plot_trend_interpolation_map(trend_df, region_shapefile_path, output_folder_path):
#     """
#     Plot interpolated warming trends (Max, Min, Avg Temperature) using Cartopy with DRC shapefile.

#     Parameters
#     ----------
#     trend_df : pd.DataFrame
#         DataFrame with columns: ['station_id', 'station_name', 'lat', 'lon',
#                                  'trend_max_temperature', 'trend_min_temperature', 'trend_avg_temperature']
#     region_shapefile_path : str
#         Path to the shapefile of the DRC border.
#     output_folder_path : str
#         Directory to save the output figure.
#     """

#     os.makedirs(output_folder_path, exist_ok=True)

#     variables = {
#         'trend_max_temperature': 'Max Temperature Trend (°C/yr)',
#         'trend_min_temperature': 'Min Temperature Trend (°C/yr)',
#         'trend_avg_temperature': 'Avg Temperature Trend (°C/yr)'
#     }

#     fig, axes = plt.subplots(1, 3, figsize=(18, 6), subplot_kw={'projection': ccrs.PlateCarree()})

#     for ax, (var_key, title) in zip(axes, variables.items()):
#         ax.set_title(title)
#         ax.set_extent([12, 32, -14, 6], crs=ccrs.PlateCarree())
#         # ax.add_feature(cfeature.BORDERS, linestyle=':')
#         ax.add_feature(cfeature.COASTLINE)
#         ax.add_feature(cfeature.LAND, edgecolor='black', facecolor='lightgray')
#         ax.add_feature(cfeature.LAKES, edgecolor='blue', facecolor='blue')
#         ax.add_feature(cfeature.RIVERS)

#         # Add DRC shapefile
#         region_shape = ShapelyFeature(
#             Reader(region_shapefile_path).geometries(),
#             ccrs.PlateCarree(), edgecolor='black', facecolor='none', linewidth=1.2
#         )
#         ax.add_feature(region_shape)

#         # Ensure required columns are present
#         required_columns = ['lat', 'lon', var_key]
#         for col in required_columns:
#             if col not in trend_df.columns:
#                 print(f"[WARNING] Missing column '{col}' in trend_df. Skipping variable: {var_key}")
#                 continue

#         # Drop rows with missing trend or missing lat/lon
#         subset = trend_df.dropna(subset=required_columns)
#         if subset.empty:
#             print(f"[WARNING] No valid data for {var_key} after filtering missing lat/lon. Skipping.")
#             continue

#         lons = subset["lon"].values
#         lats = subset["lat"].values
#         values = subset[var_key].values

#         # Grid interpolation
#         xi = np.linspace(lons.min(), lons.max(), 100)
#         yi = np.linspace(lats.min(), lats.max(), 100)
#         xi, yi = np.meshgrid(xi, yi)
#         zi = griddata((lons, lats), values, (xi, yi), method='cubic')

#         # Contour plot
#         contour = ax.contourf(xi, yi, zi, cmap='plasma', transform=ccrs.PlateCarree(), levels=20)
#         plt.colorbar(contour, ax=ax, orientation='vertical', shrink=0.8)

#         # Add station locations
#         ax.scatter(lons, lats, facecolor='black', edgecolors='white', s=40, linewidth=1.2, label='Stations', zorder=3)

#     plt.tight_layout()
#     save_path = os.path.join(output_folder_path, "spatial_trend_interpolation.jpg")
#     plt.savefig(save_path, dpi=300)
#     plt.close()


#     ## Second plot with TXx and TNn
#     second_variables = {
#         'trend_TXx': 'TXx Trend (°C/yr)',
#         'trend_TNn': 'TNn Trend (°C/yr)',
#     }

#     fig, axes = plt.subplots(1, 2, figsize=(18, 6), subplot_kw={'projection': ccrs.PlateCarree()})

#     for ax, (var_key, title) in zip(axes, second_variables.items()):
#         ax.set_title(title)
#         ax.set_extent([12, 32, -14, 6], crs=ccrs.PlateCarree())
#         # ax.add_feature(cfeature.BORDERS, linestyle=':')
#         ax.add_feature(cfeature.COASTLINE)
#         ax.add_feature(cfeature.LAND, edgecolor='black', facecolor='lightgray')
#         ax.add_feature(cfeature.LAKES, edgecolor='blue', facecolor='blue')
#         ax.add_feature(cfeature.RIVERS)

#         # Add DRC shapefile
#         region_shape = ShapelyFeature(
#             Reader(region_shapefile_path).geometries(),
#             ccrs.PlateCarree(), edgecolor='black', facecolor='none', linewidth=1.2
#         )
#         ax.add_feature(region_shape)

#         # Ensure required columns are present
#         required_columns = ['lat', 'lon', var_key]
#         for col in required_columns:
#             if col not in trend_df.columns:
#                 print(f"[WARNING] Missing column '{col}' in trend_df. Skipping variable: {var_key}")
#                 continue

#         # Drop rows with missing trend or missing lat/lon
#         subset = trend_df.dropna(subset=required_columns)
#         if subset.empty:
#             print(f"[WARNING] No valid data for {var_key} after filtering missing lat/lon. Skipping.")
#             continue

#         lons = subset["lon"].values
#         lats = subset["lat"].values
#         values = subset[var_key].values

#         # Grid interpolation
#         xi = np.linspace(lons.min(), lons.max(), 100)
#         yi = np.linspace(lats.min(), lats.max(), 100)
#         xi, yi = np.meshgrid(xi, yi)
#         zi = griddata((lons, lats), values, (xi, yi), method='cubic')

#         # Contour plot
#         contour = ax.contourf(xi, yi, zi, cmap='plasma', transform=ccrs.PlateCarree(), levels=20)
#         plt.colorbar(contour, ax=ax, orientation='vertical', shrink=0.8)

#         # Add station locations
#         ax.scatter(lons, lats, facecolor='black', edgecolors='white', s=40, linewidth=1.2, label='Stations', zorder=3)

#     plt.tight_layout()
#     save_path = os.path.join(output_folder_path, "spatial_TXx_and_TNn_trend_interpolation.jpg")
#     plt.savefig(save_path, dpi=300)
#     plt.close()

#     print(f"[INFO] Interpolated trend map saved at: {save_path}")



def plot_trend_interpolation_map(trend_df, region_shapefile_path, output_folder_path):
    """
    Plot interpolated warming trends (Max, Min, Avg Temperature) clipped to DRC border.

    Parameters
    ----------
    trend_df : pd.DataFrame
        DataFrame with columns: ['station_id', 'station_name', 'lat', 'lon',
                                 'trend_max_temperature', 'trend_min_temperature', 'trend_avg_temperature']
    region_shapefile_path : str
        Path to the shapefile of the DRC border.
    output_folder_path : str
        Directory to save the output figure.
    """

    os.makedirs(output_folder_path, exist_ok=True)

    variables = {
        'trend_max_temperature': 'Tx',
        'trend_min_temperature': 'Tn',
        'trend_avg_temperature': 'Tavg'
    }

    fig, axes = plt.subplots(1, 3, figsize=(25, 6), subplot_kw={'projection': ccrs.PlateCarree()})

    for ax, (var_key, title) in zip(axes, variables.items()):
        ax.set_title(title, fontsize = 16)
        ax.set_extent([12, 32, -14, 6], crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.COASTLINE)
        ax.add_feature(cfeature.LAND, edgecolor='black', facecolor='lightgray')
        ax.add_feature(cfeature.LAKES, edgecolor='blue', facecolor='blue')
        ax.add_feature(cfeature.RIVERS)

        # Load DRC shape
        region_reader = Reader(region_shapefile_path)
        region_geom = list(region_reader.geometries())[0]  # Assuming single polygon
        region_feature = ShapelyFeature([region_geom], ccrs.PlateCarree(), edgecolor='black', facecolor='none', linewidth=1.2)
        ax.add_feature(region_feature)

        # Filter valid station data
        required_columns = ['lat', 'lon', 'station_id', var_key]
        if not all(col in trend_df.columns for col in required_columns):
            print(f"[WARNING] Missing required columns for {var_key}. Skipping.")
            continue
        
        # Minimum years required for trend analysis
        min_years_required = 25
        # Maximum allowable internal gap
        max_gap_years = 10

        subset = trend_df.dropna(subset=required_columns)
        subset = subset[subset[f"years_span_{var_key.split('_')[1]}"] >= min_years_required]

        # exclude the other stations that have more than 25 min years and less than 10 gap years, but have more than 2 gap years without a long timeseries after the gap of atleast 10 years
        # keep the ids below. We have checked these manually to ensure they are okay to be included in the analysis
        # keep_ids = {004, 903, 605, 304, 301, 601, 203, 504, 501, 402, 106, 701, 602, 205, 603, 302, 503, 405, 104, 101, 001}
        # # keep ONLY these station IDs
        # subset = subset[subset["station_id"].astype(str).isin({str(i) for i in keep_ids})]

        # match the padding in your data (e.g., 3 digits)
        keep_ids_str = {"004", "903", "605", "304", "301", "601", "203", "504", "501",
                        "402", "106", "701", "602", "205", "603", "302", "503", "405",
                        "104", "101", "001"}

        subset = subset[
            subset["station_id"].astype(str).str.zfill(3).isin(keep_ids_str)
        ]
        
        # gap filter (expects gap_years_max/min/avg in trend_df)
        gap_col = f"gap_years_{var_key.split('_')[1]}"
        if gap_col in subset.columns:
            subset = subset[subset[gap_col] <= max_gap_years]
        else:
            # if the column is missing, be conservative and drop nothing (or choose to drop all)
            pass

        if subset.empty:
            print(f"[WARNING] No valid data for {var_key}. Skipping.")
            continue

        lons = subset["lon"].values
        lats = subset["lat"].values
        values = subset[var_key].values

        # Use DRC polygon bounds as primary extent
        minx, miny, maxx, maxy = region_geom.bounds

        # Create buffered interpolation grid
        buffer_deg = 5.0
        # min_lon, max_lon = lons.min() - buffer_deg, lons.max() + buffer_deg
        # min_lat, max_lat = lats.min() - buffer_deg, lats.max() + buffer_deg

        # xi = np.linspace(min_lon, max_lon, 200)
        # yi = np.linspace(min_lat, max_lat, 200)

        min_lon, max_lon = minx - buffer_deg, maxx + buffer_deg
        min_lat, max_lat = miny - buffer_deg, maxy + buffer_deg

        grid_res = 0.1  # degrees, ~9–11 km
        # Make sure we include the upper bound
        xi = np.arange(min_lon, max_lon + grid_res, grid_res)
        yi = np.arange(min_lat, max_lat + grid_res, grid_res)

        xi, yi = np.meshgrid(xi, yi)

        # # Interpolate
        # zi_lin   = griddata((lons, lats), values, (xi, yi), method='linear')
        # zi_near  = griddata((lons, lats), values, (xi, yi), method='nearest')
        # # # Use nearest only where linear is NaN
        # # zi = np.where(np.isnan(zi_lin), zi_near, zi_lin)

        # # Nearest interpolation (more stable with sparse data)
        # zi = griddata((lons, lats), values, (xi, yi), method='linear')
        rbf = Rbf(lons, lats, values, function='linear', smooth = 0.1)  # or 'linear', 'multiquadric', 'gaussian'.  # small smoothing in °C/decade units
        zi = rbf(xi, yi)

        # Mask outside DRC using shapely.vectorized
        mask = shapely.vectorized.contains(region_geom, xi, yi)
        zi_masked = np.where(mask, zi, np.nan)

        # Plot contour
        # contour = ax.contourf(xi, yi, zi_masked, cmap='plasma', transform=ccrs.PlateCarree(), levels=20)
        # Create a modified RdBu without white
        colors = plt.get_cmap('RdBu_r')(np.linspace(0.05, 0.95, 256))  # skip pure white center
        custom_cmap = LinearSegmentedColormap.from_list('RdBu_custom', colors)
        # contour = ax.contourf(xi, yi, zi_masked, cmap=custom_cmap, transform=ccrs.PlateCarree(), levels=20)
        # plt.colorbar(contour, ax=ax, orientation='vertical', shrink=0.8)
        
        # Colorbar settings
        vmin, vmax = -0.5, 0.5  # Trends ranging from -0.5 to 0.5 degree change per decade
        norm = TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
        levels = np.linspace(vmin, vmax, 11)

        # Contour plot
        contour = ax.contourf(xi, yi, zi_masked, cmap=custom_cmap, norm=norm, levels=levels,transform=ccrs.PlateCarree(), extend='both')

        # # Colorbar
        # plt.colorbar(contour, ax=ax, orientation='vertical', shrink=0.8, extend='both')
        # Colorbar
        cbar = plt.colorbar(contour, ax=ax, orientation='vertical', shrink=0.9)
        cbar.set_label('Trend (°C/decade)', rotation=90, labelpad=10, fontsize=16)
        # Increase tick number font size
        cbar.ax.tick_params(labelsize=16)
        cbar.ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))

        # Plot stations
        ax.scatter(lons, lats, facecolor='black', edgecolors='white', s=40, linewidth=1.2, zorder=3)

    plt.tight_layout()
    save_path = os.path.join(output_folder_path, "spatial_trend_interpolation.jpg")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[INFO] Interpolated trend map saved at: {save_path}")

    ## Second plot with TXx and TNn
    second_variables = {
        'trend_TXx': 'TXx Trend (°C/decade)',
        'trend_TNn': 'TNn Trend (°C/decade)',
    }

    fig, axes = plt.subplots(1, 2, figsize=(18, 6), subplot_kw={'projection': ccrs.PlateCarree()})

    for ax, (var_key, title) in zip(axes, second_variables.items()):
        ax.set_title(title)
        ax.set_extent([12, 32, -14, 6], crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.COASTLINE)
        ax.add_feature(cfeature.LAND, edgecolor='black', facecolor='lightgray')
        ax.add_feature(cfeature.LAKES, edgecolor='blue', facecolor='blue')
        ax.add_feature(cfeature.RIVERS)

        # Load DRC shape
        region_reader = Reader(region_shapefile_path)
        region_geom = list(region_reader.geometries())[0]  # Assuming single polygon
        region_feature = ShapelyFeature([region_geom], ccrs.PlateCarree(), edgecolor='black', facecolor='none', linewidth=1.2)
        ax.add_feature(region_feature)

        # Filter valid station data
        required_columns = ['lat', 'lon', var_key]
        if not all(col in trend_df.columns for col in required_columns):
            print(f"[WARNING] Missing required columns for {var_key}. Skipping.")
            continue
        
        # Minumum years required for span
        min_years_required = 25 
        # Maximum allowable internal gap
        max_gap_years = 10

        subset = trend_df.dropna(subset=required_columns)
        
        # Handle TXx and TNn separately, to check for minimum span required for trend
        if var_key == "trend_TXx":
            if "years_span_TXx" in subset.columns:
                subset = subset[subset["years_span_TXx"] >= min_years_required]
            if "gap_years_TXx" in subset.columns:
                subset = subset[subset["gap_years_TXx"] <= max_gap_years]

        elif var_key == "trend_TNn":
            if "years_span_TNn" in subset.columns:
                subset = subset[subset["years_span_TNn"] >= min_years_required]
            if "gap_years_TNn" in subset.columns:
                subset = subset[subset["gap_years_TNn"] <= max_gap_years]

        if subset.empty:
            print(f"[WARNING] No valid data for {var_key}. Skipping.")
            continue

        lons = subset["lon"].values
        lats = subset["lat"].values
        values = subset[var_key].values

        # Create buffered interpolation grid
        buffer_deg = 5.0
        # min_lon, max_lon = lons.min() - buffer_deg, lons.max() + buffer_deg
        # min_lat, max_lat = lats.min() - buffer_deg, lats.max() + buffer_deg

        # xi = np.linspace(min_lon, max_lon, 200)
        # yi = np.linspace(min_lat, max_lat, 200)

        # Use DRC polygon bounds as primary extent
        minx, miny, maxx, maxy = region_geom.bounds

        min_lon, max_lon = minx - buffer_deg, maxx + buffer_deg
        min_lat, max_lat = miny - buffer_deg, maxy + buffer_deg

        grid_res = 0.1  # degrees, ~9–11 km
        # Make sure we include the upper bound
        xi = np.arange(min_lon, max_lon + grid_res, grid_res)
        yi = np.arange(min_lat, max_lat + grid_res, grid_res)

        xi, yi = np.meshgrid(xi, yi)

        # # Interpolate
        # zi_lin   = griddata((lons, lats), values, (xi, yi), method='linear')
        # zi_near  = griddata((lons, lats), values, (xi, yi), method='nearest')
        # # Use nearest only where linear is NaN
        # zi = np.where(np.isnan(zi_lin), zi_near, zi_lin)

        # # Nearest interpolation (more stable with sparse data)
        # zi = griddata((lons, lats), values, (xi, yi), method='linear')
        rbf = Rbf(lons, lats, values, function='multiquadric', smooth = 0.1)  # or 'linear', 'gaussian'  # small smoothing in °C/decade units
        zi = rbf(xi, yi)

        # Mask outside DRC using shapely.vectorized
        mask = shapely.vectorized.contains(region_geom, xi, yi)
        zi_masked = np.where(mask, zi, np.nan)

        # Plot contour
        # contour = ax.contourf(xi, yi, zi_masked, cmap='plasma', transform=ccrs.PlateCarree(), levels=20)
        # Create a modified RdBu without white
        colors = plt.get_cmap('RdBu_r')(np.linspace(0.05, 0.95, 256))  # skip pure white center
        custom_cmap = LinearSegmentedColormap.from_list('RdBu_custom', colors)
        # contour = ax.contourf(xi, yi, zi_masked, cmap=custom_cmap, transform=ccrs.PlateCarree(), levels=20)
        # plt.colorbar(contour, ax=ax, orientation='vertical', shrink=0.8)

        # Colorbar settings
        vmin, vmax = -0.5, 0.5  # Trends ranging from -1 to 1 degree change per decade
        norm = TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
        levels = np.linspace(vmin, vmax, 11)

        # Contour plot
        contour = ax.contourf(xi, yi, zi_masked, cmap=custom_cmap, norm=norm, levels=levels,transform=ccrs.PlateCarree(), extend='both')

        # # Colorbar
        # plt.colorbar(contour, ax=ax, orientation='vertical', shrink=0.8, extend='both')
        # Colorbar
        cbar = plt.colorbar(contour, ax=ax, orientation='vertical', shrink=0.9)
        cbar.set_label('Trend (°C/decade)', rotation=90, labelpad=10, fontsize=16)
        # Increase tick number font size
        cbar.ax.tick_params(labelsize=16)
        cbar.ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))

        # Plot stations
        ax.scatter(lons, lats, facecolor='black', edgecolors='white', s=40, linewidth=1.2, zorder=3)

    plt.tight_layout()
    save_path = os.path.join(output_folder_path, "spatial_TXx_and_TNn_trend_interpolation.jpg")
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"[INFO] Interpolated trend map saved at: {save_path}")



def plot_trend_interpolation_map_specific_period(trend_df,
                                 region_shapefile_path,
                                 output_folder_path,
                                 period_suffix: str = "_p1961_1990",
                                 min_years_required: int = 25,
                                 max_gap_years: int = 10):
    """
    period_suffix: "" for full record, or e.g. "_p1961_1990" for common window.
    Expects columns like:
      trend_max_temperature{suffix}, years_span_max_temperature{suffix}, gap_years_max_temperature{suffix}
    """

    os.makedirs(output_folder_path, exist_ok=True)

    variables = {
        f'trend_max_temperature{period_suffix}': 'Tx',
        f'trend_min_temperature{period_suffix}': 'Tn',
        f'trend_avg_temperature{period_suffix}': 'Tavg',
    }

    # NEW: panel labels
    panel_labels = ['a)', 'b)', 'c)']

    fig, axes = plt.subplots(1, 3, figsize=(25, 6), subplot_kw={'projection': ccrs.PlateCarree()})

    region_reader = Reader(region_shapefile_path)
    region_geom = list(region_reader.geometries())[0]

    # for ax, (var_key, title) in zip(axes, variables.items()):
    for i, (ax, (var_key, title)) in enumerate(zip(axes, variables.items())):

        # NEW: add a), b), c) on the left of each panel
        ax.text(
            0.0, 1.01,                 # a bit left and above the axes
            panel_labels[i],
            transform=ax.transAxes,
            fontsize=18,
            ha='right', va='bottom'
        )

        ax.set_title(title, fontsize = 18)
        ax.set_extent([12, 32, -14, 6], crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.COASTLINE)
        ax.add_feature(cfeature.LAND, edgecolor='black', facecolor='lightgray')
        ax.add_feature(cfeature.LAKES, edgecolor='blue', facecolor='blue')
        ax.add_feature(cfeature.RIVERS)
        region_feature = ShapelyFeature([region_geom], ccrs.PlateCarree(), edgecolor='black', facecolor='none', linewidth=1.2)
        ax.add_feature(region_feature)

        base = var_key.replace("trend_", "")  # e.g., "max_temperature_p1961_1990"
        yrs_col = f"years_span_{base}"
        gap_col = f"gap_years_{base}"

        req = ['lat', 'lon', 'station_id', var_key]
        subset = trend_df.dropna(subset=req).copy()
        if yrs_col in subset.columns:
            subset = subset[subset[yrs_col] >= min_years_required]
        if gap_col in subset.columns:
            subset = subset[subset[gap_col] <= max_gap_years]

        # (optional) keep_ids filtering like you already have
        keep_ids_str = {"903","605","304","301","601","504","501","106","701","602","205","603","302","204","503","405","104","101","001"}
        subset = subset[subset["station_id"].astype(str).str.zfill(3).isin(keep_ids_str)]

        if subset.empty:
            print(f"[WARNING] No valid data for {var_key}. Skipping.")
            continue

        lons = subset["lon"].to_numpy()
        lats = subset["lat"].to_numpy()
        vals = subset[var_key].to_numpy()

        # grid covering DRC with buffer
        minx, miny, maxx, maxy = region_geom.bounds
        buffer_deg = 5.0
        xi = np.arange(minx - buffer_deg, maxx + buffer_deg + 0.1, 0.1)
        yi = np.arange(miny - buffer_deg, maxy + buffer_deg + 0.1, 0.1)
        XI, YI = np.meshgrid(xi, yi)

        rbf = Rbf(lons, lats, vals, function='linear', smooth=0.1)
        Z = rbf(XI, YI)

        mask = shapely.vectorized.contains(region_geom, XI, YI)
        Z = np.where(mask, Z, np.nan)

        # RdBu without white center
        cm = plt.get_cmap('RdBu_r')(np.linspace(0.05, 0.95, 256))
        custom = LinearSegmentedColormap.from_list('RdBu_custom', cm)

        vmin, vmax = -0.5, 0.5
        norm = TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
        levels = np.linspace(vmin, vmax, 11)

        cf = ax.contourf(XI, YI, Z, cmap=custom, norm=norm, levels=levels,
                         transform=ccrs.PlateCarree(), extend='both')
        cbar = plt.colorbar(cf, ax=ax, orientation='vertical', shrink=0.9)
        cbar.set_label('Trend (°C/decade)', rotation=90, labelpad=10, fontsize=18)
        # Increase tick number font size
        cbar.ax.tick_params(labelsize=18)
        cbar.ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))

        ax.scatter(lons, lats, facecolor='black', edgecolors='white', s=40, linewidth=1.2, zorder=3)

    plt.tight_layout()
    out = os.path.join(output_folder_path, f"spatial_trend_interpolation_{period_suffix}.jpg")
    plt.savefig(out, dpi=300); plt.close()
    print(f"[INFO] Interpolated trend map saved at: {out}")




def plot_trend_boxplot_by_station(trend_df, output_folder_path):

    trend_df_cleaned = trend_df.dropna(subset=[
        "trend_max_temperature", "trend_min_temperature", "trend_avg_temperature"
    ], how="all")

    data_to_plot = {
        "Tx (Max Temp)": trend_df_cleaned["trend_max_temperature"].dropna(),
        "Tn (Min Temp)": trend_df_cleaned["trend_min_temperature"].dropna(),
        "Tavg (Avg Temp)": trend_df_cleaned["trend_avg_temperature"].dropna()
    }

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.boxplot(data_to_plot.values(), labels=data_to_plot.keys(), showfliers=True)
    ax.set_ylabel("Trend (°C/year)")
    ax.set_title("Distribution of Station Trends (Theil–Sen)")
    ax.grid(True)

    plt.tight_layout()
    save_path = os.path.join(output_folder_path, "trend_boxplot_considering_all_stations.jpg")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[INFO] Boxplot saved to {save_path}")

    
    ## Second plot with TXx and TNn
    trend_df_cleaned = trend_df.dropna(subset=[
        "trend_TXx", "trend_TNn"
    ], how="all")

    data_to_plot = {
        "TXx (Annual Max)": trend_df_cleaned["trend_TXx"].dropna(),
        "TNn (Annual Min)": trend_df_cleaned["trend_TNn"].dropna(),
    }

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.boxplot(data_to_plot.values(), labels=data_to_plot.keys(), showfliers=True)
    ax.set_ylabel("Trend (°C/year)")
    ax.set_title("Distribution of Station Trends (Theil–Sen)")
    ax.grid(True)

    plt.tight_layout()
    save_path = os.path.join(output_folder_path, "trend_boxplot_for_TXx_and_TNn_considering_all_stations.jpg")
    plt.savefig(save_path, dpi=300)
    plt.close()