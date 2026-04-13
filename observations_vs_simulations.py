import os
import pandas as pd
import re
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import theilslopes
import xarray as xr
from matplotlib.colors import TwoSlopeNorm
from matplotlib.colors import BoundaryNorm
from matplotlib.ticker import FormatStrFormatter
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.io.shapereader import Reader
from cartopy.feature import ShapelyFeature
import shapely.vectorized


from data_formatting_and_upload import *


# def compute_theilsen(df, column):
#     """Compute Theil–Sen slope in °C/decade for a column."""
#     valid = df[column].dropna()
#     if len(valid) < 2:
#         return None
#     x = (df["Date"] - df["Date"].min()).dt.days.values
#     y = df[column].values
#     slope, _, _, _ = theilslopes(y, x)
#     return slope / 365.25 * 10  # Convert to °C/decade

def compute_theilsen(df, column):
    """Compute Theil–Sen slope in °C/decade for a column."""
    valid_df = df[["Date", column]].dropna()
    if len(valid_df) < 2:
        return None

    x = (valid_df["Date"] - valid_df["Date"].min()).dt.days.values 
    y = valid_df[column].values
    # Theil–Sen estimation
    theil_slope, intercept, _, _ = theilslopes(y, x, 0.95)
    theil_slope_decade = theil_slope * 365.25 * 10  # convert to °C/decade
    theil_pred = intercept + theil_slope * x

    return theil_slope_decade, valid_df["Date"], theil_pred

def compute_theilsen_on_dates(df, column, valid_dates):
    """Compute Theil–Sen slope (°C/decade) for ERA5 data `column` but only on `valid_dates` (dates also with observations)."""
    subset = df[df["Date"].isin(valid_dates)][["Date", column]].dropna()
    if len(subset) < 2:
        return None, None, None
    return compute_theilsen(subset, column)  # returns (slope_decade, dates, y_pred)

def load_era5_time_series(variable, lat, lon, start_date, end_date, era5_dir):
    """Extract ERA5 daily timeseries for a variable at given lat/lon."""

    var_map = {
        "Max_Temperature": "t2m_daily_max_",
        "Min_Temperature": "t2m_daily_min_",
        "Avg_Temperature": "t2m_daily_mean_"
    }
    subfolder_map = {
        "Max_Temperature": "daily_max_temperature",
        "Min_Temperature": "daily_min_temperature",
        "Avg_Temperature": "daily_mean_temperature"
    }

    file_prefix = var_map[variable]
    subdir = os.path.join(era5_dir, subfolder_map[variable])
    all_files = sorted([f for f in os.listdir(subdir) if f.startswith(file_prefix)])

    dfs = []
    for fname in all_files:
        ds = xr.open_dataset(os.path.join(subdir, fname))
        ds = ds.sel(latitude=lat, longitude=lon, method='nearest')
        df = ds.to_dataframe().reset_index()
        df = df[["time", "t2m"]].rename(columns={"time": "Date", "t2m": f"ERA5_{variable}"})
        dfs.append(df)

    full_df = pd.concat(dfs)
    full_df = full_df[(full_df["Date"] >= start_date) & (full_df["Date"] <= end_date)]
    return full_df




# def plot_observed_vs_era5(df, outdir, station_name):
#     """
#     Plot observed vs ERA5 timeseries with Theil–Sen trend lines.
#     Returns a dict of slopes in °C/decade:
#       {
#         "Tx":   {"obs": <float or None>, "era5_masked": <float or None>},
#         "Tn":   {"obs": ...}, "Tavg": {...}
#       }
#     """
#     os.makedirs(outdir, exist_ok=True)
#     fig, axes = plt.subplots(3, 1, figsize=(13, 11), sharex=True)

#     specs = [
#         ("Max_Temperature", "ERA5_Max_Temperature", "Daily Max Temp (°C)", "Tx"),
#         ("Min_Temperature", "ERA5_Min_Temperature", "Daily Min Temp (°C)", "Tn"),
#         ("Avg_Temperature", "ERA5_Avg_Temperature", "Daily Avg Temp (°C)", "Tavg")
#     ]

#     slope_out = {"Tx": {"obs": None, "era5_masked": None},
#                  "Tn": {"obs": None, "era5_masked": None},
#                  "Tavg": {"obs": None, "era5_masked": None}}

#     for ax, (obs_col, era_col, ylabel, key) in zip(axes, specs):
#         obs_df = df[["Date", obs_col]].dropna().sort_values("Date")
#         era_df = df[["Date", era_col]].dropna().sort_values("Date")

#         if era_df.empty and obs_df.empty:
#             ax.set_title(f"{ylabel} - No data available")
#             continue

#         # Draw full ERA5 line for context
#         if not era_df.empty:
#             ax.plot(era_df["Date"], era_df[era_col], label="ERA5 (time series)", color="orange", alpha=0.6, zorder=1)

#         # Scatter of observations
#         if not obs_df.empty:
#             ax.scatter(obs_df["Date"], obs_df[obs_col], label="Observed", color="steelblue", s=10, alpha=0.6, zorder=2)


#         # restrict trend computation to the intersection of dates in both datasets (Obervations and ERA5)
#         if not era_df.empty and not obs_df.empty:
#             # exact-date intersection (inner join on Date)
#             common_dates = pd.Index(obs_df["Date"]).intersection(pd.Index(era_df["Date"]))
#             # optional: require a minimum span/points to avoid noisy slopes
#             if len(common_dates) >= 2:
#                 obs_overlap = obs_df[obs_df["Date"].isin(common_dates)]
#                 era_overlap = era_df[era_df["Date"].isin(common_dates)]

#                 # Inner join on both series so you only keep rows where both obs and ERA5 have non-NaN values on the same date
#                 common_df = pd.merge(obs_df[["Date", obs_col]], era_df[["Date", era_col]], on="Date", how="inner").dropna()

#                 if len(common_df) >= 2:
#                     years_span = (common_df["Date"].max() - common_df["Date"].min()).days / 365.25
#                     if years_span >= 2:
#                         # Obs slope
#                         s_obs, d_obs, yhat_obs = compute_theilsen(common_df[["Date", obs_col]], obs_col)
#                         if s_obs is not None:
#                             slope_out[key]["obs"] = float(s_obs)
#                             ax.plot(d_obs, yhat_obs, "--", color="blue",
#                                     label=f"Obs trend (overlap) = {s_obs:.2f} °C/decade")

#                         # ERA5 slope
#                         s_e, d_e, yhat_e = compute_theilsen(common_df[["Date", era_col]], era_col)
#                         if s_e is not None:
#                             slope_out[key]["era5_masked"] = float(s_e)
#                             ax.plot(d_e, yhat_e, "--", color="darkorange",
#                                     label=f"ERA5 trend (overlap) = {s_e:.2f} °C/decade")

#         ax.set_ylabel(ylabel)
#         ax.legend(loc="upper left", frameon=True)
#         ax.grid(True)

#     plt.suptitle(f"Observed vs ERA5 Trends – {station_name}", fontsize=14)
#     plt.xlabel("Date")
#     plt.tight_layout(rect=[0, 0.03, 1, 0.97])
#     plt.savefig(os.path.join(outdir, f"{station_name}_obs_vs_era5_trends.png"))
#     plt.close()

#     return slope_out


def plot_observed_vs_era5(df, outdir, station_name):
    """
    Plot observed vs ERA5 timeseries with Theil–Sen trend lines.
    Returns a dict of slopes in °C/decade:
      {
        "Tx":   {"obs": <float or None>, "era5_masked": <float or None>},
        "Tn":   {"obs": ...}, "Tavg": {...}
      }
    """
    os.makedirs(outdir, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(13, 11), sharex=True)

    specs = [
        ("Max_Temperature", "ERA5_Max_Temperature", "Daily Max Temp (°C)", "Tx"),
        ("Min_Temperature", "ERA5_Min_Temperature", "Daily Min Temp (°C)", "Tn"),
        ("Avg_Temperature", "ERA5_Avg_Temperature", "Daily Avg Temp (°C)", "Tavg")
    ]

    slope_out = {"Tx": {"obs": None, "era5_masked": None},
                 "Tn": {"obs": None, "era5_masked": None},
                 "Tavg": {"obs": None, "era5_masked": None}}

    # will hold handles for the *global* legend (ERA5 line + Observed)
    raw_handles = []
    raw_labels  = []

    for ax, (obs_col, era_col, ylabel, key) in zip(axes, specs):
        obs_df = df[["Date", obs_col]].dropna().sort_values("Date")
        era_df = df[["Date", era_col]].dropna().sort_values("Date")

        if era_df.empty and obs_df.empty:
            ax.set_title(f"{ylabel} - No data available")
            continue

        # Draw full ERA5 line for context
        era_line = None
        if not era_df.empty:
            era_line = ax.plot(era_df["Date"], era_df[era_col],
                               label="ERA5 (time series)",
                               color="orange", alpha=0.6, zorder=1)[0]

        # Scatter of observations
        obs_scatter = None
        if not obs_df.empty:
            obs_scatter = ax.scatter(obs_df["Date"], obs_df[obs_col],
                                     label="Observed",
                                     color="steelblue", s=10,
                                     alpha=0.6, zorder=2)

        # store handles for global legend (only once is enough)
        if not raw_handles:
            if era_line is not None:
                raw_handles.append(era_line)
                raw_labels.append(era_line.get_label())
            if obs_scatter is not None:
                raw_handles.append(obs_scatter)
                raw_labels.append(obs_scatter.get_label())

        # restrict trend computation to overlapping dates
        if not era_df.empty and not obs_df.empty:
            common_df = pd.merge(
                obs_df[["Date", obs_col]],
                era_df[["Date", era_col]],
                on="Date", how="inner"
            ).dropna()

            if len(common_df) >= 2:
                years_span = (common_df["Date"].max() - common_df["Date"].min()).days / 365.25
                if years_span >= 2:
                    # Obs slope
                    s_obs, d_obs, yhat_obs = compute_theilsen(common_df[["Date", obs_col]], obs_col)
                    if s_obs is not None:
                        slope_out[key]["obs"] = float(s_obs)
                        ax.plot(d_obs, yhat_obs, "--", color="blue",
                                label=f"Obs trend (overlap) = {s_obs:.2f} °C/decade")

                    # ERA5 slope
                    s_e, d_e, yhat_e = compute_theilsen(common_df[["Date", era_col]], era_col)
                    if s_e is not None:
                        slope_out[key]["era5_masked"] = float(s_e)
                        ax.plot(d_e, yhat_e, "--", color="orangered",
                                label=f"ERA5 trend (overlap) = {s_e:.2f} °C/decade")

        ax.set_ylabel(ylabel)

        # ----- LEGEND 1: trend lines inside panel (top right) -----
        trend_handles = []
        trend_labels  = []
        for line in ax.get_lines():
            if line.get_linestyle() == "--":  # dashed = trend
                trend_handles.append(line)
                trend_labels.append(line.get_label())

        if trend_handles:
            ax.legend(trend_handles, trend_labels,
                      loc="upper right", frameon=True, fontsize=9)

        ax.grid(True)

    # ----- LEGEND 2: global legend for ERA5 + Observed under the plots -----
    if raw_handles:
        fig.legend(raw_handles, raw_labels,
                   loc="upper center",
                   bbox_to_anchor=(0.5, 0.03),   # y a bit above bottom
                   ncol=2, frameon=True)

    plt.suptitle(f"Observed vs ERA5 Trends – {station_name}", fontsize=14)
    plt.xlabel("Date")

    # leave a bit more space at the bottom for the global legend
    plt.tight_layout(rect=[0, 0.08, 1, 0.96])

    plt.savefig(os.path.join(outdir, f"{station_name}_obs_vs_era5_trends.png"),
                dpi=300, bbox_inches='tight')
    plt.close()

    return slope_out




def compare_station_to_era5(station, formatted_data, metadata_file_path, era5_dir, validation_dir_station):
    """Main callable function: Compare formatted station obs to ERA5 trends."""
    metadata_df = pd.read_excel(metadata_file_path)
    station_metadata = metadata_df[metadata_df["ID"] == int(station)].iloc[0]
    lat = dms_to_decimal(station_metadata["Latitude"])
    lon = dms_to_decimal(station_metadata["Longitude"])

    obs_df = formatted_data["data"]
    # obs_start = obs_df["Date"].min()
    # obs_end = obs_df["Date"].max()
    obs_df_valid = obs_df.dropna(subset=["Max_Temperature", "Min_Temperature", "Avg_Temperature"], how='all')
    obs_start = obs_df_valid["Date"].min()
    obs_end = obs_df_valid["Date"].max()
    start_date = max(pd.to_datetime("1950-01-01"), obs_start)
    end_date = obs_end

    era5_max = load_era5_time_series("Max_Temperature", lat, lon, start_date, end_date, era5_dir)
    era5_min = load_era5_time_series("Min_Temperature", lat, lon, start_date, end_date, era5_dir)
    era5_avg = load_era5_time_series("Avg_Temperature", lat, lon, start_date, end_date, era5_dir)

    # Clip ERA5 to observed period before merge
    era5_max = era5_max[(era5_max["Date"] >= obs_start) & (era5_max["Date"] <= obs_end)]
    era5_min = era5_min[(era5_min["Date"] >= obs_start) & (era5_min["Date"] <= obs_end)]
    era5_avg = era5_avg[(era5_avg["Date"] >= obs_start) & (era5_avg["Date"] <= obs_end)]

    # merged = obs_df.merge(era5_max, on="Date", how="inner") \
    #                .merge(era5_min, on="Date", how="inner") \
    #                .merge(era5_avg, on="Date", how="inner")
    
    merged = pd.merge(obs_df, era5_max, on="Date", how="outer") \
           .merge(era5_min, on="Date", how="outer") \
           .merge(era5_avg, on="Date", how="outer") \
           .sort_values("Date")

    # Clip merged DataFrame to observed date range only
    merged = merged[(merged["Date"] >= obs_start) & (merged["Date"] <= obs_end)]


    # trends = {
    #     "TheilSen_Observed_Tx": compute_theilsen(merged, "Max_Temperature")[0],
    #     "TheilSen_ERA5_Tx": compute_theilsen(merged, "ERA5_Max_Temperature")[0],
    #     "TheilSen_Observed_Tn": compute_theilsen(merged, "Min_Temperature")[0],
    #     "TheilSen_ERA5_Tn": compute_theilsen(merged, "ERA5_Min_Temperature")[0],
    #     "TheilSen_Observed_Tavg": compute_theilsen(merged, "Avg_Temperature")[0],
    #     "TheilSen_ERA5_Tavg": compute_theilsen(merged, "ERA5_Avg_Temperature")[0],
    # }

    slopes = plot_observed_vs_era5(merged, validation_dir_station, station)

    trends = {
    # Observed slopes (°C/decade)
    "TheilSen_Observed_Tx":   slopes["Tx"]["obs"],
    "TheilSen_Observed_Tn":   slopes["Tn"]["obs"],
    "TheilSen_Observed_Tavg": slopes["Tavg"]["obs"],

    # ERA5 slopes masked to obs dates (°C/decade)
    "TheilSen_ERA5_Tx_masked_to_Obs":   slopes["Tx"]["era5_masked"],
    "TheilSen_ERA5_Tn_masked_to_Obs":   slopes["Tn"]["era5_masked"],
    "TheilSen_ERA5_Tavg_masked_to_Obs": slopes["Tavg"]["era5_masked"],}


    os.makedirs(validation_dir_station, exist_ok=True)
    with open(os.path.join(validation_dir_station, f"{station}_trend_comparison.txt"), "w") as f:
        f.write(f"Trend Comparison (°C/decade) for station {station}\n")
        for k, v in trends.items():
            f.write(f"{k}: {v:.4f}\n" if v is not None else f"{k}: N/A\n")

    # plot_observed_vs_era5(merged, validation_dir_station, station)



def build_station_trend_df_from_files(validation_root_dir,
                                      metadata_file_path) -> pd.DataFrame:
    """
    Parse '<station>_trend_comparison.txt' files and merge station coords from metadata.

    Returns columns:
      ['station_id','station_name','lat','lon',
       'obs_Tx','era_Tx','diff_Tx',
       'obs_Tn','era_Tn','diff_Tn',
       'obs_Tavg','era_Tavg','diff_Tavg']
    """
    meta = pd.read_excel(metadata_file_path)

    def _dms_to_dec(v):
        try:
            return dms_to_decimal(v)   # uses your existing helper
        except Exception:
            return np.nan

    name_col = 'Name' if 'Name' in meta.columns else ('Station' if 'Station' in meta.columns else None)
    if name_col is None:
        name_col = "Name"
        meta[name_col] = meta["ID"].astype(str)

    meta['_lat'] = meta['Latitude'].apply(_dms_to_dec) if 'Latitude' in meta.columns else np.nan
    meta['_lon'] = meta['Longitude'].apply(_dms_to_dec) if 'Longitude' in meta.columns else np.nan
    meta = meta.rename(columns={'ID': 'station_id'})
    meta = meta[['station_id', name_col, '_lat', '_lon']].rename(
        columns={name_col: 'station_name', '_lat': 'lat', '_lon': 'lon'}
    )

    allowed_stations = (4, 903, 605, 304, 301, 601, 203, 504, 501, 402, 106, 701, 602, 205, 603, 302, 503, 405, 104, 101, 1)
    # exclude the other stations as they have either less than 25 years of data or more than 5 year data gaps
    bad_mask = meta['station_id'].isin(allowed_stations)
    if bad_mask.any():
        print("Dropping stations with insufficient data:", meta.loc[bad_mask, 'station_id'].tolist())
        meta = meta.loc[bad_mask].copy()

    rows = []
    pat = re.compile(r'(\d+)_trend_comparison\.txt$')

    for root, _, files in os.walk(validation_root_dir):
        for fn in files:
            if not fn.endswith('_trend_comparison.txt'):
                continue
            m = pat.search(fn)
            if not m:
                continue
            st_id = int(m.group(1))
            path = os.path.join(root, fn)

            vals = {
                'TheilSen_Observed_Tx': None,
                'TheilSen_Observed_Tn': None,
                'TheilSen_Observed_Tavg': None,
                'TheilSen_ERA5_Tx_masked_to_Obs': None,
                'TheilSen_ERA5_Tn_masked_to_Obs': None,
                'TheilSen_ERA5_Tavg_masked_to_Obs': None
            }
            with open(path, 'r') as f:
                for line in f:
                    if ':' not in line:
                        continue
                    k, v = line.strip().split(':', 1)
                    k, v = k.strip(), v.strip()
                    if k in vals:
                        vals[k] = None if v.upper() == 'N/A' else float(v)

            rows.append({
                'station_id': st_id,
                'obs_Tx':  vals['TheilSen_Observed_Tx'],
                'obs_Tn':  vals['TheilSen_Observed_Tn'],
                'obs_Tavg': vals['TheilSen_Observed_Tavg'],
                'era_Tx':  vals['TheilSen_ERA5_Tx_masked_to_Obs'],
                'era_Tn':  vals['TheilSen_ERA5_Tn_masked_to_Obs'],
                'era_Tavg': vals['TheilSen_ERA5_Tavg_masked_to_Obs'],
            })

    df = pd.DataFrame(rows)
    if df.empty:
        print("[Info] No trend comparison files found.")
        return df

    for key in ['Tx', 'Tn', 'Tavg']:
        # df[f'diff_{key}'] = df[f'obs_{key}'] - df[f'era_{key}']
        df[f'diff_{key}'] = df[f'era_{key}'] - df[f'obs_{key}']  # ERA5 - Observations

    out = df.merge(meta, on='station_id', how='left')
    cols = ['station_id','station_name','lat','lon',
            'obs_Tx','era_Tx','diff_Tx',
            'obs_Tn','era_Tn','diff_Tn',
            'obs_Tavg','era_Tavg','diff_Tavg']
    return out[cols]

# def jitter_close_points(df, lon_col='lon', lat_col='lat',
#                         tol=0.2, radius=0.5):
#     """
#     Create 'lon_plot' and 'lat_plot' with small offsets for points
#     that are very close to each other, so markers don't overlap.

#     tol    : how close (in degrees) points must be to be treated as a cluster
#     radius : jitter radius in degrees (~0.1–0.2 is small on our map)
#     """
#     df = df.copy()
#     df['lon_plot'] = df[lon_col].values
#     df['lat_plot'] = df[lat_col].values

#     # group points by approximate location
#     keys = list(zip((df[lon_col] / tol).round().astype(int),
#                     (df[lat_col] / tol).round().astype(int)))

#     clusters = {}
#     for idx, k in enumerate(keys):
#         clusters.setdefault(k, []).append(idx)

#     for idxs in clusters.values():
#         if len(idxs) <= 1:
#             continue

#         n = len(idxs)
#         # spread the points on a small circle around the true location
#         angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
#         for i, idx in enumerate(idxs):
#             lon0 = df.iloc[idx][lon_col]
#             lat0 = df.iloc[idx][lat_col]
#             df.at[df.index[idx], 'lon_plot'] = lon0 + radius * np.cos(angles[i])
#             df.at[df.index[idx], 'lat_plot'] = lat0 + radius * np.sin(angles[i])

#     return df

def jitter_close_points(df, lon_col='lon', lat_col='lat',
                        tol=0.2, radius=0.5,
                        drop_exact_duplicates=True):
    df = df.copy()

    # 1) Drop exact duplicate coordinate rows (keep first)
    if drop_exact_duplicates:
        df = df.drop_duplicates(subset=[lon_col, lat_col], keep='first').copy()

    # 2) Default plotting coords
    df['lon_plot'] = df[lon_col].to_numpy()
    df['lat_plot'] = df[lat_col].to_numpy()

    # 3) Cluster nearby points (same as before)
    keys = list(zip((df[lon_col] / tol).round().astype(int),
                    (df[lat_col] / tol).round().astype(int)))

    clusters = {}
    for idx, k in enumerate(keys):
        clusters.setdefault(k, []).append(idx)

    for idxs in clusters.values():
        if len(idxs) <= 1:
            continue

        n = len(idxs)
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False)

        for i, idx in enumerate(idxs):
            lon0 = df.iloc[idx][lon_col]
            lat0 = df.iloc[idx][lat_col]
            df.at[df.index[idx], 'lon_plot'] = lon0 + radius * np.cos(angles[i])
            df.at[df.index[idx], 'lat_plot'] = lat0 + radius * np.sin(angles[i])

    return df

def plot_trend_difference_maps_cartopy(trend_df: pd.DataFrame,
                                       drc_shapefile_path: str,
                                       out_png: str,
                                       vlim: float = 0.5,
                                       n_bins: int = 10,
                                       n_ticks: int = 11):
    """
    Cartopy map: 3 panels (Tx, Tn, Tavg) of Obs – ERA5_masked (°C/decade) at station points.
    Red = Obs > ERA5 (positive); White ≈ 0; Blue = ERA5 > Obs (negative).
    """
    if trend_df.empty:
        print("[Info] Empty trend_df; skipping maps.")
        return

    # # Read DRC shapefile
    # reader = Reader(drc_shapefile_path)
    # drc_geoms = list(reader.geometries())[0]  # Assuming single polygon
    # drc_feature = ShapelyFeature([drc_geoms], ccrs.PlateCarree(), edgecolor='black', facecolor='none', linewidth=1.2)

    # # bbox = (minx, miny, maxx, maxy)
    # minx, miny, maxx, maxy = reader.bbox
    # pad = 0.75  # deg padding around bbox

    proj = ccrs.PlateCarree()  # Map projection
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5),
                             subplot_kw={'projection': proj},
                             constrained_layout=True)

    # specs = [
    #     ('diff_Tx',   'Obs – ERA5 (Tx) [°C/decade]'),
    #     ('diff_Tn',   'Obs – ERA5 (Tn) [°C/decade]'),
    #     ('diff_Tavg', 'Obs – ERA5 (Tavg) [°C/decade]'),
    # ]

    specs = [
        ('diff_Tx',   'ERA5 – Obs (Tx)'),
        ('diff_Tn',   'ERA5 – Obs (Tn)'),
        ('diff_Tavg', 'ERA5 – Obs (Tavg)'),
    ]

    # Discrete levels & norm
    # boundaries length = n_bins + 1 (e.g., 10 bins → 11 boundaries)
    boundaries = np.linspace(-vlim, vlim, n_bins + 1)
    cmap = plt.get_cmap('RdBu_r', n_bins)  # discretized RdBu
    norm = BoundaryNorm(boundaries, cmap.N, clip=False)

    # Ticks (e.g., 11 ticks from -vlim..+vlim)
    ticks = np.linspace(-vlim, vlim, n_ticks)

    # Prep stations with valid coords and values
    pts = trend_df.dropna(subset=['lat','lon']).copy()
    # Jitter overlapping / very close stations for plotting only
    # pts = jitter_close_points(pts, lon_col='lon', lat_col='lat',
    #                       tol=0.5, radius=0.35)
    pts = jitter_close_points(pts, lon_col='lon', lat_col='lat',
                          tol=0.3, radius=0.3, drop_exact_duplicates=True)
    

    panel_labels = ["a)", "b)", "c)"]

    # for ax, (col, title) in zip(axes, specs):
    for idx, (ax, (col, title)) in enumerate(zip(axes, specs)):

        ax.set_extent([12, 32, -14, 6], crs=ccrs.PlateCarree()) # Set extent

        # NEW: add a), b), c) on the left of each panel
        ax.text(
            0.05, 1.01,                 # a bit left and above the axes
            panel_labels[idx],
            transform=ax.transAxes,
            fontsize=16,
            ha='right', va='bottom'
        )

        # Read DRC shapefile
        reader = Reader(drc_shapefile_path)
        drc_geoms = list(reader.geometries())[0]  # Assuming single polygon
        drc_feature = ShapelyFeature([drc_geoms], ccrs.PlateCarree(), edgecolor='black', facecolor='none', linewidth=1.2)
        ax.add_feature(drc_feature)  # Region feature

        
        # ax.set_extent([minx - pad, maxx + pad, miny - pad, maxy + pad], crs=proj)

        # # Shapefile outline
        # ax.add_geometries(drc_geoms, crs=proj, facecolor='none', edgecolor='black', linewidth=0.8)

        # Optional context
        ax.stock_img()
        ax.add_feature(cfeature.BORDERS.with_scale('50m'), linewidth=0.4)
        ax.add_feature(cfeature.COASTLINE.with_scale('50m'), linewidth=0.4)
        ax.add_feature(cfeature.LAND, edgecolor='black', facecolor='none')
        ax.add_feature(cfeature.LAKES, edgecolor='blue', facecolor='blue')
        ax.add_feature(cfeature.RIVERS)
        # ax.add_feature(cfeature.OCEAN)

        sub = pts.dropna(subset=[col])
        if sub.empty:
            ax.set_title(f"{title}\n(no data)")
            # ax.outline_patch.set_visible(False)
            ax.set_axis_off()
            continue

        sc = ax.scatter(sub['lon_plot'].values, sub['lat_plot'].values,
                        c=sub[col].values,
                        cmap=cmap, norm=norm,
                        s=100, linewidth=0.8, edgecolors='black',
                        transform=proj,
                        zorder=10)

        if title == 'ERA5 – Obs (Tavg)':
            # Discrete colorbar with fixed levels
            cbar = plt.colorbar(sc, ax=ax, shrink=0.9,
                                boundaries=boundaries, ticks=ticks, extend='both')
            cbar.set_label('Difference in Trend (°C/decade)', rotation=90, labelpad=10, fontsize=16)
            # Increase tick number font size
            cbar.ax.tick_params(labelsize=16)
            cbar.ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))

        ax.set_title(title, fontsize=16)
        ax.gridlines(draw_labels=False, linewidth=0.2, alpha=0.3)
        # ax.outline_patch.set_linewidth(0.6)

    # fig.suptitle('Observed minus ERA5-masked Theil–Sen slopes at station locations', fontsize=13)
    # fig.suptitle('ERA5-masked minus Observed Theil–Sen slopes at station locations', fontsize=13)
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.close()


def plot_obs_vs_era5_1to1(trend_df: pd.DataFrame, out_png: str):
    """
    1:1 scatter for Obs vs ERA5-masked (°C/decade) with y=x and OLS line (+ R²).
    """
    if trend_df.empty:
        print("[Info] Empty trend_df; skipping 1:1.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(19, 6), constrained_layout=False)
    # Assign colors per variable
    specs = [
        ('Tx',   'Tx',   'red'),
        ('Tn',   'Tn',   'blue'),
        ('Tavg', 'Tavg', 'orange'),
    ]
    panel_labels = ["a)", "b)", "c)"]

    # for ax, (key, title, color) in zip(axes, specs):
    for idx, (ax, (key, title, color)) in enumerate(zip(axes, specs)):

        # NEW: add a), b), c) on the left of each panel
        ax.text(
            0.0, 1.01,                 # a bit left and above the axes
            panel_labels[idx],
            transform=ax.transAxes,
            fontsize=16,
            ha='right', va='bottom'
        )

        sub = trend_df[['obs_'+key, 'era_'+key, 'station_name']].dropna()
        if sub.empty:
            ax.set_title(f"{title}\n(no data)")
            ax.axis('off')
            continue

        y = sub['era_'+key].values
        x = sub['obs_'+key].values

        # scatter with chosen color
        ax.scatter(x, y, s=35, alpha=0.8,
                   facecolor=color, edgecolor='black', linewidth=0.6)

        # 1:1 line
        # xmin = float(np.nanmin([x.min(), y.min()]))
        xmin = float(-0.4)
        # xmax = float(np.nanmax([x.max(), y.max()]))
        xmax = float(0.4)
        pad  = 0.05*(xmax - xmin if xmax > xmin else 0.2)
        ax.plot([xmin - pad, xmax + pad], [xmin - pad, xmax + pad],
                linestyle='--', color='gray')

        # # regression line
        # if len(x) >= 2:
        #     m, b = np.polyfit(x, y, 1)
        #     xx = np.linspace(xmin - pad, xmax + pad, 100)
        #     ax.plot(xx, m*xx + b, linewidth=1.8, color=color)
        #     yhat = m*x + b
        #     ss_res = np.sum((y - yhat)**2)
        #     ss_tot = np.sum((y - np.mean(y))**2) if len(y) > 1 else np.nan
        #     r2 = 1 - ss_res/ss_tot if (ss_tot and not np.isnan(ss_tot)) else np.nan
        #     ax.text(0.03, 0.95, f"slope={m:.2f}, R²={r2:.2f}",
        #             transform=ax.transAxes, ha='left', va='top')

        if title == 'Tx':
            ax.set_ylabel("ERA5-masked trend (°C/decade)", fontsize = 16)
        
        ax.set_xlabel("Observed trend (°C/decade)", fontsize = 16)
        ax.tick_params(axis='both', which='major', labelsize=16)
        ax.set_title(title, fontsize=16)
        ax.grid(True, alpha=0.3)

    # fig.suptitle("Obs vs ERA5-masked Theil–Sen trends (per station)", fontsize=13)
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.close()