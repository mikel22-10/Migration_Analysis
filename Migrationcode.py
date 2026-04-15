#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CDR-BASED INTERNAL MIGRATION ANALYSIS FOR ZIMBABWE
===================================================
Comprehensive within-CDR analysis with professional GIS visualizations.
Focus: Day 1 vs Last Day, Daily/Weekly/Monthly trends, Mahalanobis distance.
Maps: Province grids, District grids, Urban/Rural spatial distributions.

Author: CDR Migration Research Team
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
import seaborn as sns
import geopandas as gpd
from scipy.stats import (chi2_contingency, spearmanr, mannwhitneyu, kruskal,
                         ttest_rel, wilcoxon)
from scipy.spatial.distance import mahalanobis
from datetime import timedelta

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding='utf-8') if hasattr(sys.stdout, 'reconfigure') else None

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300,
    "font.family": "sans-serif", "font.size": 11,
    "axes.titlesize": 13, "axes.labelsize": 11,
    "figure.figsize": (14, 10),
    "axes.spines.top": False, "axes.spines.right": False,
})

# Paths
DATA_PATH = "synthetic_cdr_generated.csv"
OUT_TABLES = "output/tables"
OUT_FIGS = "output/figures"
SHAPEFILE_DIR = "ne_countries"

os.makedirs(OUT_TABLES, exist_ok=True)
os.makedirs(OUT_FIGS, exist_ok=True)

# Zimbabwe bounds
ZIM_BOUNDS = {"lon_min": 25.2, "lon_max": 33.0, "lat_min": -22.5, "lat_max": -15.5}

# Province centroids for labeling
PROVINCE_CENTROIDS = {
    "Harare": (31.05, -17.83), "Bulawayo": (28.58, -20.15),
    "Manicaland": (32.50, -19.00), "Mashonaland Central": (31.10, -16.70),
    "Mashonaland East": (31.80, -18.00), "Mashonaland West": (29.50, -17.50),
    "Masvingo": (31.00, -20.50), "Matabeleland North": (27.50, -18.50),
    "Matabeleland South": (29.00, -21.00), "Midlands": (29.50, -19.50),
}

# Color schemes
PROVINCE_COLORS = {
    "Harare": "#e74c3c", "Bulawayo": "#9b59b6", "Manicaland": "#3498db",
    "Mashonaland Central": "#1abc9c", "Mashonaland East": "#2ecc71",
    "Mashonaland West": "#f39c12", "Masvingo": "#e67e22",
    "Matabeleland North": "#34495e", "Matabeleland South": "#7f8c8d",
    "Midlands": "#d35400",
}
AREA_COLORS = {"Urban": "#2980b9", "Rural": "#27ae60"}


###############################################################################
#                         HELPER FUNCTIONS                                    #
###############################################################################

def hdr(section_num, title):
    print(f"\n{'=' * 75}")
    print(f"  SECTION {section_num}: {title}")
    print(f"{'=' * 75}\n", flush=True)


def save_fig(name, fig=None):
    path = os.path.join(OUT_FIGS, f"{name}.png")
    if fig:
        fig.savefig(path, bbox_inches="tight", facecolor="white")
    else:
        plt.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  -> Saved: {path}", flush=True)


def save_table(df, name):
    path = os.path.join(OUT_TABLES, f"{name}.xlsx")
    df.to_excel(path, index=True)
    print(f"  -> Saved: {path}", flush=True)


def fast_mode(df, group_cols, value_col):
    counts = df.groupby(group_cols + [value_col]).size().reset_index(name='_cnt')
    idx = counts.groupby(group_cols)['_cnt'].idxmax()
    return counts.loc[idx].drop(columns='_cnt').reset_index(drop=True)


def load_zimbabwe_shapefile():
    try:
        gdf = gpd.read_file(SHAPEFILE_DIR)
        zim = gdf[gdf['ADMIN'] == 'Zimbabwe'].copy()
        return zim if len(zim) > 0 else None
    except:
        return None


def plot_zimbabwe_base(ax, title=""):
    """Create professional Zimbabwe base map."""
    if zim_gdf is not None:
        zim_gdf.boundary.plot(ax=ax, linewidth=2.5, color='#2c3e50', zorder=2)
        zim_gdf.plot(ax=ax, color='#f5f5f5', edgecolor='#2c3e50', linewidth=2, zorder=1)
    ax.set_xlim(ZIM_BOUNDS["lon_min"], ZIM_BOUNDS["lon_max"])
    ax.set_ylim(ZIM_BOUNDS["lat_min"], ZIM_BOUNDS["lat_max"])
    ax.set_xlabel("Longitude", fontsize=12)
    ax.set_ylabel("Latitude", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_facecolor('#e8f4f8')
    ax.grid(True, linestyle='--', alpha=0.4, color='gray', zorder=0)
    return ax


def add_province_labels(ax, fontsize=9):
    for prov, (lon, lat) in PROVINCE_CENTROIDS.items():
        short = prov.replace("Mashonaland ", "Mash.\n").replace("Matabeleland ", "Mat.\n")
        ax.annotate(short, (lon, lat), fontsize=fontsize, ha='center', va='center',
                    fontweight='bold', color='#1a1a1a',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.85, edgecolor='#cccccc'))


def create_hex_grid_map(ax, lons, lats, values=None, title="", cmap='YlOrRd', gridsize=25, label="Count"):
    """Create hexbin grid map."""
    plot_zimbabwe_base(ax, title)
    if values is not None:
        hb = ax.hexbin(lons, lats, C=values, gridsize=gridsize, cmap=cmap,
                       alpha=0.85, mincnt=1, zorder=3, reduce_C_function=np.mean)
    else:
        hb = ax.hexbin(lons, lats, gridsize=gridsize, cmap=cmap,
                       alpha=0.85, mincnt=1, zorder=3)
    cb = plt.colorbar(hb, ax=ax, shrink=0.7, label=label, pad=0.02)
    cb.ax.tick_params(labelsize=10)
    add_province_labels(ax, fontsize=8)
    return hb


def create_scatter_grid_map(ax, df_plot, color_col, size_col=None, title="", cmap='viridis'):
    """Create scatter plot with grid-like appearance."""
    plot_zimbabwe_base(ax, title)
    sizes = df_plot[size_col] if size_col else 50
    scatter = ax.scatter(df_plot["Longitude"], df_plot["Latitude"],
                         c=df_plot[color_col], s=sizes, cmap=cmap,
                         alpha=0.7, edgecolors='white', linewidth=0.5, zorder=5)
    plt.colorbar(scatter, ax=ax, shrink=0.7, label=color_col, pad=0.02)
    add_province_labels(ax, fontsize=8)
    return scatter


print("=" * 75)
print("  CDR-BASED INTERNAL MIGRATION ANALYSIS FOR ZIMBABWE")
print("  Within-CDR Analysis with Professional GIS Visualizations")
print("=" * 75)
print(f"\nOutput: {OUT_TABLES}, {OUT_FIGS}")

###############################################################################
#                    SECTION 1: DATA LOADING & OVERVIEW                       #
###############################################################################
hdr(1, "DATA LOADING & OVERVIEW")

print("1.1  Loading dataset...", flush=True)
df = pd.read_csv(DATA_PATH)
for c in ["ID", "Sex", "Province", "District", "Area"]:
    df[c] = df[c].astype(str)
df["Date"] = pd.to_datetime(df["Date"])
df["Time"] = df["Time"].astype(str)
df["YearMonth"] = df["Date"].dt.to_period("M")
df["Week"] = df["Date"].dt.isocalendar().week.astype(int)
df["DayOfWeek"] = df["Date"].dt.day_name()
df["Month"] = df["Date"].dt.month
df["DayNum"] = (df["Date"] - df["Date"].min()).dt.days + 1

n_rows, n_cols = df.shape
n_ids = df["ID"].nunique()
date_min, date_max = df["Date"].min(), df["Date"].max()
n_days = (date_max - date_min).days + 1

print(f"  Rows: {n_rows:,} | Unique IDs: {n_ids:,}")
print(f"  Date range: {date_min.date()} to {date_max.date()} ({n_days} days)")
print(f"  Provinces: {df['Province'].nunique()} | Districts: {df['District'].nunique()}")

# Load shapefile
print("\n1.2  Loading Zimbabwe shapefile...", flush=True)
zim_gdf = load_zimbabwe_shapefile()
print(f"  {'Shapefile loaded' if zim_gdf is not None else 'Using coordinate bounds'}")

# 1.3 Dataset overview table
print("\n1.3  Creating dataset overview...", flush=True)
overview = pd.DataFrame({
    "Metric": ["Total Records", "Unique Individuals", "Date Range", "Days Covered",
               "Provinces", "Districts", "Urban Users", "Rural Users", "Male Users", "Female Users"],
    "Value": [f"{n_rows:,}", f"{n_ids:,}", f"{date_min.date()} to {date_max.date()}", str(n_days),
              str(df["Province"].nunique()), str(df["District"].nunique()),
              str(df[df["Area"] == "Urban"]["ID"].nunique()), str(df[df["Area"] == "Rural"]["ID"].nunique()),
              str(df[df["Sex"] == "Male"]["ID"].nunique()), str(df[df["Sex"] == "Female"]["ID"].nunique())]
})
save_table(overview.set_index("Metric"), "T01_dataset_overview")

# 1.4 Population by province
print("\n1.4  Population by province...", flush=True)
prov_pop = df.groupby("Province")["ID"].nunique().reset_index()
prov_pop.columns = ["Province", "Users"]
prov_pop["Pct"] = 100 * prov_pop["Users"] / prov_pop["Users"].sum()
prov_pop = prov_pop.sort_values("Users", ascending=False)
save_table(prov_pop.set_index("Province"), "T02_population_by_province")
print(prov_pop.to_string(index=False))

# 1.5 Population by district
print("\n1.5  Population by district (top 20)...", flush=True)
dist_pop = df.groupby(["Province", "District"]).agg({
    "ID": "nunique", "Latitude": "mean", "Longitude": "mean"
}).reset_index()
dist_pop.columns = ["Province", "District", "Users", "Lat", "Lon"]
dist_pop = dist_pop.sort_values("Users", ascending=False)
save_table(dist_pop.set_index("District"), "T03_population_by_district")
print(dist_pop.head(10).to_string(index=False))

# 1.6 Urban/Rural distribution
print("\n1.6  Urban/Rural distribution...", flush=True)
area_pop = df.groupby("Area")["ID"].nunique().reset_index()
area_pop.columns = ["Area", "Users"]
area_pop["Pct"] = 100 * area_pop["Users"] / area_pop["Users"].sum()
save_table(area_pop.set_index("Area"), "T04_urban_rural_distribution")
print(area_pop.to_string(index=False))

###############################################################################
#                    SECTION 2: SPATIAL GRID MAPS                             #
###############################################################################
hdr(2, "SPATIAL GRID MAPS - PROVINCE, DISTRICT, URBAN/RURAL")

# 2.1 Province-level hexbin grid map
print("2.1  Creating province-level hexbin grid map...", flush=True)

fig, axes = plt.subplots(1, 2, figsize=(20, 10))

# All data hexbin
ax1 = axes[0]
create_hex_grid_map(ax1, df["Longitude"].values, df["Latitude"].values,
                    title="CDR Activity Density Grid - All Data", gridsize=30, label="Record Count")

# By unique users (sample for performance)
ax2 = axes[1]
user_locs = df.groupby("ID").agg({"Latitude": "mean", "Longitude": "mean"}).reset_index()
create_hex_grid_map(ax2, user_locs["Longitude"].values, user_locs["Latitude"].values,
                    title="User Distribution Grid", gridsize=25, cmap='Blues', label="User Count")

plt.suptitle("Figure 1: Spatial Distribution Grids", fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
save_fig("F01_spatial_grid_all_data")

# 2.2 Province-colored scatter grid
print("2.2  Creating province-colored spatial grid...", flush=True)

fig, ax = plt.subplots(figsize=(16, 12))
plot_zimbabwe_base(ax, "Population Distribution by Province")

# Sample data for visualization
sample_size = min(100000, len(df))
sample_df = df.sample(n=sample_size, random_state=42)

for prov in df["Province"].unique():
    prov_data = sample_df[sample_df["Province"] == prov]
    ax.scatter(prov_data["Longitude"], prov_data["Latitude"],
               c=PROVINCE_COLORS.get(prov, '#888888'), s=3, alpha=0.4,
               label=prov, zorder=5)

# Add legend
handles = [mpatches.Patch(color=PROVINCE_COLORS.get(p, '#888'), label=p)
           for p in sorted(df["Province"].unique())]
ax.legend(handles=handles, loc='lower left', fontsize=8, ncol=2, framealpha=0.9)
add_province_labels(ax, fontsize=9)
plt.tight_layout()
save_fig("F02_province_scatter_grid")

# 2.3 District-level grid map
print("2.3  Creating district-level grid map...", flush=True)

fig, ax = plt.subplots(figsize=(16, 12))
plot_zimbabwe_base(ax, "District-Level Population Grid")

# Create district hexbin with population coloring
for _, row in dist_pop.iterrows():
    dist_data = df[df["District"] == row["District"]]
    if len(dist_data) > 0:
        # Draw small hexbin for each district
        ax.hexbin(dist_data["Longitude"], dist_data["Latitude"],
                  gridsize=8, cmap='YlOrRd', alpha=0.7, mincnt=1, zorder=3)

# Add district labels for top 15
for _, row in dist_pop.head(15).iterrows():
    ax.annotate(row["District"][:12], (row["Lon"], row["Lat"]),
                fontsize=7, ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8, edgecolor='gray'))

add_province_labels(ax, fontsize=8)
plt.tight_layout()
save_fig("F03_district_grid_map")

# 2.4 Urban/Rural spatial distribution
print("2.4  Creating Urban/Rural spatial grid...", flush=True)

fig, axes = plt.subplots(1, 2, figsize=(20, 10))

# Urban grid
ax1 = axes[0]
urban_df = df[df["Area"] == "Urban"]
plot_zimbabwe_base(ax1, "Urban Population Grid")
if len(urban_df) > 0:
    hb1 = ax1.hexbin(urban_df["Longitude"], urban_df["Latitude"],
                     gridsize=25, cmap='Blues', alpha=0.8, mincnt=1, zorder=3)
    plt.colorbar(hb1, ax=ax1, shrink=0.7, label='Urban Records')
add_province_labels(ax1, fontsize=8)

# Rural grid
ax2 = axes[1]
rural_df = df[df["Area"] == "Rural"]
plot_zimbabwe_base(ax2, "Rural Population Grid")
if len(rural_df) > 0:
    hb2 = ax2.hexbin(rural_df["Longitude"], rural_df["Latitude"],
                     gridsize=25, cmap='Greens', alpha=0.8, mincnt=1, zorder=3)
    plt.colorbar(hb2, ax=ax2, shrink=0.7, label='Rural Records')
add_province_labels(ax2, fontsize=8)

plt.suptitle("Figure 4: Urban vs Rural Spatial Distribution", fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
save_fig("F04_urban_rural_grid")

# 2.5 Combined Urban/Rural overlay
print("2.5  Creating Urban/Rural overlay map...", flush=True)

fig, ax = plt.subplots(figsize=(16, 12))
plot_zimbabwe_base(ax, "Urban (Blue) vs Rural (Green) Distribution")

urban_sample = urban_df.sample(n=min(30000, len(urban_df)), random_state=42)
rural_sample = rural_df.sample(n=min(30000, len(rural_df)), random_state=42)

ax.scatter(rural_sample["Longitude"], rural_sample["Latitude"],
           c=AREA_COLORS["Rural"], s=2, alpha=0.3, label='Rural', zorder=4)
ax.scatter(urban_sample["Longitude"], urban_sample["Latitude"],
           c=AREA_COLORS["Urban"], s=2, alpha=0.5, label='Urban', zorder=5)

ax.legend(loc='lower left', fontsize=11, markerscale=5)
add_province_labels(ax, fontsize=9)
plt.tight_layout()
save_fig("F05_urban_rural_overlay")

###############################################################################
#                    SECTION 3: DAY 1 vs LAST DAY COMPARISON                  #
###############################################################################
hdr(3, "DAY 1 vs LAST DAY COMPARISON")

first_day = df["Date"].min()
last_day = df["Date"].max()

print(f"3.1  Comparing Day 1 ({first_day.date()}) vs Last Day ({last_day.date()})...", flush=True)

# Get data for first and last day
day1_df = df[df["Date"] == first_day]
dayN_df = df[df["Date"] == last_day]

# Population by province
day1_prov = day1_df.groupby("Province")["ID"].nunique().reset_index()
day1_prov.columns = ["Province", "Day1_Users"]
dayN_prov = dayN_df.groupby("Province")["ID"].nunique().reset_index()
dayN_prov.columns = ["Province", "LastDay_Users"]

compare_prov = day1_prov.merge(dayN_prov, on="Province", how="outer").fillna(0)
compare_prov["Change"] = compare_prov["LastDay_Users"] - compare_prov["Day1_Users"]
compare_prov["Change_Pct"] = 100 * compare_prov["Change"] / compare_prov["Day1_Users"].replace(0, 1)
compare_prov = compare_prov.sort_values("Change", ascending=False)
save_table(compare_prov.set_index("Province"), "T05_day1_vs_lastday_province")
print(compare_prov.to_string(index=False))

# 3.2 Visual comparison - side by side maps
print("\n3.2  Creating Day 1 vs Last Day spatial comparison...", flush=True)

fig, axes = plt.subplots(1, 2, figsize=(20, 10))

# Day 1 grid
ax1 = axes[0]
plot_zimbabwe_base(ax1, f"Day 1: {first_day.date()}")
hb1 = ax1.hexbin(day1_df["Longitude"], day1_df["Latitude"],
                 gridsize=25, cmap='YlOrRd', alpha=0.8, mincnt=1, zorder=3)
plt.colorbar(hb1, ax=ax1, shrink=0.7, label='Users')
add_province_labels(ax1, fontsize=8)

# Last Day grid
ax2 = axes[1]
plot_zimbabwe_base(ax2, f"Last Day: {last_day.date()}")
hb2 = ax2.hexbin(dayN_df["Longitude"], dayN_df["Latitude"],
                 gridsize=25, cmap='YlOrRd', alpha=0.8, mincnt=1, zorder=3)
plt.colorbar(hb2, ax=ax2, shrink=0.7, label='Users')
add_province_labels(ax2, fontsize=8)

plt.suptitle("Figure 6: Population Distribution - Day 1 vs Last Day", fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
save_fig("F06_day1_vs_lastday_grid")

# 3.3 Bar chart comparison
print("3.3  Creating province comparison bar chart...", flush=True)

fig, ax = plt.subplots(figsize=(14, 8))
x = np.arange(len(compare_prov))
width = 0.35

bars1 = ax.bar(x - width / 2, compare_prov["Day1_Users"], width, label='Day 1', color='#3498db', edgecolor='white')
bars2 = ax.bar(x + width / 2, compare_prov["LastDay_Users"], width, label='Last Day', color='#e74c3c',
               edgecolor='white')

ax.set_xlabel("Province", fontsize=12)
ax.set_ylabel("Number of Users", fontsize=12)
ax.set_title("Figure 7: Province Population - Day 1 vs Last Day", fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([p[:15] for p in compare_prov["Province"]], rotation=45, ha='right')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, axis='y')

# Add change annotations
for i, (_, row) in enumerate(compare_prov.iterrows()):
    change = row["Change"]
    color = '#27ae60' if change > 0 else '#e74c3c' if change < 0 else '#95a5a6'
    ax.annotate(f"{change:+.0f}", (x[i], max(row["Day1_Users"], row["LastDay_Users"]) + 10),
                ha='center', fontsize=9, color=color, fontweight='bold')

plt.tight_layout()
save_fig("F07_day1_vs_lastday_bar")

# 3.4 Urban/Rural comparison Day 1 vs Last Day
print("3.4  Urban/Rural comparison Day 1 vs Last Day...", flush=True)

day1_area = day1_df.groupby("Area")["ID"].nunique().reset_index()
day1_area.columns = ["Area", "Day1"]
dayN_area = dayN_df.groupby("Area")["ID"].nunique().reset_index()
dayN_area.columns = ["Area", "LastDay"]
compare_area = day1_area.merge(dayN_area, on="Area")
compare_area["Change"] = compare_area["LastDay"] - compare_area["Day1"]
save_table(compare_area.set_index("Area"), "T06_day1_vs_lastday_area")
print(compare_area.to_string(index=False))

###############################################################################
#                    SECTION 4: DAILY TRENDS & CHANGES                        #
###############################################################################
hdr(4, "DAILY TRENDS & CHANGES")

print("4.1  Computing daily population by province...", flush=True)

daily_prov = df.groupby(["Date", "Province"])["ID"].nunique().reset_index()
daily_prov.columns = ["Date", "Province", "Users"]
daily_prov_pivot = daily_prov.pivot(index="Date", columns="Province", values="Users").fillna(0)
save_table(daily_prov_pivot, "T07_daily_population_by_province")

# 4.2 Daily trend line chart
print("4.2  Creating daily trend visualization...", flush=True)

fig, ax = plt.subplots(figsize=(16, 8))
for prov in daily_prov_pivot.columns:
    ax.plot(daily_prov_pivot.index, daily_prov_pivot[prov],
            label=prov, linewidth=1.5, alpha=0.8, color=PROVINCE_COLORS.get(prov, '#888'))

ax.set_xlabel("Date", fontsize=12)
ax.set_ylabel("Number of Users", fontsize=12)
ax.set_title("Figure 8: Daily Population Trend by Province", fontsize=14, fontweight='bold')
ax.legend(loc='upper right', fontsize=9, ncol=2)
ax.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
save_fig("F08_daily_trend_by_province")

# 4.3 Daily total users
print("4.3  Daily total active users...", flush=True)

daily_total = df.groupby("Date")["ID"].nunique().reset_index()
daily_total.columns = ["Date", "Users"]

fig, ax = plt.subplots(figsize=(14, 6))
ax.fill_between(daily_total["Date"], daily_total["Users"], alpha=0.3, color='#3498db')
ax.plot(daily_total["Date"], daily_total["Users"], linewidth=2, color='#2980b9')
ax.set_xlabel("Date", fontsize=12)
ax.set_ylabel("Active Users", fontsize=12)
ax.set_title("Figure 9: Daily Active Users Over Time", fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
save_fig("F09_daily_active_users")

# 4.4 Daily Urban/Rural trend
print("4.4  Daily Urban/Rural trend...", flush=True)

daily_area = df.groupby(["Date", "Area"])["ID"].nunique().reset_index()
daily_area.columns = ["Date", "Area", "Users"]
daily_area_pivot = daily_area.pivot(index="Date", columns="Area", values="Users").fillna(0)

fig, ax = plt.subplots(figsize=(14, 6))
ax.stackplot(daily_area_pivot.index,
             daily_area_pivot.get("Urban", [0] * len(daily_area_pivot)),
             daily_area_pivot.get("Rural", [0] * len(daily_area_pivot)),
             labels=['Urban', 'Rural'], colors=[AREA_COLORS["Urban"], AREA_COLORS["Rural"]], alpha=0.8)
ax.set_xlabel("Date", fontsize=12)
ax.set_ylabel("Users", fontsize=12)
ax.set_title("Figure 10: Daily Urban vs Rural Population", fontsize=14, fontweight='bold')
ax.legend(loc='upper right', fontsize=11)
ax.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
save_fig("F10_daily_urban_rural_trend")

# 4.5 Day-over-day change
print("4.5  Computing day-over-day changes...", flush=True)

daily_total["Change"] = daily_total["Users"].diff()
daily_total["Change_Pct"] = daily_total["Users"].pct_change() * 100

fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

ax1 = axes[0]
colors = ['#27ae60' if c > 0 else '#e74c3c' for c in daily_total["Change"].fillna(0)]
ax1.bar(daily_total["Date"], daily_total["Change"].fillna(0), color=colors, alpha=0.7)
ax1.axhline(0, color='black', linewidth=0.5)
ax1.set_ylabel("Change in Users", fontsize=11)
ax1.set_title("Day-over-Day Change (Absolute)", fontsize=12, fontweight='bold')
ax1.grid(True, alpha=0.3, axis='y')

ax2 = axes[1]
colors = ['#27ae60' if c > 0 else '#e74c3c' for c in daily_total["Change_Pct"].fillna(0)]
ax2.bar(daily_total["Date"], daily_total["Change_Pct"].fillna(0), color=colors, alpha=0.7)
ax2.axhline(0, color='black', linewidth=0.5)
ax2.set_xlabel("Date", fontsize=11)
ax2.set_ylabel("Change (%)", fontsize=11)
ax2.set_title("Day-over-Day Change (Percentage)", fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3, axis='y')

plt.suptitle("Figure 11: Daily Population Changes", fontsize=14, fontweight='bold')
plt.xticks(rotation=45)
plt.tight_layout()
save_fig("F11_daily_changes")

###############################################################################
#                    SECTION 5: WEEKLY TRENDS & ANALYSIS                      #
###############################################################################
hdr(5, "WEEKLY TRENDS & ANALYSIS")

print("5.1  Computing weekly population by province...", flush=True)

weekly_prov = df.groupby(["Week", "Province"])["ID"].nunique().reset_index()
weekly_prov.columns = ["Week", "Province", "Users"]
weekly_prov_pivot = weekly_prov.pivot(index="Week", columns="Province", values="Users").fillna(0)
save_table(weekly_prov_pivot, "T08_weekly_population_by_province")

# 5.2 Weekly trend heatmap
print("5.2  Creating weekly trend heatmap...", flush=True)

fig, ax = plt.subplots(figsize=(16, 8))
sns.heatmap(weekly_prov_pivot.T, cmap='YlOrRd', annot=False, fmt='.0f',
            linewidths=0.5, ax=ax, cbar_kws={'label': 'Users'})
ax.set_xlabel("Week Number", fontsize=12)
ax.set_ylabel("Province", fontsize=12)
ax.set_title("Figure 12: Weekly Population Heatmap by Province", fontsize=14, fontweight='bold')
plt.tight_layout()
save_fig("F12_weekly_heatmap_province")

# 5.3 Weekly total trend
print("5.3  Weekly total users trend...", flush=True)

weekly_total = df.groupby("Week")["ID"].nunique().reset_index()
weekly_total.columns = ["Week", "Users"]
weekly_total["Change"] = weekly_total["Users"].diff()
weekly_total["Change_Pct"] = weekly_total["Users"].pct_change() * 100

fig, ax = plt.subplots(figsize=(14, 6))
ax.bar(weekly_total["Week"], weekly_total["Users"], color='#3498db', edgecolor='white', alpha=0.8)
ax.plot(weekly_total["Week"], weekly_total["Users"], 'o-', color='#e74c3c', linewidth=2, markersize=6)
ax.set_xlabel("Week Number", fontsize=12)
ax.set_ylabel("Active Users", fontsize=12)
ax.set_title("Figure 13: Weekly Active Users", fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
save_fig("F13_weekly_total_users")

# 5.4 Week-over-week changes
print("5.4  Week-over-week changes...", flush=True)

fig, ax = plt.subplots(figsize=(14, 6))
colors = ['#27ae60' if c > 0 else '#e74c3c' for c in weekly_total["Change"].fillna(0)]
ax.bar(weekly_total["Week"], weekly_total["Change"].fillna(0), color=colors, edgecolor='white', alpha=0.8)
ax.axhline(0, color='black', linewidth=0.5)
ax.set_xlabel("Week Number", fontsize=12)
ax.set_ylabel("Change in Users", fontsize=12)
ax.set_title("Figure 14: Week-over-Week Population Change", fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')

# Add annotations
for i, row in weekly_total.iterrows():
    if pd.notna(row["Change"]) and row["Change"] != 0:
        ax.annotate(f"{row['Change']:+.0f}", (row["Week"], row["Change"]),
                    ha='center', va='bottom' if row["Change"] > 0 else 'top',
                    fontsize=8, fontweight='bold')

plt.tight_layout()
save_fig("F14_weekly_changes")

# 5.5 First week vs Last week comparison
print("5.5  First week vs Last week comparison...", flush=True)

first_week = df["Week"].min()
last_week = df["Week"].max()

week1_prov = df[df["Week"] == first_week].groupby("Province")["ID"].nunique().reset_index()
week1_prov.columns = ["Province", "Week1"]
weekN_prov = df[df["Week"] == last_week].groupby("Province")["ID"].nunique().reset_index()
weekN_prov.columns = ["Province", "LastWeek"]

compare_week = week1_prov.merge(weekN_prov, on="Province", how="outer").fillna(0)
compare_week["Change"] = compare_week["LastWeek"] - compare_week["Week1"]
compare_week["Change_Pct"] = 100 * compare_week["Change"] / compare_week["Week1"].replace(0, 1)
save_table(compare_week.set_index("Province"), "T09_week1_vs_lastweek")
print(compare_week.to_string(index=False))

###############################################################################
#                    SECTION 6: MONTHLY TRENDS & ANALYSIS                     #
###############################################################################
hdr(6, "MONTHLY TRENDS & ANALYSIS")

print("6.1  Computing monthly population by province...", flush=True)

monthly_prov = df.groupby(["YearMonth", "Province"])["ID"].nunique().reset_index()
monthly_prov.columns = ["Month", "Province", "Users"]
monthly_prov["Month"] = monthly_prov["Month"].astype(str)
monthly_prov_pivot = monthly_prov.pivot(index="Month", columns="Province", values="Users").fillna(0)
save_table(monthly_prov_pivot, "T10_monthly_population_by_province")

# 6.2 Monthly trend line chart
print("6.2  Creating monthly trend visualization...", flush=True)

fig, ax = plt.subplots(figsize=(14, 7))
for prov in monthly_prov_pivot.columns:
    ax.plot(monthly_prov_pivot.index, monthly_prov_pivot[prov],
            'o-', label=prov, linewidth=2, markersize=8, color=PROVINCE_COLORS.get(prov, '#888'))

ax.set_xlabel("Month", fontsize=12)
ax.set_ylabel("Number of Users", fontsize=12)
ax.set_title("Figure 15: Monthly Population Trend by Province", fontsize=14, fontweight='bold')
ax.legend(loc='upper right', fontsize=9, ncol=2)
ax.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
save_fig("F15_monthly_trend_by_province")

# 6.3 Monthly total with growth rate
print("6.3  Monthly total with growth rate...", flush=True)

monthly_total = df.groupby("YearMonth")["ID"].nunique().reset_index()
monthly_total.columns = ["Month", "Users"]
monthly_total["Month"] = monthly_total["Month"].astype(str)
monthly_total["Change"] = monthly_total["Users"].diff()
monthly_total["Growth_Rate"] = monthly_total["Users"].pct_change() * 100

fig, axes = plt.subplots(2, 1, figsize=(14, 10))

ax1 = axes[0]
ax1.bar(monthly_total["Month"], monthly_total["Users"], color='#3498db', edgecolor='white', alpha=0.8)
ax1.set_ylabel("Active Users", fontsize=11)
ax1.set_title("Monthly Active Users", fontsize=12, fontweight='bold')
ax1.grid(True, alpha=0.3, axis='y')
for i, row in monthly_total.iterrows():
    ax1.annotate(f"{row['Users']:,}", (row["Month"], row["Users"]),
                 ha='center', va='bottom', fontsize=9)

ax2 = axes[1]
colors = ['#27ae60' if c > 0 else '#e74c3c' for c in monthly_total["Growth_Rate"].fillna(0)]
ax2.bar(monthly_total["Month"], monthly_total["Growth_Rate"].fillna(0), color=colors, edgecolor='white', alpha=0.8)
ax2.axhline(0, color='black', linewidth=0.5)
ax2.set_xlabel("Month", fontsize=11)
ax2.set_ylabel("Growth Rate (%)", fontsize=11)
ax2.set_title("Month-over-Month Growth Rate", fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3, axis='y')

plt.suptitle("Figure 16: Monthly Population and Growth", fontsize=14, fontweight='bold')
plt.tight_layout()
save_fig("F16_monthly_growth")

# 6.4 First month vs Last month comparison
print("6.4  First month vs Last month comparison...", flush=True)

months = sorted(df["YearMonth"].unique())
first_month, last_month = months[0], months[-1]

month1_prov = df[df["YearMonth"] == first_month].groupby("Province")["ID"].nunique().reset_index()
month1_prov.columns = ["Province", "Month1"]
monthN_prov = df[df["YearMonth"] == last_month].groupby("Province")["ID"].nunique().reset_index()
monthN_prov.columns = ["Province", "LastMonth"]

compare_month = month1_prov.merge(monthN_prov, on="Province", how="outer").fillna(0)
compare_month["Change"] = compare_month["LastMonth"] - compare_month["Month1"]
compare_month["Change_Pct"] = 100 * compare_month["Change"] / compare_month["Month1"].replace(0, 1)
compare_month = compare_month.sort_values("Change", ascending=False)
save_table(compare_month.set_index("Province"), "T11_month1_vs_lastmonth")

# Visualization
fig, ax = plt.subplots(figsize=(14, 8))
x = np.arange(len(compare_month))
width = 0.35

ax.bar(x - width / 2, compare_month["Month1"], width, label=f'{first_month}', color='#3498db', edgecolor='white')
ax.bar(x + width / 2, compare_month["LastMonth"], width, label=f'{last_month}', color='#e74c3c', edgecolor='white')

ax.set_xlabel("Province", fontsize=12)
ax.set_ylabel("Number of Users", fontsize=12)
ax.set_title(f"Figure 17: First Month ({first_month}) vs Last Month ({last_month})", fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([p[:15] for p in compare_month["Province"]], rotation=45, ha='right')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
save_fig("F17_month1_vs_lastmonth")

###############################################################################
#                    SECTION 7: MAHALANOBIS DISTANCE ANALYSIS                 #
###############################################################################
hdr(7, "MAHALANOBIS DISTANCE ANALYSIS")

print("7.1  Computing daily locations per individual...", flush=True)

# Get daily mean location per individual
daily_coords = df.groupby(["ID", "Date"]).agg({
    "Latitude": "mean", "Longitude": "mean"
}).reset_index()
daily_coords.columns = ["ID", "Date", "Lat", "Lon"]

# Get modes using fast approach
prov_mode = fast_mode(df, ["ID", "Date"], "Province")
dist_mode = fast_mode(df, ["ID", "Date"], "District")
area_mode = fast_mode(df, ["ID", "Date"], "Area")

daily_locs = daily_coords.merge(prov_mode, on=["ID", "Date"], how="left")
daily_locs = daily_locs.merge(dist_mode, on=["ID", "Date"], how="left")
daily_locs = daily_locs.merge(area_mode, on=["ID", "Date"], how="left")

print(f"  Daily location records: {len(daily_locs):,}")

# Compute covariance matrix
print("7.2  Computing covariance matrix...", flush=True)
coords = df[["Latitude", "Longitude"]].dropna().values
sample_idx = np.random.choice(len(coords), min(100000, len(coords)), replace=False)
coords_sample = coords[sample_idx]
cov_matrix = np.cov(coords_sample.T)
try:
    cov_inv = np.linalg.inv(cov_matrix)
    print(f"  Covariance matrix computed successfully")
except:
    cov_inv = np.eye(2)
    print(f"  Using identity matrix")


def compute_mahalanobis_for_gap(daily_locs, gap_days, gap_name):
    """Compute Mahalanobis distance for a specific time gap."""
    print(f"  Computing for {gap_name}...", flush=True)

    results = []
    ids = daily_locs["ID"].unique()[:500]  # Sample for performance

    for uid in ids:
        user_data = daily_locs[daily_locs["ID"] == uid].sort_values("Date")
        if len(user_data) < 2:
            continue

        dates = user_data["Date"].values
        for i, d1 in enumerate(dates):
            target_date = pd.Timestamp(d1) + timedelta(days=gap_days)
            mask = user_data["Date"] >= target_date
            if mask.any():
                d2_row = user_data[mask].iloc[0]
                d1_row = user_data.iloc[i]

                coord1 = np.array([d1_row["Lat"], d1_row["Lon"]])
                coord2 = np.array([d2_row["Lat"], d2_row["Lon"]])
                diff = coord1 - coord2

                try:
                    maha_dist = np.sqrt(np.dot(np.dot(diff, cov_inv), diff))
                    eucl_dist = np.sqrt(np.sum(diff ** 2)) * 111  # km
                except:
                    maha_dist, eucl_dist = np.nan, np.nan

                results.append({
                    "ID": uid, "Date1": pd.Timestamp(d1), "Date2": d2_row["Date"],
                    "Mahalanobis": maha_dist, "Euclidean_km": eucl_dist,
                    "Province1": d1_row["Province"], "Province2": d2_row["Province"],
                    "Area1": d1_row["Area"], "Area2": d2_row["Area"],
                    "Changed_Province": d1_row["Province"] != d2_row["Province"],
                    "Changed_Area": d1_row["Area"] != d2_row["Area"]
                })
                break

    return pd.DataFrame(results)


# Compute for different gaps
print("\n7.3  Computing Mahalanobis distances...", flush=True)

gap_configs = [
    (1, "Daily (1 day)"), (7, "Weekly (7 days)"), (30, "Monthly (30 days)"),
    (90, "Quarterly (3 months)"), (180, "Semi-annual (6 months)")
]

mahal_results = {}
mahal_summary = []

for gap_days, gap_name in gap_configs:
    result_df = compute_mahalanobis_for_gap(daily_locs, gap_days, gap_name)
    if len(result_df) > 0:
        mahal_results[gap_name] = result_df
        summary = {
            "Time_Gap": gap_name, "N": len(result_df),
            "Mean_Mahalanobis": result_df["Mahalanobis"].mean(),
            "Median_Mahalanobis": result_df["Mahalanobis"].median(),
            "Std_Mahalanobis": result_df["Mahalanobis"].std(),
            "Mean_Euclidean_km": result_df["Euclidean_km"].mean(),
            "Province_Change_Rate": 100 * result_df["Changed_Province"].mean(),
            "Area_Change_Rate": 100 * result_df["Changed_Area"].mean()
        }
        mahal_summary.append(summary)
        print(
            f"    {gap_name}: N={len(result_df)}, Mean={summary['Mean_Mahalanobis']:.3f}, Province Change={summary['Province_Change_Rate']:.1f}%")

mahal_summary_df = pd.DataFrame(mahal_summary)
save_table(mahal_summary_df.set_index("Time_Gap"), "T12_mahalanobis_summary")

# 7.4 Visualization
print("\n7.4  Creating Mahalanobis distance visualizations...", flush=True)

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.flatten()

for i, (gap_name, result_df) in enumerate(mahal_results.items()):
    if i >= 5:
        break
    ax = axes[i]

    changed = result_df[result_df["Changed_Province"]]["Mahalanobis"].dropna()
    stayed = result_df[~result_df["Changed_Province"]]["Mahalanobis"].dropna()

    data_to_plot = [stayed, changed] if len(stayed) > 0 and len(changed) > 0 else [result_df["Mahalanobis"].dropna()]
    labels = ["Stayed", "Changed Province"] if len(data_to_plot) == 2 else ["All"]

    bp = ax.boxplot(data_to_plot, labels=labels, patch_artist=True)
    colors = ["#3498db", "#e74c3c"] if len(data_to_plot) == 2 else ["#3498db"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)

    ax.set_title(f"{gap_name}", fontsize=12, fontweight='bold')
    ax.set_ylabel("Mahalanobis Distance")
    ax.grid(True, alpha=0.3)

# Summary bar
ax = axes[5]
if len(mahal_summary_df) > 0:
    x = range(len(mahal_summary_df))
    ax.bar(x, mahal_summary_df["Mean_Mahalanobis"], color='#9b59b6', edgecolor='white', alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([s.split()[0] for s in mahal_summary_df["Time_Gap"]], rotation=45, ha='right')
    ax.set_ylabel("Mean Mahalanobis Distance")
    ax.set_title("Mean Distance by Time Gap", fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

plt.suptitle("Figure 18: Mahalanobis Distance Analysis", fontsize=16, fontweight='bold')
plt.tight_layout()
save_fig("F18_mahalanobis_analysis")

# 7.5 Spatial map of distances
print("7.5  Creating Mahalanobis spatial map...", flush=True)

if "Monthly (30 days)" in mahal_results:
    monthly_maha = mahal_results["Monthly (30 days)"]
    maha_with_loc = monthly_maha.merge(
        daily_locs[["ID", "Date", "Lat", "Lon"]].rename(columns={"Date": "Date1"}),
        on=["ID", "Date1"], how="left"
    )

    fig, ax = plt.subplots(figsize=(16, 12))
    plot_zimbabwe_base(ax, "Mahalanobis Distance Distribution (Monthly)")

    if len(maha_with_loc) > 0:
        scatter = ax.scatter(maha_with_loc["Lon"], maha_with_loc["Lat"],
                             c=maha_with_loc["Mahalanobis"], cmap='plasma',
                             s=60, alpha=0.7, edgecolors='white', linewidth=0.5, zorder=5)
        plt.colorbar(scatter, ax=ax, shrink=0.7, label='Mahalanobis Distance')

    add_province_labels(ax)
    plt.tight_layout()
    save_fig("F19_mahalanobis_spatial")

###############################################################################
#                    SECTION 8: MIGRATION FLOW ANALYSIS                       #
###############################################################################
hdr(8, "MIGRATION FLOW ANALYSIS")

print("8.1  Computing monthly modal locations...", flush=True)

# Monthly modal location per individual
monthly_coords = df.groupby(["ID", "YearMonth"]).agg({
    "Latitude": "mean", "Longitude": "mean"
}).reset_index()
monthly_coords.columns = ["ID", "YearMonth", "Lat", "Lon"]

prov_mode_m = fast_mode(df, ["ID", "YearMonth"], "Province")
dist_mode_m = fast_mode(df, ["ID", "YearMonth"], "District")
area_mode_m = fast_mode(df, ["ID", "YearMonth"], "Area")

monthly_mode = monthly_coords.merge(prov_mode_m, on=["ID", "YearMonth"], how="left")
monthly_mode = monthly_mode.merge(dist_mode_m, on=["ID", "YearMonth"], how="left")
monthly_mode = monthly_mode.merge(area_mode_m, on=["ID", "YearMonth"], how="left")

print(f"  Monthly modal records: {len(monthly_mode):,}")

# Detect migrations
print("\n8.2  Detecting migrations...", flush=True)

monthly_mode = monthly_mode.sort_values(["ID", "YearMonth"])
monthly_mode["PrevProvince"] = monthly_mode.groupby("ID")["Province"].shift(1)
monthly_mode["PrevDistrict"] = monthly_mode.groupby("ID")["District"].shift(1)
monthly_mode["PrevArea"] = monthly_mode.groupby("ID")["Area"].shift(1)
monthly_mode["PrevLat"] = monthly_mode.groupby("ID")["Lat"].shift(1)
monthly_mode["PrevLon"] = monthly_mode.groupby("ID")["Lon"].shift(1)

monthly_mode["MigratedProvince"] = (monthly_mode["Province"] != monthly_mode["PrevProvince"]) & monthly_mode[
    "PrevProvince"].notna()
monthly_mode["MigratedDistrict"] = (monthly_mode["District"] != monthly_mode["PrevDistrict"]) & monthly_mode[
    "PrevDistrict"].notna()
monthly_mode["MigratedArea"] = (monthly_mode["Area"] != monthly_mode["PrevArea"]) & monthly_mode["PrevArea"].notna()

migrations = monthly_mode[monthly_mode["MigratedProvince"]].copy()
n_migrations = len(migrations)
n_migrants = migrations["ID"].nunique()

print(f"  Inter-provincial migrations: {n_migrations:,}")
print(f"  Unique migrants: {n_migrants:,} ({100 * n_migrants / n_ids:.1f}%)")

# 8.3 Origin-Destination Matrix
print("\n8.3  Creating Origin-Destination matrix...", flush=True)

od_matrix = pd.crosstab(migrations["PrevProvince"], migrations["Province"], margins=True)
od_matrix.index.name = "Origin"
od_matrix.columns.name = "Destination"
save_table(od_matrix, "T13_od_matrix_province")
print(od_matrix.to_string())

# 8.4 Migration flow map
print("\n8.4  Creating migration flow map...", flush=True)

fig, ax = plt.subplots(figsize=(18, 14))
plot_zimbabwe_base(ax, "Inter-Provincial Migration Flows")

# Aggregate flows
flow_counts = migrations.groupby(["PrevProvince", "Province"]).size().reset_index(name="Count")
flow_counts = flow_counts[flow_counts["Count"] >= 3]

# Get province centroids from data
prov_cent = df.groupby("Province").agg({"Latitude": "mean", "Longitude": "mean"}).to_dict()

# Draw flow arrows
if len(flow_counts) > 0:
    max_flow = flow_counts["Count"].max()
    for _, row in flow_counts.iterrows():
        orig, dest, count = row["PrevProvince"], row["Province"], row["Count"]
        if orig in prov_cent["Latitude"] and dest in prov_cent["Latitude"]:
            x1, y1 = prov_cent["Longitude"][orig], prov_cent["Latitude"][orig]
            x2, y2 = prov_cent["Longitude"][dest], prov_cent["Latitude"][dest]

            width = 0.5 + 4 * (count / max_flow)
            alpha = 0.3 + 0.6 * (count / max_flow)

            ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                        arrowprops=dict(arrowstyle="-|>", color="#e74c3c", lw=width, alpha=alpha,
                                        connectionstyle="arc3,rad=0.15"))

# Add province bubbles with net migration
prov_mig_out = migrations.groupby("PrevProvince").size()
prov_mig_in = migrations.groupby("Province").size()

for prov in PROVINCE_CENTROIDS:
    if prov in prov_cent["Longitude"]:
        x, y = prov_cent["Longitude"][prov], prov_cent["Latitude"][prov]
        out_count = prov_mig_out.get(prov, 0)
        in_count = prov_mig_in.get(prov, 0)
        net = in_count - out_count

        color = "#27ae60" if net > 0 else "#e74c3c" if net < 0 else "#95a5a6"
        size = 150 + abs(net) * 8

        ax.scatter(x, y, s=size, c=color, edgecolors='white', linewidth=2, zorder=10, alpha=0.85)
        ax.annotate(f"{net:+d}", (x, y - 0.5), ha='center', fontsize=10, fontweight='bold', color='#2c3e50')

add_province_labels(ax, fontsize=9)

legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#27ae60', markersize=14, label='Net In-migration'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#e74c3c', markersize=14, label='Net Out-migration'),
    Line2D([0], [0], color='#e74c3c', lw=4, label='Migration Flow')
]
ax.legend(handles=legend_elements, loc='lower left', fontsize=11, framealpha=0.95)
plt.tight_layout()
save_fig("F20_migration_flow_map")

# 8.5 Net migration by province
print("\n8.5  Net migration by province...", flush=True)

net_mig = pd.DataFrame({"Province": list(PROVINCE_CENTROIDS.keys())})
net_mig["In_Migration"] = net_mig["Province"].map(prov_mig_in).fillna(0).astype(int)
net_mig["Out_Migration"] = net_mig["Province"].map(prov_mig_out).fillna(0).astype(int)
net_mig["Net_Migration"] = net_mig["In_Migration"] - net_mig["Out_Migration"]
net_mig["Total_Users"] = net_mig["Province"].map(lambda x: df[df["Province"] == x]["ID"].nunique())
net_mig["Migration_Rate_Pct"] = 100 * net_mig["Net_Migration"] / net_mig["Total_Users"]
net_mig = net_mig.sort_values("Net_Migration", ascending=False)
save_table(net_mig.set_index("Province"), "T14_net_migration_by_province")
print(net_mig.to_string(index=False))

# Net migration bar chart
fig, ax = plt.subplots(figsize=(14, 8))
colors = ['#27ae60' if n > 0 else '#e74c3c' for n in net_mig["Net_Migration"]]
ax.barh(net_mig["Province"], net_mig["Net_Migration"], color=colors, edgecolor='white', alpha=0.85)
ax.axvline(0, color='black', linewidth=0.5)
ax.set_xlabel("Net Migration", fontsize=12)
ax.set_ylabel("Province", fontsize=12)
ax.set_title("Figure 21: Net Migration by Province", fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3, axis='x')

for i, (_, row) in enumerate(net_mig.iterrows()):
    ax.annotate(f"{row['Net_Migration']:+d}",
                (row['Net_Migration'] + (5 if row['Net_Migration'] >= 0 else -5), i),
                va='center', ha='left' if row['Net_Migration'] >= 0 else 'right',
                fontsize=10, fontweight='bold')

plt.tight_layout()
save_fig("F21_net_migration_bar")

# 8.6 Urban-Rural migration flows
print("\n8.6  Urban-Rural migration analysis...", flush=True)

area_migrations = monthly_mode[monthly_mode["MigratedArea"]].copy()
area_od = pd.crosstab(area_migrations["PrevArea"], area_migrations["Area"], margins=True)
save_table(area_od, "T15_od_matrix_urban_rural")
print(area_od.to_string())

# Urban-Rural flow chart
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

ax1 = axes[0]
flow_types = ["Urban->Rural", "Rural->Urban"]
flow_counts_area = []
for ft in flow_types:
    orig, dest = ft.split("->")
    count = len(area_migrations[(area_migrations["PrevArea"] == orig) & (area_migrations["Area"] == dest)])
    flow_counts_area.append(count)

colors = ["#e74c3c", "#27ae60"]
bars = ax1.barh(flow_types, flow_counts_area, color=colors, edgecolor='white', height=0.5)
ax1.set_xlabel("Number of Migrations", fontsize=12)
ax1.set_title("Urban-Rural Migration Flows", fontsize=13, fontweight='bold')
for bar, count in zip(bars, flow_counts_area):
    ax1.text(bar.get_width() + 2, bar.get_y() + bar.get_height() / 2, f"{count:,}", va='center', fontsize=11,
             fontweight='bold')
ax1.grid(True, alpha=0.3, axis='x')

# Net urbanization
ax2 = axes[1]
u2r = flow_counts_area[0]
r2u = flow_counts_area[1]
net_urban = r2u - u2r
ax2.bar(["Urban to Rural", "Rural to Urban", "Net Urbanization"],
        [u2r, r2u, net_urban],
        color=["#e74c3c", "#27ae60", "#3498db" if net_urban > 0 else "#e74c3c"],
        edgecolor='white', alpha=0.85)
ax2.axhline(0, color='black', linewidth=0.5)
ax2.set_ylabel("Count", fontsize=12)
ax2.set_title("Net Urbanization", fontsize=13, fontweight='bold')
ax2.grid(True, alpha=0.3, axis='y')

plt.suptitle("Figure 22: Urban-Rural Migration Analysis", fontsize=16, fontweight='bold')
plt.tight_layout()
save_fig("F22_urban_rural_migration")

###############################################################################
#                    SECTION 9: STATISTICAL ANALYSIS                          #
###############################################################################
hdr(9, "STATISTICAL ANALYSIS (WITHIN-CDR)")

print("9.1  Paired comparison: Day 1 vs Last Day...", flush=True)

# Get users present on both days
day1_users = set(day1_df["ID"].unique())
dayN_users = set(dayN_df["ID"].unique())
common_users = day1_users & dayN_users
print(f"  Users on both Day 1 and Last Day: {len(common_users):,}")

# Wilcoxon test on province population
if len(compare_prov) >= 5:
    stat, p = wilcoxon(compare_prov["Day1_Users"], compare_prov["LastDay_Users"])
    print(f"  Wilcoxon signed-rank test (Day1 vs LastDay): W={stat:.2f}, p={p:.4f}")
    wilcoxon_result = {"Test": "Wilcoxon (Day1 vs LastDay)", "Statistic": stat, "P_value": p}
else:
    wilcoxon_result = {"Test": "Wilcoxon (Day1 vs LastDay)", "Statistic": np.nan, "P_value": np.nan}

# 9.2 Chi-square: Sex vs Migration
print("\n9.2  Chi-square test: Sex vs Migration...", flush=True)

sex_mig = df.merge(migrations[["ID"]].drop_duplicates().assign(Migrated=1), on="ID", how="left")
sex_mig["Migrated"] = sex_mig["Migrated"].fillna(0).astype(int)
sex_mig_unique = sex_mig.drop_duplicates("ID")

contingency = pd.crosstab(sex_mig_unique["Sex"], sex_mig_unique["Migrated"])
chi2, p_val, dof, expected = chi2_contingency(contingency)
print(f"  Chi-square = {chi2:.4f}, p = {p_val:.4e}, dof = {dof}")
print(f"  {'Significant' if p_val < 0.05 else 'Not significant'} association")

# 9.3 Spearman correlation: Week number vs Active users
print("\n9.3  Spearman correlation: Week vs Active users...", flush=True)

rho, rho_p = spearmanr(weekly_total["Week"], weekly_total["Users"])
print(f"  Spearman rho = {rho:.4f}, p = {rho_p:.4f}")

# 9.4 Mann-Whitney: Urban vs Rural Mahalanobis distance
print("\n9.4  Mann-Whitney U: Urban vs Rural mobility...", flush=True)

if "Monthly (30 days)" in mahal_results:
    monthly_maha = mahal_results["Monthly (30 days)"]
    urban_dist = monthly_maha[monthly_maha["Area1"] == "Urban"]["Mahalanobis"].dropna()
    rural_dist = monthly_maha[monthly_maha["Area1"] == "Rural"]["Mahalanobis"].dropna()

    if len(urban_dist) > 5 and len(rural_dist) > 5:
        mw_stat, mw_p = mannwhitneyu(urban_dist, rural_dist, alternative='two-sided')
        print(f"  Mann-Whitney U = {mw_stat:.2f}, p = {mw_p:.4f}")
        print(f"  Urban median: {urban_dist.median():.4f}, Rural median: {rural_dist.median():.4f}")
    else:
        mw_stat, mw_p = np.nan, np.nan
else:
    mw_stat, mw_p = np.nan, np.nan

# 9.5 Kruskal-Wallis: Migration rates across provinces
print("\n9.5  Kruskal-Wallis: Migration rates by province...", flush=True)

prov_rates = []
for prov in df["Province"].unique():
    prov_users = df[df["Province"] == prov]["ID"].nunique()
    prov_migrants = migrations[migrations["ID"].isin(df[df["Province"] == prov]["ID"].unique())]["ID"].nunique()
    rate = prov_migrants / prov_users if prov_users > 0 else 0
    prov_rates.append(rate)

print(f"  Migration rates range: {min(prov_rates):.3f} to {max(prov_rates):.3f}")

# 9.6 Summary table
print("\n9.6  Creating statistical summary table...", flush=True)

stats_summary = pd.DataFrame([
    {"Test": "Wilcoxon (Day1 vs LastDay Province Pop)",
     "Statistic": f"{wilcoxon_result['Statistic']:.2f}" if pd.notna(wilcoxon_result['Statistic']) else "N/A",
     "P_value": f"{wilcoxon_result['P_value']:.4f}" if pd.notna(wilcoxon_result['P_value']) else "N/A",
     "Significant": "Yes" if pd.notna(wilcoxon_result['P_value']) and wilcoxon_result['P_value'] < 0.05 else "No"},
    {"Test": "Chi-square (Sex vs Migration)", "Statistic": f"{chi2:.4f}", "P_value": f"{p_val:.4e}",
     "Significant": "Yes" if p_val < 0.05 else "No"},
    {"Test": "Spearman (Week vs Users)", "Statistic": f"{rho:.4f}", "P_value": f"{rho_p:.4f}",
     "Significant": "Yes" if rho_p < 0.05 else "No"},
    {"Test": "Mann-Whitney (Urban vs Rural Distance)", "Statistic": f"{mw_stat:.2f}" if pd.notna(mw_stat) else "N/A",
     "P_value": f"{mw_p:.4f}" if pd.notna(mw_p) else "N/A",
     "Significant": "Yes" if pd.notna(mw_p) and mw_p < 0.05 else "No"},
])
save_table(stats_summary.set_index("Test"), "T16_statistical_tests_summary")
print(stats_summary.to_string(index=False))

###############################################################################
#                    SECTION 10: DESCRIPTIVE SUMMARY TABLE                    #
###############################################################################
hdr(10, "COMPREHENSIVE DESCRIPTIVE SUMMARY")

print("10.1  Creating comprehensive summary table...", flush=True)

summary_table = pd.DataFrame({
    "Category": [
        "Dataset Overview", "", "", "", "",
        "Population Distribution", "", "", "",
        "Temporal Changes", "", "", "",
        "Migration Statistics", "", "", "", "",
        "Mobility (Mahalanobis)", "", ""
    ],
    "Metric": [
        "Total CDR Records", "Unique Individuals", "Date Range", "Days Covered", "Provinces/Districts",
        "Urban Users", "Rural Users", "Male Users", "Female Users",
        "Day 1 Total Users", "Last Day Total Users", "Change (Day1 to LastDay)", "Max Weekly Change",
        "Inter-provincial Migrations", "Unique Migrants", "Migration Rate (%)", "Net Urbanization", "Top Destination",
        "Mean Monthly Mahalanobis", "Mean 6-Month Mahalanobis", "Province Change Rate (6mo)"
    ],
    "Value": [
        f"{n_rows:,}", f"{n_ids:,}", f"{date_min.date()} to {date_max.date()}", str(n_days),
        f"{df['Province'].nunique()}/{df['District'].nunique()}",
        str(df[df["Area"] == "Urban"]["ID"].nunique()), str(df[df["Area"] == "Rural"]["ID"].nunique()),
        str(df[df["Sex"] == "Male"]["ID"].nunique()), str(df[df["Sex"] == "Female"]["ID"].nunique()),
        str(day1_df["ID"].nunique()), str(dayN_df["ID"].nunique()),
        f"{dayN_df['ID'].nunique() - day1_df['ID'].nunique():+d}",
        f"{weekly_total['Change'].abs().max():.0f}" if weekly_total['Change'].notna().any() else "N/A",
        f"{n_migrations:,}", f"{n_migrants:,}", f"{100 * n_migrants / n_ids:.1f}%",
        f"{net_urban:+d}", str(prov_mig_in.idxmax()) if len(prov_mig_in) > 0 else "N/A",
        f"{mahal_summary_df[mahal_summary_df['Time_Gap'].str.contains('Monthly')]['Mean_Mahalanobis'].values[0]:.4f}" if len(
            mahal_summary_df) > 0 else "N/A",
        f"{mahal_summary_df[mahal_summary_df['Time_Gap'].str.contains('Semi')]['Mean_Mahalanobis'].values[0]:.4f}" if len(
            mahal_summary_df) > 0 else "N/A",
        f"{mahal_summary_df[mahal_summary_df['Time_Gap'].str.contains('Semi')]['Province_Change_Rate'].values[0]:.1f}%" if len(
            mahal_summary_df) > 0 else "N/A"
    ]
})
save_table(summary_table.set_index("Metric"), "T17_comprehensive_summary")
print(summary_table.to_string(index=False))

###############################################################################
#                    SECTION 11: FINAL OUTPUTS                                #
###############################################################################
hdr(11, "ANALYSIS COMPLETE")

print("Summary of outputs generated:")
print(f"\n  TABLES ({OUT_TABLES}/):")
tables = [
    "T01_dataset_overview", "T02_population_by_province", "T03_population_by_district",
    "T04_urban_rural_distribution", "T05_day1_vs_lastday_province", "T06_day1_vs_lastday_area",
    "T07_daily_population_by_province", "T08_weekly_population_by_province", "T09_week1_vs_lastweek",
    "T10_monthly_population_by_province", "T11_month1_vs_lastmonth", "T12_mahalanobis_summary",
    "T13_od_matrix_province", "T14_net_migration_by_province", "T15_od_matrix_urban_rural",
    "T16_statistical_tests_summary", "T17_comprehensive_summary"
]
for t in tables:
    print(f"    - {t}.xlsx")

print(f"\n  FIGURES ({OUT_FIGS}/):")
figures = [
    "F01_spatial_grid_all_data", "F02_province_scatter_grid", "F03_district_grid_map",
    "F04_urban_rural_grid", "F05_urban_rural_overlay", "F06_day1_vs_lastday_grid",
    "F07_day1_vs_lastday_bar", "F08_daily_trend_by_province", "F09_daily_active_users",
    "F10_daily_urban_rural_trend", "F11_daily_changes", "F12_weekly_heatmap_province",
    "F13_weekly_total_users", "F14_weekly_changes", "F15_monthly_trend_by_province",
    "F16_monthly_growth", "F17_month1_vs_lastmonth", "F18_mahalanobis_analysis",
    "F19_mahalanobis_spatial", "F20_migration_flow_map", "F21_net_migration_bar",
    "F22_urban_rural_migration"
]
for f in figures:
    print(f"    - {f}.png")

print("\n" + "=" * 75)
print("  ANALYSIS COMPLETE - All outputs saved successfully")
print("=" * 75)