#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CDR-BASED INTERNAL MIGRATION ANALYSIS FOR ZIMBABWE
===================================================
Comprehensive within-CDR analysis with professional GIS visualizations.
Focus: Day 1 vs Last Day, Daily/Weekly/Monthly trends, Mahalanobis distance.
Maps: Province grids, District grids, Urban/Rural spatial distributions.

Author: CDR Migration Research Team

UPDATES:
- Analysis period set to 182 days
- inter_district_migration_flows: clean non-overlapping arrows with volume-based thickness and district labels
- population_first_vs_last_day_district: user counts displayed on map
- district_population_map: user counts displayed on map
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import seaborn as sns
import geopandas as gpd
from scipy.stats import (chi2_contingency, spearmanr, mannwhitneyu,
                         kruskal, ttest_rel, wilcoxon)
from scipy.spatial.distance import mahalanobis
from datetime import timedelta

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding='utf-8') if hasattr(sys.stdout, 'reconfigure') else None

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.figsize": (14, 10),
    "axes.spines.top": False,
    "axes.spines.right": False,
})

DATA_PATH = "synthetic_cdr_generated.csv"
OUT_TABLES = "output/tables"
OUT_FIGS = "output/figures"
SHAPEFILE_DIR = "ZWE_adm"

# ── Analysis window ──────────────────────────────────────────────────────────
ANALYSIS_DAYS = 182          # <-- changed from unlimited to 182 days

os.makedirs(OUT_TABLES, exist_ok=True)
os.makedirs(OUT_FIGS, exist_ok=True)

ADM0_FILE = os.path.join(SHAPEFILE_DIR, "ZWE_adm0.shp")
ADM1_FILE = os.path.join(SHAPEFILE_DIR, "ZWE_adm1.shp")
ADM2_FILE = os.path.join(SHAPEFILE_DIR, "ZWE_adm2.shp")


def load_zimbabwe_shapefiles():
    try:
        adm0 = gpd.read_file(ADM0_FILE)
        adm1 = gpd.read_file(ADM1_FILE)
        adm2 = gpd.read_file(ADM2_FILE)
        for gdf in [adm0, adm1, adm2]:
            if gdf.crs is None:
                gdf.set_crs(epsg=4326, inplace=True)
            else:
                gdf.to_crs(epsg=4326, inplace=True)
        print("DIVA-GIS shapefiles loaded successfully.")
        return adm0, adm1, adm2
    except Exception as e:
        print("⚠ Shapefile loading error:", e)
        return None, None, None


zim_adm0, zim_adm1, zim_adm2 = load_zimbabwe_shapefiles()

if zim_adm1 is not None:
    zim_adm1["centroid"] = zim_adm1.geometry.centroid
    PROVINCE_CENTROIDS = {
        row["NAME_1"]: (row["centroid"].x, row["centroid"].y)
        for _, row in zim_adm1.iterrows()
    }
else:
    PROVINCE_CENTROIDS = {}

if zim_adm2 is not None:
    zim_adm2["centroid"] = zim_adm2.geometry.centroid
    DISTRICT_CENTROIDS = {
        row["NAME_2"]: (row["centroid"].x, row["centroid"].y)
        for _, row in zim_adm2.iterrows()
    }
else:
    DISTRICT_CENTROIDS = {}

PROVINCE_COLORS = {
    "Harare": "#e74c3c",
    "Bulawayo": "#9b59b6",
    "Manicaland": "#3498db",
    "Mashonaland Central": "#1abc9c",
    "Mashonaland East": "#2ecc71",
    "Mashonaland West": "#f39c12",
    "Masvingo": "#e67e22",
    "Matabeleland North": "#34495e",
    "Matabeleland South": "#7f8c8d",
    "Midlands": "#d35400",
}

AREA_COLORS = {
    "Urban": "#2980b9",
    "Rural": "#27ae60"
}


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


def plot_zimbabwe_base_province_only(ax, title=""):
    if zim_adm0 is not None:
        zim_adm0.plot(ax=ax, color="#f5f5f5", edgecolor="#2c3e50", linewidth=2.5, zorder=1)
    if zim_adm1 is not None:
        zim_adm1.boundary.plot(ax=ax, color="#7f8c8d", linewidth=1.2, zorder=2)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(title, fontweight='bold')
    ax.set_facecolor('#e8f4f8')
    ax.grid(True, linestyle='--', alpha=0.3)
    return ax


def plot_zimbabwe_base_district_only(ax, title=""):
    if zim_adm0 is not None:
        zim_adm0.plot(ax=ax, color="#f5f5f5", edgecolor="#2c3e50", linewidth=2.5, zorder=1)
    if zim_adm2 is not None:
        zim_adm2.boundary.plot(ax=ax, color="#bdc3c7", linewidth=0.5, zorder=2)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(title, fontweight='bold')
    ax.set_facecolor('#e8f4f8')
    ax.grid(True, linestyle='--', alpha=0.3)
    return ax


def plot_zimbabwe_base_both_boundaries(ax, title=""):
    if zim_adm0 is not None:
        zim_adm0.plot(ax=ax, color="#f5f5f5", edgecolor="#2c3e50", linewidth=2.5, zorder=1)
    if zim_adm1 is not None:
        zim_adm1.boundary.plot(ax=ax, color="#7f8c8d", linewidth=1.2, zorder=2)
    if zim_adm2 is not None:
        zim_adm2.boundary.plot(ax=ax, color="#bdc3c7", linewidth=0.5, zorder=2)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(title, fontweight='bold')
    ax.set_facecolor('#e8f4f8')
    ax.grid(True, linestyle='--', alpha=0.3)
    return ax


def add_province_labels(ax, fontsize=9):
    for prov, (lon, lat) in PROVINCE_CENTROIDS.items():
        short = prov.replace("Mashonaland ", "Mash.\n").replace("Matabeleland ", "Mat.\n")
        ax.annotate(short, (lon, lat), fontsize=fontsize, ha='center', va='center', fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.85, edgecolor='#cccccc'))


def add_district_labels(ax, districts, fontsize=7):
    for dist in districts:
        if dist in DISTRICT_CENTROIDS:
            lon, lat = DISTRICT_CENTROIDS[dist]
            ax.annotate(dist[:10], (lon, lat), fontsize=fontsize, ha='center', va='center',
                        bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7, edgecolor='gray'))


# ── Helper: curved arrow between two points with a radial offset ─────────────
def _draw_curved_arrow(ax, x1, y1, x2, y2, lw, alpha, color, rad=0.2):
    """Draw a single curved annotation arrow."""
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=lw,
            alpha=alpha,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=6,
    )


print("=" * 75)
print("  CDR-BASED INTERNAL MIGRATION ANALYSIS FOR ZIMBABWE")
print("  Within-CDR Analysis with Professional GIS Visualizations")
print("=" * 75)
print(f"\nOutput: {OUT_TABLES}, {OUT_FIGS}")

hdr(1, "DATA LOADING & OVERVIEW")

print("1.1  Loading dataset...", flush=True)
df_raw = pd.read_csv(DATA_PATH)
for c in ["ID", "Sex", "Province", "District", "Area"]:
    df_raw[c] = df_raw[c].astype(str)
df_raw["Date"] = pd.to_datetime(df_raw["Date"])
df_raw["Time"] = df_raw["Time"].astype(str)

# ── FILTER TO FIRST 182 DAYS ─────────────────────────────────────────────────
global_date_min = df_raw["Date"].min()
cutoff_date = global_date_min + timedelta(days=ANALYSIS_DAYS - 1)
df = df_raw[df_raw["Date"] <= cutoff_date].copy()
print(f"  Filtered to {ANALYSIS_DAYS} days: {global_date_min.date()} → {cutoff_date.date()}")
# ─────────────────────────────────────────────────────────────────────────────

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

print("\n1.2  Confirming Zimbabwe DIVA-GIS boundaries...", flush=True)
if zim_adm0 is not None:
    print("  ✓ adm0 (country boundary) loaded")
else:
    print("  ✗ adm0 not loaded")
if zim_adm1 is not None:
    print("  ✓ adm1 (province boundaries) loaded")
else:
    print("  ✗ adm1 not loaded")
if zim_adm2 is not None:
    print("  ✓ adm2 (district boundaries) loaded")
else:
    print("  ✗ adm2 not loaded")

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

print("\n1.4  Population by province...", flush=True)
prov_pop = df.groupby("Province")["ID"].nunique().reset_index()
prov_pop.columns = ["Province", "Users"]
prov_pop["Pct"] = 100 * prov_pop["Users"] / prov_pop["Users"].sum()
prov_pop = prov_pop.sort_values("Users", ascending=False)
save_table(prov_pop.set_index("Province"), "T02_population_by_province")
print(prov_pop.to_string(index=False))

print("\n1.5  Population by district (top 20)...", flush=True)
dist_pop = df.groupby(["Province", "District"]).agg({
    "ID": "nunique", "Latitude": "mean", "Longitude": "mean"
}).reset_index()
dist_pop.columns = ["Province", "District", "Users", "Lat", "Lon"]
dist_pop = dist_pop.sort_values("Users", ascending=False)
save_table(dist_pop.set_index("District"), "T03_population_by_district")
print(dist_pop.head(10).to_string(index=False))

print("\n1.6  Urban/Rural distribution...", flush=True)
area_pop = df.groupby("Area")["ID"].nunique().reset_index()
area_pop.columns = ["Area", "Users"]
area_pop["Pct"] = 100 * area_pop["Users"] / area_pop["Users"].sum()
save_table(area_pop.set_index("Area"), "T04_urban_rural_distribution")
print(area_pop.to_string(index=False))

# ── NEW: District-Level Population Distribution map WITH numbers ──────────────
print("\n1.7  Creating District-Level Population Distribution map with numbers...", flush=True)

# Build district-level user count and area type lookup
dist_users = df.groupby("District").agg(
    Users=("ID", "nunique"),
    Area=("Area", lambda x: x.mode()[0]),
    Lat=("Latitude", "mean"),
    Lon=("Longitude", "mean"),
).reset_index()

fig, ax = plt.subplots(figsize=(18, 14))
if zim_adm0 is not None:
    zim_adm0.plot(ax=ax, color="#f0f4f8", edgecolor="#2c3e50", linewidth=2.5, zorder=1)
if zim_adm1 is not None:
    zim_adm1.boundary.plot(ax=ax, color="#7f8c8d", linewidth=1.0, zorder=2)
if zim_adm2 is not None:
    zim_adm2.boundary.plot(ax=ax, color="#bdc3c7", linewidth=0.4, zorder=2)

ax.set_facecolor('#e8f4f8')
ax.grid(True, linestyle='--', alpha=0.3)
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_title("District-Level Population Distribution", fontsize=15, fontweight='bold')

# Plot dots sized by users; colour by area type
_area_color_map = {"Urban": "#2980b9", "Rural": "#27ae60"}
_max_users = dist_users["Users"].max()

for _, row in dist_users.iterrows():
    if pd.isna(row["Lon"]) or pd.isna(row["Lat"]):
        continue
    dot_color = _area_color_map.get(row["Area"], "#27ae60")
    dot_size  = 80 + 500 * (row["Users"] / _max_users)

    ax.scatter(row["Lon"], row["Lat"], s=dot_size, c=dot_color,
               alpha=0.75, edgecolors='white', linewidth=1.2, zorder=5)

    # User count label just below the dot
    ax.annotate(
        f"{int(row['Users'])}",
        (row["Lon"], row["Lat"]),
        textcoords="offset points", xytext=(0, -12),
        ha='center', va='top', fontsize=6.5, fontweight='bold', color='#1a1a1a',
        bbox=dict(boxstyle='round,pad=0.15', facecolor='white', alpha=0.75,
                  edgecolor='none'),
        zorder=7,
    )

# Province labels
for prov, (lon, lat) in PROVINCE_CENTROIDS.items():
    short = prov.replace("Mashonaland ", "Mash. ").replace("Matabeleland ", "Mat. ")
    ax.annotate(short, (lon, lat), fontsize=8.5, ha='center', va='center',
                fontweight='bold', color='#2c3e50',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                          alpha=0.85, edgecolor='#cccccc'),
                zorder=8)

legend_elements = [
    mpatches.Patch(facecolor='#2980b9', label='Urban District'),
    mpatches.Patch(facecolor='#27ae60', label='Rural District'),
]
ax.legend(handles=legend_elements, loc='lower left', fontsize=10, framealpha=0.9)
plt.tight_layout()
save_fig("F10_district_population_map")

hdr(2, "DAY 1 vs LAST DAY ANALYSIS")

first_day = df["Date"].min()
last_day = df["Date"].max()

print(f"2.1  Comparing Day 1 ({first_day.date()}) vs Last Day ({last_day.date()})...", flush=True)

day1_df = df[df["Date"] == first_day]
dayN_df = df[df["Date"] == last_day]

day1_prov = day1_df.groupby("Province")["ID"].nunique().reset_index()
day1_prov.columns = ["Province", "Day1_Users"]
dayN_prov = dayN_df.groupby("Province")["ID"].nunique().reset_index()
dayN_prov.columns = ["Province", "LastDay_Users"]

compare_prov = day1_prov.merge(dayN_prov, on="Province", how="outer").fillna(0)
compare_prov["Change"] = compare_prov["LastDay_Users"] - compare_prov["Day1_Users"]
compare_prov["Change_Pct"] = 100 * compare_prov["Change"] / compare_prov["Day1_Users"].replace(0, 1)
compare_prov["Day1_Pct"] = 100 * compare_prov["Day1_Users"] / compare_prov["Day1_Users"].sum()
compare_prov["LastDay_Pct"] = 100 * compare_prov["LastDay_Users"] / compare_prov["LastDay_Users"].sum()
compare_prov = compare_prov.sort_values("Change", ascending=False)
save_table(compare_prov.set_index("Province"), "T05_day1_vs_lastday_province")
print(compare_prov.to_string(index=False))

day1_dist = day1_df.groupby("District")["ID"].nunique().reset_index()
day1_dist.columns = ["District", "Day1_Users"]
dayN_dist = dayN_df.groupby("District")["ID"].nunique().reset_index()
dayN_dist.columns = ["District", "LastDay_Users"]
compare_dist = day1_dist.merge(dayN_dist, on="District", how="outer").fillna(0)
compare_dist["Change"] = compare_dist["LastDay_Users"] - compare_dist["Day1_Users"]
compare_dist = compare_dist.sort_values("Change", ascending=False)
save_table(compare_dist.set_index("District"), "T05b_day1_vs_lastday_district")

print("\n2.2  Creating Population Distribution Comparison (First vs Last Day) - Province...", flush=True)
fig, axes = plt.subplots(1, 2, figsize=(20, 10))

ax1 = axes[0]
plot_zimbabwe_base_province_only(ax1, f"Population Distribution - {first_day.date()}")
prov_cent_df = pd.DataFrame([
    {"Province": p, "Lon": PROVINCE_CENTROIDS[p][0], "Lat": PROVINCE_CENTROIDS[p][1]}
    for p in PROVINCE_CENTROIDS.keys()
])
day1_map = compare_prov.merge(prov_cent_df, on="Province", how="left")
for _, row in day1_map.iterrows():
    size = 300 + row["Day1_Users"] * 0.5
    color = PROVINCE_COLORS.get(row["Province"], '#888888')
    ax1.scatter(row["Lon"], row["Lat"], s=size, c=color, alpha=0.7, edgecolors='white', linewidth=2, zorder=5)
    pct = row["Day1_Pct"]
    ax1.annotate(f"{row['Province']}\n{int(row['Day1_Users'])} ({pct:.1f}%)",
                 (row["Lon"], row["Lat"] - 0.3), ha='center', fontsize=8, fontweight='bold')

ax2 = axes[1]
plot_zimbabwe_base_province_only(ax2, f"Population Distribution - {last_day.date()}")
for _, row in day1_map.iterrows():
    size = 300 + row["LastDay_Users"] * 0.5
    color = PROVINCE_COLORS.get(row["Province"], '#888888')
    ax2.scatter(row["Lon"], row["Lat"], s=size, c=color, alpha=0.7, edgecolors='white', linewidth=2, zorder=5)
    pct = row["LastDay_Pct"]
    ax2.annotate(f"{row['Province']}\n{int(row['LastDay_Users'])} ({pct:.1f}%)",
                 (row["Lon"], row["Lat"] - 0.3), ha='center', fontsize=8, fontweight='bold')

plt.suptitle("Population Distribution Comparison (First vs Last Day)", fontsize=16, fontweight='bold', y=0.98)
plt.tight_layout()
save_fig("population_first_vs_last_day_province")

# ── UPDATED: population_first_vs_last_day_district WITH user counts on map ───
print("\n2.3  Creating Population Distribution Comparison - District WITH numbers...", flush=True)
dist_cent_df = pd.DataFrame([
    {"District": d, "Lon": DISTRICT_CENTROIDS[d][0], "Lat": DISTRICT_CENTROIDS[d][1]}
    for d in DISTRICT_CENTROIDS.keys()
])
compare_dist_map = compare_dist.merge(dist_cent_df, on="District", how="left").dropna()

# Merge district area type for colouring
_dist_area = df.groupby("District")["Area"].agg(lambda x: x.mode()[0]).reset_index()
compare_dist_map = compare_dist_map.merge(_dist_area, on="District", how="left")

_max_d1 = compare_dist_map["Day1_Users"].max()
_max_dN = compare_dist_map["LastDay_Users"].max()

fig, axes = plt.subplots(1, 2, figsize=(22, 12))

# ─ Day 1 panel ─
ax1 = axes[0]
plot_zimbabwe_base_district_only(ax1, f"District Population – Day 1 ({first_day.date()})")
for _, row in compare_dist_map.iterrows():
    dot_color = '#2980b9' if row.get("Area") == "Urban" else '#3498db'
    dot_size  = 60 + 400 * (row["Day1_Users"] / max(_max_d1, 1))
    ax1.scatter(row["Lon"], row["Lat"], s=dot_size, c=dot_color,
                alpha=0.65, edgecolors='white', linewidth=0.8, zorder=5)
    if row["Day1_Users"] > 0:
        ax1.annotate(
            f"{int(row['Day1_Users'])}",
            (row["Lon"], row["Lat"]),
            textcoords="offset points", xytext=(0, -10),
            ha='center', va='top', fontsize=5.5, fontweight='bold',
            color='#1a1a1a',
            bbox=dict(boxstyle='round,pad=0.1', facecolor='white',
                      alpha=0.7, edgecolor='none'),
            zorder=7,
        )

# ─ Last Day panel ─
ax2 = axes[1]
plot_zimbabwe_base_district_only(ax2, f"District Population – Last Day ({last_day.date()})")
for _, row in compare_dist_map.iterrows():
    dot_color = '#c0392b' if row.get("Area") == "Urban" else '#e74c3c'
    dot_size  = 60 + 400 * (row["LastDay_Users"] / max(_max_dN, 1))
    ax2.scatter(row["Lon"], row["Lat"], s=dot_size, c=dot_color,
                alpha=0.65, edgecolors='white', linewidth=0.8, zorder=5)
    if row["LastDay_Users"] > 0:
        ax2.annotate(
            f"{int(row['LastDay_Users'])}",
            (row["Lon"], row["Lat"]),
            textcoords="offset points", xytext=(0, -10),
            ha='center', va='top', fontsize=5.5, fontweight='bold',
            color='#1a1a1a',
            bbox=dict(boxstyle='round,pad=0.1', facecolor='white',
                      alpha=0.7, edgecolor='none'),
            zorder=7,
        )

plt.suptitle("District Population Distribution (First vs Last Day)", fontsize=16, fontweight='bold', y=0.98)
plt.tight_layout()
save_fig("population_first_vs_last_day_district")

print("\n2.4  Creating Population Share Pie Charts...", flush=True)
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

ax1 = axes[0]
colors = [PROVINCE_COLORS.get(p, '#888888') for p in compare_prov["Province"]]
wedges, texts, autotexts = ax1.pie(compare_prov["Day1_Users"], labels=compare_prov["Province"], autopct='%1.1f%%',
                                   colors=colors, startangle=90)
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')
ax1.set_title(f"Population Share - Day 1 ({first_day.date()})", fontweight='bold', fontsize=13)

ax2 = axes[1]
wedges, texts, autotexts = ax2.pie(compare_prov["LastDay_Users"], labels=compare_prov["Province"], autopct='%1.1f%%',
                                   colors=colors, startangle=90)
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')
ax2.set_title(f"Population Share - Last Day ({last_day.date()})", fontweight='bold', fontsize=13)

plt.suptitle("Population Share by Province: First vs Last Day", fontsize=16, fontweight='bold')
plt.tight_layout()
save_fig("population_share_first_vs_last_day")

print("\n2.5  Creating Province Population Bar Chart...", flush=True)
fig, ax = plt.subplots(figsize=(14, 8))
x = np.arange(len(compare_prov))
width = 0.35

bars1 = ax.bar(x - width / 2, compare_prov["Day1_Users"], width, label='Day 1', color='#3498db', edgecolor='white')
bars2 = ax.bar(x + width / 2, compare_prov["LastDay_Users"], width, label='Last Day', color='#e74c3c',
               edgecolor='white')

ax.set_xlabel("Province", fontsize=12)
ax.set_ylabel("Number of Users", fontsize=12)
ax.set_title("Province Population - Day 1 vs Last Day", fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([p[:15] for p in compare_prov["Province"]], rotation=45, ha='right')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, axis='y')

for i, (_, row) in enumerate(compare_prov.iterrows()):
    change = row["Change"]
    color = '#27ae60' if change > 0 else '#e74c3c' if change < 0 else '#95a5a6'
    ax.annotate(f"{change:+.0f}", (x[i], max(row["Day1_Users"], row["LastDay_Users"]) + 10),
                ha='center', fontsize=9, color=color, fontweight='bold')

plt.tight_layout()
save_fig("province_population_day1_vs_lastday")

day1_area = day1_df.groupby("Area")["ID"].nunique().reset_index()
day1_area.columns = ["Area", "Day1"]
dayN_area = dayN_df.groupby("Area")["ID"].nunique().reset_index()
dayN_area.columns = ["Area", "LastDay"]
compare_area = day1_area.merge(dayN_area, on="Area")
compare_area["Change"] = compare_area["LastDay"] - compare_area["Day1"]
save_table(compare_area.set_index("Area"), "T06_day1_vs_lastday_area")
print(compare_area.to_string(index=False))

hdr(3, "DAILY TRENDS & MIGRATION EVENTS")

print("3.1  Computing daily population by province...", flush=True)
daily_prov = df.groupby(["Date", "Province"])["ID"].nunique().reset_index()
daily_prov.columns = ["Date", "Province", "Users"]
daily_prov_pivot = daily_prov.pivot(index="Date", columns="Province", values="Users").fillna(0)
save_table(daily_prov_pivot, "T07_daily_population_by_province")

print("3.2  Computing daily population by district...", flush=True)
daily_dist = df.groupby(["Date", "District"])["ID"].nunique().reset_index()
daily_dist.columns = ["Date", "District", "Users"]
daily_dist_pivot = daily_dist.pivot(index="Date", columns="District", values="Users").fillna(0)
save_table(daily_dist_pivot, "T07b_daily_population_by_district")

print("3.3  Creating daily trend visualization...", flush=True)
fig, ax = plt.subplots(figsize=(16, 8))
for prov in daily_prov_pivot.columns:
    ax.plot(daily_prov_pivot.index, daily_prov_pivot[prov],
            label=prov, linewidth=1.5, alpha=0.8, color=PROVINCE_COLORS.get(prov, '#888'))
ax.set_xlabel("Date", fontsize=12)
ax.set_ylabel("Number of Users", fontsize=12)
ax.set_title("Daily Population Trend by Province", fontsize=14, fontweight='bold')
ax.legend(loc='upper right', fontsize=9, ncol=2)
ax.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
save_fig("daily_population_trend_by_province")

print("3.4  Daily total active users...", flush=True)
daily_total = df.groupby("Date")["ID"].nunique().reset_index()
daily_total.columns = ["Date", "Users"]

fig, ax = plt.subplots(figsize=(14, 6))
ax.fill_between(daily_total["Date"], daily_total["Users"], alpha=0.3, color='#3498db')
ax.plot(daily_total["Date"], daily_total["Users"], linewidth=2, color='#2980b9')
ax.set_xlabel("Date", fontsize=12)
ax.set_ylabel("Active Users", fontsize=12)
ax.set_title("Daily Active Users Over Time", fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
save_fig("daily_active_users")

print("3.5  Daily Urban/Rural trend...", flush=True)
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
ax.set_title("Daily Urban vs Rural Population", fontsize=14, fontweight='bold')
ax.legend(loc='upper right', fontsize=11)
ax.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
save_fig("daily_urban_rural_population")

print("3.6  Computing day-over-day changes...", flush=True)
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

plt.suptitle("Daily Population Changes", fontsize=14, fontweight='bold')
plt.xticks(rotation=45)
plt.tight_layout()
save_fig("daily_population_changes")

hdr(4, "WEEKLY TRENDS & MIGRATION")

print("4.1  Computing weekly population by province...", flush=True)
weekly_prov = df.groupby(["Week", "Province"])["ID"].nunique().reset_index()
weekly_prov.columns = ["Week", "Province", "Users"]
weekly_prov_pivot = weekly_prov.pivot(index="Week", columns="Province", values="Users").fillna(0)
save_table(weekly_prov_pivot, "T08_weekly_population_by_province")

print("4.2  Creating weekly trend heatmap...", flush=True)
fig, ax = plt.subplots(figsize=(16, 8))
sns.heatmap(weekly_prov_pivot.T, cmap='YlOrRd', annot=False, fmt='.0f',
            linewidths=0.5, ax=ax, cbar_kws={'label': 'Users'})
ax.set_xlabel("Week Number", fontsize=12)
ax.set_ylabel("Province", fontsize=12)
ax.set_title("Weekly Population Heatmap by Province", fontsize=14, fontweight='bold')
plt.tight_layout()
save_fig("weekly_population_heatmap")

print("4.3  Weekly total users trend...", flush=True)
weekly_total = df.groupby("Week")["ID"].nunique().reset_index()
weekly_total.columns = ["Week", "Users"]
weekly_total["Change"] = weekly_total["Users"].diff()
weekly_total["Change_Pct"] = weekly_total["Users"].pct_change() * 100

fig, ax = plt.subplots(figsize=(14, 6))
ax.bar(weekly_total["Week"], weekly_total["Users"], color='#3498db', edgecolor='white', alpha=0.8)
ax.plot(weekly_total["Week"], weekly_total["Users"], 'o-', color='#e74c3c', linewidth=2, markersize=6)
ax.set_xlabel("Week Number", fontsize=12)
ax.set_ylabel("Active Users", fontsize=12)
ax.set_title("Weekly Active Users", fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
save_fig("weekly_active_users")

print("4.4  Week-over-week changes...", flush=True)
fig, ax = plt.subplots(figsize=(14, 6))
colors = ['#27ae60' if c > 0 else '#e74c3c' for c in weekly_total["Change"].fillna(0)]
ax.bar(weekly_total["Week"], weekly_total["Change"].fillna(0), color=colors, edgecolor='white', alpha=0.8)
ax.axhline(0, color='black', linewidth=0.5)
ax.set_xlabel("Week Number", fontsize=12)
ax.set_ylabel("Change in Users", fontsize=12)
ax.set_title("Week-over-Week Population Change", fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
for i, row in weekly_total.iterrows():
    if pd.notna(row["Change"]) and row["Change"] != 0:
        ax.annotate(f"{row['Change']:+.0f}", (row["Week"], row["Change"]),
                    ha='center', va='bottom' if row["Change"] > 0 else 'top',
                    fontsize=8, fontweight='bold')
plt.tight_layout()
save_fig("weekly_population_changes")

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

hdr(5, "MONTHLY TRENDS & MIGRATION EVENTS")

print("5.1  Computing monthly population by province...", flush=True)
monthly_prov = df.groupby(["YearMonth", "Province"])["ID"].nunique().reset_index()
monthly_prov.columns = ["Month", "Province", "Users"]
monthly_prov["Month"] = monthly_prov["Month"].astype(str)
monthly_prov_pivot = monthly_prov.pivot(index="Month", columns="Province", values="Users").fillna(0)
save_table(monthly_prov_pivot, "T10_monthly_population_by_province")

print("5.2  Computing monthly population by district...", flush=True)
monthly_dist = df.groupby(["YearMonth", "District"])["ID"].nunique().reset_index()
monthly_dist.columns = ["Month", "District", "Users"]
monthly_dist["Month"] = monthly_dist["Month"].astype(str)
monthly_dist_pivot = monthly_dist.pivot(index="Month", columns="District", values="Users").fillna(0)
save_table(monthly_dist_pivot, "T10b_monthly_population_by_district")

print("5.3  Creating monthly trend line chart...", flush=True)
fig, ax = plt.subplots(figsize=(14, 7))
for prov in monthly_prov_pivot.columns:
    ax.plot(monthly_prov_pivot.index, monthly_prov_pivot[prov],
            'o-', label=prov, linewidth=2, markersize=8, color=PROVINCE_COLORS.get(prov, '#888'))
ax.set_xlabel("Month", fontsize=12)
ax.set_ylabel("Number of Users", fontsize=12)
ax.set_title("Monthly Population Trend by Province", fontsize=14, fontweight='bold')
ax.legend(loc='upper right', fontsize=9, ncol=2)
ax.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
save_fig("monthly_population_trend_by_province")

print("5.4  Creating monthly district trend (top 10)...", flush=True)
top_districts = dist_pop.head(10)["District"].tolist()
fig, ax = plt.subplots(figsize=(14, 7))
for dist in top_districts:
    if dist in monthly_dist_pivot.columns:
        ax.plot(monthly_dist_pivot.index, monthly_dist_pivot[dist], 'o-', label=dist, linewidth=2, markersize=6)
ax.set_xlabel("Month", fontsize=12)
ax.set_ylabel("Number of Users", fontsize=12)
ax.set_title("Monthly Population Trend by District (Top 10)", fontsize=14, fontweight='bold')
ax.legend(loc='upper right', fontsize=9, ncol=2)
ax.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
save_fig("monthly_population_trend_by_district")

print("5.5  Monthly total with growth rate...", flush=True)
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

plt.suptitle("Monthly Population and Growth", fontsize=14, fontweight='bold')
plt.tight_layout()
save_fig("monthly_population_and_growth")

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

fig, ax = plt.subplots(figsize=(14, 8))
x = np.arange(len(compare_month))
width = 0.35
ax.bar(x - width / 2, compare_month["Month1"], width, label=f'{first_month}', color='#3498db', edgecolor='white')
ax.bar(x + width / 2, compare_month["LastMonth"], width, label=f'{last_month}', color='#e74c3c', edgecolor='white')
ax.set_xlabel("Province", fontsize=12)
ax.set_ylabel("Number of Users", fontsize=12)
ax.set_title(f"First Month ({first_month}) vs Last Month ({last_month})", fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([p[:15] for p in compare_month["Province"]], rotation=45, ha='right')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
save_fig("first_month_vs_last_month")

print("5.6  Creating Monthly CDR Population by Province with Census comparison...", flush=True)
census_2022 = {
    "Harare": 1937000,
    "Bulawayo": 678000,
    "Manicaland": 1867000,
    "Mashonaland Central": 1344000,
    "Mashonaland East": 1652000,
    "Mashonaland West": 1629000,
    "Masvingo": 1376000,
    "Matabeleland North": 840000,
    "Matabeleland South": 685000,
    "Midlands": 1854000,
}

fig = plt.figure(figsize=(20, 12))
gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)

for idx, prov in enumerate(monthly_prov_pivot.columns):
    row = idx // 4
    col = idx % 4
    ax = fig.add_subplot(gs[row, col])

    ax.plot(monthly_prov_pivot.index, monthly_prov_pivot[prov], 'o-', linewidth=2, markersize=8, color='#3498db')
    census_val = census_2022.get(prov, 0)
    if census_val > 0:
        ax.axhline(y=census_val, color='red', linestyle='--', linewidth=2, label=f'Census 2022: {census_val:,}',
                   alpha=0.7)
        ax.legend(fontsize=8)

    ax.set_title(prov, fontsize=11, fontweight='bold')
    ax.set_xlabel("Month", fontsize=9)
    ax.set_ylabel("Users", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.grid(True, alpha=0.3)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

plt.suptitle("Monthly CDR Population by Province (red = Census 2022)", fontsize=16, fontweight='bold')
plt.tight_layout()
save_fig("monthly_cdr_population_by_province")

hdr(6, "MIGRATION FLOW ANALYSIS")

print("6.1  Computing monthly modal locations...", flush=True)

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

print("\n6.2  Detecting migrations...", flush=True)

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

migrations_prov = monthly_mode[monthly_mode["MigratedProvince"]].copy()
migrations_dist = monthly_mode[monthly_mode["MigratedDistrict"]].copy()
n_migrations_prov = len(migrations_prov)
n_migrants_prov = migrations_prov["ID"].nunique()
n_migrations_dist = len(migrations_dist)
n_migrants_dist = migrations_dist["ID"].nunique()

print(f"  Inter-provincial migrations: {n_migrations_prov:,}")
print(f"  Unique provincial migrants: {n_migrants_prov:,} ({100 * n_migrants_prov / n_ids:.1f}%)")
print(f"  Inter-district migrations: {n_migrations_dist:,}")
print(f"  Unique district migrants: {n_migrants_dist:,} ({100 * n_migrants_dist / n_ids:.1f}%)")

print("\n6.3  Creating monthly migration events by province...", flush=True)
migrations_prov["Month"] = migrations_prov["YearMonth"].astype(str)
monthly_mig_prov = migrations_prov.groupby("Month").size().reset_index(name="Migration_Events")
save_table(monthly_mig_prov.set_index("Month"), "T12_monthly_migration_events_province")

fig, ax = plt.subplots(figsize=(14, 6))
ax.bar(monthly_mig_prov["Month"], monthly_mig_prov["Migration_Events"], color='#3498db', edgecolor='white', alpha=0.8)
ax.set_xlabel("Month", fontsize=12)
ax.set_ylabel("Number of Migration Events", fontsize=12)
ax.set_title("Monthly Migration Events (Province-Level)", fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
for i, row in monthly_mig_prov.iterrows():
    ax.annotate(f"{int(row['Migration_Events']):,}", (row["Month"], row["Migration_Events"]),
                ha='center', va='bottom', fontsize=10, fontweight='bold')
plt.xticks(rotation=45)
plt.tight_layout()
save_fig("monthly_migration_events_province")

print("\n6.4  Creating monthly migration events by district...", flush=True)
migrations_dist["Month"] = migrations_dist["YearMonth"].astype(str)
monthly_mig_dist = migrations_dist.groupby("Month").size().reset_index(name="Migration_Events")
save_table(monthly_mig_dist.set_index("Month"), "T12b_monthly_migration_events_district")

fig, ax = plt.subplots(figsize=(14, 6))
ax.bar(monthly_mig_dist["Month"], monthly_mig_dist["Migration_Events"], color='#e67e22', edgecolor='white', alpha=0.8)
ax.set_xlabel("Month", fontsize=12)
ax.set_ylabel("Number of Migration Events", fontsize=12)
ax.set_title("Monthly Migration Events (District-Level)", fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
for i, row in monthly_mig_dist.iterrows():
    ax.annotate(f"{int(row['Migration_Events']):,}", (row["Month"], row["Migration_Events"]),
                ha='center', va='bottom', fontsize=10, fontweight='bold')
plt.xticks(rotation=45)
plt.tight_layout()
save_fig("monthly_migration_events_district")

print("\n6.5  Daily migration events by urban/rural flow...", flush=True)
daily_coords = df.groupby(["ID", "Date"]).agg({"Latitude": "mean", "Longitude": "mean"}).reset_index()
daily_coords.columns = ["ID", "Date", "Lat", "Lon"]
area_mode_d = fast_mode(df, ["ID", "Date"], "Area")
daily_mode = daily_coords.merge(area_mode_d, on=["ID", "Date"], how="left")
daily_mode = daily_mode.sort_values(["ID", "Date"])
daily_mode["PrevArea"] = daily_mode.groupby("ID")["Area"].shift(1)
daily_mode["MigratedArea"] = (daily_mode["Area"] != daily_mode["PrevArea"]) & daily_mode["PrevArea"].notna()

area_migrations_daily = daily_mode[daily_mode["MigratedArea"]].copy()
area_migrations_daily["Flow"] = area_migrations_daily["PrevArea"] + " → " + area_migrations_daily["Area"]
daily_mig_flow = area_migrations_daily.groupby(["Date", "Flow"]).size().reset_index(name="Events")

fig, ax = plt.subplots(figsize=(16, 6))
for flow in daily_mig_flow["Flow"].unique():
    flow_data = daily_mig_flow[daily_mig_flow["Flow"] == flow]
    color = '#e74c3c' if 'Urban' in flow.split(' → ')[0] else '#27ae60'
    ax.plot(flow_data["Date"], flow_data["Events"], 'o-', label=flow, linewidth=2, markersize=5, color=color, alpha=0.7)
ax.set_xlabel("Date", fontsize=12)
ax.set_ylabel("Migration Events", fontsize=12)
ax.set_title("Daily Migration Events by Urban/Rural Flow", fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
save_fig("daily_migration_events_urban_rural_flow")

# ── NEW: F08 – Daily migration timeseries (Province-level + District-level) ───
print("\n6.5b  Creating F08 daily migration timeseries figure...", flush=True)

# Province-level daily migrations
prov_mode_d = fast_mode(df, ["ID", "Date"], "Province")
daily_mode_prov = daily_coords.merge(prov_mode_d, on=["ID", "Date"], how="left").sort_values(["ID", "Date"])
daily_mode_prov["PrevProvince"] = daily_mode_prov.groupby("ID")["Province"].shift(1)
daily_mode_prov["MigratedProv"] = (
    (daily_mode_prov["Province"] != daily_mode_prov["PrevProvince"]) &
    daily_mode_prov["PrevProvince"].notna()
)
daily_prov_mig = daily_mode_prov[daily_mode_prov["MigratedProv"]].groupby("Date").size().reset_index(name="Events")

# District-level daily migrations
dist_mode_d = fast_mode(df, ["ID", "Date"], "District")
daily_mode_dist = daily_coords.merge(dist_mode_d, on=["ID", "Date"], how="left").sort_values(["ID", "Date"])
daily_mode_dist["PrevDistrict"] = daily_mode_dist.groupby("ID")["District"].shift(1)
daily_mode_dist["MigratedDist"] = (
    (daily_mode_dist["District"] != daily_mode_dist["PrevDistrict"]) &
    daily_mode_dist["PrevDistrict"].notna()
)
daily_dist_mig = daily_mode_dist[daily_mode_dist["MigratedDist"]].groupby("Date").size().reset_index(name="Events")

all_dates = pd.DataFrame({"Date": pd.date_range(date_min, date_max)})
daily_prov_mig = all_dates.merge(daily_prov_mig, on="Date", how="left").fillna(0)
daily_dist_mig = all_dates.merge(daily_dist_mig, on="Date", how="left").fillna(0)

fig, ax = plt.subplots(figsize=(16, 5))
ax.plot(daily_prov_mig["Date"], daily_prov_mig["Events"],
        label="Province-level", linewidth=1.5, color='#2196F3', alpha=0.85)
ax.plot(daily_dist_mig["Date"], daily_dist_mig["Events"],
        label="District-level", linewidth=1.5, color='#FF9800', alpha=0.85)
ax.set_xlabel("Date", fontsize=12)
ax.set_ylabel("Number of location changes", fontsize=12)
ax.set_title("Daily Migration Events Over Time", fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, linestyle='--')
ax.set_facecolor('#f9f9f9')
plt.xticks(rotation=0)
plt.tight_layout()
save_fig("F08_daily_migration_timeseries")

print("\n6.6  Weekly out-migration by province of origin...", flush=True)
weekly_coords = df.groupby(["ID", "Week"]).agg({"Latitude": "mean", "Longitude": "mean"}).reset_index()
prov_mode_w = fast_mode(df, ["ID", "Week"], "Province")
weekly_mode = weekly_coords.merge(prov_mode_w, on=["ID", "Week"], how="left")
weekly_mode = weekly_mode.sort_values(["ID", "Week"])
weekly_mode["PrevProvince"] = weekly_mode.groupby("ID")["Province"].shift(1)
weekly_mode["MigratedProvince"] = (weekly_mode["Province"] != weekly_mode["PrevProvince"]) & weekly_mode[
    "PrevProvince"].notna()

weekly_migrations = weekly_mode[weekly_mode["MigratedProvince"]].copy()
weekly_outmig = weekly_migrations.groupby(["Week", "PrevProvince"]).size().reset_index(name="OutMigration")
weekly_outmig_pivot = weekly_outmig.pivot(index="Week", columns="PrevProvince", values="OutMigration").fillna(0)
save_table(weekly_outmig_pivot, "T13_weekly_outmigration_by_province")

fig, ax = plt.subplots(figsize=(16, 8))
for prov in weekly_outmig_pivot.columns:
    ax.plot(weekly_outmig_pivot.index, weekly_outmig_pivot[prov], 'o-', label=prov,
            linewidth=2, markersize=6, color=PROVINCE_COLORS.get(prov, '#888'))
ax.set_xlabel("Week Number", fontsize=12)
ax.set_ylabel("Out-Migration Count", fontsize=12)
ax.set_title("Weekly Out-Migration by Province of Origin", fontsize=14, fontweight='bold')
ax.legend(loc='upper right', fontsize=9, ncol=2)
ax.grid(True, alpha=0.3)
plt.tight_layout()
save_fig("weekly_outmigration_by_province")

print("\n6.7  Creating Origin-Destination matrices...", flush=True)
od_matrix_prov = pd.crosstab(migrations_prov["PrevProvince"], migrations_prov["Province"], margins=True)
od_matrix_prov.index.name = "Origin"
od_matrix_prov.columns.name = "Destination"
save_table(od_matrix_prov, "T14_od_matrix_province")
print(od_matrix_prov.to_string())

od_matrix_dist = pd.crosstab(migrations_dist["PrevDistrict"], migrations_dist["District"], margins=True)
od_matrix_dist.index.name = "Origin"
od_matrix_dist.columns.name = "Destination"
save_table(od_matrix_dist, "T14b_od_matrix_district")

print("\n6.8  Top 20 district monthly migration corridors...", flush=True)
dist_corridors = migrations_dist.groupby(["PrevDistrict", "District"]).size().reset_index(name="Count")
dist_corridors = dist_corridors.sort_values("Count", ascending=False).head(20)
dist_corridors["Corridor"] = dist_corridors["PrevDistrict"] + " → " + dist_corridors["District"]
save_table(dist_corridors.set_index("Corridor"), "T15_top20_district_corridors")

fig, ax = plt.subplots(figsize=(14, 10))
colors_corridor = ['#3498db' if i % 2 == 0 else '#e74c3c' for i in range(len(dist_corridors))]
ax.barh(dist_corridors["Corridor"], dist_corridors["Count"], color=colors_corridor, edgecolor='white', alpha=0.8)
ax.set_xlabel("Number of Migrations", fontsize=12)
ax.set_ylabel("Migration Corridor", fontsize=12)
ax.set_title("Top 20 District Monthly Migration Corridors", fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3, axis='x')
for i, row in dist_corridors.iterrows():
    ax.annotate(f"{int(row['Count']):,}", (row['Count'] + 5, row['Corridor']),
                va='center', fontsize=9, fontweight='bold')
plt.tight_layout()
save_fig("top20_district_migration_corridors")

print("\n6.9  Creating inter-provincial migration flow map...", flush=True)
fig, ax = plt.subplots(figsize=(18, 14))
plot_zimbabwe_base_province_only(ax, "Inter-Provincial Migration Flows")

flow_counts_prov = migrations_prov.groupby(["PrevProvince", "Province"]).size().reset_index(name="Count")
flow_counts_prov = flow_counts_prov[flow_counts_prov["Count"] >= 3]

prov_cent = df.groupby("Province").agg({"Latitude": "mean", "Longitude": "mean"}).to_dict()

if len(flow_counts_prov) > 0:
    max_flow = flow_counts_prov["Count"].max()
    for _, row in flow_counts_prov.iterrows():
        orig, dest, count = row["PrevProvince"], row["Province"], row["Count"]
        if orig in prov_cent["Latitude"] and dest in prov_cent["Latitude"]:
            x1, y1 = prov_cent["Longitude"][orig], prov_cent["Latitude"][orig]
            x2, y2 = prov_cent["Longitude"][dest], prov_cent["Latitude"][dest]

            width = 0.5 + 4 * (count / max_flow)
            alpha = 0.3 + 0.6 * (count / max_flow)

            ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                        arrowprops=dict(arrowstyle="-|>", color="#e74c3c", lw=width, alpha=alpha,
                                        connectionstyle="arc3,rad=0.15"))

prov_mig_out = migrations_prov.groupby("PrevProvince").size()
prov_mig_in = migrations_prov.groupby("Province").size()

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
save_fig("inter_provincial_migration_flows")

# ── UPDATED: inter_district_migration_flows – clean non-overlapping arrows ────
print("\n6.10  Creating inter-district migration flow map (clean arrows)...", flush=True)

dist_cent = df.groupby("District").agg({"Latitude": "mean", "Longitude": "mean"}).to_dict()

# Build corridor dataframe with coordinates
flow_counts_dist = migrations_dist.groupby(["PrevDistrict", "District"]).size().reset_index(name="Count")
flow_counts_dist = flow_counts_dist[flow_counts_dist["Count"] >= 5].copy()   # threshold for readability

# Attach coordinates
flow_counts_dist["x1"] = flow_counts_dist["PrevDistrict"].map(dist_cent.get("Longitude", {}))
flow_counts_dist["y1"] = flow_counts_dist["PrevDistrict"].map(dist_cent.get("Latitude", {}))
flow_counts_dist["x2"] = flow_counts_dist["District"].map(dist_cent.get("Longitude", {}))
flow_counts_dist["y2"] = flow_counts_dist["District"].map(dist_cent.get("Latitude", {}))
flow_counts_dist = flow_counts_dist.dropna(subset=["x1", "y1", "x2", "y2"])

# Alternate curvature sign per (A,B) pair so bidirectional arrows don't overlap
flow_counts_dist = flow_counts_dist.reset_index(drop=True)
seen_pairs = {}
curvatures = []
for _, r in flow_counts_dist.iterrows():
    pair = tuple(sorted([r["PrevDistrict"], r["District"]]))
    if pair not in seen_pairs:
        seen_pairs[pair] = 0.18
        curvatures.append(0.18)
    else:
        curvatures.append(-0.18)
flow_counts_dist["rad"] = curvatures

fig, ax = plt.subplots(figsize=(20, 16))
plot_zimbabwe_base_district_only(ax, "Inter-District Migration Flows")

if len(flow_counts_dist) > 0:
    max_flow_dist = flow_counts_dist["Count"].max()

    for _, row in flow_counts_dist.iterrows():
        count = row["Count"]
        lw    = 0.5 + 4.5 * (count / max_flow_dist)     # line width encodes volume
        alpha = 0.35 + 0.55 * (count / max_flow_dist)

        _draw_curved_arrow(
            ax,
            row["x1"], row["y1"], row["x2"], row["y2"],
            lw=lw, alpha=alpha, color="#8e44ad", rad=row["rad"],
        )

# ── District dots sized by in-migration – with net-migration number ───────────
dist_mig_out = migrations_dist.groupby("PrevDistrict").size()
dist_mig_in  = migrations_dist.groupby("District").size()

# Collect all districts that appear in any corridor
corridor_districts = set(flow_counts_dist["PrevDistrict"]) | set(flow_counts_dist["District"])

plotted_labels = []   # track label positions to nudge overlapping ones

for dist in corridor_districts:
    if dist not in dist_cent.get("Longitude", {}):
        continue
    x = dist_cent["Longitude"][dist]
    y = dist_cent["Latitude"][dist]
    out_c = dist_mig_out.get(dist, 0)
    in_c  = dist_mig_in.get(dist, 0)
    net   = int(in_c - out_c)

    dot_color = "#27ae60" if net > 0 else "#e74c3c" if net < 0 else "#95a5a6"
    dot_size  = 90 + min(abs(net) * 3, 400)

    ax.scatter(x, y, s=dot_size, c=dot_color, edgecolors='white',
               linewidth=1.5, zorder=10, alpha=0.85)

    # ── Nudge label if too close to a previous one ───────────────────────────
    lx, ly = x, y + 0.22
    for (px, py) in plotted_labels:
        if abs(px - lx) < 0.4 and abs(py - ly) < 0.22:
            ly += 0.28   # push up
    plotted_labels.append((lx, ly))

    # District name (truncated) + net migration count
    short_name = dist[:12]
    ax.annotate(
        f"{short_name}\n({net:+d})",
        (lx, ly),
        ha='center', va='bottom', fontsize=6.5, fontweight='bold',
        color='#1a252f',
        bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                  alpha=0.82, edgecolor='#cccccc'),
        zorder=11,
    )

# Legend
legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#27ae60',
           markersize=12, label='Net In-migration'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#e74c3c',
           markersize=12, label='Net Out-migration'),
    Line2D([0], [0], color='#8e44ad', lw=3, label='Migration Flow\n(thickness = volume)'),
]
ax.legend(handles=legend_elements, loc='lower left', fontsize=10, framealpha=0.95)
plt.tight_layout()
save_fig("inter_district_migration_flows")

print("\n6.11  Net migration by province...", flush=True)
net_mig = pd.DataFrame({"Province": list(PROVINCE_CENTROIDS.keys())})
net_mig["In_Migration"] = net_mig["Province"].map(prov_mig_in).fillna(0).astype(int)
net_mig["Out_Migration"] = net_mig["Province"].map(prov_mig_out).fillna(0).astype(int)
net_mig["Net_Migration"] = net_mig["In_Migration"] - net_mig["Out_Migration"]
net_mig["Total_Users"] = net_mig["Province"].map(lambda x: df[df["Province"] == x]["ID"].nunique())
net_mig["Migration_Rate_Pct"] = 100 * net_mig["Net_Migration"] / net_mig["Total_Users"]
net_mig = net_mig.sort_values("Net_Migration", ascending=False)
save_table(net_mig.set_index("Province"), "T16_net_migration_by_province")
print(net_mig.to_string(index=False))

fig, ax = plt.subplots(figsize=(14, 8))
colors = ['#27ae60' if n > 0 else '#e74c3c' for n in net_mig["Net_Migration"]]
ax.barh(net_mig["Province"], net_mig["Net_Migration"], color=colors, edgecolor='white', alpha=0.85)
ax.axvline(0, color='black', linewidth=0.5)
ax.set_xlabel("Net Migration", fontsize=12)
ax.set_ylabel("Province", fontsize=12)
ax.set_title("Net Migration by Province", fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3, axis='x')

for i, (_, row) in enumerate(net_mig.iterrows()):
    ax.annotate(f"{row['Net_Migration']:+d}",
                (row['Net_Migration'] + (5 if row['Net_Migration'] >= 0 else -5), i),
                va='center', ha='left' if row['Net_Migration'] >= 0 else 'right',
                fontsize=10, fontweight='bold')

plt.tight_layout()
save_fig("net_migration_by_province")

print("\n6.12  Urban-Rural migration analysis...", flush=True)
area_migrations = monthly_mode[monthly_mode["MigratedArea"]].copy()
area_od = pd.crosstab(area_migrations["PrevArea"], area_migrations["Area"], margins=True)
save_table(area_od, "T17_od_matrix_urban_rural")
print(area_od.to_string())

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

ax1 = axes[0]
flow_types = ["Urban→Rural", "Rural→Urban"]
flow_counts_area = []
for ft in flow_types:
    orig, dest = ft.split("→")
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

plt.suptitle("Urban-Rural Migration Analysis", fontsize=16, fontweight='bold')
plt.tight_layout()
save_fig("urban_rural_migration_analysis")

hdr(7, "MAHALANOBIS DISTANCE ANALYSIS")

print("7.1  Computing daily locations per individual...", flush=True)

daily_coords = df.groupby(["ID", "Date"]).agg({
    "Latitude": "mean", "Longitude": "mean"
}).reset_index()
daily_coords.columns = ["ID", "Date", "Lat", "Lon"]

prov_mode = fast_mode(df, ["ID", "Date"], "Province")
dist_mode = fast_mode(df, ["ID", "Date"], "District")
area_mode = fast_mode(df, ["ID", "Date"], "Area")

daily_locs = daily_coords.merge(prov_mode, on=["ID", "Date"], how="left")
daily_locs = daily_locs.merge(dist_mode, on=["ID", "Date"], how="left")
daily_locs = daily_locs.merge(area_mode, on=["ID", "Date"], how="left")

print(f"  Daily location records: {len(daily_locs):,}")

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
    print(f"  Computing for {gap_name}...", flush=True)

    results = []
    ids = daily_locs["ID"].unique()[:500]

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
                    eucl_dist = np.sqrt(np.sum(diff ** 2)) * 111
                except:
                    maha_dist, eucl_dist = np.nan, np.nan

                results.append({
                    "ID": uid, "Date1": pd.Timestamp(d1), "Date2": d2_row["Date"],
                    "Mahalanobis": maha_dist, "Euclidean_km": eucl_dist,
                    "Province1": d1_row["Province"], "Province2": d2_row["Province"],
                    "District1": d1_row["District"], "District2": d2_row["District"],
                    "Area1": d1_row["Area"], "Area2": d2_row["Area"],
                    "Changed_Province": d1_row["Province"] != d2_row["Province"],
                    "Changed_District": d1_row["District"] != d2_row["District"],
                    "Changed_Area": d1_row["Area"] != d2_row["Area"]
                })
                break

    return pd.DataFrame(results)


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
            "District_Change_Rate": 100 * result_df["Changed_District"].mean(),
            "Area_Change_Rate": 100 * result_df["Changed_Area"].mean()
        }
        mahal_summary.append(summary)
        print(
            f"    {gap_name}: N={len(result_df)}, Mean={summary['Mean_Mahalanobis']:.3f}, Province Change={summary['Province_Change_Rate']:.1f}%")

mahal_summary_df = pd.DataFrame(mahal_summary)
save_table(mahal_summary_df.set_index("Time_Gap"), "T18_mahalanobis_summary")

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

ax = axes[5]
if len(mahal_summary_df) > 0:
    x = range(len(mahal_summary_df))
    ax.bar(x, mahal_summary_df["Mean_Mahalanobis"], color='#9b59b6', edgecolor='white', alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([s.split()[0] for s in mahal_summary_df["Time_Gap"]], rotation=45, ha='right')
    ax.set_ylabel("Mean Mahalanobis Distance")
    ax.set_title("Mean Distance by Time Gap", fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

plt.suptitle("Mahalanobis Distance Analysis", fontsize=16, fontweight='bold')
plt.tight_layout()
save_fig("mahalanobis_distance_analysis")

print("7.5  Creating Mahalanobis spatial distribution map...", flush=True)

if "Monthly (30 days)" in mahal_results:
    monthly_maha = mahal_results["Monthly (30 days)"]
    maha_with_loc = monthly_maha.merge(
        daily_locs[["ID", "Date", "Lat", "Lon"]].rename(columns={"Date": "Date1"}),
        on=["ID", "Date1"], how="left"
    )

    fig, ax = plt.subplots(figsize=(16, 12))
    plot_zimbabwe_base_both_boundaries(ax, "Mahalanobis Distance Distribution (Monthly)")

    if len(maha_with_loc) > 0:
        scatter = ax.scatter(maha_with_loc["Lon"], maha_with_loc["Lat"],
                             c=maha_with_loc["Mahalanobis"], cmap='plasma',
                             s=60, alpha=0.7, edgecolors='white', linewidth=0.5, zorder=5)
        plt.colorbar(scatter, ax=ax, shrink=0.7, label='Mahalanobis Distance')

    add_province_labels(ax)
    plt.tight_layout()
    save_fig("mahalanobis_distance_distribution")

hdr(8, "STATISTICAL ANALYSIS")

print("8.1  Paired comparison: Day 1 vs Last Day...", flush=True)

day1_users = set(day1_df["ID"].unique())
dayN_users = set(dayN_df["ID"].unique())
common_users = day1_users & dayN_users
print(f"  Users on both Day 1 and Last Day: {len(common_users):,}")

if len(compare_prov) >= 5:
    stat, p = wilcoxon(compare_prov["Day1_Users"], compare_prov["LastDay_Users"])
    print(f"  Wilcoxon signed-rank test (Day1 vs LastDay): W={stat:.2f}, p={p:.4f}")
    wilcoxon_result = {"Test": "Wilcoxon (Day1 vs LastDay)", "Statistic": stat, "P_value": p}
else:
    wilcoxon_result = {"Test": "Wilcoxon (Day1 vs LastDay)", "Statistic": np.nan, "P_value": np.nan}

print("\n8.2  Chi-square test: Sex vs Migration...", flush=True)

sex_mig = df.merge(migrations_prov[["ID"]].drop_duplicates().assign(Migrated=1), on="ID", how="left")
sex_mig["Migrated"] = sex_mig["Migrated"].fillna(0).astype(int)
sex_mig_unique = sex_mig.drop_duplicates("ID")

contingency = pd.crosstab(sex_mig_unique["Sex"], sex_mig_unique["Migrated"])
chi2, p_val, dof, expected = chi2_contingency(contingency)
print(f"  Chi-square = {chi2:.4f}, p = {p_val:.4e}, dof = {dof}")
print(f"  {'Significant' if p_val < 0.05 else 'Not significant'} association")

print("\n8.3  Spearman correlation: Week vs Active users...", flush=True)

rho, rho_p = spearmanr(weekly_total["Week"], weekly_total["Users"])
print(f"  Spearman rho = {rho:.4f}, p = {rho_p:.4f}")

print("\n8.4  Mann-Whitney U: Urban vs Rural mobility...", flush=True)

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

print("\n8.5  Mean Square Error (MSE) calculation...", flush=True)

if len(monthly_prov_pivot) >= 2:
    mse_results = []
    for prov in monthly_prov_pivot.columns:
        actual = monthly_prov_pivot[prov].values
        predicted = np.mean(actual)
        mse = np.mean((actual - predicted) ** 2)
        rmse = np.sqrt(mse)
        mse_results.append({"Province": prov, "MSE": mse, "RMSE": rmse, "Mean_Pop": predicted})

    mse_df = pd.DataFrame(mse_results)
    save_table(mse_df.set_index("Province"), "T19_mean_square_error_by_province")

    print("\nMSE by Province:")
    print(mse_df.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    ax1 = axes[0]
    colors_mse = [PROVINCE_COLORS.get(p, '#888888') for p in mse_df["Province"]]
    ax1.bar(mse_df["Province"], mse_df["MSE"], color=colors_mse, edgecolor='white', alpha=0.8)
    ax1.set_xlabel("Province", fontsize=12)
    ax1.set_ylabel("Mean Square Error", fontsize=12)
    ax1.set_title("Mean Square Error by Province", fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')

    ax2 = axes[1]
    ax2.bar(mse_df["Province"], mse_df["RMSE"], color=colors_mse, edgecolor='white', alpha=0.8)
    ax2.set_xlabel("Province", fontsize=12)
    ax2.set_ylabel("Root Mean Square Error", fontsize=12)
    ax2.set_title("Root Mean Square Error by Province", fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')

    plt.suptitle("Model Error Analysis", fontsize=16, fontweight='bold')
    plt.tight_layout()
    save_fig("mean_square_error_analysis")

print("\n8.6  Creating statistical summary table...", flush=True)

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
save_table(stats_summary.set_index("Test"), "T20_statistical_tests_summary")
print(stats_summary.to_string(index=False))

hdr(9, "COMPREHENSIVE SUMMARY")

print("9.1  Creating comprehensive summary table...", flush=True)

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
        "Inter-provincial Migrations", "Unique Provincial Migrants", "Inter-district Migrations", "Net Urbanization",
        "Top Destination",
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
        f"{n_migrations_prov:,}", f"{n_migrants_prov:,}", f"{n_migrations_dist:,}",
        f"{net_urban:+d}", str(prov_mig_in.idxmax()) if len(prov_mig_in) > 0 else "N/A",
        f"{mahal_summary_df[mahal_summary_df['Time_Gap'].str.contains('Monthly')]['Mean_Mahalanobis'].values[0]:.4f}" if len(
            mahal_summary_df) > 0 else "N/A",
        f"{mahal_summary_df[mahal_summary_df['Time_Gap'].str.contains('Semi')]['Mean_Mahalanobis'].values[0]:.4f}" if len(
            mahal_summary_df) > 0 else "N/A",
        f"{mahal_summary_df[mahal_summary_df['Time_Gap'].str.contains('Semi')]['Province_Change_Rate'].values[0]:.1f}%" if len(
            mahal_summary_df) > 0 else "N/A"
    ]
})
save_table(summary_table.set_index("Metric"), "T21_comprehensive_summary")
print(summary_table.to_string(index=False))

hdr(10, "ANALYSIS COMPLETE")

print("Summary of outputs generated:")
print(f"\n  TABLES ({OUT_TABLES}/):")
tables = [
    "T01_dataset_overview", "T02_population_by_province", "T03_population_by_district",
    "T04_urban_rural_distribution", "T05_day1_vs_lastday_province", "T05b_day1_vs_lastday_district",
    "T06_day1_vs_lastday_area", "T07_daily_population_by_province", "T07b_daily_population_by_district",
    "T08_weekly_population_by_province", "T09_week1_vs_lastweek", "T10_monthly_population_by_province",
    "T10b_monthly_population_by_district", "T11_month1_vs_lastmonth", "T12_monthly_migration_events_province",
    "T12b_monthly_migration_events_district", "T13_weekly_outmigration_by_province", "T14_od_matrix_province",
    "T14b_od_matrix_district", "T15_top20_district_corridors", "T16_net_migration_by_province",
    "T17_od_matrix_urban_rural", "T18_mahalanobis_summary", "T19_mean_square_error_by_province",
    "T20_statistical_tests_summary", "T21_comprehensive_summary"
]
for t in tables:
    print(f"    - {t}.xlsx")

print(f"\n  FIGURES ({OUT_FIGS}/):")
figures = [
    "F10_district_population_map",
    "population_first_vs_last_day_province", "population_first_vs_last_day_district",
    "population_share_first_vs_last_day", "province_population_day1_vs_lastday",
    "daily_population_trend_by_province", "daily_active_users", "daily_urban_rural_population",
    "daily_population_changes", "weekly_population_heatmap", "weekly_active_users",
    "weekly_population_changes", "monthly_population_trend_by_province", "monthly_population_trend_by_district",
    "monthly_population_and_growth", "first_month_vs_last_month", "monthly_cdr_population_by_province",
    "monthly_migration_events_province", "monthly_migration_events_district",
    "daily_migration_events_urban_rural_flow",
    "F08_daily_migration_timeseries",
    "weekly_outmigration_by_province",
    "top20_district_migration_corridors", "inter_provincial_migration_flows",
    "inter_district_migration_flows", "net_migration_by_province", "urban_rural_migration_analysis",
    "mahalanobis_distance_analysis", "mahalanobis_distance_distribution", "mean_square_error_analysis"
]
for f in figures:
    print(f"    - {f}.png")

print("\n" + "=" * 75)
print("  ANALYSIS COMPLETE - All outputs saved successfully")
print("=" * 75)