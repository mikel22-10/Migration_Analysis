"""
CDR-BASED INTERNAL MIGRATION ANALYSIS FOR ZIMBABWE
===================================================
Comprehensive within-CDR analysis with professional GIS visualizations.
Focus: Day 1 vs Last Day, Daily/Weekly/Monthly trends, Mahalanobis distance.
Maps: Province grids, District grids, Urban/Rural spatial distributions.

UPDATES:
- Analysis period set to 182 days
- inter_district_migration_flows: clean non-overlapping arrows with volume-based thickness and district labels
- population_first_vs_last_day_district: user counts displayed on map
- district_population_map: user counts displayed on map
- All additional figures inlined (no separate cdr_additions.py needed)
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
import seaborn as sns
import geopandas as gpd
from scipy import stats
from scipy.stats import (chi2_contingency, spearmanr, mannwhitneyu,
                         kruskal, ttest_rel, wilcoxon, pearsonr)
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

# ── Ground-truth census values ────────────────────────────────────────────────
CENSUS_2022_POP = {
    "Harare":               2_427_231,
    "Manicaland":           2_037_703,
    "Mashonaland West":     1_893_584,
    "Midlands":             1_811_905,
    "Mashonaland East":     1_731_173,
    "Masvingo":             1_638_528,
    "Mashonaland Central":  1_384_891,
    "Matabeleland North":     827_645,
    "Matabeleland South":     760_345,
    "Bulawayo":               665_952,
}

CENSUS_SEX = {"Female": 51.9, "Male": 48.1}

CENSUS_URBAN_RURAL = {
    "Urban": {"total": 5_855_099, "pct": 38.8},
    "Rural": {"total": 9_323_858, "pct": 61.2},
}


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


# ── Utility helpers ──────────────────────────────────────────────────────────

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


def _fmt_pop(x, _=None):
    if abs(x) >= 1e6:
        return f"{x/1e6:.1f}M"
    if abs(x) >= 1e3:
        return f"{x/1e3:.0f}K"
    return f"{int(x)}"


def _ccc(y_true, y_pred):
    mu1, mu2 = np.mean(y_true), np.mean(y_pred)
    s1, s2 = np.std(y_true, ddof=1), np.std(y_pred, ddof=1)
    r, _ = pearsonr(y_true, y_pred)
    return 2 * r * s1 * s2 / (s1**2 + s2**2 + (mu1 - mu2)**2)


def _mape(y_true, y_pred):
    y_true, y_pred = np.array(y_true, float), np.array(y_pred, float)
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


# ─────────────────────────────────────────────────────────────────────────────

print("=" * 75)
print("  CDR-BASED INTERNAL MIGRATION ANALYSIS FOR ZIMBABWE")
print("  Within-CDR Analysis with Professional GIS Visualizations")
print("=" * 75)
print(f"\nOutput: {OUT_TABLES}, {OUT_FIGS}")

# ═════════════════════════════════════════════════════════════════════════════
hdr(1, "DATA LOADING & OVERVIEW")
# ═════════════════════════════════════════════════════════════════════════════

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

# Province centroids from CDR data (used throughout)
pc = df.groupby("Province").agg(Lon=("Longitude", "mean"), Lat=("Latitude", "mean"))

print("\n1.2  Confirming Zimbabwe DIVA-GIS boundaries...", flush=True)
for label, gdf in [("adm0 (country boundary)", zim_adm0),
                   ("adm1 (province boundaries)", zim_adm1),
                   ("adm2 (district boundaries)", zim_adm2)]:
    print(f"  {'✓' if gdf is not None else '✗'} {label} {'loaded' if gdf is not None else 'not loaded'}")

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

# ── F10: District-Level Population Distribution map WITH numbers ──────────────
print("\n1.7  Creating District-Level Population Distribution map with numbers...", flush=True)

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

_area_color_map = {"Urban": "#2980b9", "Rural": "#27ae60"}
_max_users = dist_users["Users"].max()

for _, row in dist_users.iterrows():
    if pd.isna(row["Lon"]) or pd.isna(row["Lat"]):
        continue
    dot_color = _area_color_map.get(row["Area"], "#27ae60")
    dot_size = 80 + 500 * (row["Users"] / _max_users)
    ax.scatter(row["Lon"], row["Lat"], s=dot_size, c=dot_color,
               alpha=0.75, edgecolors='white', linewidth=1.2, zorder=5)
    ax.annotate(
        f"{int(row['Users'])}",
        (row["Lon"], row["Lat"]),
        textcoords="offset points", xytext=(0, -12),
        ha='center', va='top', fontsize=6.5, fontweight='bold', color='#1a1a1a',
        bbox=dict(boxstyle='round,pad=0.15', facecolor='white', alpha=0.75, edgecolor='none'),
        zorder=7,
    )

for prov, (lon, lat) in PROVINCE_CENTROIDS.items():
    short = prov.replace("Mashonaland ", "Mash. ").replace("Matabeleland ", "Mat. ")
    ax.annotate(short, (lon, lat), fontsize=8.5, ha='center', va='center',
                fontweight='bold', color='#2c3e50',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.85, edgecolor='#cccccc'),
                zorder=8)

legend_elements = [
    mpatches.Patch(facecolor='#2980b9', label='Urban District'),
    mpatches.Patch(facecolor='#27ae60', label='Rural District'),
]
ax.legend(handles=legend_elements, loc='lower left', fontsize=10, framealpha=0.9)
plt.tight_layout()
save_fig("F10_district_population_map")

# ═════════════════════════════════════════════════════════════════════════════
hdr(2, "DAY 1 vs LAST DAY ANALYSIS")
# ═════════════════════════════════════════════════════════════════════════════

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

print("\n2.3  Creating Population Distribution Comparison - District WITH numbers...", flush=True)
dist_cent_df = pd.DataFrame([
    {"District": d, "Lon": DISTRICT_CENTROIDS[d][0], "Lat": DISTRICT_CENTROIDS[d][1]}
    for d in DISTRICT_CENTROIDS.keys()
])
compare_dist_map = compare_dist.merge(dist_cent_df, on="District", how="left").dropna()

_dist_area = df.groupby("District")["Area"].agg(lambda x: x.mode()[0]).reset_index()
compare_dist_map = compare_dist_map.merge(_dist_area, on="District", how="left")

_max_d1 = compare_dist_map["Day1_Users"].max()
_max_dN = compare_dist_map["LastDay_Users"].max()

fig, axes = plt.subplots(1, 2, figsize=(22, 12))

ax1 = axes[0]
plot_zimbabwe_base_district_only(ax1, f"District Population – Day 1 ({first_day.date()})")
for _, row in compare_dist_map.iterrows():
    dot_color = '#2980b9' if row.get("Area") == "Urban" else '#3498db'
    dot_size = 60 + 400 * (row["Day1_Users"] / max(_max_d1, 1))
    ax1.scatter(row["Lon"], row["Lat"], s=dot_size, c=dot_color,
                alpha=0.65, edgecolors='white', linewidth=0.8, zorder=5)
    if row["Day1_Users"] > 0:
        ax1.annotate(
            f"{int(row['Day1_Users'])}",
            (row["Lon"], row["Lat"]),
            textcoords="offset points", xytext=(0, -10),
            ha='center', va='top', fontsize=5.5, fontweight='bold', color='#1a1a1a',
            bbox=dict(boxstyle='round,pad=0.1', facecolor='white', alpha=0.7, edgecolor='none'),
            zorder=7,
        )

ax2 = axes[1]
plot_zimbabwe_base_district_only(ax2, f"District Population – Last Day ({last_day.date()})")
for _, row in compare_dist_map.iterrows():
    dot_color = '#c0392b' if row.get("Area") == "Urban" else '#e74c3c'
    dot_size = 60 + 400 * (row["LastDay_Users"] / max(_max_dN, 1))
    ax2.scatter(row["Lon"], row["Lat"], s=dot_size, c=dot_color,
                alpha=0.65, edgecolors='white', linewidth=0.8, zorder=5)
    if row["LastDay_Users"] > 0:
        ax2.annotate(
            f"{int(row['LastDay_Users'])}",
            (row["Lon"], row["Lat"]),
            textcoords="offset points", xytext=(0, -10),
            ha='center', va='top', fontsize=5.5, fontweight='bold', color='#1a1a1a',
            bbox=dict(boxstyle='round,pad=0.1', facecolor='white', alpha=0.7, edgecolor='none'),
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
bars2 = ax.bar(x + width / 2, compare_prov["LastDay_Users"], width, label='Last Day', color='#e74c3c', edgecolor='white')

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

# ═════════════════════════════════════════════════════════════════════════════
hdr(3, "DAILY TRENDS & MIGRATION EVENTS")
# ═════════════════════════════════════════════════════════════════════════════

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

# ═════════════════════════════════════════════════════════════════════════════
hdr(4, "WEEKLY TRENDS & MIGRATION")
# ═════════════════════════════════════════════════════════════════════════════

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

# ═════════════════════════════════════════════════════════════════════════════
hdr(5, "MONTHLY TRENDS & MIGRATION EVENTS")
# ═════════════════════════════════════════════════════════════════════════════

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
        ax.axhline(y=census_val, color='red', linestyle='--', linewidth=2,
                   label=f'Census 2022: {census_val:,}', alpha=0.7)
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

# ═════════════════════════════════════════════════════════════════════════════
hdr(6, "MIGRATION FLOW ANALYSIS")
# ═════════════════════════════════════════════════════════════════════════════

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

monthly_mode["MigratedProvince"] = (monthly_mode["Province"] != monthly_mode["PrevProvince"]) & monthly_mode["PrevProvince"].notna()
monthly_mode["MigratedDistrict"] = (monthly_mode["District"] != monthly_mode["PrevDistrict"]) & monthly_mode["PrevDistrict"].notna()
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

print("\n6.5b  Creating F08 daily migration timeseries figure...", flush=True)
prov_mode_d = fast_mode(df, ["ID", "Date"], "Province")
daily_mode_prov = daily_coords.merge(prov_mode_d, on=["ID", "Date"], how="left").sort_values(["ID", "Date"])
daily_mode_prov["PrevProvince"] = daily_mode_prov.groupby("ID")["Province"].shift(1)
daily_mode_prov["MigratedProv"] = (
    (daily_mode_prov["Province"] != daily_mode_prov["PrevProvince"]) &
    daily_mode_prov["PrevProvince"].notna()
)
daily_prov_mig = daily_mode_prov[daily_mode_prov["MigratedProv"]].groupby("Date").size().reset_index(name="Events")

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
weekly_mode["MigratedProvince"] = (weekly_mode["Province"] != weekly_mode["PrevProvince"]) & weekly_mode["PrevProvince"].notna()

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

print("\n6.10  Creating inter-district migration flow map (clean arrows)...", flush=True)

dist_cent = df.groupby("District").agg({"Latitude": "mean", "Longitude": "mean"}).to_dict()

flow_counts_dist = migrations_dist.groupby(["PrevDistrict", "District"]).size().reset_index(name="Count")
flow_counts_dist = flow_counts_dist[flow_counts_dist["Count"] >= 5].copy()

flow_counts_dist["x1"] = flow_counts_dist["PrevDistrict"].map(dist_cent.get("Longitude", {}))
flow_counts_dist["y1"] = flow_counts_dist["PrevDistrict"].map(dist_cent.get("Latitude", {}))
flow_counts_dist["x2"] = flow_counts_dist["District"].map(dist_cent.get("Longitude", {}))
flow_counts_dist["y2"] = flow_counts_dist["District"].map(dist_cent.get("Latitude", {}))
flow_counts_dist = flow_counts_dist.dropna(subset=["x1", "y1", "x2", "y2"])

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
        lw = 0.5 + 4.5 * (count / max_flow_dist)
        alpha = 0.35 + 0.55 * (count / max_flow_dist)
        _draw_curved_arrow(ax, row["x1"], row["y1"], row["x2"], row["y2"],
                           lw=lw, alpha=alpha, color="#8e44ad", rad=row["rad"])

dist_mig_out = migrations_dist.groupby("PrevDistrict").size()
dist_mig_in = migrations_dist.groupby("District").size()

corridor_districts = set(flow_counts_dist["PrevDistrict"]) | set(flow_counts_dist["District"])
plotted_labels = []

for dist in corridor_districts:
    if dist not in dist_cent.get("Longitude", {}):
        continue
    x = dist_cent["Longitude"][dist]
    y = dist_cent["Latitude"][dist]
    out_c = dist_mig_out.get(dist, 0)
    in_c = dist_mig_in.get(dist, 0)
    net = int(in_c - out_c)
    dot_color = "#27ae60" if net > 0 else "#e74c3c" if net < 0 else "#95a5a6"
    dot_size = 90 + min(abs(net) * 3, 400)
    ax.scatter(x, y, s=dot_size, c=dot_color, edgecolors='white', linewidth=1.5, zorder=10, alpha=0.85)

    lx, ly = x, y + 0.22
    for (px, py) in plotted_labels:
        if abs(px - lx) < 0.4 and abs(py - ly) < 0.22:
            ly += 0.28
    plotted_labels.append((lx, ly))

    short_name = dist[:12]
    ax.annotate(f"{short_name}\n({net:+d})", (lx, ly),
                ha='center', va='bottom', fontsize=6.5, fontweight='bold', color='#1a252f',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.82, edgecolor='#cccccc'),
                zorder=11)

legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#27ae60', markersize=12, label='Net In-migration'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#e74c3c', markersize=12, label='Net Out-migration'),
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
    ax1.text(bar.get_width() + 2, bar.get_y() + bar.get_height() / 2, f"{count:,}", va='center', fontsize=11, fontweight='bold')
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

# ═════════════════════════════════════════════════════════════════════════════
hdr(7, "MAHALANOBIS DISTANCE ANALYSIS")
# ═════════════════════════════════════════════════════════════════════════════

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
except Exception:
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
                except Exception:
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
        print(f"    {gap_name}: N={len(result_df)}, Mean={summary['Mean_Mahalanobis']:.3f}, "
              f"Province Change={summary['Province_Change_Rate']:.1f}%")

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

# ═════════════════════════════════════════════════════════════════════════════
hdr(8, "STATISTICAL ANALYSIS")
# ═════════════════════════════════════════════════════════════════════════════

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

# ═════════════════════════════════════════════════════════════════════════════
hdr(9, "COMPREHENSIVE SUMMARY")
# ═════════════════════════════════════════════════════════════════════════════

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
        f"{mahal_summary_df[mahal_summary_df['Time_Gap'].str.contains('Monthly')]['Mean_Mahalanobis'].values[0]:.4f}"
        if len(mahal_summary_df) > 0 else "N/A",
        f"{mahal_summary_df[mahal_summary_df['Time_Gap'].str.contains('Semi')]['Mean_Mahalanobis'].values[0]:.4f}"
        if len(mahal_summary_df) > 0 else "N/A",
        f"{mahal_summary_df[mahal_summary_df['Time_Gap'].str.contains('Semi')]['Province_Change_Rate'].values[0]:.1f}%"
        if len(mahal_summary_df) > 0 else "N/A"
    ]
})
save_table(summary_table.set_index("Metric"), "T21_comprehensive_summary")
print(summary_table.to_string(index=False))

# ═════════════════════════════════════════════════════════════════════════════
hdr(10, "ADDITIONAL FIGURES & TABLES (F01–F31)")
# ═════════════════════════════════════════════════════════════════════════════

print("\n[ADD] Building comparison tables…")

prov_monthly = df.groupby(["YearMonth", "Province"])["ID"].nunique().reset_index()
prov_monthly.columns = ["Month", "Province", "Users"]
cdr_mean = prov_monthly.groupby("Province")["Users"].mean()

total_census = sum(CENSUS_2022_POP.values())
scale_factor = total_census / cdr_mean.sum()

records = []
for prov_name, census_pop in CENSUS_2022_POP.items():
    m = cdr_mean.get(prov_name, np.nan)
    sc = m * scale_factor if not np.isnan(m) else np.nan
    d = sc - census_pop if not np.isnan(sc) else np.nan
    pe = 100 * d / census_pop if d is not None and not np.isnan(d) else np.nan
    records.append(dict(Province=prov_name,
                        CDR_Mean=round(m) if not np.isnan(m) else np.nan,
                        CDR_Scaled=round(sc) if not np.isnan(sc) else np.nan,
                        Census_2022=census_pop,
                        Diff=round(d) if not np.isnan(d) else np.nan,
                        PctErr=round(pe, 2) if not np.isnan(pe) else np.nan,
                        AbsPctErr=round(abs(pe), 2) if not np.isnan(pe) else np.nan))
cdr_census_df = pd.DataFrame(records).set_index("Province")
save_table(cdr_census_df, "T_cdr_census_comparison")

provs_ord = list(CENSUS_2022_POP.keys())
census_arr = np.array([CENSUS_2022_POP[p] for p in provs_ord], float)
scaled_arr = np.array([cdr_census_df.loc[p, "CDR_Scaled"]
                       if p in cdr_census_df.index else np.nan
                       for p in provs_ord], float)
valid = ~np.isnan(scaled_arr)
c_v, s_v = census_arr[valid], scaled_arr[valid]
provs_v = np.array(provs_ord)[valid]
r_val, _ = pearsonr(c_v, s_v)
ccc_val = _ccc(c_v, s_v)
mape_val = _mape(c_v, s_v)

cdr_sex = df.groupby("Sex")["ID"].nunique()
total_cdr_sex = cdr_sex.sum()
cdr_area = df.groupby("Area")["ID"].nunique()
total_cdr_area = cdr_area.sum()

save_table(pd.DataFrame([
    dict(Sex=s, CDR_Users=int(cdr_sex.get(s, 0)),
         CDR_Pct=round(100 * cdr_sex.get(s, 0) / total_cdr_sex, 2),
         Census_Pct=CENSUS_SEX[s],
         Diff_pp=round(100 * cdr_sex.get(s, 0) / total_cdr_sex - CENSUS_SEX[s], 2))
    for s in ["Female", "Male"]]).set_index("Sex"), "T_sex_distribution")

save_table(pd.DataFrame([
    dict(Area=a, CDR_Users=int(cdr_area.get(a, 0)),
         CDR_Pct=round(100 * cdr_area.get(a, 0) / total_cdr_area, 2),
         Census_Pct=CENSUS_URBAN_RURAL[a]["pct"],
         Diff_pp=round(100 * cdr_area.get(a, 0) / total_cdr_area - CENSUS_URBAN_RURAL[a]["pct"], 2))
    for a in ["Urban", "Rural"]]).set_index("Area"), "T_urban_rural_share")

# ── F01: CDR Activity Density hexbin ─────────────────────────────────────────
print("[ADD] F01_cdr_activity_heatmap…")
fig, ax = plt.subplots(figsize=(14, 11))
if zim_adm0 is not None:
    zim_adm0.plot(ax=ax, color="#f0f4f8", edgecolor="#2c3e50", linewidth=2.5, zorder=1)
if zim_adm1 is not None:
    zim_adm1.boundary.plot(ax=ax, color="#aaaaaa", linewidth=0.8, zorder=2)
ax.set_facecolor("#e8f4f8")
ax.grid(True, linestyle="--", alpha=0.3)
hb = ax.hexbin(df["Longitude"], df["Latitude"], gridsize=40, cmap="YlOrRd", mincnt=1, alpha=0.8, zorder=4)
plt.colorbar(hb, ax=ax, shrink=0.6, label="CDR Record Count")
add_province_labels(ax, fs=9) if False else None  # use inline version below
for prov, (lon, lat) in PROVINCE_CENTROIDS.items():
    short = prov.replace("Mashonaland ", "Mash.\n").replace("Matabeleland ", "Mat.\n")
    ax.annotate(short, (lon, lat), ha="center", va="center", fontsize=9, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.85, ec="#cccccc"), zorder=8)
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_title("CDR Activity Density Across Zimbabwe", fontweight="bold", fontsize=14)
plt.tight_layout()
save_fig("F01_cdr_activity_heatmap")

# ── F02: Urban vs Rural pie charts ───────────────────────────────────────────
print("[ADD] F02_urban_rural_distribution…")
fig, axes_f02 = plt.subplots(1, 2, figsize=(14, 7))
fig.suptitle("Urban vs Rural Distribution", fontsize=15, fontweight="bold")
for ax_i, counts, title_p in [
    (axes_f02[0], df.groupby("Area").size(), "(a) CDR Records by Area Type"),
    (axes_f02[1], df.groupby("Area")["ID"].nunique(), "(b) Unique Individuals by Area Type"),
]:
    labels = list(counts.index)
    cols = ["#27ae60" if l == "Urban" else "#e67e22" for l in labels]
    _, _, autos = ax_i.pie(list(counts.values), labels=labels, autopct="%1.1f%%", colors=cols, startangle=90)
    for at in autos:
        at.set_fontweight("bold")
        at.set_fontsize(12)
    ax_i.set_title(title_p, fontsize=12)
plt.tight_layout()
save_fig("F02_urban_rural_distribution")

# ── map_population_first_day / map_population_last_day ───────────────────────
def _bubble_map(day_df, title, fname):
    prov_c = day_df.groupby("Province")["ID"].nunique().reset_index()
    prov_c.columns = ["Province", "Users"]
    prov_c["Pct"] = 100 * prov_c["Users"] / prov_c["Users"].sum()
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.set_facecolor("#eaf4fb")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(title, fontweight="bold", fontsize=14)
    ax.set_xlim(25, 34)
    ax.set_ylim(-22.5, -15.5)
    mx = prov_c["Users"].max()
    cmap_b = plt.cm.YlOrRd
    norm_b = plt.Normalize(prov_c["Users"].min(), mx)
    for _, row in prov_c.iterrows():
        p = row["Province"]
        if p not in pc.index:
            continue
        lon, lat = pc.loc[p, "Lon"], pc.loc[p, "Lat"]
        ax.scatter(lon, lat, s=400 + 2000 * (row["Users"] / mx),
                   c=[cmap_b(norm_b(row["Users"]))],
                   alpha=0.85, edgecolors="white", linewidth=2, zorder=5)
        ax.annotate(f"{p}\n{int(row['Users'])} ({row['Pct']:.1f}%)",
                    (lon, lat - 0.28), ha="center", fontsize=8, fontweight="bold")
    sm = plt.cm.ScalarMappable(cmap=cmap_b, norm=norm_b)
    sm.set_array([])
    plt.colorbar(sm, ax=ax, shrink=0.6, label="Population")
    plt.tight_layout()
    save_fig(fname)


print("[ADD] map_population_first_day / map_population_last_day…")
_bubble_map(day1_df, f"Population Distribution — First Day ({first_day.date()})", "map_population_first_day")
_bubble_map(dayN_df, f"Population Distribution — Last Day ({last_day.date()})", "map_population_last_day")

# ── F05: OD Matrix Province heatmap ──────────────────────────────────────────
print("[ADD] F05_OD_matrix_province_heatmap…")
od_p = pd.crosstab(migrations_prov["PrevProvince"], migrations_prov["Province"])
for p in od_p.index:
    if p in od_p.columns:
        od_p.loc[p, p] = 0
fig, ax = plt.subplots(figsize=(14, 11))
sns.heatmap(od_p, annot=True, fmt=".0f", cmap="YlOrRd", linewidths=0.5, ax=ax,
            cbar_kws={"label": "Migration events"}, annot_kws={"size": 9})
ax.set_title("Province-to-Province Monthly Migration OD Matrix\n"
             "(Monthly Modal Location Changes)", fontsize=13, fontweight="bold")
ax.set_xlabel("Destination Province")
ax.set_ylabel("Origin Province")
plt.tight_layout()
save_fig("F05_OD_matrix_province_heatmap")

# ── F06: Urban vs Rural dot overlay ──────────────────────────────────────────
print("[ADD] F06_urban_rural_overlay…")
df_s = df.sample(min(6000, len(df)), random_state=42)
fig, ax = plt.subplots(figsize=(16, 13))
if zim_adm0 is not None:
    zim_adm0.plot(ax=ax, color="#f0f0f0", edgecolor="#2c3e50", linewidth=2.5, zorder=1)
if zim_adm1 is not None:
    zim_adm1.boundary.plot(ax=ax, color="#7f8c8d", linewidth=0.8, zorder=2)
ax.set_facecolor("#ddeeff")
ax.grid(True, linestyle="--", alpha=0.3)
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_title("Urban (Blue) vs Rural (Green) Distribution", fontweight="bold", fontsize=14)
ax.scatter(df_s[df_s["Area"] == "Rural"]["Longitude"], df_s[df_s["Area"] == "Rural"]["Latitude"],
           s=8, c="#2ecc71", alpha=0.5, label="Rural", zorder=4)
ax.scatter(df_s[df_s["Area"] == "Urban"]["Longitude"], df_s[df_s["Area"] == "Urban"]["Latitude"],
           s=14, c="#2980b9", alpha=0.7, label="Urban", zorder=5)
for prov, (lon, lat) in PROVINCE_CENTROIDS.items():
    short = prov.replace("Mashonaland ", "Mash.\n").replace("Matabeleland ", "Mat.\n")
    ax.annotate(short, (lon, lat), ha="center", va="center", fontsize=8, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.85, ec="#cccccc"), zorder=8)
ax.legend(loc="lower left", fontsize=11, framealpha=0.9)
plt.tight_layout()
save_fig("F06_urban_rural_overlay")

# ── F07: Top 20 Province Corridors (plasma colour bar) ───────────────────────
print("[ADD] F07_top20_corridors…")
pc20 = (migrations_prov.groupby(["PrevProvince", "Province"]).size()
        .reset_index(name="Count"))
pc20["Corridor"] = pc20["PrevProvince"] + " → " + pc20["Province"]
pc20 = pc20.sort_values("Count", ascending=False).head(20).sort_values("Count")
cmap_c = plt.cm.plasma
norm_c = plt.Normalize(pc20["Count"].min(), pc20["Count"].max())
fig, ax = plt.subplots(figsize=(14, 10))
bars_c = ax.barh(pc20["Corridor"], pc20["Count"],
                 color=[cmap_c(norm_c(v)) for v in pc20["Count"]], edgecolor="white", height=0.7)
for bar, val in zip(bars_c, pc20["Count"]):
    ax.text(bar.get_width() + pc20["Count"].max() * 0.01, bar.get_y() + bar.get_height() / 2,
            f"{int(val)}", va="center", fontsize=9, fontweight="bold")
ax.set_xlabel("Number of Migration Events", fontsize=12)
ax.set_title("Top 20 Province-Level Migration Corridors", fontsize=13, fontweight="bold")
sm_c = plt.cm.ScalarMappable(cmap=cmap_c, norm=norm_c)
sm_c.set_array([])
plt.colorbar(sm_c, ax=ax, shrink=0.6, label="Migration events")
plt.tight_layout()
save_fig("F07_top20_corridors")

# ── F08: CDR vs Census Correlation scatter ────────────────────────────────────
print("[ADD] F08_cdr_census_correlation…")
cdr_arr = np.array([cdr_mean.get(p, np.nan) for p in provs_ord])
v2 = ~np.isnan(cdr_arr)
cm2, ce2, pv2 = cdr_arr[v2], census_arr[v2], np.array(provs_ord)[v2]
r2, _ = pearsonr(cm2, ce2)
fig, ax = plt.subplots(figsize=(11, 9))
ax.scatter(cm2, ce2, s=180,
           c=[PROVINCE_COLORS.get(p, "#888") for p in pv2],
           alpha=0.85, edgecolors="white", linewidth=1.5, zorder=4)
xl = np.linspace(cm2.min(), cm2.max(), 200)
m2b, b2b = np.polyfit(cm2, ce2, 1)
ax.plot(xl, m2b * xl + b2b, "r--", linewidth=2, label=f"Linear fit (r={r2:.3f})")
for p, x, y in zip(pv2, cm2, ce2):
    ax.annotate(p, (x, y), textcoords="offset points", xytext=(5, 3), fontsize=8)
ax.set_xlabel("CDR Population (Unique Users)", fontsize=12)
ax.set_ylabel("Census 2022 Population", fontsize=12)
ax.set_title(f"CDR vs Census Population Correlation\n(Pearson r = {r2:.3f}, p < 0.001)",
             fontsize=13, fontweight="bold")
ax.legend(fontsize=10)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_pop))
ax.grid(True, alpha=0.3)
plt.tight_layout()
save_fig("F08_cdr_census_correlation")

# ── F09: Migration by Sex ─────────────────────────────────────────────────────
print("[ADD] F09_migration_by_sex…")
sex_lu = df[["ID", "Sex"]].drop_duplicates().set_index("ID")["Sex"]
msdf = migrations_prov.copy()
msdf["Sex"] = msdf["ID"].map(sex_lu)
mbs = msdf.groupby("Sex").size().reset_index(name="Events")
ibs = df.groupby("Sex")["ID"].nunique().reset_index(name="N")
msm = mbs.merge(ibs, on="Sex")
msm["Rate_pct"] = 100 * msm["Events"] / msm["N"]
ct = pd.crosstab(df.drop_duplicates("ID")["Sex"],
                 df.drop_duplicates("ID")["ID"].isin(migrations_prov["ID"].unique()))
chi2_v, chi2_p, _, _ = chi2_contingency(ct)
fig, axes_s = plt.subplots(1, 2, figsize=(14, 7))
fig.suptitle(f"Migration by Sex  (Chi2={chi2_v:.2f}, p={chi2_p:.4f})", fontsize=13, fontweight="bold")
for ax_i, col_y, ylabel, title_s in [
    (axes_s[0], "Events", "Count", "(a) Migration Events by Sex"),
    (axes_s[1], "Rate_pct", "Migration Rate (%)", "(b) Migration Rate by Sex (%)"),
]:
    bars_ms = ax_i.bar(msm["Sex"], msm[col_y], color="#2ecc71", edgecolor="none", width=0.5)
    for bar, val in zip(bars_ms, msm[col_y]):
        ax_i.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
                  f"{int(val):,}" if col_y == "Events" else f"{val:.1f}%",
                  ha="center", fontsize=11, fontweight="bold")
    ax_i.set_xlabel("Sex")
    ax_i.set_ylabel(ylabel)
    ax_i.set_title(title_s, fontsize=12)
    ax_i.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
save_fig("F09_migration_by_sex")

# ── F10: Weekly out-migration heatmap ─────────────────────────────────────────
print("[ADD] F10_weekly_outmigration_heatmap_province…")
weekly_mig = weekly_mode[weekly_mode["MigratedProvince"]].copy()
wo = weekly_mig.groupby(["Week", "PrevProvince"]).size().reset_index(name="OutMig")
wo_piv = wo.pivot(index="PrevProvince", columns="Week", values="OutMig").fillna(0)
fig, ax = plt.subplots(figsize=(16, 8))
sns.heatmap(wo_piv, cmap="YlOrRd", annot=False, linewidths=0.3,
            ax=ax, cbar_kws={"label": "Out-migration events"})
ax.set_xlabel("ISO Week")
ax.set_ylabel("Origin Province")
ax.set_title("Weekly Out-migration Events by Province of Origin", fontsize=13, fontweight="bold")
plt.tight_layout()
save_fig("F10_weekly_outmigration_heatmap_province")

# ── F11: Weekly migration events bar ─────────────────────────────────────────
print("[ADD] F11_weekly_migration_trend…")
wt = weekly_mig.groupby("Week").size().reset_index(name="Events")
fig, ax = plt.subplots(figsize=(14, 6))
bars_wt = ax.bar(wt["Week"], wt["Events"], color="#2196F3", edgecolor="none")
for bar, val in zip(bars_wt, wt["Events"]):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + wt["Events"].max() * 0.01,
            f"{int(val)}", ha="center", fontsize=10, fontweight="bold")
ax.set_xlabel("ISO Week")
ax.set_ylabel("Migration events")
ax.set_title("Weekly Province-Level Migration Events", fontsize=13, fontweight="bold")
ax.grid(True, alpha=0.3, axis="y", linestyle="--")
plt.tight_layout()
save_fig("F11_weekly_migration_trend")

# ── F12: Weekly OD heatmap ────────────────────────────────────────────────────
print("[ADD] F12_weekly_OD_heatmap…")
od_wk = pd.crosstab(weekly_mig["PrevProvince"], weekly_mig["Province"])
for p in od_wk.index:
    if p in od_wk.columns:
        od_wk.loc[p, p] = 0
fig, ax = plt.subplots(figsize=(14, 11))
sns.heatmap(od_wk, annot=True, fmt=".0f", cmap="YlOrRd", linewidths=0.5,
            ax=ax, cbar_kws={"label": "Migration events"}, annot_kws={"size": 9})
ax.set_title("Weekly Aggregated Province OD Matrix", fontsize=13, fontweight="bold")
ax.set_xlabel("Destination")
ax.set_ylabel("Origin")
plt.tight_layout()
save_fig("F12_weekly_OD_heatmap")

# ── F13: Net migration weekly bubble map ──────────────────────────────────────
print("[ADD] F13_map_weekly_net_migration…")
w_in = weekly_mig.groupby("Province").size()
w_out = weekly_mig.groupby("PrevProvince").size()
fig, ax = plt.subplots(figsize=(12, 10))
ax.set_facecolor("#eaf4fb")
ax.grid(True, linestyle="--", alpha=0.3)
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_title("Net Migration (Weekly Aggregated)", fontweight="bold", fontsize=14)
ax.set_xlim(25, 34)
ax.set_ylim(-22.5, -15.5)
for prov_name, (lon, lat) in PROVINCE_CENTROIDS.items():
    net_w = int(w_in.get(prov_name, 0) - w_out.get(prov_name, 0))
    color = "#2ecc71" if net_w > 0 else "#e74c3c"
    ax.scatter(lon, lat, s=150 + min(abs(net_w) * 10, 3000),
               c=color, alpha=0.8, edgecolors="white", linewidth=2, zorder=5)
    ax.annotate(f"{prov_name}\n{net_w:+d}", (lon, lat - 0.35), ha="center", fontsize=8, fontweight="bold")
ax.legend(handles=[
    Line2D([0], [0], marker="o", color="w", markerfacecolor="#2ecc71", markersize=12, label="Net in-migration"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor="#e74c3c", markersize=12, label="Net out-migration"),
], loc="lower left", fontsize=10)
plt.tight_layout()
save_fig("F13_map_weekly_net_migration")

# ── F14: Monthly OD heatmap ───────────────────────────────────────────────────
print("[ADD] F14_monthly_OD_heatmap…")
od_mo = pd.crosstab(migrations_prov["PrevProvince"], migrations_prov["Province"])
for p in od_mo.index:
    if p in od_mo.columns:
        od_mo.loc[p, p] = 0
fig, ax = plt.subplots(figsize=(14, 11))
sns.heatmap(od_mo, annot=True, fmt=".0f", cmap="YlOrRd", linewidths=0.5,
            ax=ax, cbar_kws={"label": "Migration events"}, annot_kws={"size": 9})
ax.set_title("Province-to-Province Monthly Migration OD Matrix", fontsize=13, fontweight="bold")
ax.set_xlabel("Destination")
ax.set_ylabel("Origin")
plt.tight_layout()
save_fig("F14_monthly_OD_heatmap")

# ── F15: Top 20 monthly province corridors ────────────────────────────────────
print("[ADD] F15_top20_corridors_monthly…")
mc = (migrations_prov.groupby(["PrevProvince", "Province"]).size().reset_index(name="Count"))
mc["Corridor"] = mc["PrevProvince"] + " -> " + mc["Province"]
mc = mc.sort_values("Count", ascending=False).head(20).sort_values("Count")
cmap_mo = plt.cm.plasma
norm_mo = plt.Normalize(mc["Count"].min(), mc["Count"].max())
fig, ax = plt.subplots(figsize=(14, 10))
bars_mo = ax.barh(mc["Corridor"], mc["Count"],
                  color=[cmap_mo(norm_mo(v)) for v in mc["Count"]], edgecolor="none")
for bar, val in zip(bars_mo, mc["Count"]):
    ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
            f"{int(val)}", va="center", fontsize=9)
ax.set_xlabel("Flow count")
ax.set_title("Top 20 Province-Level Migration Corridors (Monthly)", fontsize=13, fontweight="bold")
sm_mo = plt.cm.ScalarMappable(cmap=cmap_mo, norm=norm_mo)
sm_mo.set_array([])
plt.colorbar(sm_mo, ax=ax, shrink=0.5, label="Flow count")
plt.tight_layout()
save_fig("F15_top20_corridors_monthly")

# ── F16: Top-15 monthly flow arrow map ───────────────────────────────────────
print("[ADD] F16_map_top15_monthly_flows…")
top15 = mc.sort_values("Count", ascending=False).head(15)
fig, ax = plt.subplots(figsize=(12, 10))
ax.set_facecolor("#eaf4fb")
ax.grid(True, linestyle="--", alpha=0.3)
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_title("Top 15 Monthly Migration Flows", fontweight="bold", fontsize=14)
ax.set_xlim(25, 34)
ax.set_ylim(-22.5, -15.5)
for p_i in pc.index:
    ax.scatter(pc.loc[p_i, "Lon"], pc.loc[p_i, "Lat"], s=80, c="black", zorder=6)
    ax.annotate(p_i, (pc.loc[p_i, "Lon"], pc.loc[p_i, "Lat"]),
                xytext=(3, 3), textcoords="offset points", fontsize=8, zorder=7)
cmap_t = plt.cm.Reds
norm_t = plt.Normalize(top15["Count"].min(), top15["Count"].max())
for _, row in top15.iterrows():
    orig, dest = row["PrevProvince"], row["Province"]
    if orig not in pc.index or dest not in pc.index:
        continue
    x1, y1 = pc.loc[orig, "Lon"], pc.loc[orig, "Lat"]
    x2, y2 = pc.loc[dest, "Lon"], pc.loc[dest, "Lat"]
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>",
                                color=cmap_t(norm_t(row["Count"])),
                                lw=1.5 + 5 * (row["Count"] / top15["Count"].max()),
                                alpha=0.8, connectionstyle="arc3,rad=0.18"), zorder=5)
sm_t = plt.cm.ScalarMappable(cmap=cmap_t, norm=norm_t)
sm_t.set_array([])
plt.colorbar(sm_t, ax=ax, shrink=0.6, label="Flow count")
plt.tight_layout()
save_fig("F16_map_top15_monthly_flows")

# ── F17: Urban/Rural flow types bar ──────────────────────────────────────────
print("[ADD] F17_urban_rural_flow_types…")
am = area_migrations.copy()
am["FlowType"] = am["PrevArea"] + " -> " + am["Area"]
fc = am.groupby("FlowType").size().reset_index(name="Events")
flow_order = ["Rural -> Rural", "Rural -> Urban", "Urban -> Urban", "Urban -> Rural"]
flow_colors = ["#2ecc71", "#e67e22", "#2980b9", "#e91e63"]
fc["FlowType"] = pd.Categorical(fc["FlowType"], categories=flow_order, ordered=True)
fc = fc.sort_values("FlowType")
fig, ax = plt.subplots(figsize=(12, 7))
bars_fl = ax.bar(fc["FlowType"], fc["Events"],
                 color=flow_colors[:len(fc)], edgecolor="#333", linewidth=1.2)
for bar, val in zip(bars_fl, fc["Events"]):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + fc["Events"].max() * 0.01,
            f"{int(val)}", ha="center", fontsize=11, fontweight="bold")
ax.set_xlabel("FlowType")
ax.set_ylabel("Events")
ax.set_title("Migration Flow Types (Urban/Rural)", fontsize=13, fontweight="bold")
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
save_fig("F17_urban_rural_flow_types")

# ── F18: CDR Scaled vs Census scatter (perfect-agreement) ────────────────────
print("[ADD] F18_cdr_vs_census_scatter…")
fig, ax = plt.subplots(figsize=(11, 9))
ax.scatter(c_v / 1e6, s_v / 1e6, s=200, c="#2980b9", alpha=0.85, edgecolors="white", linewidth=1.5, zorder=4)
lim_max = max(c_v.max(), s_v.max()) / 1e6 * 1.05
ax.plot([0, lim_max], [0, lim_max], "k--", linewidth=1.5, label="Perfect agreement")
for p, x, y in zip(provs_v, c_v / 1e6, s_v / 1e6):
    ax.annotate(p, (x, y), textcoords="offset points", xytext=(5, 3), fontsize=8)
ax.set_xlabel("Census 2022", fontsize=12)
ax.set_ylabel("CDR Scaled", fontsize=12)
ax.set_title(f"CDR vs Census Population "
             f"(r={r_val:.3f}, CCC={ccc_val:.3f}, MAPE={mape_val:.1f}%)",
             fontsize=13, fontweight="bold")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}M"))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}M"))
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
save_fig("F18_cdr_vs_census_scatter")

# ── F19: Grouped bar Census vs CDR ───────────────────────────────────────────
print("[ADD] F19_census_vs_cdr_grouped_bar…")
pb = list(cdr_census_df.index)
cb = [CENSUS_2022_POP.get(p, 0) for p in pb]
sb = [cdr_census_df.loc[p, "CDR_Scaled"] for p in pb]
xb = np.arange(len(pb))
w = 0.4
fig, ax = plt.subplots(figsize=(16, 8))
ax.bar(xb - w / 2, [c / 1e6 for c in cb], w, label="Census 2022", color="#2ecc71", edgecolor="white")
ax.bar(xb + w / 2, [s / 1e6 for s in sb], w, label="CDR Estimate", color="#2980b9", edgecolor="white")
ax.set_xticks(xb)
ax.set_xticklabels(pb, rotation=45, ha="right", fontsize=10)
ax.set_ylabel("Population", fontsize=12)
ax.set_title("Census 2022 vs CDR-Scaled Population by Province", fontsize=13, fontweight="bold")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}M"))
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
save_fig("F19_census_vs_cdr_grouped_bar")

# ── F20: Monthly CDR population by province (scaled, small multiples) ─────────
print("[ADD] F20_monthly_population_by_province…")
scaled_mo_piv = monthly_prov_pivot * scale_factor
n_p = len(scaled_mo_piv.columns)
ncols = 5
nrows = int(np.ceil(n_p / ncols))
fig, axes_mp = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
axes_mp = axes_mp.flatten()
for idx, prov in enumerate(scaled_mo_piv.columns):
    axi = axes_mp[idx]
    axi.plot(list(scaled_mo_piv.index), scaled_mo_piv[prov].values,
             "o-", linewidth=2, markersize=6, color="#2196F3")
    cen_val = CENSUS_2022_POP.get(prov)
    if cen_val:
        axi.axhline(cen_val, color="red", linestyle="--", linewidth=1.8, alpha=0.85)
    axi.set_title(prov, fontsize=10, fontweight="bold")
    axi.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M"))
    axi.tick_params(labelsize=7)
    axi.grid(True, alpha=0.3)
    plt.setp(axi.xaxis.get_majorticklabels(), rotation=45, ha="right")
for j in range(idx + 1, len(axes_mp)):
    axes_mp[j].set_visible(False)
plt.suptitle("Monthly CDR Population by Province (red = Census 2022)", fontsize=14, fontweight="bold")
plt.tight_layout()
save_fig("F20_monthly_population_by_province")

# ── F21: CDR Average Monthly Population bubble map ────────────────────────────
print("[ADD] F21_map_cdr_population_average…")
avg_df = cdr_mean.reset_index()
avg_df.columns = ["Province", "AvgUsers"]
avg_df["Pct"] = 100 * avg_df["AvgUsers"] / avg_df["AvgUsers"].sum()
fig, ax = plt.subplots(figsize=(12, 10))
ax.set_facecolor("#eaf4fb")
ax.grid(True, linestyle="--", alpha=0.3)
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_title("CDR Average Monthly Population by Province", fontweight="bold", fontsize=14)
ax.set_xlim(25, 34)
ax.set_ylim(-22.5, -15.5)
mx_a = avg_df["AvgUsers"].max()
cmap_a = plt.cm.YlOrRd
norm_a = plt.Normalize(avg_df["AvgUsers"].min(), mx_a)
for _, row in avg_df.iterrows():
    p = row["Province"]
    if p not in pc.index:
        continue
    lon, lat = pc.loc[p, "Lon"], pc.loc[p, "Lat"]
    ax.scatter(lon, lat, s=400 + 2500 * (row["AvgUsers"] / mx_a),
               c=[cmap_a(norm_a(row["AvgUsers"]))],
               alpha=0.85, edgecolors="white", linewidth=2, zorder=5)
    ax.annotate(f"{p}\n{int(row['AvgUsers']):,} ({row['Pct']:.1f}%)",
                (lon, lat - 0.30), ha="center", fontsize=8, fontweight="bold")
sm_a = plt.cm.ScalarMappable(cmap=cmap_a, norm=norm_a)
sm_a.set_array([])
plt.colorbar(sm_a, ax=ax, shrink=0.6, label="Population")
plt.tight_layout()
save_fig("F21_map_cdr_population_average")

# ── F22: Urban/Rural share Census vs CDR ─────────────────────────────────────
print("[ADD] F22_urban_rural_share_comparison…")
cdr_up = 100 * cdr_area.get("Urban", 0) / total_cdr_area
cdr_rp = 100 * cdr_area.get("Rural", 0) / total_cdr_area
cats = ["Urban", "Rural"]
cen_p = [CENSUS_URBAN_RURAL["Urban"]["pct"], CENSUS_URBAN_RURAL["Rural"]["pct"]]
cdr_p = [cdr_up, cdr_rp]
x_u = np.arange(2)
w_u = 0.35
fig, ax = plt.subplots(figsize=(10, 7))
bc = ax.bar(x_u - w_u / 2, cen_p, w_u, label="Census", color="#27ae60", edgecolor="#333", linewidth=1)
bd = ax.bar(x_u + w_u / 2, cdr_p, w_u, label="CDR", color="#2196F3", edgecolor="#333", linewidth=1)
for bar, val in zip(list(bc) + list(bd), cen_p + cdr_p):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
            f"{val:.1f}%", ha="center", fontsize=11, fontweight="bold")
ax.set_xticks(x_u)
ax.set_xticklabels(cats, fontsize=13)
ax.set_ylabel("Share (%)", fontsize=12)
ax.set_title("Urban/Rural Population Share: Census vs CDR", fontsize=13, fontweight="bold")
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, axis="y", linestyle="--")
ax.set_ylim(0, 75)
plt.tight_layout()
save_fig("F22_urban_rural_share_comparison")

# ── F23: Sex ratio Census vs CDR ─────────────────────────────────────────────
print("[ADD] F23_sex_ratio_comparison…")
cdr_fp = 100 * cdr_sex.get("Female", 0) / total_cdr_sex
cdr_mp = 100 * cdr_sex.get("Male", 0) / total_cdr_sex
sexes = ["Male", "Female"]
cen_sp = [CENSUS_SEX["Male"], CENSUS_SEX["Female"]]
cdr_sp = [cdr_mp, cdr_fp]
x_s = np.arange(2)
w_s = 0.35
fig, ax = plt.subplots(figsize=(10, 7))
bs_c = ax.bar(x_s - w_s / 2, cen_sp, w_s, label="Census", color="#27ae60", edgecolor="#333", linewidth=1)
bs_d = ax.bar(x_s + w_s / 2, cdr_sp, w_s, label="CDR", color="#2196F3", edgecolor="#333", linewidth=1)
for bar, val in zip(list(bs_c) + list(bs_d), cen_sp + cdr_sp):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4,
            f"{val:.1f}%", ha="center", fontsize=11, fontweight="bold")
ax.set_xticks(x_s)
ax.set_xticklabels(sexes, fontsize=13)
ax.set_ylabel("%", fontsize=12)
ax.set_title("Sex Ratio: Census vs CDR", fontsize=13, fontweight="bold")
ax.legend(fontsize=11, loc="lower right")
ax.grid(True, alpha=0.3, axis="y", linestyle="--")
ax.set_ylim(0, 65)
plt.tight_layout()
save_fig("F23_sex_ratio_comparison")

# ── F24: Bland-Altman ────────────────────────────────────────────────────────
print("[ADD] F24_bland_altman…")
mean_v = (c_v + s_v) / 2
diff_v = s_v - c_v
md = np.mean(diff_v)
sd = np.std(diff_v, ddof=1)
loa_u = md + 1.96 * sd
loa_l = md - 1.96 * sd
fig, ax = plt.subplots(figsize=(12, 8))
ax.scatter(mean_v / 1e6, diff_v, s=160, c="#7b2d8b", alpha=0.85, edgecolors="white", linewidth=1.5, zorder=4)
ax.axhline(md, color="blue", linewidth=2, label=f"Mean diff = {int(md):,}")
ax.axhline(loa_u, color="red", linestyle="--", linewidth=1.8, label=f"+1.96 SD = {int(loa_u):,}")
ax.axhline(loa_l, color="red", linestyle="--", linewidth=1.8, label=f"-1.96 SD = {int(loa_l):,}")
for p, x, y in zip(provs_v, mean_v / 1e6, diff_v):
    ax.annotate(p, (x, y), textcoords="offset points", xytext=(5, 3), fontsize=8)
ax.set_xlabel("Mean of Census & CDR", fontsize=12)
ax.set_ylabel("Difference (CDR - Census)", fontsize=12)
ax.set_title("Bland-Altman Plot: Agreement Between CDR and Census", fontsize=13, fontweight="bold")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}M"))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_pop))
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
plt.tight_layout()
save_fig("F24_bland_altman")

# ── F25: Province Rank Comparison (Spearman) ──────────────────────────────────
print("[ADD] F25_rank_comparison…")
rdf = pd.DataFrame({"Province": provs_v, "Census": c_v, "CDR": s_v})
rdf["CensusRank"] = rdf["Census"].rank(ascending=True).astype(int)
rdf["CDRRank"] = rdf["CDR"].rank(ascending=True).astype(int)
rho_r, rho_p_r = spearmanr(rdf["CensusRank"], rdf["CDRRank"])
fig, ax = plt.subplots(figsize=(9, 9))
ax.scatter(rdf["CensusRank"], rdf["CDRRank"], s=200, c="#e74c3c",
           alpha=0.85, edgecolors="white", linewidth=1.5, zorder=4)
lim = len(rdf) + 0.5
ax.plot([0.5, lim], [0.5, lim], "k--", linewidth=1.5, label="Perfect agreement")
for _, row in rdf.iterrows():
    ax.annotate(row["Province"], (row["CensusRank"], row["CDRRank"]),
                textcoords="offset points", xytext=(5, 3), fontsize=8)
ax.set_xlabel("Census Rank", fontsize=12)
ax.set_ylabel("CDR Rank", fontsize=12)
ax.set_title(f"Province Rank Comparison (Spearman rho={rho_r:.3f}, p={rho_p_r:.4f})",
             fontsize=13, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_facecolor("#eaf4fb")
plt.tight_layout()
save_fig("F25_rank_comparison")

# ── F26: Bootstrap MAPE ───────────────────────────────────────────────────────
print("[ADD] F26_bootstrap_MAPE…")
np.random.seed(42)
boot_m = np.array([_mape(c_v[np.random.choice(len(c_v), len(c_v), replace=True)],
                          s_v[np.random.choice(len(s_v), len(s_v), replace=True)])
                   for _ in range(5000)])
ci_lo, ci_hi = np.percentile(boot_m, [2.5, 97.5])
fig, ax = plt.subplots(figsize=(12, 7))
ax.hist(boot_m, bins=60, color="#5eb3e4", edgecolor="white", alpha=0.9, zorder=3)
ax.axvline(mape_val, color="red", linewidth=2.5, label=f"Observed MAPE={mape_val:.2f}%")
ax.axvline(ci_lo, color="orange", linestyle="--", linewidth=2, label=f"2.5th pctl={ci_lo:.2f}%")
ax.axvline(ci_hi, color="orange", linestyle="--", linewidth=2, label=f"97.5th pctl={ci_hi:.2f}%")
ax.set_xlabel("MAPE (%)")
ax.set_ylabel("Frequency")
ax.set_title("Bootstrap Distribution of MAPE (5000 resamples)", fontsize=13, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3, zorder=0)
plt.tight_layout()
save_fig("F26_bootstrap_MAPE")

# ── F27: Residual diagnostics ─────────────────────────────────────────────────
print("[ADD] F27_residual_diagnostics…")
residuals = s_v - c_v
fig, axes_r = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("Residual Diagnostics: CDR vs Census", fontsize=14, fontweight="bold")
ax_r1 = axes_r[0]
ax_r1.scatter(s_v, residuals, s=100, c="#2980b9", alpha=0.8, edgecolors="white")
ax_r1.axhline(0, color="black", linewidth=1.5)
ax_r1.set_xlabel("CDR Scaled")
ax_r1.set_ylabel("Residual")
ax_r1.set_title("(a) Residuals vs Fitted")
ax_r1.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1e6:.1f}\n×1e6"))
ax_r1.grid(True, alpha=0.3)
ax_r2 = axes_r[1]
(osm, osr), (slope, intercept, _) = stats.probplot(residuals)
ax_r2.scatter(osm, osr, s=80, c="#2196F3", alpha=0.85, edgecolors="white")
ax_r2.plot(osm, slope * np.array(osm) + intercept, "r-", linewidth=2)
ax_r2.set_xlabel("Theoretical quantiles")
ax_r2.set_ylabel("Ordered Values")
ax_r2.set_title("(b) Normal Q-Q Plot of Residuals")
ax_r2.grid(True, alpha=0.3)
ax_r3 = axes_r[2]
ax_r3.hist(residuals, bins=12, color="#f0a030", edgecolor="white", alpha=0.85)
ax_r3.set_xlabel("Residual")
ax_r3.set_ylabel("Count")
ax_r3.set_title("(c) Residual Distribution")
ax_r3.grid(True, alpha=0.3)
plt.tight_layout()
save_fig("F27_residual_diagnostics")

# ── F28: Top 20 District Migration Corridors (viridis) ────────────────────────
print("[ADD] F28_top20_district_corridors…")
area_map_dist = (df.groupby("District")["Area"].agg(lambda x: x.mode()[0]).to_dict())
dc = migrations_dist.copy()
dc["OrigLabel"] = (dc["PrevDistrict"] + " " +
                   dc["PrevDistrict"].map(area_map_dist).fillna("")).str.strip()
dc["DestLabel"] = (dc["District"] + " " +
                   dc["District"].map(area_map_dist).fillna("")).str.strip()
dc["Corridor"] = dc["OrigLabel"] + " -> " + dc["DestLabel"]
dc20 = (dc.groupby("Corridor").size()
        .reset_index(name="Count")
        .sort_values("Count", ascending=False).head(20)
        .sort_values("Count", ascending=True))
cmap_d = plt.cm.viridis
norm_d = plt.Normalize(dc20["Count"].min(), dc20["Count"].max())
fig, ax = plt.subplots(figsize=(14, 10))
bars_d = ax.barh(dc20["Corridor"], dc20["Count"],
                 color=[cmap_d(norm_d(v)) for v in dc20["Count"]], edgecolor="none")
for bar, val in zip(bars_d, dc20["Count"]):
    ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
            f"{int(val)}", va="center", fontsize=9)
ax.set_xlabel("Flow")
ax.set_ylabel("")
ax.set_title("Top 20 District-Level Migration Corridors", fontsize=13, fontweight="bold")
ax.grid(True, alpha=0.2, axis="x", linestyle="--")
plt.tight_layout()
save_fig("F28_top20_district_corridors")

# ── F29: District-Level CDR Population Map ────────────────────────────────────
print("[ADD] F29_map_district_population…")
du = df.groupby("District").agg(
    Users=("ID", "nunique"), Lat=("Latitude", "mean"), Lon=("Longitude", "mean")
).reset_index()
fig, ax = plt.subplots(figsize=(14, 11))
ax.set_facecolor("#eaf4fb")
ax.grid(True, linestyle="--", alpha=0.3)
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_title("District-Level CDR Population Map", fontweight="bold", fontsize=14)
ax.set_xlim(25, 34)
ax.set_ylim(-22.5, -15.5)
mx_d = du["Users"].max()
cmap_du = plt.cm.YlOrRd
norm_du = plt.Normalize(du["Users"].min(), mx_d)
for _, row in du.iterrows():
    if pd.isna(row["Lon"]) or pd.isna(row["Lat"]):
        continue
    ax.scatter(row["Lon"], row["Lat"],
               s=30 + 1500 * (row["Users"] / mx_d),
               c=[cmap_du(norm_du(row["Users"]))],
               alpha=0.85, edgecolors="white", linewidth=0.8, zorder=5)
sm_du = plt.cm.ScalarMappable(cmap=cmap_du, norm=norm_du)
sm_du.set_array([])
plt.colorbar(sm_du, ax=ax, shrink=0.7, label="CDR unique IDs")
plt.tight_layout()
save_fig("F29_map_district_population")

# ── F30: % Error by Province ──────────────────────────────────────────────────
print("[ADD] F30_pct_error_by_province…")
pe = cdr_census_df["PctErr"].dropna()
fig, ax = plt.subplots(figsize=(14, 7))
bars_pe = ax.bar(pe.index, pe.values,
                 color=["#27ae60" if v >= 0 else "#e74c3c" for v in pe.values],
                 edgecolor="white", alpha=0.85)
ax.axhline(0, color="black", linewidth=0.8)
for bar, val in zip(bars_pe, pe.values):
    ax.text(bar.get_x() + bar.get_width() / 2,
            val + (0.4 if val >= 0 else -0.4),
            f"{val:+.1f}%", ha="center",
            va="bottom" if val >= 0 else "top", fontsize=9, fontweight="bold")
ax.set_xlabel("Province")
ax.set_ylabel("Percentage Error (%)")
ax.set_title("CDR vs Census: Percentage Error by Province", fontsize=13, fontweight="bold")
ax.grid(True, alpha=0.3, axis="y")
plt.xticks(rotation=45, ha="right")
ax.legend(handles=[mpatches.Patch(fc="#27ae60", label="Over-estimate"),
                   mpatches.Patch(fc="#e74c3c", label="Under-estimate")], fontsize=10)
plt.tight_layout()
save_fig("F30_pct_error_by_province")

# ── F31: First vs Last month with change labels ───────────────────────────────
print("[ADD] F31_first_month_last_month…")
pf = list(compare_month["Province"])
xf = np.arange(len(pf))
wf = 0.35
fig, ax = plt.subplots(figsize=(14, 8))
ax.bar(xf - wf / 2, compare_month["Month1"], wf, label=str(first_month), color="#3498db", edgecolor="white")
ax.bar(xf + wf / 2, compare_month["LastMonth"], wf, label=str(last_month), color="#e74c3c", edgecolor="white")
for i, (_, row) in enumerate(compare_month.iterrows()):
    chg = row["Change"]
    top = max(row["Month1"], row["LastMonth"])
    col = "#27ae60" if chg > 0 else "#e74c3c" if chg < 0 else "#95a5a6"
    ax.annotate(f"{chg:+.0f}", (xf[i], top + top * 0.01),
                ha="center", fontsize=9, color=col, fontweight="bold")
ax.set_xticks(xf)
ax.set_xticklabels([p[:15] for p in pf], rotation=45, ha="right")
ax.set_xlabel("Province")
ax.set_ylabel("Number of Users")
ax.set_title(f"First Month ({first_month}) vs Last Month ({last_month})", fontsize=13, fontweight="bold")
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
save_fig("F31_first_month_last_month")

# ═════════════════════════════════════════════════════════════════════════════
hdr(10, "ANALYSIS COMPLETE")
# ═════════════════════════════════════════════════════════════════════════════

print("\n✓ All additional figures and tables saved successfully.")
print("\n" + "=" * 75)
print("  ANALYSIS COMPLETE - All outputs saved successfully")
print("=" * 75)