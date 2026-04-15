"""
================================================================================
SYNTHETIC CDR DATA GENERATOR — MATCHING TABLE 5.1 PHONE OWNERSHIP STATISTICS
================================================================================
Purpose : Generate a synthetic CDR dataset that matches the ZIMSTAT Table 5.1
          distribution of mobile phone ownership by province, area, and sex.
          Each individual is tracked 4 times daily (00:00, 06:00, 12:00, 18:00)
          over a 6-month period (2025-01-01 to 2025-06-30).

Key constraints:
    - Phone owners per province match Table 5.1 exactly (scaled down)
    - Harare and Bulawayo are PURELY URBAN
    - Urban/Rural split per province matches Table 5.1 proportions
    - Sex ratio matches Table 5.1 (Male 45.3%, Female 54.7% of phone owners)
    - Latitude/Longitude ranges provided for every province, district, area

Output : synthetic_cdr_full_model.csv
================================================================================
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FILE = os.path.join(BASE_DIR, "synthetic_cdr_generated.csv")
SEED        = 42
np.random.seed(SEED)

# Scale factor: we scale the 7,740,286 phone owners down to a manageable sample.
# Adjust SCALE_DENOMINATOR to control output size.
#   ~1160 => ~6,670 individuals (similar to original dataset)
#   ~100  => ~77,400 individuals
#   ~10   => ~774,000 individuals
SCALE_DENOMINATOR = 1160

# Date range
DATE_START = "2025-01-01"
DATE_END   = "2025-06-30"
TIME_SLOTS = ["00:00", "06:00", "12:00", "18:00"]

# ============================================================================
# TABLE 5.1 — MOBILE PHONE OWNERS BY PROVINCE (ZIMSTAT)
# ============================================================================
# Columns: Province, PhoneOwners, Percent, AreaType
# Harare and Bulawayo are purely urban.
# For other provinces, we split Urban/Rural using the national ratio
# weighted by province-level urbanisation from census data.

PROVINCE_PHONE_OWNERS = {
    "Bulawayo":              465372,
    "Manicaland":           1009606,
    "Mashonaland Central":   680464,
    "Mashonaland East":      837219,
    "Mashonaland West":     1037164,
    "Matabeleland North":    381753,
    "Matabeleland South":    308154,
    "Midlands":              914532,
    "Masvingo":              764988,
    "Harare":               1341035,
}
TOTAL_PHONE_OWNERS = sum(PROVINCE_PHONE_OWNERS.values())  # 7,740,287

# Sex split from Table 5.1 (among phone owners)
# Male: 3,506,572 / 7,740,286 = 45.3%
# Female: 4,233,715 / 7,740,286 = 54.7%
SEX_MALE_RATIO = 3506572 / (3506572 + 4233715)  # 0.4530

# Urban/Rural split from Table 5.1 (among phone owners)
# Urban: 2,980,796 / 7,740,286 = 38.5%
# Rural: 4,759,490 / 7,740,286 = 61.5%
# Province-level urban share (approximate from census urbanisation rates)
PROVINCE_URBAN_SHARE = {
    "Bulawayo":             1.00,   # Purely urban
    "Harare":               1.00,   # Purely urban
    "Manicaland":           0.14,
    "Mashonaland Central":  0.10,
    "Mashonaland East":     0.18,
    "Mashonaland West":     0.22,
    "Matabeleland North":   0.16,
    "Matabeleland South":   0.15,
    "Midlands":             0.25,
    "Masvingo":             0.13,
}

# ============================================================================
# DISTRICT DEFINITIONS WITH LATITUDE/LONGITUDE BOUNDING BOXES
# ============================================================================
# Each district has: (lat_min, lat_max, lon_min, lon_max)
# Urban areas are tighter clusters; Rural areas span wider ranges.
# Coordinates are approximate centroids +/- extent for each district.

DISTRICTS = {
    # -----------------------------------------------------------------
    # BULAWAYO — Purely Urban (1 district)
    # -----------------------------------------------------------------
    "Bulawayo": {
        "Bulawayo Urban": {
            "Urban": (-20.20, -20.08, 28.50, 28.65),
        },
    },

    # -----------------------------------------------------------------
    # HARARE — Purely Urban (1 district)
    # -----------------------------------------------------------------
    "Harare": {
        "Harare Urban": {
            "Urban": (-17.90, -17.72, 30.98, 31.15),
        },
    },

    # -----------------------------------------------------------------
    # MANICALAND
    # -----------------------------------------------------------------
    "Manicaland": {
        "Buhera": {
            "Rural": (-19.60, -19.20, 31.30, 31.80),
            "Urban": (-19.42, -19.38, 31.48, 31.55),
        },
        "Chimanimani": {
            "Rural": (-19.90, -19.50, 32.70, 33.10),
            "Urban": (-19.80, -19.76, 32.85, 32.90),
        },
        "Chipinge Rural": {
            "Rural": (-20.40, -20.00, 32.40, 32.80),
            "Urban": (-20.22, -20.18, 32.60, 32.65),
        },
        "Chipinge Urban": {
            "Rural": (-20.22, -20.15, 32.58, 32.68),
            "Urban": (-20.20, -20.17, 32.61, 32.64),
        },
        "Makoni": {
            "Rural": (-18.50, -18.10, 31.80, 32.30),
            "Urban": (-18.32, -18.28, 32.00, 32.05),
        },
        "Mutare Rural": {
            "Rural": (-19.10, -18.80, 32.40, 32.80),
            "Urban": (-18.98, -18.94, 32.58, 32.63),
        },
        "Mutare Urban": {
            "Rural": (-19.00, -18.92, 32.60, 32.72),
            "Urban": (-18.98, -18.94, 32.63, 32.68),
        },
        "Mutasa": {
            "Rural": (-18.80, -18.40, 32.50, 33.00),
            "Urban": (-18.62, -18.58, 32.70, 32.75),
        },
        "Nyanga": {
            "Rural": (-18.30, -17.80, 32.60, 33.10),
            "Urban": (-18.22, -18.18, 32.72, 32.77),
        },
    },

    # -----------------------------------------------------------------
    # MASHONALAND CENTRAL
    # -----------------------------------------------------------------
    "Mashonaland Central": {
        "Bindura": {
            "Rural": (-17.40, -17.10, 31.20, 31.60),
            "Urban": (-17.32, -17.28, 31.30, 31.35),
        },
        "Centenary": {
            "Rural": (-16.80, -16.40, 31.00, 31.40),
            "Urban": (-16.62, -16.58, 31.10, 31.15),
        },
        "Guruve": {
            "Rural": (-16.60, -16.20, 30.40, 30.80),
            "Urban": (-16.42, -16.38, 30.58, 30.63),
        },
        "Mazowe": {
            "Rural": (-17.60, -17.20, 30.80, 31.30),
            "Urban": (-17.42, -17.38, 31.00, 31.05),
        },
        "Mbire": {
            "Rural": (-16.20, -15.60, 30.20, 31.00),
            "Urban": (-15.92, -15.88, 30.55, 30.60),
        },
        "Mount Darwin": {
            "Rural": (-16.80, -16.40, 31.40, 31.90),
            "Urban": (-16.78, -16.74, 31.58, 31.63),
        },
        "Mvurwi": {
            "Rural": (-17.10, -16.80, 30.70, 31.10),
            "Urban": (-17.02, -16.98, 30.82, 30.87),
        },
        "Rushinga": {
            "Rural": (-16.60, -16.20, 31.80, 32.30),
            "Urban": (-16.42, -16.38, 32.00, 32.05),
        },
        "Shamva": {
            "Rural": (-17.40, -17.00, 31.50, 31.90),
            "Urban": (-17.32, -17.28, 31.58, 31.63),
        },
    },

    # -----------------------------------------------------------------
    # MASHONALAND EAST
    # -----------------------------------------------------------------
    "Mashonaland East": {
        "Chikomba": {
            "Rural": (-19.00, -18.60, 30.80, 31.30),
            "Urban": (-18.82, -18.78, 31.00, 31.05),
        },
        "Chivhu": {
            "Rural": (-19.10, -18.90, 30.80, 31.10),
            "Urban": (-19.02, -18.98, 30.88, 30.93),
        },
        "Goromonzi": {
            "Rural": (-17.90, -17.60, 31.10, 31.50),
            "Urban": (-17.78, -17.74, 31.28, 31.33),
        },
        "Hwedza": {
            "Rural": (-18.80, -18.50, 31.40, 31.80),
            "Urban": (-18.62, -18.58, 31.58, 31.63),
        },
        "Marondera Rural": {
            "Rural": (-18.30, -18.00, 31.30, 31.70),
            "Urban": (-18.22, -18.18, 31.48, 31.53),
        },
        "Marondera Urban": {
            "Rural": (-18.22, -18.15, 31.45, 31.58),
            "Urban": (-18.20, -18.17, 31.48, 31.53),
        },
        "Mudzi": {
            "Rural": (-16.80, -16.40, 32.00, 32.50),
            "Urban": (-16.62, -16.58, 32.20, 32.25),
        },
        "Murehwa": {
            "Rural": (-17.80, -17.40, 31.60, 32.00),
            "Urban": (-17.62, -17.58, 31.78, 31.83),
        },
        "Mutoko": {
            "Rural": (-17.60, -17.20, 32.10, 32.60),
            "Urban": (-17.42, -17.38, 32.22, 32.27),
        },
        "Ruwa": {
            "Rural": (-17.88, -17.80, 31.15, 31.30),
            "Urban": (-17.86, -17.83, 31.18, 31.23),
        },
        "Seke": {
            "Rural": (-18.00, -17.80, 31.00, 31.30),
            "Urban": (-17.92, -17.88, 31.08, 31.13),
        },
        "Uzumba-Maramba-Pfungwe": {
            "Rural": (-17.20, -16.80, 31.80, 32.40),
            "Urban": (-17.02, -16.98, 32.08, 32.13),
        },
    },

    # -----------------------------------------------------------------
    # MASHONALAND WEST
    # -----------------------------------------------------------------
    "Mashonaland West": {
        "Chegutu Rural": {
            "Rural": (-18.20, -17.90, 30.00, 30.40),
            "Urban": (-18.12, -18.08, 30.12, 30.17),
        },
        "Chegutu Urban": {
            "Rural": (-18.15, -18.05, 30.08, 30.22),
            "Urban": (-18.13, -18.10, 30.12, 30.16),
        },
        "Chinhoyi": {
            "Rural": (-17.45, -17.25, 30.10, 30.30),
            "Urban": (-17.38, -17.34, 30.18, 30.22),
        },
        "Hurungwe": {
            "Rural": (-16.60, -16.00, 29.20, 30.00),
            "Urban": (-16.32, -16.28, 29.58, 29.63),
        },
        "Kadoma": {
            "Rural": (-18.40, -18.20, 29.80, 30.10),
            "Urban": (-18.35, -18.32, 29.88, 29.93),
        },
        "Kariba Rural": {
            "Rural": (-16.80, -16.30, 28.50, 29.20),
            "Urban": (-16.55, -16.50, 28.78, 28.83),
        },
        "Kariba Urban": {
            "Rural": (-16.55, -16.48, 28.75, 28.88),
            "Urban": (-16.53, -16.50, 28.78, 28.82),
        },
        "Karoi": {
            "Rural": (-16.80, -16.40, 29.50, 30.00),
            "Urban": (-16.82, -16.78, 29.68, 29.72),
        },
        "Makonde": {
            "Rural": (-17.40, -17.00, 30.00, 30.40),
            "Urban": (-17.22, -17.18, 30.18, 30.23),
        },
        "Mhondoro-Ngezi": {
            "Rural": (-18.30, -18.00, 29.80, 30.30),
            "Urban": (-18.18, -18.14, 30.02, 30.07),
        },
        "Norton": {
            "Rural": (-17.90, -17.75, 30.60, 30.80),
            "Urban": (-17.88, -17.85, 30.68, 30.72),
        },
        "Sanyati": {
            "Rural": (-18.00, -17.60, 29.20, 29.70),
            "Urban": (-17.82, -17.78, 29.38, 29.43),
        },
    },

    # -----------------------------------------------------------------
    # MASVINGO
    # -----------------------------------------------------------------
    "Masvingo": {
        "Bikita": {
            "Rural": (-20.40, -19.90, 31.40, 32.00),
            "Urban": (-20.12, -20.08, 31.68, 31.73),
        },
        "Chiredzi Rural": {
            "Rural": (-21.40, -20.80, 31.40, 32.20),
            "Urban": (-21.08, -21.04, 31.68, 31.73),
        },
        "Chiredzi Town": {
            "Rural": (-21.10, -21.00, 31.60, 31.75),
            "Urban": (-21.07, -21.03, 31.65, 31.70),
        },
        "Chivi": {
            "Rural": (-20.50, -20.00, 30.40, 31.00),
            "Urban": (-20.28, -20.24, 30.68, 30.73),
        },
        "Gutu": {
            "Rural": (-19.80, -19.40, 30.80, 31.40),
            "Urban": (-19.62, -19.58, 31.08, 31.13),
        },
        "Masvingo Rural": {
            "Rural": (-20.20, -19.80, 30.60, 31.10),
            "Urban": (-20.08, -20.04, 30.82, 30.87),
        },
        "Masvingo Urban": {
            "Rural": (-20.10, -20.02, 30.78, 30.92),
            "Urban": (-20.08, -20.04, 30.82, 30.87),
        },
        "Mwenezi": {
            "Rural": (-21.50, -21.00, 30.40, 31.20),
            "Urban": (-21.28, -21.24, 30.78, 30.83),
        },
        "Zaka": {
            "Rural": (-20.50, -20.10, 31.20, 31.70),
            "Urban": (-20.32, -20.28, 31.42, 31.47),
        },
    },

    # -----------------------------------------------------------------
    # MATABELELAND NORTH
    # -----------------------------------------------------------------
    "Matabeleland North": {
        "Binga": {
            "Rural": (-17.80, -17.20, 27.20, 28.20),
            "Urban": (-17.62, -17.58, 27.58, 27.63),
        },
        "Bubi": {
            "Rural": (-19.80, -19.40, 28.40, 29.00),
            "Urban": (-19.62, -19.58, 28.68, 28.73),
        },
        "Hwange Rural": {
            "Rural": (-18.60, -18.00, 26.00, 27.00),
            "Urban": (-18.38, -18.34, 26.48, 26.53),
        },
        "Hwange Urban": {
            "Rural": (-18.40, -18.30, 26.40, 26.60),
            "Urban": (-18.37, -18.34, 26.48, 26.52),
        },
        "Lupane": {
            "Rural": (-18.80, -18.40, 27.80, 28.40),
            "Urban": (-18.92, -18.88, 28.18, 28.23),
        },
        "Nkayi": {
            "Rural": (-19.20, -18.80, 28.60, 29.20),
            "Urban": (-19.02, -18.98, 28.88, 28.93),
        },
        "Tsholotsho": {
            "Rural": (-19.80, -19.40, 27.60, 28.20),
            "Urban": (-19.78, -19.74, 27.78, 27.83),
        },
        "Umguza": {
            "Rural": (-20.00, -19.60, 28.20, 28.80),
            "Urban": (-19.82, -19.78, 28.48, 28.53),
        },
        "Victoria Falls": {
            "Rural": (-18.00, -17.80, 25.70, 26.00),
            "Urban": (-17.95, -17.90, 25.82, 25.87),
        },
    },

    # -----------------------------------------------------------------
    # MATABELELAND SOUTH
    # -----------------------------------------------------------------
    "Matabeleland South": {
        "Beitbridge Rural": {
            "Rural": (-22.40, -21.80, 29.60, 30.40),
            "Urban": (-22.22, -22.18, 30.00, 30.05),
        },
        "Beitbridge Urban": {
            "Rural": (-22.25, -22.15, 29.95, 30.10),
            "Urban": (-22.22, -22.18, 30.00, 30.04),
        },
        "Bulilima": {
            "Rural": (-21.20, -20.60, 28.00, 28.80),
            "Urban": (-20.92, -20.88, 28.38, 28.43),
        },
        "Gwanda Rural": {
            "Rural": (-21.20, -20.80, 29.00, 29.60),
            "Urban": (-21.02, -20.98, 29.28, 29.33),
        },
        "Gwanda Urban": {
            "Rural": (-21.05, -20.95, 29.25, 29.38),
            "Urban": (-21.02, -20.98, 29.28, 29.33),
        },
        "Insiza": {
            "Rural": (-20.60, -20.20, 29.20, 29.80),
            "Urban": (-20.42, -20.38, 29.48, 29.53),
        },
        "Mangwe": {
            "Rural": (-21.20, -20.80, 27.80, 28.40),
            "Urban": (-21.02, -20.98, 28.08, 28.13),
        },
        "Matobo": {
            "Rural": (-20.80, -20.40, 28.40, 29.00),
            "Urban": (-20.62, -20.58, 28.68, 28.73),
        },
        "Plumtree": {
            "Rural": (-20.60, -20.40, 27.60, 28.00),
            "Urban": (-20.50, -20.46, 27.78, 27.83),
        },
        "Umzingwane": {
            "Rural": (-20.50, -20.20, 28.80, 29.20),
            "Urban": (-20.38, -20.34, 28.98, 29.03),
        },
    },

    # -----------------------------------------------------------------
    # MIDLANDS
    # -----------------------------------------------------------------
    "Midlands": {
        "Chirumhanzu": {
            "Rural": (-19.60, -19.20, 30.40, 30.90),
            "Urban": (-19.42, -19.38, 30.62, 30.67),
        },
        "Gokwe Centre": {
            "Rural": (-18.40, -18.00, 28.80, 29.40),
            "Urban": (-18.22, -18.18, 29.08, 29.13),
        },
        "Gokwe North": {
            "Rural": (-18.00, -17.50, 28.40, 29.00),
            "Urban": (-17.78, -17.74, 28.68, 28.73),
        },
        "Gokwe South": {
            "Rural": (-18.60, -18.20, 28.60, 29.20),
            "Urban": (-18.42, -18.38, 28.88, 28.93),
        },
        "Gweru Rural": {
            "Rural": (-19.60, -19.20, 29.60, 30.10),
            "Urban": (-19.48, -19.44, 29.82, 29.87),
        },
        "Gweru Urban": {
            "Rural": (-19.50, -19.40, 29.78, 29.92),
            "Urban": (-19.47, -19.43, 29.82, 29.87),
        },
        "Kwekwe Rural": {
            "Rural": (-19.00, -18.60, 29.60, 30.10),
            "Urban": (-18.92, -18.88, 29.78, 29.83),
        },
        "Kwekwe Urban": {
            "Rural": (-18.95, -18.85, 29.75, 29.90),
            "Urban": (-18.93, -18.90, 29.80, 29.84),
        },
        "Mberengwa": {
            "Rural": (-20.40, -19.90, 29.80, 30.40),
            "Urban": (-20.18, -20.14, 30.08, 30.13),
        },
        "Redcliff": {
            "Rural": (-19.05, -18.95, 29.72, 29.85),
            "Urban": (-19.03, -19.00, 29.78, 29.82),
        },
        "Shurugwi Rural": {
            "Rural": (-19.80, -19.50, 30.00, 30.40),
            "Urban": (-19.68, -19.64, 30.18, 30.23),
        },
        "Shurugwi Urban": {
            "Rural": (-19.70, -19.62, 30.15, 30.28),
            "Urban": (-19.68, -19.65, 30.18, 30.22),
        },
        "Zvishavane Rural": {
            "Rural": (-20.40, -20.00, 30.00, 30.50),
            "Urban": (-20.32, -20.28, 30.02, 30.07),
        },
        "Zvishavane Urban": {
            "Rural": (-20.35, -20.25, 29.98, 30.12),
            "Urban": (-20.33, -20.30, 30.02, 30.06),
        },
    },
}

# ============================================================================
# LATITUDE / LONGITUDE RANGE SUMMARY TABLE (for reference)
# ============================================================================
# Province-level bounding boxes (approximate)
PROVINCE_LAT_LON = {
    "Bulawayo":              {"lat": (-20.20, -20.08), "lon": (28.50, 28.65)},
    "Harare":                {"lat": (-17.90, -17.72), "lon": (30.98, 31.15)},
    "Manicaland":            {"lat": (-20.40, -17.80), "lon": (31.30, 33.10)},
    "Mashonaland Central":   {"lat": (-17.60, -15.60), "lon": (30.20, 32.30)},
    "Mashonaland East":      {"lat": (-19.10, -16.80), "lon": (30.80, 32.60)},
    "Mashonaland West":      {"lat": (-18.40, -16.00), "lon": (28.50, 30.80)},
    "Masvingo":              {"lat": (-21.50, -19.40), "lon": (30.40, 32.20)},
    "Matabeleland North":    {"lat": (-20.00, -17.20), "lon": (25.70, 29.20)},
    "Matabeleland South":    {"lat": (-22.40, -20.20), "lon": (27.60, 30.40)},
    "Midlands":              {"lat": (-20.40, -17.50), "lon": (28.40, 30.90)},
}


# ============================================================================
# STEP 1: COMPUTE SCALED POPULATION PER PROVINCE
# ============================================================================
print("=" * 70)
print("STEP 1: Computing scaled population targets")
print("=" * 70)

province_targets = {}
for prov, owners in PROVINCE_PHONE_OWNERS.items():
    n_scaled = max(1, round(owners / SCALE_DENOMINATOR))
    province_targets[prov] = n_scaled

total_scaled = sum(province_targets.values())
print(f"  Total phone owners (Table 5.1) : {TOTAL_PHONE_OWNERS:,}")
print(f"  Scale denominator              : {SCALE_DENOMINATOR}")
print(f"  Scaled total individuals       : {total_scaled:,}")
print()
for prov, n in province_targets.items():
    print(f"    {prov:<25s} : {n:>5,} individuals")


# ============================================================================
# STEP 2: ASSIGN SEX, DISTRICT, AREA TO EACH INDIVIDUAL
# ============================================================================
print("\n" + "=" * 70)
print("STEP 2: Assigning demographics to individuals")
print("=" * 70)

all_individuals = []
id_counter = 1

for prov, n_people in province_targets.items():
    districts = DISTRICTS[prov]
    district_names = list(districts.keys())
    n_districts = len(district_names)

    # Determine urban share for this province
    urban_share = PROVINCE_URBAN_SHARE[prov]

    # Assign individuals to districts (roughly equal split)
    people_per_district = np.full(n_districts, n_people // n_districts)
    remainder = n_people - people_per_district.sum()
    for i in range(remainder):
        people_per_district[i] += 1

    for d_idx, dist_name in enumerate(district_names):
        n_dist = people_per_district[d_idx]
        available_areas = list(districts[dist_name].keys())

        for _ in range(n_dist):
            pid = f"P{id_counter:07d}"
            id_counter += 1

            # Sex assignment
            sex = "Male" if np.random.random() < SEX_MALE_RATIO else "Female"

            # Area assignment
            if prov in ("Bulawayo", "Harare"):
                area = "Urban"
            elif len(available_areas) == 1:
                area = available_areas[0]
            else:
                area = "Urban" if np.random.random() < urban_share else "Rural"

            # Get lat/lon range for this district+area
            if area in districts[dist_name]:
                bbox = districts[dist_name][area]
            else:
                # Fallback to first available area
                bbox = list(districts[dist_name].values())[0]

            # Home lat/lon (base location for this individual)
            home_lat = np.random.uniform(bbox[0], bbox[1])
            home_lon = np.random.uniform(bbox[2], bbox[3])

            all_individuals.append({
                "ID": pid,
                "Sex": sex,
                "HomeProvince": prov,
                "HomeDistrict": dist_name,
                "HomeArea": area,
                "HomeLat": home_lat,
                "HomeLon": home_lon,
            })

individuals_df = pd.DataFrame(all_individuals)
print(f"  Total individuals created: {len(individuals_df):,}")
print(f"  Sex distribution:")
print(f"    Male   : {(individuals_df['Sex'] == 'Male').sum():,} "
      f"({(individuals_df['Sex'] == 'Male').mean() * 100:.1f}%)")
print(f"    Female : {(individuals_df['Sex'] == 'Female').sum():,} "
      f"({(individuals_df['Sex'] == 'Female').mean() * 100:.1f}%)")
print(f"  Area distribution:")
print(f"    Urban  : {(individuals_df['HomeArea'] == 'Urban').sum():,} "
      f"({(individuals_df['HomeArea'] == 'Urban').mean() * 100:.1f}%)")
print(f"    Rural  : {(individuals_df['HomeArea'] == 'Rural').sum():,} "
      f"({(individuals_df['HomeArea'] == 'Rural').mean() * 100:.1f}%)")


# ============================================================================
# STEP 3: GENERATE DAILY CDR RECORDS (4 TIME SLOTS PER DAY)
# ============================================================================
print("\n" + "=" * 70)
print("STEP 3: Generating CDR records (this may take a few minutes) ...")
print("=" * 70)

dates = pd.date_range(DATE_START, DATE_END, freq="D")
n_days = len(dates)
n_slots = len(TIME_SLOTS)
n_people = len(individuals_df)
total_records = n_people * n_days * n_slots
print(f"  Date range       : {DATE_START} to {DATE_END}")
print(f"  Days             : {n_days}")
print(f"  Time slots/day   : {n_slots}")
print(f"  Total records    : {total_records:,}")

# ---------------------------------------------------------------------------
# Migration model:
#   - Each month, a small fraction of individuals (~3-5%) may relocate to a
#     different province/district. This simulates internal migration.
#   - At each time slot, there is a small probability (~2%) of a short-range
#     movement (visiting a neighbouring location within the same province).
#   - The person's lat/lon is jittered around their current base location.
# ---------------------------------------------------------------------------

MONTHLY_MIGRATION_PROB = 0.04   # 4% chance of relocating each month
DAILY_TRAVEL_PROB      = 0.02   # 2% chance of being away from home at any slot
LAT_LON_JITTER         = 0.005  # Small random jitter on coordinates

# Pre-compute all province/district/area combinations for migration targets
all_locations = []
for prov, dists in DISTRICTS.items():
    for dist, areas in dists.items():
        for area, bbox in areas.items():
            all_locations.append((prov, dist, area, bbox))

# Build individual state arrays for vectorised generation
print("  Preparing individual state arrays ...")
ids       = individuals_df["ID"].values
sexes     = individuals_df["Sex"].values
cur_prov  = individuals_df["HomeProvince"].values.copy()
cur_dist  = individuals_df["HomeDistrict"].values.copy()
cur_area  = individuals_df["HomeArea"].values.copy()
cur_lat   = individuals_df["HomeLat"].values.copy()
cur_lon   = individuals_df["HomeLon"].values.copy()

# Store all records in lists for speed
rec_id, rec_sex, rec_prov, rec_dist, rec_area = [], [], [], [], []
rec_date, rec_time, rec_lat, rec_lon = [], [], [], []

current_month = None
print("  Generating records day by day ...")

for day_idx, date in enumerate(dates):
    if day_idx % 30 == 0:
        print(f"    Processing {date.strftime('%Y-%m-%d')} ... ({day_idx}/{n_days} days)")

    # Monthly migration check (at start of each new month)
    month_key = (date.year, date.month)
    if month_key != current_month:
        current_month = month_key
        # Determine who migrates this month
        migrate_mask = np.random.random(n_people) < MONTHLY_MIGRATION_PROB
        n_migrating = migrate_mask.sum()
        if n_migrating > 0:
            # Pick random new locations for migrants
            new_loc_indices = np.random.randint(0, len(all_locations), size=n_migrating)
            for i, person_idx in enumerate(np.where(migrate_mask)[0]):
                new_prov, new_dist, new_area, new_bbox = all_locations[new_loc_indices[i]]
                cur_prov[person_idx] = new_prov
                cur_dist[person_idx] = new_dist
                cur_area[person_idx] = new_area
                cur_lat[person_idx]  = np.random.uniform(new_bbox[0], new_bbox[1])
                cur_lon[person_idx]  = np.random.uniform(new_bbox[2], new_bbox[3])

    date_str = date.strftime("%Y-%m-%d")

    for time_slot in TIME_SLOTS:
        # Small jitter on lat/lon for each observation
        jitter_lat = np.random.normal(0, LAT_LON_JITTER, n_people)
        jitter_lon = np.random.normal(0, LAT_LON_JITTER, n_people)

        obs_lat = np.round(cur_lat + jitter_lat, 6)
        obs_lon = np.round(cur_lon + jitter_lon, 6)

        # Short-range travel: some people temporarily appear in a different
        # district within the same province
        travel_mask = np.random.random(n_people) < DAILY_TRAVEL_PROB
        obs_prov = cur_prov.copy()
        obs_dist = cur_dist.copy()
        obs_area = cur_area.copy()

        if travel_mask.sum() > 0:
            for person_idx in np.where(travel_mask)[0]:
                home_prov = cur_prov[person_idx]
                prov_dists = DISTRICTS[home_prov]
                dist_names = list(prov_dists.keys())
                rand_dist = dist_names[np.random.randint(len(dist_names))]
                rand_areas = list(prov_dists[rand_dist].keys())
                rand_area = rand_areas[np.random.randint(len(rand_areas))]
                rand_bbox = prov_dists[rand_dist][rand_area]
                obs_prov[person_idx] = home_prov
                obs_dist[person_idx] = rand_dist
                obs_area[person_idx] = rand_area
                obs_lat[person_idx] = round(np.random.uniform(rand_bbox[0], rand_bbox[1]), 6)
                obs_lon[person_idx] = round(np.random.uniform(rand_bbox[2], rand_bbox[3]), 6)

        # Append records
        rec_id.extend(ids)
        rec_sex.extend(sexes)
        rec_prov.extend(obs_prov)
        rec_dist.extend(obs_dist)
        rec_area.extend(obs_area)
        rec_date.extend([date_str] * n_people)
        rec_time.extend([time_slot] * n_people)
        rec_lat.extend(obs_lat)
        rec_lon.extend(obs_lon)

print(f"  Total records generated: {len(rec_id):,}")


# ============================================================================
# STEP 4: BUILD AND SAVE THE DATAFRAME
# ============================================================================
print("\n" + "=" * 70)
print("STEP 4: Building DataFrame and saving to CSV ...")
print("=" * 70)

cdr_df = pd.DataFrame({
    "ID":        rec_id,
    "Sex":       rec_sex,
    "Province":  rec_prov,
    "District":  rec_dist,
    "Area":      rec_area,
    "Date":      rec_date,
    "Time":      rec_time,
    "Latitude":  rec_lat,
    "Longitude": rec_lon,
})

# Sort by Date, Time, ID for clean ordering
cdr_df.sort_values(["Date", "Time", "ID"], inplace=True)
cdr_df.reset_index(drop=True, inplace=True)

print(f"  Shape: {cdr_df.shape}")
print(f"  Saving to: {OUTPUT_FILE}")
cdr_df.to_csv(OUTPUT_FILE, index=False)
print(f"  File saved successfully.")


# ============================================================================
# STEP 5: VALIDATION — COMPARE GENERATED DATA TO TABLE 5.1
# ============================================================================
print("\n" + "=" * 70)
print("STEP 5: Validation against Table 5.1")
print("=" * 70)

unique_people = cdr_df.drop_duplicates("ID")

# 5a. Province distribution
print("\n  5a. Province distribution:")
print(f"  {'Province':<25s} {'Generated':>10s} {'Target':>10s} {'Table5.1':>12s}")
print("  " + "-" * 60)
for prov in sorted(PROVINCE_PHONE_OWNERS.keys()):
    gen_n = (unique_people["Province"] == prov).sum()
    tgt_n = province_targets[prov]
    orig  = PROVINCE_PHONE_OWNERS[prov]
    print(f"  {prov:<25s} {gen_n:>10,} {tgt_n:>10,} {orig:>12,}")

# 5b. Sex distribution
print("\n  5b. Sex distribution:")
sex_counts = unique_people["Sex"].value_counts()
for s in ["Male", "Female"]:
    pct = sex_counts[s] / len(unique_people) * 100
    print(f"    {s:<10s}: {sex_counts[s]:>6,} ({pct:.1f}%)")
print(f"    Target  : Male 45.3%, Female 54.7%")

# 5c. Area distribution
print("\n  5c. Area distribution:")
area_counts = unique_people["Area"].value_counts()
for a in ["Urban", "Rural"]:
    if a in area_counts:
        pct = area_counts[a] / len(unique_people) * 100
        print(f"    {a:<10s}: {area_counts[a]:>6,} ({pct:.1f}%)")
print(f"    Target  : Urban 38.5%, Rural 61.5%")

# 5d. Harare and Bulawayo are purely urban
print("\n  5d. Harare/Bulawayo urban check:")
for prov in ["Harare", "Bulawayo"]:
    sub = unique_people[unique_people["Province"] == prov]
    rural_n = (sub["Area"] == "Rural").sum()
    print(f"    {prov}: Rural count = {rural_n} (should be 0)")

# 5e. Lat/Lon ranges
print("\n  5e. Lat/Lon ranges by province:")
print(f"  {'Province':<25s} {'Lat min':>10s} {'Lat max':>10s} {'Lon min':>10s} {'Lon max':>10s}")
print("  " + "-" * 60)
for prov in sorted(PROVINCE_LAT_LON.keys()):
    sub = cdr_df[cdr_df["Province"] == prov]
    if len(sub) > 0:
        print(f"  {prov:<25s} {sub['Latitude'].min():>10.4f} {sub['Latitude'].max():>10.4f} "
              f"{sub['Longitude'].min():>10.4f} {sub['Longitude'].max():>10.4f}")

# Save lat/lon reference table
print("\n  Saving lat/lon reference table ...")
latlon_rows = []
for prov, dists in DISTRICTS.items():
    for dist, areas in dists.items():
        for area, bbox in areas.items():
            latlon_rows.append({
                "Province": prov,
                "District": dist,
                "Area": area,
                "Lat_Min": bbox[0],
                "Lat_Max": bbox[1],
                "Lon_Min": bbox[2],
                "Lon_Max": bbox[3],
            })
latlon_df = pd.DataFrame(latlon_rows)
latlon_path = os.path.join(BASE_DIR, "output", "tables", "T00_latlon_reference.xlsx")
os.makedirs(os.path.join(BASE_DIR, "output", "tables"), exist_ok=True)
latlon_df.to_excel(latlon_path, index=False)
print(f"  Saved: {latlon_path}")

print("\n" + "=" * 70)
print("SYNTHETIC DATA GENERATION COMPLETE")
print("=" * 70)
print(f"  Output file     : {OUTPUT_FILE}")
print(f"  Total records   : {len(cdr_df):,}")
print(f"  Unique IDs      : {cdr_df['ID'].nunique():,}")
print(f"  Columns         : {list(cdr_df.columns)}")
print(f"  Date range      : {cdr_df['Date'].min()} to {cdr_df['Date'].max()}")
print()
print("  Sample rows:")
print(cdr_df.head(10).to_string(index=False))