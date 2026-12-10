"""Agronomic physics helpers and Barind FAO-56 irrigation impact calculator."""

import pandas as pd

# Verified seasonal net irrigation depths (mm/ha) from High Barind Tract FAO-56 hydrology modeling:
# - Boro Rice monoculture: 1,244.8 mm/ha
# - Climate-smart diversified rotation (Wheat -> Aus -> Aman): 726.5 mm/ha (41.6% savings)
BORO_NET_IRRIGATION_MM = 1244.8
DIVERSIFIED_NET_IRRIGATION_MM = 726.5

# Verified Godagari Upazila (Rajshahi, AEZ-26) crop-wise Net IWR & BARC suitability metrics
GODAGARI_CROP_PROFILES = [
    {"crop": "Aman Rice", "net_iwr_mm": 106.7, "suitability_pct": 78.92, "suitability_class": "S1 (Highly Suitable)"},
    {"crop": "Maize", "net_iwr_mm": 475.8, "suitability_pct": 73.44, "suitability_class": "S2 (Suitable)"},
    {"crop": "Wheat", "net_iwr_mm": 280.4, "suitability_pct": 57.41, "suitability_class": "S3 (Moderately Suitable)"},
    {"crop": "Aus Rice", "net_iwr_mm": 274.7, "suitability_pct": 40.98, "suitability_class": "S4 (Marginally Suitable)"},
    {"crop": "Boro Rice", "net_iwr_mm": 568.0, "suitability_pct": 40.51, "suitability_class": "S4 (Marginally Suitable)"},
]


def derive_indices_from_bands(
    b2: float,
    b3: float,
    b4: float,
    b8: float,
    b11: float,
) -> dict[str, float]:
    """Compute concurrent Sentinel-2 spectral and moisture indices from raw reflectance bands."""
    eps = 1e-7
    ndvi = (b8 - b4) / (b8 + b4 + eps)
    ndwi = (b3 - b8) / (b3 + b8 + eps)
    ndmi = (b8 - b11) / (b8 + b11 + eps)
    evi_denom = b8 + 6.0 * b4 - 7.5 * b2 + 1.0
    evi = max(-1.0, min(1.5, 2.5 * (b8 - b4) / evi_denom)) if evi_denom > 0.05 else 0.0
    ndbi = (b11 - b8) / (b11 + b8 + eps)
    bsi = ((b11 + b4) - (b8 + b2)) / ((b11 + b4) + (b8 + b2) + eps)
    mndwi = (b3 - b11) / (b3 + b11 + eps)

    return {
        "NDVI_Rabi": round(float(ndvi), 4),
        "NDWI_McFeeters": round(float(ndwi), 4),
        "NDMI_Moisture": round(float(ndmi), 4),
        "EVI_Rabi": round(float(evi), 4),
        "NDBI_Rabi": round(float(ndbi), 4),
        "BSI_Rabi": round(float(bsi), 4),
        "MNDWI_Rabi": round(float(mndwi), 4),
    }


def compute_irrigation_impact(
    predicted_class: str,
    area_ha: float,
    cropping_system: str = "Boro Rice Monoculture",
) -> dict:
    """Estimate FAO-56 irrigation volume and Barind groundwater savings for a field plot."""
    safe_area = max(0.0, float(area_ha))

    if predicted_class != "Cropland":
        notes = {
            "Tree_Cover": "Perennial orchard canopy detected; avoid flood irrigation and schedule supplemental watering only during prolonged dry spells.",
            "Permanent_Water": "Surface water reserve detected; prioritize conjunctive rainwater storage to recharge local aquifers.",
            "Built_Up": "Non-agricultural built-up surface detected; zero agricultural irrigation allocation required.",
        }
        return {
            "is_cropland": False,
            "irrigation_mm_per_ha": 0.0,
            "total_water_m3": 0.0,
            "potential_savings_m3": 0.0,
            "savings_pct": 0.0,
            "recommendation": notes.get(predicted_class, "No crop irrigation allocation needed."),
        }

    # 1 mm water depth over 1 hectare = 10 cubic meters (m^3)
    boro_m3 = safe_area * BORO_NET_IRRIGATION_MM * 10.0
    diversified_m3 = safe_area * DIVERSIFIED_NET_IRRIGATION_MM * 10.0
    savings_m3 = boro_m3 - diversified_m3
    savings_pct = (savings_m3 / boro_m3) * 100.0 if boro_m3 > 0 else 0.0

    if cropping_system == "Boro Rice Monoculture":
        return {
            "is_cropland": True,
            "irrigation_mm_per_ha": BORO_NET_IRRIGATION_MM,
            "total_water_m3": round(boro_m3, 1),
            "potential_savings_m3": round(savings_m3, 1),
            "savings_pct": round(savings_pct, 1),
            "recommendation": (
                f"High groundwater demand ({boro_m3:,.0f} m3/season). Switching this {safe_area:.1f} ha plot to "
                f"Wheat -> Aus -> Aman saves {savings_m3:,.0f} m3 ({savings_pct:.1f}% groundwater reduction)."
            ),
        }

    return {
        "is_cropland": True,
        "irrigation_mm_per_ha": DIVERSIFIED_NET_IRRIGATION_MM,
        "total_water_m3": round(diversified_m3, 1),
        "potential_savings_m3": round(savings_m3, 1),
        "savings_pct": round(savings_pct, 1),
        "recommendation": (
            f"Sustainable Water-Saving Mode: uses {diversified_m3:,.0f} m3/season across {safe_area:.1f} ha, "
            f"conserving {savings_m3:,.0f} m3 ({savings_pct:.1f}%) compared to Boro rice monoculture."
        ),
    }


def simulate_godagari_crops(area_ha: float, cost_per_m3_bdt: float = 3.5) -> pd.DataFrame:
    """Compare Net IWR volume, pumping cost, and BARC suitability across 5 Godagari crops."""
    safe_area = max(0.1, float(area_ha))
    boro_m3 = safe_area * 568.0 * 10.0
    rows = []
    for item in GODAGARI_CROP_PROFILES:
        water_m3 = safe_area * item["net_iwr_mm"] * 10.0
        cost_bdt = water_m3 * float(cost_per_m3_bdt)
        saved_vs_boro_pct = ((boro_m3 - water_m3) / boro_m3) * 100.0 if boro_m3 > 0 else 0.0
        rows.append({
            "Crop": item["crop"],
            "Net IWR (mm/ha)": item["net_iwr_mm"],
            "Water Volume (m3)": round(water_m3, 0),
            "Est. Pump Cost (BDT)": round(cost_bdt, 0),
            "Water Saved vs Boro (%)": round(saved_vs_boro_pct, 1),
            "BARC Suitability (%)": item["suitability_pct"],
            "BARC Class": item["suitability_class"],
        })
    return pd.DataFrame(rows)
