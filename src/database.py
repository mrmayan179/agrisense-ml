"""Local SQLite database setup, authentication (PBKDF2-SHA256), and prediction history."""

import hashlib
import hmac
import json
import secrets
import sqlite3
from pathlib import Path

from src.data_loader import PROJECT_ROOT

DB_PATH = PROJECT_ROOT / "database" / "agrisense_ml.db"

BARIND_PRESETS = [
    {
        "name": "Godagari Irrigated Boro Cropland",
        "crop_context": "High Barind Rabi Boro Paddy — requires FAO-56 irrigation scheduling (~1,245 mm/ha peak season).",
        "features": {
            "Blue_B02": 0.1580, "Green_B03": 0.1896, "Red_B04": 0.1816, "NIR_B08": 0.3236, "SWIR1_B11": 0.2604,
            "NDVI_Rabi": 0.2524, "NDWI_McFeeters": -0.2437, "NDMI_Moisture": 0.1265, "EVI_Rabi": 0.2521,
            "Delta_NDVI_Kharif_Rabi": 0.0885, "NDVI_Seasonal_Min": 0.1243, "NDVI_Seasonal_Max": 0.5594,
            "NDVI_Seasonal_Amplitude": 0.4344, "NDMI_Seasonal_Mean": 0.0811, "EVI_Temporal_Change": 0.1174,
            "NDBI_Rabi": -0.1265, "BSI_Rabi": -0.0536, "MNDWI_Rabi": -0.1896,
            "NDVI_Seasonal_Std": 0.1492, "NDWI_Seasonal_Max": -0.1665, "NDMI_Seasonal_Min": -0.1039,
        },
    },
    {
        "name": "Barind Mango Orchard / Tree Cover",
        "crop_context": "Perennial Tree Canopy — deep roots reduce irrigation extraction compared to Boro rice.",
        "features": {
            "Blue_B02": 0.1439, "Green_B03": 0.1682, "Red_B04": 0.1588, "NIR_B08": 0.3212, "SWIR1_B11": 0.2761,
            "NDVI_Rabi": 0.3304, "NDWI_McFeeters": -0.3107, "NDMI_Moisture": 0.0713, "EVI_Rabi": 0.3284,
            "Delta_NDVI_Kharif_Rabi": 0.0936, "NDVI_Seasonal_Min": 0.2541, "NDVI_Seasonal_Max": 0.5160,
            "NDVI_Seasonal_Amplitude": 0.2415, "NDMI_Seasonal_Mean": 0.1059, "EVI_Temporal_Change": 0.1465,
            "NDBI_Rabi": -0.0713, "BSI_Rabi": -0.0295, "MNDWI_Rabi": -0.2407,
            "NDVI_Seasonal_Std": 0.0666, "NDWI_Seasonal_Max": -0.2397, "NDMI_Seasonal_Min": -0.0006,
        },
    },
    {
        "name": "Padma / Beel Surface Water Body",
        "crop_context": "Permanent Surface Water — critical monsoon recharge & surface irrigation buffer.",
        "features": {
            "Blue_B02": 0.2398, "Green_B03": 0.2798, "Red_B04": 0.3006, "NIR_B08": 0.3654, "SWIR1_B11": 0.4280,
            "NDVI_Rabi": 0.0485, "NDWI_McFeeters": -0.0882, "NDMI_Moisture": -0.0872, "EVI_Rabi": 0.0634,
            "Delta_NDVI_Kharif_Rabi": -0.1671, "NDVI_Seasonal_Min": -0.1350, "NDVI_Seasonal_Max": 0.0721,
            "NDVI_Seasonal_Amplitude": 0.2094, "NDMI_Seasonal_Mean": -0.0008, "EVI_Temporal_Change": -0.1744,
            "NDBI_Rabi": 0.0872, "BSI_Rabi": 0.0950, "MNDWI_Rabi": -0.1862,
            "NDVI_Seasonal_Std": 0.0638, "NDWI_Seasonal_Max": 0.1192, "NDMI_Seasonal_Min": -0.1206,
        },
    },
    {
        "name": "Rural Homestead / Built-Up Settlement",
        "crop_context": "Non-agricultural Built-Up / Dry Bare Soil — excluded from field irrigation budgeting.",
        "features": {
            "Blue_B02": 0.1773, "Green_B03": 0.2022, "Red_B04": 0.2138, "NIR_B08": 0.2990, "SWIR1_B11": 0.3201,
            "NDVI_Rabi": 0.1620, "NDWI_McFeeters": -0.1935, "NDMI_Moisture": -0.0342, "EVI_Rabi": 0.1681,
            "Delta_NDVI_Kharif_Rabi": 0.0605, "NDVI_Seasonal_Min": 0.1179, "NDVI_Seasonal_Max": 0.2482,
            "NDVI_Seasonal_Amplitude": 0.1290, "NDMI_Seasonal_Mean": -0.0090, "EVI_Temporal_Change": 0.0876,
            "NDBI_Rabi": 0.0342, "BSI_Rabi": 0.0546, "MNDWI_Rabi": -0.2295,
            "NDVI_Seasonal_Std": 0.0379, "NDWI_Seasonal_Max": -0.1580, "NDMI_Seasonal_Min": -0.0671,
        },
    },
]


def _get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _hash_password(password: str, salt: str | None = None) -> str:
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000).hex()
    return f"{salt}${digest}"


def _verify_password(password: str, stored_hash: str) -> bool:
    if "$" not in stored_hash:
        return False
    salt, _ = stored_hash.split("$", 1)
    candidate = _hash_password(password, salt)
    return hmac.compare_digest(candidate, stored_hash)


def init_db() -> None:
    """Create SQLite tables and seed demo user + Barind field presets."""
    with _get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                role TEXT NOT NULL DEFAULT 'Farmer',
                password_hash TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                preset_name TEXT,
                predicted_class TEXT NOT NULL,
                confidence_pct REAL NOT NULL,
                probabilities_json TEXT NOT NULL,
                inputs_json TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id)
            );

            CREATE TABLE IF NOT EXISTS field_presets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                crop_context TEXT NOT NULL,
                features_json TEXT NOT NULL
            );
            """
        )

        # Seed or refresh default presets
        for preset in BARIND_PRESETS:
            conn.execute(
                "INSERT OR REPLACE INTO field_presets (name, crop_context, features_json) VALUES (?, ?, ?)",
                (preset["name"], preset["crop_context"], json.dumps(preset["features"])),
            )

        # Seed a ready-to-use demo account for quick class presentation login
        demo_email = "demo@agrisense.local"
        existing = conn.execute("SELECT id FROM users WHERE email = ?", (demo_email,)).fetchone()
        if not existing:
            conn.execute(
                "INSERT INTO users (full_name, email, role, password_hash) VALUES (?, ?, ?, ?)",
                ("Demo Agronomist (DIU)", demo_email, "Agronomist", _hash_password("demo1234")),
            )


def register_user(full_name: str, email: str, password: str, role: str = "Farmer") -> tuple[bool, str]:
    """Register a new user into local SQLite database."""
    clean_email = email.strip().lower()
    if not full_name.strip() or not clean_email or len(password) < 4:
        return False, "Please enter full name, valid email, and password (at least 4 characters)."

    init_db()
    try:
        with _get_conn() as conn:
            conn.execute(
                "INSERT INTO users (full_name, email, role, password_hash) VALUES (?, ?, ?, ?)",
                (full_name.strip(), clean_email, role, _hash_password(password)),
            )
        return True, "Account created successfully. You can now sign in."
    except sqlite3.IntegrityError:
        return False, "An account with this email already exists."


def authenticate_user(email: str, password: str) -> dict | None:
    """Validate email/password against local SQLite users table."""
    init_db()
    clean_email = email.strip().lower()
    with _get_conn() as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (clean_email,)).fetchone()
    if not row or not _verify_password(password, row["password_hash"]):
        return None
    return {
        "id": row["id"],
        "full_name": row["full_name"],
        "email": row["email"],
        "role": row["role"],
        "created_at": row["created_at"],
    }


def get_presets() -> list[dict]:
    """Fetch stored Barind Tract presets from SQLite."""
    init_db()
    with _get_conn() as conn:
        rows = conn.execute("SELECT name, crop_context, features_json FROM field_presets ORDER BY id").fetchall()
    return [
        {
            "name": r["name"],
            "crop_context": r["crop_context"],
            "features": json.loads(r["features_json"]),
        }
        for r in rows
    ]


def save_prediction_log(
    user_id: int,
    preset_name: str,
    predicted_class: str,
    confidence_pct: float,
    probabilities: dict,
    inputs: dict,
) -> None:
    """Persist a user's live prediction result to SQLite."""
    init_db()
    with _get_conn() as conn:
        conn.execute(
            """
            INSERT INTO prediction_logs
            (user_id, preset_name, predicted_class, confidence_pct, probabilities_json, inputs_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                preset_name,
                predicted_class,
                round(float(confidence_pct), 2),
                json.dumps(probabilities),
                json.dumps(inputs),
            ),
        )


def get_user_history(user_id: int, limit: int = 25) -> list[dict]:
    """Return recent saved predictions for the logged-in user."""
    init_db()
    with _get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, preset_name, predicted_class, confidence_pct, probabilities_json, created_at
            FROM prediction_logs
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()
    return [
        {
            "ID": r["id"],
            "Scenario": r["preset_name"],
            "Predicted Class": r["predicted_class"],
            "Confidence (%)": r["confidence_pct"],
            "Timestamp": r["created_at"],
        }
        for r in rows
    ]


def delete_prediction_log(user_id: int, log_id: int) -> bool:
    """Delete a single prediction log owned by user_id."""
    init_db()
    with _get_conn() as conn:
        cur = conn.execute("DELETE FROM prediction_logs WHERE id = ? AND user_id = ?", (int(log_id), int(user_id)))
    return cur.rowcount > 0


def clear_user_history(user_id: int) -> int:
    """Delete all prediction logs for user_id and return deleted count."""
    init_db()
    with _get_conn() as conn:
        cur = conn.execute("DELETE FROM prediction_logs WHERE user_id = ?", (int(user_id),))
    return int(cur.rowcount)
