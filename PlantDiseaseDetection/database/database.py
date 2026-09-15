"""SQLite storage for disease information and prediction history."""
from __future__ import annotations

import sqlite3
from datetime import datetime

from utils.helper import DATABASE_PATH, display_name, label_parts


def _connection() -> sqlite3.Connection:
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database(labels: list[str] | None = None) -> None:
    with _connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS disease_information (
                disease TEXT PRIMARY KEY,
                symptoms TEXT NOT NULL,
                treatment TEXT NOT NULL,
                prevention TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_name TEXT NOT NULL,
                disease TEXT NOT NULL,
                confidence REAL NOT NULL,
                prediction_date TEXT NOT NULL
            );
            """
        )
        for label in labels or []:
            _insert_default_advice(conn, label)


def _insert_default_advice(conn: sqlite3.Connection, label: str) -> None:
    plant, condition = label_parts(label)
    healthy = "healthy" in condition.lower()
    if healthy:
        symptoms = f"No disease symptoms identified; the {plant} leaf resembles a healthy sample."
        treatment = "No disease treatment is indicated. Continue regular crop monitoring."
        prevention = "Use clean planting material, provide balanced nutrition, and inspect leaves weekly."
    else:
        symptoms = f"The model detected a pattern consistent with {condition} on {plant}."
        treatment = (
            "Remove heavily affected leaves, improve airflow, and consult a local agricultural expert "
            "for an approved treatment suitable for this crop and disease."
        )
        prevention = (
            "Avoid overhead watering, sanitize tools, rotate crops where appropriate, and use disease-free seed or seedlings."
        )
    conn.execute(
        """INSERT OR IGNORE INTO disease_information (disease, symptoms, treatment, prevention)
           VALUES (?, ?, ?, ?)""",
        (label, symptoms, treatment, prevention),
    )


def get_disease_information(label: str) -> dict[str, str]:
    initialize_database([label])
    with _connection() as conn:
        row = conn.execute("SELECT * FROM disease_information WHERE disease = ?", (label,)).fetchone()
    return dict(row) if row else {"disease": label, "symptoms": "No information available.", "treatment": "Consult an expert.", "prevention": "Monitor the crop."}


def save_prediction(image_name: str, label: str, confidence: float) -> None:
    initialize_database([label])
    with _connection() as conn:
        conn.execute(
            "INSERT INTO prediction_history (image_name, disease, confidence, prediction_date) VALUES (?, ?, ?, ?)",
            (image_name, label, confidence, datetime.now().isoformat(timespec="seconds")),
        )


def get_history(limit: int = 100) -> list[dict[str, object]]:
    initialize_database()
    with _connection() as conn:
        rows = conn.execute(
            "SELECT id, image_name, disease, confidence, prediction_date FROM prediction_history ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]
