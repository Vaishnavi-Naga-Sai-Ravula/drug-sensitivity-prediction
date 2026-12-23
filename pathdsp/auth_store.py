"""Always-online SQLite database for Biovyra member accounts and persistent analysis history."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import hmac
import json
from pathlib import Path
import re
import secrets
import sqlite3
from typing import Any, Iterator

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = ROOT / "app_data" / "biovyra_studio.db"
GUEST_EMAIL = "guest@biovyra.research"

EMAIL_RE = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
MEMBER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,39}$")

PRIMARY_ROLES: tuple[str, ...] = (
    "Oncology Researcher",
    "Clinician / Reference User",
    "Bioinformatics Scientist",
    "Data Scientist / ML Engineer",
    "Student / Research Scholar",
    "Reviewer / Evaluator",
    "General User / Other",
)


def is_valid_email(value: str) -> bool:
    """Accept any standard personal, academic, institutional, or lab email format."""
    cleaned = str(value or "").strip()
    if not cleaned or " " in cleaned or len(cleaned) > 254:
        return False
    return bool(EMAIL_RE.match(cleaned))


def is_valid_member_id(value: str) -> bool:
    """Accept alphanumeric Member IDs (e.g. BV-1001 or custom 3-40 char IDs without @)."""
    cleaned = str(value or "").strip()
    if not cleaned or "@" in cleaned:
        return False
    return bool(MEMBER_ID_RE.match(cleaned))


def validate_passkey(passkey: str) -> list[str]:
    """Return a list of unmet passkey complexity rules (empty list means valid)."""
    pw = str(passkey or "")
    missing: list[str] = []
    if len(pw) < 6:
        missing.append("at least 6 characters")
    if not any(ch.isupper() for ch in pw):
        missing.append("1 uppercase letter (A-Z)")
    if not any(ch.islower() for ch in pw):
        missing.append("1 lowercase letter (a-z)")
    if not any(ch.isdigit() for ch in pw):
        missing.append("1 number (0-9)")
    if not any(not ch.isalnum() and not ch.isspace() for ch in pw):
        missing.append("1 special character (e.g., @, #, $, !, %, &)")
    return missing


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def _connect(db_path: Path | str = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> Path:
    path = Path(db_path)
    with _connect(path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                member_id TEXT UNIQUE,
                email TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'Oncology Researcher',
                password_salt TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                last_login_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS analysis_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_email TEXT NOT NULL,
                analysis_type TEXT NOT NULL,
                dataset TEXT NOT NULL DEFAULT 'GDSC',
                target_label TEXT NOT NULL,
                details TEXT NOT NULL DEFAULT '',
                key_score REAL,
                predicted_ic50_uM REAL,
                uncertainty_interval TEXT NOT NULL DEFAULT '',
                mc_stability TEXT NOT NULL DEFAULT '',
                sensitivity_band TEXT NOT NULL DEFAULT '',
                payload_json TEXT NOT NULL DEFAULT '{}',
                created_at_utc TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_history_user_time
            ON analysis_history (user_email, created_at_utc DESC);
            """
        )
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(users)").fetchall()}
        if "member_id" not in cols:
            conn.execute("ALTER TABLE users ADD COLUMN member_id TEXT;")
        missing_rows = conn.execute("SELECT id FROM users WHERE member_id IS NULL OR TRIM(member_id) = ''").fetchall()
        for row in missing_rows:
            conn.execute("UPDATE users SET member_id = ? WHERE id = ?", (f"BV-{1000 + int(row['id'])}", row["id"]))
        conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_users_member_id ON users (LOWER(member_id));")
    return path


def _hash_password(password: str, salt: str) -> str:
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return digest.hex()


def db_health_status(db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Live database readiness check (always connected via embedded SQLite WAL)."""
    try:
        path = init_db(db_path)
        with _connect(path) as conn:
            user_count = int(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])
            record_count = int(conn.execute("SELECT COUNT(*) FROM analysis_history").fetchone()[0])
        return {
            "connected": True,
            "engine": f"SQLite {sqlite3.sqlite_version} (WAL)",
            "users": user_count,
            "records": record_count,
            "path": path.name,
        }
    except sqlite3.Error as exc:
        return {"connected": False, "engine": "SQLite", "users": 0, "records": 0, "error": str(exc)}


def create_account(
    full_name: str,
    email: str,
    password: str,
    role: str = "Oncology Researcher",
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, str]:
    clean_name = str(full_name or "").strip()
    clean_email = str(email or "").strip().lower()
    clean_role = str(role or "Oncology Researcher").strip() or "Oncology Researcher"
    if len(clean_name) < 2:
        raise ValueError("Please enter your Member Name (at least 2 characters).")
    if not is_valid_email(clean_email):
        raise ValueError("Please enter a valid email address (personal, academic, or lab email).")
    missing_rules = validate_passkey(password)
    if missing_rules:
        raise ValueError("Passkey must contain " + ", ".join(missing_rules) + ".")
    init_db(db_path)
    salt = secrets.token_hex(16)
    pw_hash = _hash_password(password, salt)
    now = _utc_now()
    try:
        with _connect(db_path) as conn:
            cur = conn.execute(
                """
                INSERT INTO users (email, full_name, role, password_salt, password_hash, created_at_utc, last_login_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (clean_email, clean_name, clean_role, salt, pw_hash, now, now),
            )
            member_id = f"BV-{1000 + int(cur.lastrowid)}"
            conn.execute("UPDATE users SET member_id = ? WHERE id = ?", (member_id, cur.lastrowid))
    except sqlite3.IntegrityError as exc:
        raise ValueError("An account with this email already exists. Please sign in instead.") from exc
    return {
        "email": clean_email,
        "member_id": member_id,
        "full_name": clean_name,
        "role": clean_role,
        "created_at_utc": now,
    }


def authenticate_user(
    identifier: str,
    password: str,
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, str]:
    clean_id = str(identifier or "").strip()
    if not clean_id or not password:
        raise ValueError("Enter both your registered email or Member ID and your Access Passkey.")
    if "@" in clean_id:
        if not is_valid_email(clean_id):
            raise ValueError("Please enter a valid registered email address or Member ID.")
    elif not is_valid_member_id(clean_id):
        raise ValueError("Please enter a valid registered email address or Member ID.")
    lookup = clean_id.lower()
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE LOWER(email) = ? OR LOWER(member_id) = ?",
            (lookup, lookup),
        ).fetchone()
        if row is None:
            raise ValueError("No member profile found for that email or Member ID. Register Lab Profile first.")
        expected = _hash_password(password, row["password_salt"])
        if not hmac.compare_digest(expected, row["password_hash"]):
            raise ValueError("Incorrect Access Passkey. Please try again.")
        now = _utc_now()
        conn.execute("UPDATE users SET last_login_utc = ? WHERE id = ?", (now, row["id"]))
    return {
        "email": row["email"],
        "member_id": row["member_id"] or f"BV-{1000 + int(row['id'])}",
        "full_name": row["full_name"],
        "role": row["role"],
        "last_login_utc": now,
    }


def save_analysis_record(
    user_email: str,
    analysis_type: str,
    target_label: str,
    *,
    dataset: str = "GDSC",
    details: str = "",
    key_score: float | None = None,
    predicted_ic50_uM: float | None = None,
    uncertainty_interval: str = "",
    mc_stability: str = "",
    sensitivity_band: str = "",
    payload: dict[str, Any] | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    init_db(db_path)
    email = str(user_email or GUEST_EMAIL).strip().lower() or GUEST_EMAIL
    score_val = None if key_score is None or pd.isna(key_score) else float(key_score)
    ic50_val = None if predicted_ic50_uM is None or pd.isna(predicted_ic50_uM) else float(predicted_ic50_uM)
    now = _utc_now()
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO analysis_history (
                user_email, analysis_type, dataset, target_label, details,
                key_score, predicted_ic50_uM, uncertainty_interval,
                mc_stability, sensitivity_band, payload_json, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                email,
                str(analysis_type),
                str(dataset),
                str(target_label),
                str(details),
                score_val,
                ic50_val,
                str(uncertainty_interval or ""),
                str(mc_stability or ""),
                str(sensitivity_band or ""),
                json.dumps(payload or {}, default=str),
                now,
            ),
        )
        return int(cur.lastrowid)


def list_analysis_history(
    user_email: str,
    *,
    category: str = "All",
    limit: int = 250,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    init_db(db_path)
    email = str(user_email or GUEST_EMAIL).strip().lower() or GUEST_EMAIL
    where = "WHERE user_email = ?"
    params: list[Any] = [email]
    if category == "Predictions":
        where += " AND analysis_type = 'Prediction'"
    elif category == "Rankings":
        where += " AND analysis_type IN ('Drug Ranking', 'Cell-Line Ranking')"
    elif category == "Comparisons":
        where += " AND analysis_type IN ('Compare Drugs', 'Compare Cell Lines')"
    elif category not in ("All", "", None):
        where += " AND analysis_type = ?"
        params.append(category)
    params.append(int(limit))
    with _connect(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT id, created_at_utc, analysis_type, dataset, target_label, details,
                   key_score, predicted_ic50_uM, uncertainty_interval, mc_stability,
                   sensitivity_band, payload_json
            FROM analysis_history
            {where}
            ORDER BY id DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
    if not rows:
        return pd.DataFrame(
            columns=[
                "id", "created_at_utc", "analysis_type", "dataset", "target_label", "details",
                "key_score", "predicted_ic50_uM", "uncertainty_interval", "mc_stability",
                "sensitivity_band", "payload_json",
            ]
        )
    return pd.DataFrame([dict(r) for r in rows])


def delete_analysis_record(user_email: str, record_id: int, *, db_path: Path | str = DEFAULT_DB_PATH) -> None:
    init_db(db_path)
    email = str(user_email or GUEST_EMAIL).strip().lower() or GUEST_EMAIL
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM analysis_history WHERE id = ? AND user_email = ?", (int(record_id), email))


def clear_user_history(user_email: str, *, db_path: Path | str = DEFAULT_DB_PATH) -> None:
    init_db(db_path)
    email = str(user_email or GUEST_EMAIL).strip().lower() or GUEST_EMAIL
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM analysis_history WHERE user_email = ?", (email,))


def user_history_summary(user_email: str, *, db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, Any]:
    df = list_analysis_history(user_email, category="All", limit=500, db_path=db_path)
    if df.empty:
        return {
            "total_saved": 0,
            "single_predictions": 0,
            "rankings": 0,
            "comparisons": 0,
            "mean_score": None,
            "most_sensitive": None,
            "most_resistant": None,
            "latest_type": "None yet",
            "latest_band": "—",
        }
    preds = df[df["analysis_type"] == "Prediction"]
    rankings = df[df["analysis_type"].isin(["Drug Ranking", "Cell-Line Ranking"])]
    comps = df[df["analysis_type"].isin(["Compare Drugs", "Compare Cell Lines"])]
    scores = pd.to_numeric(df["key_score"], errors="coerce").dropna()
    pred_scores = preds.dropna(subset=["key_score"]) if not preds.empty else pd.DataFrame()
    most_sens = None
    most_res = None
    if not pred_scores.empty:
        hi = pred_scores.sort_values("key_score", ascending=False).iloc[0]
        lo = pred_scores.sort_values("key_score", ascending=True).iloc[0]
        most_sens = f"{hi['target_label']} ({hi['key_score']:+.3f})"
        most_res = f"{lo['target_label']} ({lo['key_score']:+.3f})"
    latest = df.iloc[0]
    return {
        "total_saved": int(len(df)),
        "single_predictions": int(len(preds)),
        "rankings": int(len(rankings)),
        "comparisons": int(len(comps)),
        "mean_score": float(scores.mean()) if not scores.empty else None,
        "most_sensitive": most_sens,
        "most_resistant": most_res,
        "latest_type": str(latest["analysis_type"]),
        "latest_band": str(latest["sensitivity_band"] or "—"),
    }
