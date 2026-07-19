"""Shared user-database loading and normalization."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

USER_COLUMN_ALIASES = {
    "UserID": {"userid", "user_id", "user id", "id"},
    "Name": {"name", "username", "user_name", "user name"},
    "Email": {"email", "mail", "email_address", "email address"},
}


def normalize_user_database(csv_path: str | os.PathLike[str]) -> pd.DataFrame:
    """Load a user CSV and normalize common column-name variants."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"User database not found: {path}")

    raw = pd.read_csv(path, dtype=str).fillna("")
    normalized_lookup = {
        str(column).strip().lower().replace("-", "_"): column
        for column in raw.columns
    }

    selected_columns: dict[str, str] = {}
    for canonical, aliases in USER_COLUMN_ALIASES.items():
        for alias in aliases:
            lookup_key = alias.strip().lower().replace("-", "_")
            if lookup_key in normalized_lookup:
                selected_columns[canonical] = normalized_lookup[lookup_key]
                break

    missing = [column for column in USER_COLUMN_ALIASES if column not in selected_columns]
    if missing:
        raise ValueError(
            "User CSV must contain columns for UserID, Name, and Email. "
            f"Missing: {', '.join(missing)}"
        )

    users = raw[[selected_columns["UserID"], selected_columns["Name"], selected_columns["Email"]]].copy()
    users.columns = ["UserID", "Name", "Email"]
    for column in users.columns:
        users[column] = users[column].astype(str).str.strip()

    users = users[(users["UserID"] != "") | (users["Name"] != "") | (users["Email"] != "")]
    if users.empty:
        raise ValueError("User CSV has no usable rows.")
    return users.reset_index(drop=True)
