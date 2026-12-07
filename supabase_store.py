from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError


EMPTY_DATASET_COLUMNS = {
    "resources": [
        "resource_id",
        "item_name",
        "category",
        "quantity_available",
        "location",
        "status",
    ],
}


def _credentials() -> tuple[str, str] | None:
    try:
        config = st.secrets.get("supabase", {})
    except StreamlitSecretNotFoundError:
        return None
    url = str(config.get("url", "")).strip()
    key = str(config.get("service_role_key", "")).strip()
    if not url and not key:
        return None
    if not url or not key:
        raise ValueError(
            "Configure both supabase.url and supabase.service_role_key "
            "in .streamlit/secrets.toml."
        )
    return url, key


def is_configured() -> bool:
    return _credentials() is not None


@st.cache_resource
def _client(url: str, key: str):
    from supabase import create_client

    return create_client(url, key)


@st.cache_data(ttl=60)
def _load_dataset(dataset: str, url: str, key: str) -> pd.DataFrame:
    try:
        response = (
            _client(url, key)
            .table("app_data")
            .select("record_id,data")
            .eq("dataset", dataset)
            .order("record_id")
            .execute()
        )
    except Exception as error:
        raise RuntimeError(f"Could not load Supabase dataset '{dataset}': {error}") from error
    rows = response.data
    if not rows:
        if dataset in EMPTY_DATASET_COLUMNS:
            return pd.DataFrame(columns=EMPTY_DATASET_COLUMNS[dataset])
        raise ValueError(
            f"Supabase dataset '{dataset}' is empty. Follow SUPABASE_SETUP.md "
            "to import the project CSV files."
        )
    return pd.DataFrame([row["data"] for row in rows])


def load_dataset(dataset: str) -> pd.DataFrame:
    credentials = _credentials()
    if credentials is None:
        raise RuntimeError("Supabase is not configured.")
    return _load_dataset(dataset, *credentials)


def load_records(dataset: str) -> list[dict[str, Any]]:
    credentials = _credentials()
    if credentials is None:
        return []
    url, key = credentials
    try:
        response = (
            _client(url, key)
            .table("app_data")
            .select("record_id,data")
            .eq("dataset", dataset)
            .order("record_id")
            .execute()
        )
    except Exception as error:
        raise RuntimeError(f"Could not load Supabase records '{dataset}': {error}") from error
    return [
        {"record_id": row["record_id"], **row["data"]}
        for row in response.data
    ]


def save_record(dataset: str, record_id: str, record: dict[str, Any]) -> None:
    credentials = _credentials()
    if credentials is None:
        raise RuntimeError("Supabase is not configured.")
    url, key = credentials
    try:
        _client(url, key).table("app_data").upsert(
            {
                "dataset": dataset,
                "record_id": record_id,
                "data": record,
            },
            on_conflict="dataset,record_id",
        ).execute()
    except Exception as error:
        raise RuntimeError(f"Could not save Supabase record '{record_id}': {error}") from error
    _load_dataset.clear()
