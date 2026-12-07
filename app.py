import csv
import hashlib
import hmac
import html
import io
import json
import math
import os
import re
import secrets
import unicodedata
import uuid
from datetime import datetime
from pathlib import Path
from PIL import Image, ImageOps
import folium
import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
from streamlit_folium import st_folium
from gemini_api import generate_content
from supabase_store import is_configured, load_dataset, load_records, save_record
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics.pairwise import cosine_similarity

# Konfigurasi Page
st.set_page_config(
    page_title="MUAR Smart Volunteer AI",
    page_icon="🌍",
    layout="wide"
)

# State (EN / BM) 
if 'lang' not in st.session_state:
    st.session_state.lang = "EN"

if 'page' not in st.session_state:
    st.session_state.page = "welcome"

st.session_state.setdefault("auth_user", None)
st.session_state.setdefault("entry_role", None)

supabase_enabled = is_configured()


def auth_config() -> dict:
    try:
        return dict(st.secrets.get("auth", {}))
    except StreamlitSecretNotFoundError:
        return {}


def normalized_name(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).casefold()


def volunteer_account_username(
    display_name: str,
    reserved_usernames: set[str],
) -> str:
    ascii_name = (
        unicodedata.normalize("NFKD", display_name)
        .encode("ascii", "ignore")
        .decode("ascii")
        .casefold()
    )
    base = re.sub(r"[^a-z0-9]+", ".", ascii_name).strip(".")[:56].rstrip(".")
    if len(base) < 3:
        base = "volunteer"
    username = base
    suffix = 2
    while username.casefold() in reserved_usernames:
        suffix_text = f"-{suffix}"
        username = f"{base[:64 - len(suffix_text)].rstrip('.-')}{suffix_text}"
        suffix += 1
    reserved_usernames.add(username.casefold())
    return username


def demo_phone_placeholder(category: str, identity: object) -> str:
    normalized_identity = normalized_name(identity)
    digest = hashlib.sha256(
        f"{category.casefold()}:{normalized_identity}".encode("utf-8")
    ).hexdigest()
    number = int(digest[:12], 16) % 10_000_000
    return f"000-{number:07d}"


def phone_value(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    phone = str(value).strip()
    digits = normalized_phone(phone)
    if phone.startswith("000-") or (digits and not digits.strip("0")):
        return ""
    return phone


def normalized_phone(value: object) -> str:
    return re.sub(r"\D", "", str(value or ""))


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        310_000,
    )
    return f"{salt.hex()}${password_hash.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_hex, expected_hash = stored_hash.split("$", 1)
        actual_hash = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            bytes.fromhex(salt_hex),
            310_000,
        ).hex()
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual_hash, expected_hash)


def authenticated_session(username: str, role: str) -> dict:
    signing_key = str(auth_config().get("admin_password", ""))
    if not signing_key or role not in {"admin", "volunteer"}:
        raise ValueError("Staff authentication is not configured.")
    normalized_username = username.strip().casefold()
    message = f"{role}:{normalized_username}".encode("utf-8")
    signature = hmac.new(
        signing_key.encode("utf-8"),
        message,
        hashlib.sha256,
    ).hexdigest()
    return {
        "username": username.strip(),
        "role": role,
        "signature": signature,
    }


def is_authenticated_session(user: object) -> bool:
    if not isinstance(user, dict) or user.get("role") not in {"admin", "volunteer"}:
        return False
    try:
        expected = authenticated_session(
            str(user.get("username", "")),
            str(user.get("role", "")),
        )["signature"]
    except ValueError:
        return False
    return hmac.compare_digest(str(user.get("signature", "")), expected)


def load_auth_users(users_path: Path) -> list[dict]:
    if supabase_enabled:
        users = load_records("users")
    elif users_path.is_file():
        with users_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
            users = list(csv.DictReader(csv_file))
    else:
        users = []

    return [
        {
            **user,
            "username": str(user.get("username") or "").strip(),
            "role": str(user.get("role") or "").strip().casefold(),
            "active": str(user.get("active", "true")).strip().casefold()
            in {"true", "1", "yes"},
            "claimed": str(
                user.get(
                    "claimed",
                    bool(user.get("username") and user.get("password_hash")),
                )
            ).strip().casefold()
            in {"true", "1", "yes"},
            "phone": str(user.get("phone") or "").strip(),
        }
        for user in users
    ]


def auth_users_path() -> Path:
    return Path(
        st.session_state.get(
            "user_accounts_path",
            Path(__file__).resolve().with_name("muar_users.csv"),
        )
    )


def save_auth_user(users_path: Path, user: dict) -> None:
    username = str(user.get("username", "")).strip().casefold()
    if not username or user.get("role") != "volunteer":
        raise ValueError("Only volunteer accounts with a username can be saved.")

    existing_users = load_auth_users(users_path)
    existing_user = next(
        (
            existing
            for existing in existing_users
            if existing["username"].casefold() == username
        ),
        {},
    )
    user_record = {
        "username": username,
        "display_name": str(user.get("display_name", "")).strip(),
        "role": "volunteer",
        "password_hash": str(user.get("password_hash", "")),
        "active": bool(user.get("active", True)),
        "claimed": bool(user.get("claimed", existing_user.get("claimed", True))),
        "phone": str(user.get("phone") or existing_user.get("phone") or "").strip(),
    }
    if not user_record["password_hash"]:
        raise ValueError("A volunteer account must have a password hash.")

    if supabase_enabled:
        save_record("users", username, user_record)
        return

    users = existing_users
    updated = False
    rows = []
    for existing_user in users:
        existing_username = existing_user["username"].casefold()
        if existing_username == username:
            rows.append(user_record)
            updated = True
        else:
            rows.append({
                "username": existing_user["username"],
                "display_name": existing_user.get("display_name", ""),
                "role": existing_user.get("role", ""),
                "password_hash": existing_user.get("password_hash", ""),
                "active": existing_user["active"],
                "claimed": existing_user["claimed"],
                "phone": existing_user.get("phone", ""),
            })
    if not updated:
        rows.append(user_record)

    temporary_path = users_path.with_name(
        f"{users_path.name}.{uuid.uuid4().hex}.tmp"
    )
    try:
        with temporary_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=(
                    "username",
                    "display_name",
                    "role",
                    "password_hash",
                    "active",
                    "claimed",
                    "phone",
                ),
            )
            writer.writeheader()
            writer.writerows(rows)
        temporary_path.replace(users_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def load_app_dataset(dataset: str, csv_path: Path) -> pd.DataFrame:
    if supabase_enabled:
        try:
            return load_dataset(dataset)
        except (RuntimeError, ValueError) as error:
            st.error(f"Could not load '{dataset}' from Supabase: {error}")
            st.stop()
    if dataset == "volunteers":
        return pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    return pd.read_csv(csv_path)


# Fungsi helper bilingual (t)
def t(en, bm):
    return en if st.session_state.lang == "EN" else bm


VOLUNTEER_INTEREST_OPTIONS = ("Emergency response", "Special tasks")


def volunteer_interest_label(value: object) -> str:
    normalized_value = (
        ""
        if value is None or pd.isna(value)
        else str(value).strip().casefold()
    )
    if normalized_value in {"emergency response", "tindak balas kecemasan"}:
        return t("Emergency response", "Tindak balas kecemasan")
    if normalized_value in {"special task", "special tasks", "tugas khas"}:
        return t("Special tasks", "Tugas khas")
    return t("Not specified", "Belum ditetapkan")


def is_special_task_interest(value: object) -> bool:
    value_text = "" if value is None or pd.isna(value) else str(value)
    normalized_value = " ".join(
        value_text.casefold().replace("_", " ").replace("-", " ").split()
    )
    return normalized_value in {"special task", "special tasks", "tugas khas"}


def priority_for_urgency_rank(
    rank: float,
    rank_cutoffs: tuple[float, float, float],
) -> str:
    if rank <= rank_cutoffs[0]:
        return "Low"
    if rank <= rank_cutoffs[1]:
        return "Moderate"
    if rank <= rank_cutoffs[2]:
        return "High"
    return "Critical"


@st.cache_resource
def train_report_models(
    dataset_path: str,
    dataset_mtime: float,
    dataset_data: pd.DataFrame | None = None,
):
    required_columns = (
        "raw_message",
        "natural_disaster",
        "urgency_rank",
        "people_count",
    )
    location_columns = ("location_raw", "location_std")
    columns_to_load = set(required_columns) | set(location_columns) | {"report_status"}
    training_data = (
        dataset_data.copy()
        if dataset_data is not None
        else pd.read_csv(
            dataset_path,
            usecols=lambda column: column in columns_to_load,
        )
    )
    training_data = training_data[
        [column for column in training_data.columns if column in columns_to_load]
    ]
    missing_columns = set(required_columns) - set(training_data.columns)
    if missing_columns:
        raise ValueError(
            "The chatbot dataset is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    if "report_status" in training_data.columns:
        training_data = training_data[
            training_data["report_status"].fillna("").str.strip()
            != "Merged (Duplicate)"
        ]

    location_aliases = {}
    for _, row in training_data.iterrows():
        standard_location = str(row.get("location_std", "")).strip()
        if not standard_location or standard_location.lower() == "nan":
            standard_location = str(row.get("location_raw", "")).strip()
        for column in location_columns:
            location = str(row.get(column, "")).strip()
            if location and location.lower() != "nan" and standard_location:
                location_aliases[normalize_place(location)] = standard_location

    training_data = training_data[list(required_columns)].copy()
    training_data["raw_message"] = training_data["raw_message"].fillna("").astype(str).str.strip()
    training_data["natural_disaster"] = training_data["natural_disaster"].fillna("").astype(str).str.strip()
    training_data["urgency_rank"] = pd.to_numeric(training_data["urgency_rank"], errors="coerce")
    training_data["people_count"] = pd.to_numeric(training_data["people_count"], errors="coerce")
    training_data = training_data[
        (training_data["raw_message"] != "")
        & (training_data["natural_disaster"] != "")
    ].dropna(subset=["urgency_rank", "people_count"])
    training_data = training_data.drop_duplicates(subset="raw_message")

    if len(training_data) < 2 or training_data["natural_disaster"].nunique() < 2:
        raise ValueError("The chatbot dataset needs at least two unique labeled reports.")

    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        sublinear_tf=True
    )
    features = vectorizer.fit_transform(training_data["raw_message"])
    rank_cutoffs = (
        float(training_data["urgency_rank"].quantile(0.25)),
        float(training_data["urgency_rank"].quantile(0.50)),
        float(training_data["urgency_rank"].quantile(0.75)),
    )

    priority_labels = training_data["urgency_rank"].apply(
        lambda rank: priority_for_urgency_rank(rank, rank_cutoffs)
    )

    incident_model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ).fit(features, training_data["natural_disaster"])
    urgency_model = Ridge(alpha=10.0).fit(features, training_data["urgency_rank"])
    priority_model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ).fit(features, priority_labels)
    demand_model = RandomForestRegressor(
        n_estimators=150,
        max_depth=5,
        min_samples_leaf=3,
        random_state=42
    ).fit(features, training_data["people_count"])

    return (
        vectorizer,
        incident_model,
        urgency_model,
        priority_model,
        demand_model,
        features,
        len(training_data),
        rank_cutoffs,
        location_aliases,
    )


def normalize_place(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", " ", str(value).casefold()).strip()
    normalized = re.sub(r"^(kampung|kg|mukim|pekan|taman)\s+", "", normalized)
    if normalized in {"bandar maharani muar", "muar town"}:
        return "muar"
    return normalized


def extract_location(message: str, location_aliases: dict[str, str]) -> str | None:
    normalized_message = normalize_place(message)
    for alias in sorted(location_aliases, key=len, reverse=True):
        if alias and re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", normalized_message):
            return location_aliases[alias]
    return None


def extract_people_count(message: str) -> int | None:
    word_counts = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
        "satu": 1, "dua": 2, "tiga": 3, "empat": 4, "lima": 5,
        "enam": 6, "tujuh": 7, "lapan": 8, "sembilan": 9, "sepuluh": 10,
    }
    patterns = (
        r"\b(?:family|household|keluarga)\s*(?:of|ada|seramai)?\s*(\d{1,3})\b",
        r"\b(\d{1,3})\s*(?:people|persons?|orang|mangsa|victims?)\b",
    )
    for pattern in patterns:
        match = re.search(pattern, message, flags=re.IGNORECASE)
        if match:
            count = int(match.group(1))
            if 1 <= count <= 1000:
                return count
    word_pattern = "|".join(word_counts)
    word_count_patterns = (
        rf"\b(?:family|household|keluarga)\s*(?:of|ada|seramai)?\s*({word_pattern})\b",
        rf"\b({word_pattern})\s*(?:people|persons?|orang|mangsa|victims?)\b",
    )
    for pattern in word_count_patterns:
        match = re.search(pattern, message, flags=re.IGNORECASE)
        if match:
            return word_counts[match.group(1).casefold()]
    return None


def extract_special_needs(message: str) -> list[str]:
    normalized = message.casefold()
    patterns = {
        "children": ("child", "children", "baby", "infant", "kanak-kanak", "bayi", "budak"),
        "older adults / OKU": ("elderly", "older adult", "warga emas", "oku", "wheelchair"),
        "mobility assistance": ("mobility", "cannot walk", "can't walk", "tidak boleh berjalan"),
        "medical or injury": ("injury", "injured", "medical", "sick", "cedera", "sakit", "perubatan"),
        "pregnancy": ("pregnant", "pregnancy", "hamil", "mengandung"),
    }
    needs = [
        need
        for need, terms in patterns.items()
        if any(term in normalized for term in terms)
    ]
    no_injury_patterns = (
        r"\bno (?:one is )?injur(?:y|ies|ed)\b",
        r"\bno injuries\b",
        r"\btiada (?:yang )?cedera\b",
        r"\btiada kecederaan\b",
        r"\btidak cedera\b",
        r"\btiada kecemasan perubatan\b",
    )
    if not needs and any(re.search(pattern, normalized) for pattern in no_injury_patterns):
        needs.append("no injuries reported")
    return needs


def haversine_distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    earth_radius_km = 6371.0
    lat1_rad, lat2_rad = map(math.radians, (lat1, lat2))
    lat_delta = math.radians(lat2 - lat1)
    lon_delta = math.radians(lon2 - lon1)
    value = (
        math.sin(lat_delta / 2) ** 2
        + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(lon_delta / 2) ** 2
    )
    return 2 * earth_radius_km * math.asin(math.sqrt(value))


def is_available(value) -> bool:
    if pd.isna(value):
        return False
    return str(value).strip().casefold() in {
        "yes", "available", "ready", "active", "true", "1", "in stock",
    }

def get_actively_assigned_volunteer_keys(
    submitted_records_by_id: dict[str, dict],
    dashboard_users: list[dict] | None = None,
) -> set[str]:
    busy_keys: set[str] = set()
    username_to_display: dict[str, str] = {}
    for user in dashboard_users or []:
        uname = str(user.get("username") or "").strip().casefold()
        dname = normalized_name(user.get("display_name"))
        if uname:
            username_to_display[uname] = dname

    for record in submitted_records_by_id.values():
        status = normalize_report_status(str(record.get("status") or ""))
        if status == "Resolved":
            continue
        assigned_user = str(record.get("assigned_volunteer_username") or "").strip().casefold()
        assigned_name = normalized_name(record.get("assigned_volunteer"))
        if assigned_user:
            busy_keys.add(assigned_user)
            if username_to_display.get(assigned_user):
                busy_keys.add(username_to_display[assigned_user])
        if assigned_name:
            busy_keys.add(assigned_name)
    return busy_keys

def recommend_volunteers(
    incident: str,
    priority: str,
    location: str | None,
    special_needs: list[str],
    volunteers: pd.DataFrame,
    registered_volunteers: list,
    availability_state,
    pps_data: pd.DataFrame,
    busy_volunteer_keys: set[str] | None = None,
) -> list[dict]:
    incident_skills = {
        "Flood": {"Water Rescue", "Boat Operation", "First Aid"},
        "Fire / Smoke": {"Rescue Support", "First Aid", "Logistics"},
        "Storm / Fallen Tree": {"Rescue Support", "First Aid"},
        "Storm / Roof Damage": {"Rescue Support", "Logistics", "First Aid"},
        "Landslide": {"Rescue Support", "First Aid"},
        "Utility Outage / Isolation": {"Logistics", "Rescue Support"},
    }
    required_skills = set(incident_skills.get(incident, set()))
    if priority in {"High", "Critical"}:
        required_skills.update({"Rescue Support", "First Aid"})
    if "older adults / OKU" in special_needs or "mobility assistance" in special_needs:
        required_skills.add("Elderly & OKU Care")
    if "medical or injury" in special_needs or "pregnancy" in special_needs:
        required_skills.update({"Medical Aid", "First Aid"})
    if "children" in special_needs:
        required_skills.update({"Medical Aid", "Shelter Management (PPS)"})

    skill_aliases = {
        "pertolongan cemas": "first aid",
        "bantuan perubatan": "medical aid",
        "pengurusan pusat pemindahan": "shelter management (pps)",
        "bantuan menyelamat": "rescue support",
        "operasi bot": "boat operation",
        "boat": "boat operation",
        "menyelamat air": "water rescue",
        "swimming": "water rescue",
        "renang": "water rescue",
        "penjagaan warga emas & oku": "elderly & oku care",
        "shelter management": "shelter management (pps)",
        "logistik": "logistics",
    }

    def canonical_skill(skill: str) -> str:
        normalized = skill.strip().casefold()
        return skill_aliases.get(normalized, normalized)

    def parse_skills(skills) -> set[str]:
        if pd.isna(skills):
            return set()
        return {
            canonical_skill(skill)
            for skill in str(skills).split(",")
            if skill.strip()
        }

    required_canonical = {canonical_skill(skill) for skill in required_skills}
    busy_keys = {
        str(key or "").strip().casefold()
        for key in (busy_volunteer_keys or set())
        if str(key or "").strip()
    }
    candidates = []

    origin_coordinates = None
    if location:
        origins = pps_data[
            pps_data["origin_location"].apply(
                lambda value: normalize_place(value) == normalize_place(location)
            )
        ]
        if not origins.empty:
            origin = origins.iloc[0]
            origin_coordinates = (float(origin["origin_lat"]), float(origin["origin_lon"]))

    def add_candidate(
        name,
        candidate_location,
        skills,
        availability_key,
        default_available,
        transport="",
        phone="",
        latitude=None,
        longitude=None,
    ) -> None:
        candidate_location = (
            "" if pd.isna(candidate_location) else str(candidate_location).strip()
        )
        is_available = availability_state.get(availability_key, default_available)
        if not bool(is_available):
            return
        candidate_name_clean = "" if pd.isna(name) else str(name).strip()
        if normalized_name(candidate_name_clean) in busy_keys:
            return
        candidate_skills = parse_skills(skills)
        matched_skills = sorted(candidate_skills & required_canonical)
        if not matched_skills:
            return
        location_match = bool(
            location
            and normalize_place(candidate_location) == normalize_place(location)
        )
        distance_km = None
        if origin_coordinates is not None:
            try:
                volunteer_latitude = float(latitude)
                volunteer_longitude = float(longitude)
                if (
                    -90 <= volunteer_latitude <= 90
                    and -180 <= volunteer_longitude <= 180
                ):
                    distance_km = haversine_distance_km(
                        origin_coordinates[0],
                        origin_coordinates[1],
                        volunteer_latitude,
                        volunteer_longitude,
                    )
            except (TypeError, ValueError):
                pass
        candidates.append({
            "name": "" if pd.isna(name) else str(name).strip(),
            "location": candidate_location,
            "skills": matched_skills,
            "transport": "" if pd.isna(transport) else str(transport).strip(),
            "phone": "" if pd.isna(phone) else str(phone).strip(),
            "availability": "Available",
            "location_match": location_match,
            "distance_km": distance_km,
        })

    for row_index, row in volunteers.iterrows():
        volunteer_interest = str(
            row.get(
                "Volunteer Interest",
                row.get("volunteer_interest", ""),
            )
            or ""
        ).strip().casefold()
        if is_special_task_interest(volunteer_interest):
            continue
        availability = is_available(
            row.get("Availability", row.get("availability_status", row.get("status", "")))
        )
        add_candidate(
            row.get("Name", row.get("name", "")),
            row.get("Location", row.get("area", row.get("mukim", row.get("location", "")))),
            row.get("Skills", row.get("skills", "")),
            f"dataset_status_{row_index}_{row.get('Name', '')}",
            availability,
            row.get("Transport", row.get("transport", "")),
            row.get("Phone", row.get("phone", row.get("contact", ""))),
            row.get("lat", row.get("latitude")),
            row.get("lon", row.get("longitude")),
        )

    for index, person in enumerate(registered_volunteers):
        volunteer_interest = str(person.get("volunteer_interest") or "").strip().casefold()
        if is_special_task_interest(volunteer_interest):
            continue
        add_candidate(
            person.get("name", ""),
            person.get("location", ""),
            person.get("skills", ""),
            f"registered_status_{index}",
            True,
            person.get("transport", ""),
            person.get("phone", ""),
            person.get("lat"),
            person.get("lon"),
        )

    candidates.sort(
        key=lambda candidate: (
            not candidate["location_match"],
            -len(candidate["skills"]),
            candidate["distance_km"] is None,
            candidate["distance_km"] if candidate["distance_km"] is not None else float("inf"),
            candidate["name"].casefold(),
        )
    )
    return candidates[:3]


def recommend_pps_facilities(
    location: str | None,
    incident: str,
    special_needs: list[str],
    pps_data: pd.DataFrame,
) -> list[dict]:
    if not location:
        return []

    required_facilities = set()
    if incident in {"Flood", "Landslide"}:
        required_facilities.update({"Kitchen", "Toilets"})
    if "children" in special_needs:
        required_facilities.update({"Baby Care Room", "Medical Bay"})
    if "older adults / OKU" in special_needs or "mobility assistance" in special_needs:
        required_facilities.add("OKU Access")
    if "medical or injury" in special_needs or "pregnancy" in special_needs:
        required_facilities.add("Medical Bay")

    matching_origins = pps_data[
        pps_data["origin_location"].apply(
            lambda value: normalize_place(value) == normalize_place(location)
        )
    ]
    suggestions = []
    for _, row in matching_origins.iterrows():
        facilities = {
            facility.strip()
            for facility in str(row["facilities"]).split(",")
            if facility.strip()
        }
        suggestions.append({
            "id": str(row["pps_id"]),
            "name": str(row["pps_name"]),
            "address": str(row["pps_address"]),
            "distance_km": float(row["distance_km"]),
            "travel_time_mins": float(row["est_travel_time_mins"]),
            "status": str(row["pps_status"]),
            "facilities": sorted(facilities),
            "matched_facilities": sorted(facilities & required_facilities),
        })

    suggestions.sort(
        key=lambda centre: (
            -len(centre["matched_facilities"]),
            centre["distance_km"],
            centre["name"].casefold(),
        )
    )
    return suggestions[:3]


def infer_incident_from_text(message: str) -> str | None:
    normalized = message.casefold()
    incident_terms = {
        "Flood": (
            "flood", "banjir", "air naik", "air masuk", "air banjir",
            "water entering", "water rising",
        ),
        "Storm / Fallen Tree": (
            "fallen tree", "tree fell", "tree blocking", "pokok tumbang",
            "kayu balak", "dahan tumbang",
        ),
        "Landslide": ("landslide", "tanah runtuh", "cerun runtuh"),
        "Utility Outage / Isolation": (
            "power outage", "blackout", "tiada elektrik", "bekalan elektrik terputus",
            "terputus hubungan",
        ),
        "Fire / Smoke": (
            "fire", "kebakaran", "kebaran", "terbakar", "asap", "heavy smoke",
            "building is burning", "kedai terbakar",
        ),
        "Storm / Roof Damage": (
            "roof damage", "roof damaged", "bumbung rosak", "bumbung tercabut",
        ),
    }
    return next(
        (
            incident
            for incident, terms in incident_terms.items()
            if any(term in normalized for term in terms)
        ),
        None,
    )


def classify_emergency_level(
    message: str,
    model_priority: str,
    affected_people: int | None,
    special_needs: list[str],
) -> tuple[str, str]:
    normalized = message.casefold()
    immediate_risk_terms = (
        "trapped", "terperangkap", "drowning", "lemas", "hanyut", "washed away",
        "can't escape", "cannot escape", "tidak dapat keluar", "tak boleh keluar",
        "not breathing", "tidak bernafas", "severe bleeding", "pendarahan teruk",
        "nyawa dalam bahaya", "life in danger",
    )
    hazard_terms = (
        "flood", "banjir", "pokok tumbang", "fallen tree", "jalan blocked",
        "block jalan", "blocked road", "road blocked", "road obstruction",
        "jalan terhalang", "live wire", "wayar elektrik",
        "landslide", "tanah runtuh", "roof damage", "bumbung rosak",
        "fire", "kebakaran", "kebaran", "terbakar", "asap", "heavy smoke",
    )
    active_fire_terms = (
        "fire", "kebakaran", "kebaran", "terbakar", "heavy smoke", "asap",
    )
    vulnerable_needs = {
        "children",
        "older adults / OKU",
        "mobility assistance",
        "pregnancy",
    }
    has_immediate_risk = any(term in normalized for term in immediate_risk_terms)
    has_hazard = any(term in normalized for term in hazard_terms)
    has_active_fire = any(term in normalized for term in active_fire_terms)
    has_injury = "medical or injury" in special_needs
    has_vulnerable_person = bool(vulnerable_needs & set(special_needs))
    reasons = []
    if has_immediate_risk:
        reasons.append("Report includes a possible immediate threat to life.")
    if has_injury:
        reasons.append("Injury or medical needs are reported.")
    if has_vulnerable_person:
        reasons.append("A child, older adult, person with disability, or pregnant person may need help.")
    if has_hazard and not has_active_fire:
        reasons.append("An active hazard or obstruction is reported.")
    if has_active_fire:
        reasons.append("A fire or heavy smoke hazard is reported.")
    if affected_people is not None and affected_people >= 10:
        reasons.append(f"{affected_people} people are affected.")
    elif affected_people is not None and affected_people >= 5:
        reasons.append(f"{affected_people} people are affected.")
    if model_priority in {"High", "Critical"}:
        reasons.append("The local model estimates elevated urgency relative to its training data.")

    if has_immediate_risk:
        level = "Critical"
    elif has_injury or has_active_fire or (
        (has_hazard or has_vulnerable_person)
        and (model_priority in {"High", "Critical"} or (affected_people or 0) >= 5)
    ) or (affected_people or 0) >= 10:
        level = "High"
    elif has_hazard or has_vulnerable_person or has_injury or (affected_people or 0) >= 5:
        level = "Medium"
    else:
        level = "Low"

    if not reasons:
        reasons.append("No immediate life-threat indicator was identified in the report.")
    return level, " ".join(reasons)


def localize_triage_reason(reason: str, language: str) -> str:
    if language != "Bahasa Melayu":
        return reason
    translations = {
        "Report includes a possible immediate threat to life.": "Laporan menunjukkan kemungkinan ancaman segera kepada nyawa.",
        "Injury or medical needs are reported.": "Kecederaan atau keperluan perubatan dilaporkan.",
        "A child, older adult, person with disability, or pregnant person may need help.": "Kanak-kanak, warga emas, OKU atau individu hamil mungkin memerlukan bantuan.",
        "An active hazard or obstruction is reported.": "Bahaya aktif atau halangan dilaporkan.",
        "The local model estimates elevated urgency relative to its training data.": "Model setempat menganggarkan tahap segera yang tinggi berbanding data latihannya.",
        "No immediate life-threat indicator was identified in the report.": "Tiada petunjuk ancaman segera kepada nyawa dikenal pasti dalam laporan.",
        "A fire or heavy smoke hazard is reported.": "Bahaya kebakaran atau asap tebal dilaporkan.",
    }
    for english, malay in translations.items():
        reason = reason.replace(english, malay)
    reason = re.sub(
        r"(\d+) people are affected\.",
        r"\1 orang terjejas.",
        reason,
    )
    return reason


def extract_requested_resources(
    message: str,
    incident: str,
    special_needs: list[str],
    affected_people: int | None,
) -> list[dict]:
    normalized = message.casefold()
    requests = {}

    def add_request(key: str, item_name: str, category: str, per_person: bool = False) -> None:
        quantity = affected_people if per_person else 1
        requests[key] = {
            "resource_key": key,
            "requested_item": item_name,
            "category": category,
            "quantity_requested": quantity,
            "unit": "people" if per_person else "units",
        }

    fallen_tree = incident == "Storm / Fallen Tree" or any(
        term in normalized
        for term in (
            "pokok tumbang", "kayu balak", "fallen tree", "tree blocking",
            "chainsaw", "chain saw", "clearing crew",
        )
    )
    if fallen_tree:
        add_request("tree_clearing", "Chainsaw / clearing crew", "clearing")

    if incident == "Fire / Smoke":
        add_request(
            "fire_response",
            "Firefighting support / extinguisher",
            "fire response",
        )

    if incident == "Flood":
        add_request("water_rescue", "Boat / water rescue gear", "water rescue")
        add_request("drinking_water", "Drinking water", "drinking water", per_person=True)
        add_request("shelter", "Temporary shelter", "shelter", per_person=True)

    if "medical or injury" in special_needs or "pregnancy" in special_needs:
        add_request("medical_kit", "Medical / first-aid kit", "medical")
    if "children" in special_needs:
        add_request("child_care", "Baby / child care supplies", "baby care")
    if "older adults / OKU" in special_needs or "mobility assistance" in special_needs:
        add_request("mobility_support", "Mobility assistance", "mobility")
    if any(term in normalized for term in ("food", "meal", "makanan", "bekalan makanan")):
        add_request("food", "Food / meals", "food", per_person=True)
    if any(term in normalized for term in ("drinking water", "air minum", "air bersih")):
        add_request("drinking_water", "Drinking water", "drinking water", per_person=True)
    if any(term in normalized for term in ("shelter", "evacuate", "tempat perlindungan", "pindah ke pps")):
        add_request("shelter", "Temporary shelter", "shelter", per_person=True)
    if any(term in normalized for term in ("boat", "bot", "life jacket", "jaket keselamatan")):
        add_request("water_rescue", "Boat / water rescue gear", "water rescue")

    return list(requests.values())


RESOURCE_MATCH_RULES = {
    "fire_response": {
        "name_terms": ("fire extinguisher", "firefighting", "fire response", "fire crew"),
        "category_terms": ("fire response", "firefighting", "fire safety"),
    },
    "tree_clearing": {
        "name_terms": ("chainsaw", "chain saw", "clearing crew", "tree clearing", "tree removal"),
        "category_terms": ("clearing", "tree removal", "debris clearance"),
    },
    "water_rescue": {
        "name_terms": ("boat", "life jacket", "life vest", "water rescue", "rescue gear"),
        "category_terms": ("water rescue", "boat", "rescue equipment"),
    },
    "medical_kit": {
        "name_terms": ("medical kit", "first aid kit", "medical supplies"),
        "category_terms": ("medical", "first aid"),
    },
    "child_care": {
        "name_terms": ("baby care", "child care", "infant supplies", "baby supplies"),
        "category_terms": ("baby care", "child care", "infant care"),
    },
    "mobility_support": {
        "name_terms": ("wheelchair", "mobility aid", "walking aid"),
        "category_terms": ("mobility", "oku support", "disability support"),
    },
    "drinking_water": {
        "name_terms": ("drinking water", "bottled water", "clean water"),
        "category_terms": ("drinking water", "water supply"),
    },
    "food": {
        "name_terms": ("food", "meal", "ration"),
        "category_terms": ("food", "meals", "ration"),
    },
    "shelter": {
        "name_terms": ("shelter", "tent", "tarpaulin", "temporary shelter"),
        "category_terms": ("shelter", "accommodation"),
    },
}


def match_requested_resources(
    requests: list[dict],
    inventory: pd.DataFrame,
    location: str | None,
) -> list[dict]:
    matches = []
    for requested in requests:
        rules = RESOURCE_MATCH_RULES[requested["resource_key"]]
        rows = []
        for _, row in inventory.iterrows():
            if not is_available(row["status"]):
                continue
            item_text = str(row["item_name"]).casefold()
            category_text = str(row["category"]).casefold()
            if not (
                any(term in item_text for term in rules["name_terms"])
                or any(term in category_text for term in rules["category_terms"])
            ):
                continue
            depot = str(row["location"]).strip()
            rows.append({
                "resource_id": str(row["resource_id"]),
                "item_name": str(row["item_name"]),
                "category": str(row["category"]),
                "quantity_available": float(row["quantity_available"]),
                "location": depot,
                "area_match": bool(
                    location
                    and normalize_place(depot) == normalize_place(location)
                ),
            })
        rows.sort(
            key=lambda row: (
                not row["area_match"],
                -row["quantity_available"],
                row["location"].casefold(),
            )
        )
        available_quantity = sum(row["quantity_available"] for row in rows)
        quantity_requested = requested["quantity_requested"]
        matches.append({
            **requested,
            "matched_items": rows,
            "available_quantity": available_quantity,
            "shortfall": (
                max(0, quantity_requested - available_quantity)
                if quantity_requested is not None
                else None
            ),
        })
    return matches


@st.cache_data
def load_resource_data(
    dataset_path: str,
    dataset_mtime: float,
    dataset_data: pd.DataFrame | None = None,
) -> pd.DataFrame:
    data = dataset_data.copy() if dataset_data is not None else pd.read_csv(dataset_path)
    required_columns = {
        "resource_id",
        "item_name",
        "category",
        "quantity_available",
        "status",
    }
    if "location" not in data.columns and "depot" in data.columns:
        data = data.rename(columns={"depot": "location"})
    if "location" not in data.columns:
        required_columns.add("location")
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        raise ValueError(
            "The resource inventory is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    if data.empty:
        return data

    data = data.dropna(subset=["resource_id", "item_name", "category", "status", "location"])
    for column in ("resource_id", "item_name", "category", "status", "location"):
        data[column] = data[column].astype(str).str.strip()
    data["quantity_available"] = pd.to_numeric(data["quantity_available"], errors="coerce")
    if data["quantity_available"].isna().any() or (data["quantity_available"] < 0).any():
        raise ValueError("Resource quantities must be valid non-negative numbers.")
    if data[["resource_id", "item_name", "category", "status", "location"]].eq("").any().any():
        raise ValueError("Resource inventory rows must not contain blank required values.")
    return data


RESOURCE_INVENTORY_COLUMNS = (
    "resource_id",
    "item_name",
    "category",
    "quantity_available",
    "location",
    "status",
)


@st.cache_data
def load_volunteer_data(
    dataset_path: str,
    dataset_mtime: float,
    dataset_data: pd.DataFrame | None = None,
) -> pd.DataFrame:
    data = dataset_data.copy() if dataset_data is not None else pd.read_csv(dataset_path)
    column_aliases = {
        "Name": ("name", "volunteer_name"),
        "Location": ("location", "area", "mukim", "area_name"),
        "Skills": ("skills", "skill"),
        "Availability": ("availability", "availability_status", "status"),
        "Transport": ("transport", "vehicle"),
        "Volunteer Interest": (
            "volunteer interest",
            "volunteer_interest",
            "service_type",
            "volunteer_type",
        ),
        "Phone": ("phone", "contact", "contact_number"),
        "lat": ("lat", "latitude"),
        "lon": ("lon", "lng", "longitude"),
    }
    columns_by_name = {str(column).casefold(): column for column in data.columns}
    rename_columns = {}
    for target, aliases in column_aliases.items():
        source = next(
            (columns_by_name[alias] for alias in aliases if alias in columns_by_name),
            None,
        )
        if source is not None and source != target and target not in data.columns:
            rename_columns[source] = target
    data = data.rename(columns=rename_columns)
    required_columns = {"Name", "Location", "Skills", "Availability"}
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        raise ValueError(
            "The volunteer dataset is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    for column in ("Transport", "Volunteer Interest", "Phone", "lat", "lon"):
        if column not in data.columns:
            data[column] = ""
    data["Availability"] = data["Availability"].apply(
        lambda value: "Yes" if is_available(value) else "No"
    )
    for coordinate in ("lat", "lon"):
        nonblank = data[coordinate].notna() & data[coordinate].astype(str).str.strip().ne("")
        parsed = pd.to_numeric(data[coordinate], errors="coerce")
        if (nonblank & parsed.isna()).any():
            raise ValueError(f"Volunteer {coordinate} coordinates contain invalid values.")
        data[coordinate] = parsed
    if not data["lat"].dropna().between(-90, 90).all():
        raise ValueError("Volunteer latitude must be between -90 and 90.")
    if not data["lon"].dropna().between(-180, 180).all():
        raise ValueError("Volunteer longitude must be between -180 and 180.")
    return data


def append_volunteer_to_csv(
    volunteer_path: Path,
    volunteer: dict,
    application_id: str = "",
) -> None:
    required_headers = (
        {"name", "volunteer_name"},
        {"location", "area", "mukim", "area_name"},
        {"skills", "skill"},
        {"availability", "availability_status", "status"},
    )
    existing_records = []
    if volunteer_path.is_file() and volunteer_path.stat().st_size > 0:
        with volunteer_path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            existing_columns = reader.fieldnames or []
            normalized_columns = {
                column.strip().casefold() for column in existing_columns
            }
            if any(
                not normalized_columns.intersection(group)
                for group in required_headers
            ):
                raise ValueError(
                    f"{volunteer_path.name} has an unsupported header and "
                    "cannot be updated safely."
                )
            existing_records = list(reader)
            application_id_column = next(
                (
                    column
                    for column in existing_columns
                    if column.strip().casefold()
                    in {"application id", "application_id"}
                ),
                None,
            )
            if application_id and application_id_column and any(
                str(record.get(application_id_column) or "").strip()
                == application_id
                for record in existing_records
            ):
                return
    else:
        existing_columns = ["Name", "Location", "Skills", "Transport", "Availability"]

    fieldnames = list(existing_columns)
    normalized_columns = {column.strip().casefold() for column in fieldnames}
    if not normalized_columns.intersection({"transport", "vehicle"}):
        fieldnames.append("Transport")
    if not normalized_columns.intersection(
        {"volunteer interest", "volunteer_interest", "service_type", "volunteer_type"}
    ):
        fieldnames.append("Volunteer Interest")
    if not normalized_columns.intersection({"phone", "contact", "contact_number"}):
        fieldnames.append("Phone")
    if application_id and not normalized_columns.intersection(
        {"application id", "application_id"}
    ):
        fieldnames.append("Application ID")

    value_by_header = {
        "name": volunteer["name"],
        "volunteer_name": volunteer["name"],
        "location": volunteer["location"],
        "area": volunteer["location"],
        "mukim": volunteer["location"],
        "area_name": volunteer["location"],
        "skills": volunteer["skills"],
        "skill": volunteer["skills"],
        "transport": volunteer["transport"],
        "vehicle": volunteer["transport"],
        "volunteer interest": volunteer.get("volunteer_interest", ""),
        "volunteer_interest": volunteer.get("volunteer_interest", ""),
        "service_type": volunteer.get("volunteer_interest", ""),
        "volunteer_type": volunteer.get("volunteer_interest", ""),
        "availability": volunteer["availability"],
        "availability_status": volunteer["availability"],
        "status": volunteer["availability"],
        "phone": volunteer["phone"],
        "contact": volunteer["phone"],
        "contact_number": volunteer["phone"],
        "application id": application_id,
        "application_id": application_id,
    }
    temporary_path = volunteer_path.with_name(
        f"{volunteer_path.name}.{uuid.uuid4().hex}.tmp"
    )
    try:
        with temporary_path.open("w", encoding="utf-8-sig", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=fieldnames)
            writer.writeheader()
            for existing_record in existing_records:
                writer.writerow({
                    column: existing_record.get(column, "") or ""
                    for column in fieldnames
                })
            writer.writerow({
                column: value_by_header.get(column.strip().casefold(), "")
                for column in fieldnames
            })
        temporary_path.replace(volunteer_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

def update_volunteer_availability(
    volunteer_path: Path,
    volunteer_name: str,
    is_ready: bool,
) -> bool:
    new_status = "Yes" if is_ready else "No"
    target_key = normalized_name(volunteer_name)
    if not target_key:
        return False

    if supabase_enabled:
        updated = False
        for record in load_records("registered_volunteers"):
            if normalized_name(record.get("name")) == target_key:
                record_id = str(
                    record.get("record_id") or record.get("id") or ""
                ).strip()
                if record_id:
                    updated_rec = {k: v for k, v in record.items() if k != "record_id"}
                    updated_rec["availability"] = new_status
                    save_record("registered_volunteers", record_id, updated_rec)
                    updated = True
        if updated:
            return True

    if not volunteer_path.is_file() or volunteer_path.stat().st_size == 0:
        return False

    with volunteer_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    name_col = next(
        (c for c in fieldnames if c.strip().casefold() in {"name", "volunteer_name"}),
        None,
    )
    avail_col = next(
        (
            c
            for c in fieldnames
            if c.strip().casefold() in {"availability", "availability_status", "status"}
        ),
        None,
    )
    if not name_col or not avail_col:
        return False

    updated = False
    for row in rows:
        if normalized_name(row.get(name_col)) == target_key:
            row[avail_col] = new_status
            updated = True

    if not updated:
        return False

    temporary_path = volunteer_path.with_name(
        f"{volunteer_path.name}.{uuid.uuid4().hex}.tmp"
    )
    try:
        with temporary_path.open("w", encoding="utf-8-sig", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        temporary_path.replace(volunteer_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    load_volunteer_data.clear()
    return True


def load_volunteer_applications(applications_path: Path) -> list[dict]:
    if supabase_enabled:
        applications = load_records("volunteer_applications")
    elif applications_path.is_file():
        with applications_path.open("r", encoding="utf-8-sig", newline="") as source:
            applications = list(csv.DictReader(source))
    else:
        applications = []

    return [
        {
            **application,
            "application_id": str(
                application.get("application_id")
                or application.get("record_id")
                or ""
            ).strip(),
            "name": str(application.get("name") or "").strip(),
            "phone": str(application.get("phone") or "").strip(),
            "location": str(application.get("location") or "").strip(),
            "skills": str(application.get("skills") or "").strip(),
            "transport": str(application.get("transport") or "").strip(),
            "volunteer_interest": str(
                application.get("volunteer_interest") or "Emergency response"
            ).strip(),
            "availability": str(application.get("availability") or "Yes").strip(),
            "status": str(application.get("status") or "Pending").strip(),
        }
        for application in applications
        if str(application.get("status") or "Pending").strip().casefold()
        == "pending"
    ]


def save_volunteer_application(
    applications_path: Path,
    application: dict,
) -> None:
    application_id = str(application.get("application_id") or "").strip()
    if not application_id:
        raise ValueError("A volunteer application ID is required.")
    if supabase_enabled:
        save_record("volunteer_applications", application_id, application)
        return

    required_columns = {
        "application_id",
        "name",
        "phone",
        "location",
        "skills",
        "transport",
        "availability",
        "status",
    }
    existing_columns = [
        "application_id",
        "name",
        "phone",
        "location",
        "skills",
        "transport",
        "volunteer_interest",
        "availability",
        "status",
    ]
    existing_applications = []
    if applications_path.is_file():
        with applications_path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if reader.fieldnames and required_columns.issubset(reader.fieldnames):
                existing_columns = list(reader.fieldnames)
                if "volunteer_interest" not in existing_columns:
                    existing_columns.append("volunteer_interest")
                existing_applications = list(reader)
            elif reader.fieldnames:
                raise ValueError(
                    f"{applications_path.name} has an unsupported header."
                )

    rows = []
    replaced = False
    for existing in existing_applications:
        if existing.get("application_id") == application_id:
            rows.append({**existing, **application})
            replaced = True
        else:
            rows.append(existing)
    if not replaced:
        rows.append(application)

    applications_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = applications_path.with_name(
        f"{applications_path.name}.{uuid.uuid4().hex}.tmp"
    )
    try:
        with temporary_path.open("w", encoding="utf-8-sig", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=existing_columns)
            writer.writeheader()
            writer.writerows(
                {
                    column: row.get(column, "") or ""
                    for column in existing_columns
                }
                for row in rows
            )
        temporary_path.replace(applications_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


COMMUNITY_RECORD_COLUMNS = {
    "volunteer_activities": (
        "record_id",
        "volunteer_username",
        "volunteer_name",
        "title",
        "activity_type",
        "activity_date",
        "activity_time",
        "location",
        "description",
        "status",
        "attendees",
        "submitted_at",
    ),
    "volunteer_pps_assignments": (
        "record_id",
        "volunteer_username",
        "volunteer_name",
        "pps_id",
        "pps_name",
        "pps_address",
        "status",
        "assigned_by_username",
        "assigned_at",
    ),
    "volunteer_activity_assignments": (
        "record_id",
        "activity_id",
        "volunteer_usernames",
        "assigned_by_username",
        "assigned_at",
    ),
}


def community_records_path(dataset: str) -> Path:
    filenames = {
        "volunteer_activities": "muar_volunteer_activities.csv",
        "volunteer_pps_assignments": "muar_volunteer_pps_assignments.csv",
        "volunteer_activity_assignments": (
            "muar_volunteer_activity_assignments.csv"
        ),
    }
    if dataset not in filenames:
        raise ValueError(f"Unsupported volunteer community dataset: {dataset}")
    return Path(
        st.session_state.get(
            f"{dataset}_path",
            Path(__file__).resolve().with_name(filenames[dataset]),
        )
    )


def load_community_records(dataset: str, records_path: Path) -> list[dict]:
    if dataset not in COMMUNITY_RECORD_COLUMNS:
        raise ValueError(f"Unsupported volunteer community dataset: {dataset}")
    if supabase_enabled:
        records = load_records(dataset)
    elif records_path.is_file():
        with records_path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            expected_columns = set(COMMUNITY_RECORD_COLUMNS[dataset])
            if reader.fieldnames and set(reader.fieldnames) != expected_columns:
                raise ValueError(
                    f"{records_path.name} has an unsupported header."
                )
            records = list(reader)
    else:
        records = []

    if dataset == "volunteer_activities":
        for record in records:
            attendees = record.get("attendees", [])
            if isinstance(attendees, str):
                try:
                    attendees = json.loads(attendees) if attendees else []
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Activity {record.get('record_id', '')} has invalid RSVP data."
                    ) from error
            if not isinstance(attendees, list) or not all(
                isinstance(username, str) for username in attendees
            ):
                raise ValueError(
                    f"Activity {record.get('record_id', '')} has invalid RSVP data."
                )
            record["attendees"] = attendees
    elif dataset == "volunteer_activity_assignments":
        for record in records:
            volunteer_usernames = record.get("volunteer_usernames", [])
            if isinstance(volunteer_usernames, str):
                try:
                    volunteer_usernames = (
                        json.loads(volunteer_usernames)
                        if volunteer_usernames
                        else []
                    )
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Activity assignment {record.get('record_id', '')} "
                        "has invalid volunteer data."
                    ) from error
            if not isinstance(volunteer_usernames, list) or not all(
                isinstance(username, str) for username in volunteer_usernames
            ):
                raise ValueError(
                    f"Activity assignment {record.get('record_id', '')} "
                    "has invalid volunteer data."
                )
            record["volunteer_usernames"] = volunteer_usernames
    return records


def save_community_record(
    dataset: str,
    records_path: Path,
    record: dict,
) -> None:
    if dataset not in COMMUNITY_RECORD_COLUMNS:
        raise ValueError(f"Unsupported volunteer community dataset: {dataset}")
    record_id = str(record.get("record_id") or "").strip()
    if not record_id:
        raise ValueError("A volunteer community record ID is required.")

    record_data = {
        column: record.get(column, "")
        for column in COMMUNITY_RECORD_COLUMNS[dataset]
    }
    record_data["record_id"] = record_id
    if dataset == "volunteer_activities":
        attendees = record_data.get("attendees") or []
        if not isinstance(attendees, list) or not all(
            isinstance(username, str) for username in attendees
        ):
            raise ValueError("Activity RSVPs must be a list of usernames.")
        record_data["attendees"] = list(dict.fromkeys(attendees))
    elif dataset == "volunteer_activity_assignments":
        volunteer_usernames = record_data.get("volunteer_usernames") or []
        if not isinstance(volunteer_usernames, list) or not all(
            isinstance(username, str) for username in volunteer_usernames
        ):
            raise ValueError(
                "Activity assignments must be a list of volunteer usernames."
            )
        record_data["volunteer_usernames"] = list(
            dict.fromkeys(volunteer_usernames)
        )

    if supabase_enabled:
        save_record(
            dataset,
            record_id,
            {key: value for key, value in record_data.items() if key != "record_id"},
        )
        return

    records = load_community_records(dataset, records_path)
    updated = False
    for existing in records:
        if str(existing.get("record_id") or "").strip() == record_id:
            existing.update(record_data)
            updated = True
            break
    if not updated:
        records.append(record_data)

    records_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = records_path.with_name(
        f"{records_path.name}.{uuid.uuid4().hex}.tmp"
    )
    try:
        with temporary_path.open("w", encoding="utf-8-sig", newline="") as target:
            writer = csv.DictWriter(
                target,
                fieldnames=COMMUNITY_RECORD_COLUMNS[dataset],
            )
            writer.writeheader()
            for saved_record in records:
                csv_record = {
                    column: saved_record.get(column, "")
                    for column in COMMUNITY_RECORD_COLUMNS[dataset]
                }
                list_column = {
                    "volunteer_activities": "attendees",
                    "volunteer_activity_assignments": "volunteer_usernames",
                }.get(dataset)
                if list_column:
                    csv_record[list_column] = json.dumps(
                        csv_record[list_column] or [],
                        ensure_ascii=False,
                    )
                writer.writerow(csv_record)
        temporary_path.replace(records_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def analyze_report(
    message: str,
    models,
    volunteers: pd.DataFrame,
    registered_volunteers: list,
    availability_state,
    pps_data: pd.DataFrame,
    resource_inventory: pd.DataFrame,
    reported_area: str = "",
) -> dict | None:
    (
        vectorizer,
        incident_model,
        urgency_model,
        priority_model,
        demand_model,
        training_features,
        training_count,
        _,
        location_aliases,
    ) = models
    features = vectorizer.transform([message])
    similarity = float(cosine_similarity(features, training_features).max())
    has_model_match = similarity >= 0.25
    incident = infer_incident_from_text(message) or (
        str(incident_model.predict(features)[0]) if has_model_match else None
    )
    if incident is None:
        incident = "Unclassified"

    urgency_rank = (
        max(0, min(100, round(float(urgency_model.predict(features)[0]))))
        if has_model_match
        else None
    )
    model_priority = str(priority_model.predict(features)[0]) if has_model_match else "Low"
    reported_count = extract_people_count(message)
    estimated_demand = (
        reported_count
        if reported_count is not None
        else (
            max(1, round(float(demand_model.predict(features)[0])))
            if has_model_match
            else None
        )
    )
    location = extract_location(message, location_aliases) or reported_area.strip() or None
    special_needs = extract_special_needs(message)
    emergency_level, triage_reason = classify_emergency_level(
        message,
        model_priority,
        reported_count,
        special_needs,
    )
    if incident == "Unclassified":
        emergency_level = "Unclassified"
        triage_reason = "Incident details are insufficient to classify urgency."
    recommendations = recommend_volunteers(
        incident,
        model_priority,
        location,
        special_needs,
        volunteers,
        registered_volunteers,
        availability_state,
        pps_data,
    )
    pps_suggestions = recommend_pps_facilities(
        location,
        incident,
        special_needs,
        pps_data,
    )
    resource_requests = extract_requested_resources(
        message,
        incident,
        special_needs,
        reported_count,
    )
    resource_matches = match_requested_resources(
        resource_requests,
        resource_inventory,
        location,
    )
    normalized_message = message.casefold()
    injury_status_known = any(
        term in normalized_message
        for term in (
            "injur", "hurt", "cedera", "sakit", "medical", "perubatan",
            "no injury", "no injuries", "tiada kecederaan", "tidak cedera",
        )
    )
    missing_details = []
    if incident == "Unclassified":
        missing_details.append("what happened or the type of incident")
    if not location:
        missing_details.append("exact location or area")
    if not reported_count:
        missing_details.append("number of people affected")
    if not injury_status_known:
        missing_details.append("whether anyone is injured or has special needs")
    return {
        "incident": incident,
        "incident_type": incident,
        "urgency_rank": urgency_rank,
        "priority": emergency_level,
        "emergency_level": emergency_level,
        "triage_reason": triage_reason,
        "model_priority": model_priority,
        "people_count": reported_count,
        "estimated_demand": estimated_demand,
        "location": location or "",
        "special_needs": special_needs,
        "injuries_or_special_needs": special_needs,
        "requested_resources": resource_requests,
        "matched_resources": resource_matches,
        "volunteers": recommendations,
        "pps_suggestions": pps_suggestions,
        "missing_details": missing_details,
        "training_count": training_count,
        "response_language": detect_report_language(message),
    }


@st.dialog("Volunteer suggestions / Cadangan sukarelawan", width="large")
def show_volunteer_suggestions(
    report_id: str,
    volunteers: list[dict] | None,
) -> None:
    with st.container(key="volunteer_suggestions_content"):
        st.caption(report_id)
        if volunteers is None:
            st.error(
                t(
                    "Volunteer suggestions could not be calculated for this report.",
                    "Cadangan sukarelawan tidak dapat dikira untuk laporan ini.",
                )
            )
        elif not volunteers:
            st.info(
                t(
                    "No available volunteer with a matching skill was found.",
                    "Tiada sukarelawan tersedia dengan kemahiran sepadan ditemui.",
                )
            )
        else:
            for volunteer in volunteers:
                with st.container(border=True):
                    st.markdown(f"**{volunteer['name']}**")
                    location = volunteer["location"]
                    if volunteer["location_match"]:
                        location += f" · {t('Same area', 'Kawasan sama')}"
                    if volunteer["distance_km"] is not None:
                        location += f" · {volunteer['distance_km']:.1f} km"
                    st.caption(
                        f"{location} · {t('Available', 'Tersedia')}"
                    )
                    if volunteer["skills"]:
                        st.caption(
                            f"{t('Relevant skills', 'Kemahiran berkaitan')}: "
                            + ", ".join(skill.title() for skill in volunteer["skills"])
                        )

        st.caption(
            t(
                "Suggestions only. Confirm availability with a coordinator; no volunteer has been assigned.",
                "Cadangan sahaja. Sahkan ketersediaan dengan penyelaras; tiada sukarelawan ditugaskan.",
            )
        )


def format_missing_followup(analysis: dict) -> str:
    labels = {
        "what happened or the type of incident": ("what happened", "apa yang berlaku"),
        "exact location or area": ("the exact location or area", "lokasi atau kawasan tepat"),
        "number of people affected": ("how many people are affected", "jumlah orang yang terjejas"),
        "whether anyone is injured or has special needs": (
            "whether anyone is injured or needs special assistance",
            "sama ada sesiapa cedera atau memerlukan bantuan khas",
        ),
    }
    requested = [
        labels[item][1 if analysis["response_language"] == "Bahasa Melayu" else 0]
        for item in analysis["missing_details"]
        if item in labels
    ]
    if not requested:
        return ""
    if analysis["response_language"] == "Bahasa Melayu":
        return "Boleh maklumkan " + ", ".join(requested) + "?"
    return "Could you share " + ", ".join(requested) + "?"


def report_assistant_reply(analysis: dict | None) -> str:
    if analysis is None:
        return t(
            "I need a little more detail before I can estimate the incident type. "
            "Please share your exact location, what happened, how many people are affected, "
            "and any injuries or special needs. Call 999 if anyone is in immediate danger.",
            "Saya perlukan sedikit maklumat lagi sebelum menganggarkan jenis kejadian. "
            "Sila nyatakan lokasi tepat, apa yang berlaku, jumlah orang terjejas serta "
            "kecederaan atau keperluan khas. Telefon 999 jika sesiapa berada dalam bahaya segera."
        )

    is_malay = analysis["response_language"] == "Bahasa Melayu"
    incident_labels = {
        "Flood": ("flood", "banjir"),
        "Fire / Smoke": ("fire or smoke", "kebakaran atau asap"),
        "Storm / Fallen Tree": ("storm or fallen tree", "ribut atau pokok tumbang"),
        "Landslide": ("landslide", "tanah runtuh"),
        "Utility Outage / Isolation": ("utility outage", "gangguan utiliti"),
        "Storm / Roof Damage": ("storm or roof damage", "ribut atau kerosakan bumbung"),
        "Unclassified": ("incident needing clarification", "kejadian yang perlu dijelaskan"),
    }
    incident = incident_labels.get(
        analysis["incident_type"],
        (analysis["incident_type"], analysis["incident_type"]),
    )[1 if is_malay else 0]
    location = analysis["location"] or (
        "belum dikenal pasti" if is_malay else "not identified"
    )
    if analysis["people_count"] is not None:
        people = str(analysis["people_count"])
    elif analysis["estimated_demand"] is not None:
        people = (
            f"kira-kira {analysis['estimated_demand']} (anggaran)"
            if is_malay
            else f"about {analysis['estimated_demand']} (estimate)"
        )
    else:
        people = "belum dinyatakan" if is_malay else "not stated"
    need_labels = {
        "children": ("children", "kanak-kanak"),
        "older adults / OKU": ("older adults / OKU", "warga emas / OKU"),
        "mobility assistance": ("mobility assistance", "bantuan pergerakan"),
        "medical or injury": ("medical needs or injuries", "keperluan perubatan atau kecederaan"),
        "pregnancy": ("pregnancy", "kehamilan"),
        "no injuries reported": ("no injuries reported", "tiada kecederaan dilaporkan"),
    }
    needs = ", ".join(
        need_labels.get(need, (need, need))[1 if is_malay else 0]
        for need in analysis["special_needs"]
    ) or ("tiada dinyatakan" if is_malay else "none mentioned")
    priority = analysis["emergency_level"]
    priority_label = {
        "Critical": ("critical", "kritikal"),
        "High": ("high", "tinggi"),
        "Medium": ("medium", "sederhana"),
        "Moderate": ("moderate", "sederhana"),
        "Low": ("low", "rendah"),
        "Unclassified": ("needs clarification", "perlu penjelasan"),
    }.get(priority, (priority, priority))[1 if is_malay else 0]
    followup = format_missing_followup(analysis)
    if is_malay:
        return (
            f"**Ringkasan laporan:** Kejadian: {incident}; lokasi: {location}; "
            f"orang terjejas: {people}; kecederaan atau keperluan khas: {needs}.\n\n"
            f"Anggaran tahap kecemasan: **{priority_label}**. Ini bukan penilaian rasmi. "
            f"{followup} Telefon 999 jika nyawa dalam bahaya segera."
        )
    return (
        f"**Report summary:** Incident: {incident}; location: {location}; "
        f"people affected: {people}; injuries or special needs: {needs}.\n\n"
        f"Estimated emergency level: **{priority_label}**. This is not an official assessment. "
        f"{followup} Call 999 if anyone is in immediate danger."
    )


def redact_report_text(message: str) -> str:
    redacted = re.sub(
        r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b",
        "[email removed]",
        message,
    )
    redacted = re.sub(
        r"(?<!\w)(?:\+?60|0)?1[0-9](?:[\s-]?\d){7,8}(?!\w)",
        "[phone removed]",
        redacted,
    )
    name_pattern = re.compile(
        r"(?i:\b(?:my name is|i am called|nama saya|saya bernama)\s+)"
        r"([\w'-]+(?:\s+[\w'-]+){0,2})"
    )
    non_name_starts = {
        "help", "injured", "missing", "trapped", "safe", "in", "at", "from",
        "near", "alone", "stuck", "hurt",
    }

    def remove_name(match: re.Match) -> str:
        if match.group(1).split()[0].casefold() in non_name_starts:
            return match.group(0)
        return "[name removed]"

    return name_pattern.sub(remove_name, redacted)


def detect_report_language(message: str) -> str:
    words = set(re.findall(r"[a-z]+", message.casefold()))
    malay_words = {
        "ada", "air", "awak", "bantuan", "banjir", "balak", "di", "dah",
        "kami", "kayu", "keluarga", "mangsa", "orang", "rumah", "saya",
        "terdapat", "terjatuh", "tolong", "perlukan", "kecemasan", "cedera",
        "terperangkap", "nak", "kawasan",
    }
    english_words = {
        "a", "are", "family", "flood", "help", "injured", "is", "need",
        "people", "please", "the", "there", "trapped", "we", "water",
    }
    malay_score = len(words & malay_words)
    english_score = len(words & english_words)
    if malay_score == english_score:
        return "Bahasa Melayu" if st.session_state.lang == "BM" else "English"
    return "Bahasa Melayu" if malay_score > english_score else "English"


def generate_ai_reply(report_text: str, analysis: dict | None) -> str:
    try:
        api_key = str(st.secrets["GEMINI_API_KEY"]).strip()
    except (FileNotFoundError, KeyError) as error:
        raise RuntimeError(
            "Configure GEMINI_API_KEY in .streamlit/secrets.toml to enable AI replies."
        ) from error
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is empty. Configure it in .streamlit/secrets.toml."
        )
    model = str(st.secrets.get("GEMINI_MODEL", "gemini-3.5-flash-lite")).strip()

    safe_analysis = None
    if analysis is not None:
        safe_analysis = {
            "incident": analysis["incident"],
            "relative_priority": analysis["priority"],
            "location": analysis["location"],
            "people_count": analysis["people_count"] or analysis["estimated_demand"],
            "people_count_is_estimated": analysis["people_count"] is None,
            "special_needs": analysis["special_needs"],
            "requested_resources": analysis["requested_resources"],
            "emergency_level": analysis["emergency_level"],
            "triage_reason": analysis["triage_reason"],
            "missing_details": analysis["missing_details"],
            "pps_suggestions": [
                {
                    "name": centre["name"],
                    "distance_km": centre["distance_km"],
                    "matched_facilities": centre["matched_facilities"],
                    "recorded_status": centre["status"],
                }
                for centre in analysis["pps_suggestions"]
            ],
        }

    language = detect_report_language(report_text)
    system_instruction = (
        "You are MUAR Smart Volunteer, a calm, empathetic emergency-report assistant. "
        f"Reply naturally in {language}. Use the provided local analysis as the source "
        "of truth; do not change its incident category, emergency level, counts, location, "
        "or inventory quantities. "
        "If analysis is null, ask concise follow-up questions. When the local analysis "
        "shows missing details, refer the user to the follow-up question in the card "
        "instead of repeating it. Give brief, practical safety advice relevant to the "
        "incident, using a short numbered list when several steps are useful. Ask for "
        "the location, number of people affected, and injuries or special needs when "
        "those details are missing. Keep the reply concise and focus on information "
        "the person reporting needs to understand. Do not reveal volunteer matching, "
        "volunteer identity, availability, skills, assignments, or internal inventory. "
        "Tell the user a coordinator will review the report after submission if asked "
        "about responders. "
        "Never claim that responders were contacted, a volunteer was dispatched, or a "
        "PPS has live capacity/occupancy. PPS results are suggestions only. "
        "Do not invent resources or facts. Advise calling 999 for immediate danger."
    )
    user_content = json.dumps(
        {
            "report": redact_report_text(report_text),
            "local_analysis": safe_analysis,
        },
        ensure_ascii=False,
    )
    return generate_content(system_instruction, user_content, api_key, model)


def report_conversational_reply(analysis: dict | None) -> str:
    if analysis is None:
        return report_assistant_reply(None)
    if analysis["response_language"] == "Bahasa Melayu":
        return "Terima kasih, saya sudah susun maklumat laporan ini untuk semakan."
    return "Thanks, I’ve organized the report details for review."


def render_report_step(number: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class='how-row'>
            <div class='how-number'>{number}</div>
            <div>
                <h4 class='how-step-title'>{title}</h4>
                <p class='how-step-body'>{description}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_report_triage(
    analysis: dict,
    message_index: int,
) -> None:
    is_malay = analysis["response_language"] == "Bahasa Melayu"

    def label(english: str, malay: str) -> str:
        return malay if is_malay else english

    incident_labels = {
        "Flood": ("Flood", "Banjir"),
        "Fire / Smoke": ("Fire / smoke", "Kebakaran / asap"),
        "Storm / Fallen Tree": ("Storm / fallen tree", "Ribut / pokok tumbang"),
        "Landslide": ("Landslide", "Tanah runtuh"),
        "Utility Outage / Isolation": (
            "Utility outage / isolation",
            "Gangguan utiliti / terputus hubungan",
        ),
        "Storm / Roof Damage": ("Storm / roof damage", "Ribut / kerosakan bumbung"),
        "Unclassified": ("Needs more details", "Perlu maklumat lanjut"),
    }
    severity_labels = {
        "Critical": ("Critical", "Kritikal"),
        "High": ("High", "Tinggi"),
        "Medium": ("Medium", "Sederhana"),
        "Low": ("Low", "Rendah"),
        "Unclassified": ("Unclassified", "Belum dikelaskan"),
    }
    need_labels = {
        "children": ("children", "kanak-kanak"),
        "older adults / OKU": ("older adults / OKU", "warga emas / OKU"),
        "mobility assistance": ("mobility assistance", "bantuan pergerakan"),
        "medical or injury": ("injuries / medical needs", "kecederaan / keperluan perubatan"),
        "pregnancy": ("pregnancy", "kehamilan"),
        "no injuries reported": ("no injuries reported", "tiada kecederaan dilaporkan"),
    }
    incident = incident_labels.get(
        analysis["incident_type"],
        (analysis["incident_type"], analysis["incident_type"]),
    )
    severity = severity_labels.get(
        analysis["emergency_level"],
        (analysis["emergency_level"], analysis["emergency_level"]),
    )
    if analysis["people_count"] is not None:
        affected_count = str(analysis["people_count"])
        count_note = label("reported", "dilaporkan")
    elif analysis["estimated_demand"] is not None:
        affected_count = f"~{analysis['estimated_demand']}"
        count_note = label("local estimate", "anggaran setempat")
    else:
        affected_count = label("Not stated", "Belum dinyatakan")
        count_note = ""
    needs = [
        need_labels.get(item, (item, item))[1 if is_malay else 0]
        for item in analysis["injuries_or_special_needs"]
    ]
    requested_items = [
        item["requested_item"] for item in analysis["requested_resources"]
    ]
    location = analysis["location"] or label("Not detected", "Belum dikesan")

    with st.container(border=True, key=f"report_triage_{message_index}"):
        st.markdown(
            "#### :material/assignment_turned_in: "
            + label("Report summary", "Ringkasan laporan")
        )
        st.caption(
            label(
                "This is an automated estimate, not an official emergency assessment. A coordinator will review your report after you submit it.",
                "Ini anggaran automatik, bukan penilaian kecemasan rasmi. Penyelaras akan menyemak laporan selepas anda menghantarnya.",
            )
        )

        incident_col, severity_col = st.columns(2)
        incident_col.metric(label("Incident", "Kejadian"), incident[1 if is_malay else 0])
        severity_col.metric(label("Priority", "Keutamaan"), severity[1 if is_malay else 0])
        location_col, affected_col = st.columns(2)
        location_col.metric(label("Location", "Lokasi"), location)
        affected_col.metric(label("People affected", "Orang terjejas"), affected_count)
        if count_note:
            st.caption(
                f"{label('Affected people', 'Orang terjejas')}: {count_note}."
            )
        st.caption(
            localize_triage_reason(
                analysis["triage_reason"],
                analysis["response_language"],
            )
        )
        st.error(
            label(
                "Call 999 if anyone is in immediate life danger.",
                "Telefon 999 jika nyawa sesiapa dalam bahaya segera.",
            ),
            icon=":material/emergency:",
        )

        with st.container(border=True, key=f"report_needs_{message_index}"):
            st.markdown(
                "##### :material/medical_services: "
                + label("Needs identified", "Keperluan dikenal pasti")
            )
            st.write(
                f"**{label('Injuries / special needs', 'Kecederaan / keperluan khas')}:** "
                + (", ".join(needs) or label("Not mentioned", "Tidak dinyatakan"))
            )
            st.write(
                f"**{label('Requested support', 'Bantuan diminta')}:** "
                + (", ".join(requested_items) or label("Not detected yet", "Belum dikenal pasti"))
            )

        with st.container(border=True, key=f"report_pps_matches_{message_index}"):
            st.markdown(
                "##### :material/location_on: "
                + label("Nearby relief centres", "PPS berhampiran")
            )
            if not analysis["pps_suggestions"]:
                st.write(label("No centre is listed for this area.", "Tiada pusat direkodkan untuk kawasan ini."))
            for centre in analysis["pps_suggestions"]:
                facilities = centre["matched_facilities"]
                st.markdown(
                    f"**{centre['name']}** · {centre['distance_km']:.1f} km · "
                    f"{centre['travel_time_mins']:.0f} min"
                )
                st.caption(
                    ", ".join(facilities)
                    if facilities
                    else label("No matching facility listed", "Tiada kemudahan sepadan direkodkan")
                )
            st.caption(
                label(
                    "Recorded status and facilities are not live capacity information.",
                    "Status dan kemudahan direkodkan bukan maklumat kapasiti semasa.",
                )
            )

        followup = format_missing_followup(analysis)
        if followup:
            st.info(followup, icon=":material/help:")


REPORT_CSV_COLUMNS = (
    "report_id",
    "timestamp",
    "submitted_at",
    "reporter_name",
    "reporter_phone",
    "reporter_area",
    "report_text",
    "incident_type",
    "incident",
    "emergency_level",
    "priority",
    "triage_reason",
    "urgency_rank",
    "location",
    "affected_people",
    "people_count",
    "demand_source",
    "injuries_or_special_needs",
    "special_needs",
    "requested_resources",
    "suggested_volunteers",
    "volunteer_suggestions",
    "matched_resources",
    "pps_suggestions",
    "status",
    "assigned_volunteer_username",
    "assigned_volunteer",
    "field_notes",
)


def create_report_record(
    report_text: str,
    analysis: dict | None,
    reporter_name: str,
    reporter_phone: str,
    reporter_area: str = "",
) -> dict:
    now = datetime.now().astimezone()
    submitted_at = now.isoformat(timespec="seconds")
    if analysis is None:
        analysis = {
            "incident": "",
            "incident_type": "",
            "priority": "Unclassified",
            "emergency_level": "Unclassified",
            "triage_reason": "",
            "urgency_rank": "",
            "location": "",
            "people_count": None,
            "estimated_demand": "",
            "special_needs": [],
            "injuries_or_special_needs": [],
            "requested_resources": [],
            "matched_resources": [],
            "volunteers": [],
            "pps_suggestions": [],
        }
    return {
        "report_id": f"MUAR-{now.strftime('%Y%m%d')}-{uuid.uuid4().hex[:8].upper()}",
        "timestamp": submitted_at,
        "submitted_at": submitted_at,
        "reporter_name": reporter_name.strip(),
        "reporter_phone": reporter_phone.strip(),
        "reporter_area": reporter_area.strip(),
        "report_text": report_text,
        "incident_type": analysis.get("incident_type", analysis["incident"]),
        "incident": analysis["incident"],
        "emergency_level": analysis.get("emergency_level", analysis["priority"]),
        "priority": analysis["priority"],
        "triage_reason": analysis.get("triage_reason", ""),
        "urgency_rank": analysis["urgency_rank"],
        "location": analysis["location"],
        "affected_people": (
            analysis["people_count"] if analysis["people_count"] is not None else ""
        ),
        "people_count": (
            analysis["people_count"]
            if analysis["people_count"] is not None
            else analysis.get("estimated_demand", "")
        ),
        "demand_source": (
            "reported"
            if analysis["people_count"] is not None
            else (
                "ML estimate"
                if analysis.get("estimated_demand") not in (None, "")
                else ""
            )
        ),
        "injuries_or_special_needs": json.dumps(
            analysis.get("injuries_or_special_needs", analysis["special_needs"]),
            ensure_ascii=False,
        ),
        "special_needs": json.dumps(analysis["special_needs"], ensure_ascii=False),
        "requested_resources": json.dumps(
            analysis.get("requested_resources", []),
            ensure_ascii=False,
        ),
        "suggested_volunteers": json.dumps(analysis["volunteers"], ensure_ascii=False),
        "volunteer_suggestions": json.dumps(
            analysis["volunteers"],
            ensure_ascii=False,
        ),
        "matched_resources": json.dumps(
            analysis.get("matched_resources", []),
            ensure_ascii=False,
        ),
        "pps_suggestions": json.dumps(
            analysis["pps_suggestions"],
            ensure_ascii=False,
        ),
        "status": (
            "Pending coordinator review"
            if (analysis.get("incident_type") or analysis.get("incident"))
            and analysis.get("incident_type", analysis.get("incident")) != "Unclassified"
            else "Pending coordinator review - triage incomplete"
        ),
        "assigned_volunteer_username": "",
        "assigned_volunteer": "",
        "field_notes": "",
    }


LEGACY_REPORT_COLUMN_ALIASES = {
    "id": "report_id",
    "created_at": "timestamp",
    "reporter": "reporter_name",
    "phone": "reporter_phone",
    "phone_norm": "reporter_phone",
    "area": "reporter_area",
    "location_std": "location",
    "location_raw": "location",
    "message": "report_text",
    "raw_message": "report_text",
    "disaster_type": "incident_type",
    "priority_level": "emergency_level",
    "headcount": "affected_people",
    "people": "affected_people",
    "special_need": "special_needs",
    "notes": "field_notes",
    "assigned_to": "assigned_volunteer",
    "volunteer_name": "assigned_volunteer",
    "volunteer_username": "assigned_volunteer_username",
}


def migrate_report_csv(report_path: Path, existing_columns: list[str]) -> None:
    normalized_headers = [
        str(col or "").strip().casefold() for col in existing_columns
    ]

    temporary_path = report_path.with_name(
        f"{report_path.name}.{uuid.uuid4().hex}.tmp"
    )
    try:
        with report_path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            with temporary_path.open("w", encoding="utf-8-sig", newline="") as target:
                writer = csv.DictWriter(target, fieldnames=REPORT_CSV_COLUMNS)
                writer.writeheader()
                for old_record in reader:
                    mapped_record: dict[str, str] = {}
                    for raw_key, raw_val in old_record.items():
                        key_clean = str(raw_key or "").strip()
                        key_lower = key_clean.casefold()
                        val_str = "" if raw_val is None else str(raw_val).strip()

                        target_col = (
                            key_clean
                            if key_clean in REPORT_CSV_COLUMNS
                            else LEGACY_REPORT_COLUMN_ALIASES.get(key_lower)
                        )
                        if target_col and not mapped_record.get(target_col):
                            mapped_record[target_col] = val_str

                    record = {
                        column: mapped_record.get(column, "")
                        for column in REPORT_CSV_COLUMNS
                    }
                    record["timestamp"] = record["timestamp"] or record["submitted_at"]
                    record["submitted_at"] = record["submitted_at"] or record["timestamp"]
                    record["incident_type"] = record["incident_type"] or record["incident"]
                    record["incident"] = record["incident"] or record["incident_type"]
                    record["emergency_level"] = (
                        record["emergency_level"] or record["priority"]
                    )
                    record["priority"] = record["priority"] or record["emergency_level"]
                    record["location"] = record["location"] or record["reporter_area"]
                    record["affected_people"] = (
                        record["affected_people"]
                        or (
                            record["people_count"]
                            if record["demand_source"] == "reported"
                            else ""
                        )
                    )
                    record["people_count"] = record["people_count"] or record["affected_people"]
                    record["injuries_or_special_needs"] = (
                        record["injuries_or_special_needs"] or record["special_needs"]
                    )
                    record["special_needs"] = (
                        record["special_needs"] or record["injuries_or_special_needs"]
                    )
                    record["suggested_volunteers"] = (
                        record["suggested_volunteers"] or record["volunteer_suggestions"]
                    )
                    record["volunteer_suggestions"] = (
                        record["volunteer_suggestions"] or record["suggested_volunteers"]
                    )
                    record["status"] = normalize_report_status(
                        record["status"] or "Pending"
                    )
                    writer.writerow(record)
        temporary_path.replace(report_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def append_report_to_csv(report_path: Path, report: dict) -> None:
    file_exists = report_path.exists() and report_path.stat().st_size > 0
    if file_exists:
        with report_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
            existing_columns = next(csv.reader(csv_file), [])
        if tuple(existing_columns) != REPORT_CSV_COLUMNS:
            migrate_report_csv(report_path, existing_columns)

    with report_path.open("a", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=REPORT_CSV_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(report)


def save_submitted_report(report_path: Path, report: dict) -> None:
    report_id = str(report.get("report_id", "")).strip()
    if not report_id:
        raise ValueError("A report ID is required to update a submitted report.")

    record_data = {
        key: value for key, value in report.items() if key != "record_id"
    }
    if supabase_enabled:
        save_record("submitted_reports", report_id, record_data)
        return

    if not report_path.is_file():
        raise FileNotFoundError(f"Submitted report file not found: {report_path}")
    with report_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        existing_columns = next(csv.reader(csv_file), [])
    if tuple(existing_columns) != REPORT_CSV_COLUMNS:
        migrate_report_csv(report_path, existing_columns)

    with report_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        records = list(csv.DictReader(csv_file))
    for existing_record in records:
        if str(existing_record.get("report_id", "")).strip() == report_id:
            existing_record.update(
                {
                    column: str(record_data.get(column, "") or "")
                    for column in REPORT_CSV_COLUMNS
                }
            )
            break
    else:
        new_row = {
            column: str(record_data.get(column, "") or "")
            for column in REPORT_CSV_COLUMNS
        }
        new_row["report_id"] = report_id
        new_row["timestamp"] = (
            new_row["timestamp"]
            or new_row["submitted_at"]
            or datetime.now().astimezone().isoformat(timespec="seconds")
        )
        new_row["submitted_at"] = new_row["submitted_at"] or new_row["timestamp"]
        new_row["incident"] = new_row["incident"] or new_row["incident_type"]
        new_row["incident_type"] = new_row["incident_type"] or new_row["incident"]
        new_row["priority"] = new_row["priority"] or new_row["emergency_level"]
        new_row["emergency_level"] = new_row["emergency_level"] or new_row["priority"]
        new_row["status"] = normalize_report_status(new_row["status"] or "Pending")
        records.append(new_row)
    temporary_path = report_path.with_name(
        f"{report_path.name}.{uuid.uuid4().hex}.tmp"
    )
    try:
        with temporary_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=REPORT_CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(records)
        temporary_path.replace(report_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


REPORT_DASHBOARD_COLUMNS = (
    "report_id",
    "reporter_phone",
    "timestamp",
    "incident_type",
    "location",
    "affected_people",
    "urgency_rank",
    "emergency_level",
    "status",
    "source_message",
    "assigned_volunteer_username",
    "assigned_volunteer",
    "field_notes",
)

REPORT_STATUS_OPTIONS = ("Pending", "In Progress", "Resolved")
REPORT_STATUS_MAP = {
    "pending triage": "Pending",
    "pending dispatch": "Pending",
    "pending coordinator review": "Pending",
    "pending": "Pending",
    "in progress": "In Progress",
    "verifying": "In Progress",
    "team dispatched": "In Progress",
    "on-site rescue": "In Progress",
    "resolved": "Resolved",
    "merged (duplicate)": "Resolved",
    "closed": "Resolved",
    "complete": "Resolved",
    "completed": "Resolved",
}


def normalize_report_status(status: str) -> str:
    return REPORT_STATUS_MAP.get(status.strip().casefold(), "Pending")


def submitted_report_for_dashboard(report: dict) -> dict:
    affected_people = report.get("affected_people")
    if affected_people in (None, "") and report.get("demand_source") == "reported":
        affected_people = report.get("people_count", "")

    return {
        "report_id": str(report.get("report_id") or "").strip(),
        "reporter_phone": phone_value(report.get("reporter_phone")),
        "timestamp": report.get("timestamp") or report.get("submitted_at", ""),
        "incident_type": report.get("incident_type") or report.get("incident", ""),
        "location": report.get("location") or report.get("reporter_area", ""),
        "affected_people": affected_people or "",
        "urgency_rank": report.get("urgency_rank") or "",
        "emergency_level": (
            report.get("emergency_level") or report.get("priority", "")
        ),
        "status": normalize_report_status(str(report.get("status") or "")),
        "source_message": report.get("report_text") or "",
        "assigned_volunteer_username": str(
            report.get("assigned_volunteer_username") or ""
        ).strip(),
        "assigned_volunteer": str(report.get("assigned_volunteer") or "").strip(),
        "field_notes": str(report.get("field_notes") or "").strip(),
    }


def format_report_age(timestamp: str) -> str:
    if not timestamp:
        return t("Time unavailable", "Masa tidak tersedia")

    try:
        submitted_at = datetime.fromisoformat(str(timestamp).strip())
    except ValueError:
        return t("Time unavailable", "Masa tidak tersedia")

    now = datetime.now().astimezone()
    if submitted_at.tzinfo is None:
        submitted_at = submitted_at.replace(tzinfo=now.tzinfo)
    else:
        submitted_at = submitted_at.astimezone(now.tzinfo)

    elapsed_seconds = max(0, int((now - submitted_at).total_seconds()))
    if elapsed_seconds < 60:
        return t("Just now", "Baru sahaja")
    if elapsed_seconds < 3600:
        minutes = elapsed_seconds // 60
        return (
            f"{minutes} min ago"
            if st.session_state.lang == "EN"
            else f"{minutes} minit lalu"
        )
    if elapsed_seconds < 86400:
        hours = elapsed_seconds // 3600
        return (
            f"{hours} hr ago"
            if st.session_state.lang == "EN"
            else f"{hours} jam lalu"
        )
    if elapsed_seconds < 30 * 86400:
        days = elapsed_seconds // 86400
        return (
            f"{days} days ago"
            if st.session_state.lang == "EN"
            else f"{days} hari lalu"
        )
    return submitted_at.strftime("%d/%m/%Y")

@st.cache_data
def load_dataset_reports(
    dataset_path: str,
    dataset_mtime: float,
    rank_cutoffs: tuple[float, float, float],
    dataset_data: pd.DataFrame | None = None,
) -> pd.DataFrame:
    path = Path(dataset_path)
    if dataset_data is None and (not path.exists() or path.stat().st_size == 0):
        return pd.DataFrame(columns=REPORT_DASHBOARD_COLUMNS)

    dataset_columns = {
        "report_id",
        "timestamp",
        "raw_message",
        "phone_norm",
        "location_raw",
        "location_std",
        "natural_disaster",
        "people_count",
        "urgency_rank",
        "report_status",
    }
    data = (
        dataset_data.copy()
        if dataset_data is not None
        else pd.read_csv(
            path,
            usecols=lambda column: column in dataset_columns,
            dtype=str,
            keep_default_na=False,
        )
    )
    data = data[
        [column for column in data.columns if column in dataset_columns]
    ].fillna("").astype(str)
    required_columns = {
        "report_id",
        "timestamp",
        "raw_message",
        "natural_disaster",
        "people_count",
        "urgency_rank",
        "report_status",
        "phone_norm",
    }
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        raise ValueError(
            "The chatbot dataset is missing report columns: "
            + ", ".join(sorted(missing_columns))
        )
    if "location_std" not in data.columns and "location_raw" not in data.columns:
        raise ValueError(
            "The chatbot dataset needs location_std or location_raw for report cards."
        )
    if data["report_id"].str.strip().eq("").any():
        raise ValueError("The chatbot dataset contains a report without a report_id.")
    if data["report_id"].duplicated().any():
        raise ValueError("The chatbot dataset contains duplicate report_id values.")
    phone_numbers = data["phone_norm"].str.strip()
    if not phone_numbers.str.fullmatch(r"\d{7,15}").all():
        raise ValueError("The chatbot dataset contains an invalid phone_norm value.")

    timestamps = pd.to_datetime(data["timestamp"], errors="coerce", utc=True)
    if timestamps.isna().any():
        raise ValueError("The chatbot dataset contains an invalid report timestamp.")
    urgency_scores = pd.to_numeric(data["urgency_rank"], errors="coerce")
    if urgency_scores.isna().any() or not urgency_scores.between(0, 100).all():
        raise ValueError("Dataset urgency_rank values must be between 0 and 100.")
    affected_counts = pd.to_numeric(data["people_count"], errors="coerce")
    if (
        affected_counts.isna().any()
        or (affected_counts < 0).any()
        or (affected_counts % 1 != 0).any()
    ):
        raise ValueError("Dataset people_count values must be non-negative integers.")

    location = (
        data["location_std"]
        if "location_std" in data.columns
        else pd.Series("", index=data.index, dtype="string")
    )
    if "location_raw" in data.columns:
        location = location.where(location.str.strip().ne(""), data["location_raw"])
    reports = pd.DataFrame({
        "report_id": data["report_id"].str.strip(),
        "reporter_phone": phone_numbers,
        "timestamp": data["timestamp"],
        "incident_type": data["natural_disaster"].str.strip(),
        "location": location.str.strip(),
        "affected_people": affected_counts.astype(int).astype(str),
        "urgency_rank": urgency_scores.round().astype(int).astype(str),
        "emergency_level": urgency_scores.apply(
            lambda rank: priority_for_urgency_rank(rank, rank_cutoffs)
        ),
        "status": data["report_status"].map(normalize_report_status),
        "source_message": data["raw_message"],
        "assigned_volunteer_username": "",
        "assigned_volunteer": "",
        "field_notes": "",
    })
    reports = reports.assign(
        _sort_timestamp=timestamps,
    )
    return (
        reports.sort_values("_sort_timestamp", ascending=False, na_position="last")
        .drop(columns="_sort_timestamp")
        .reset_index(drop=True)
    )


def summarize_report_metrics(reports: pd.DataFrame) -> dict[str, int]:
    statuses = reports["status"].fillna("").astype(str).str.casefold().str.strip()
    closed_statuses = {
        "resolved",
        "closed",
        "cancelled",
        "canceled",
        "complete",
        "completed",
        "merged (duplicate)",
    }
    open_reports = ~statuses.isin(closed_statuses)
    priorities = (
        reports["emergency_level"].fillna("").astype(str).str.casefold().str.strip()
    )
    return {
        "total": len(reports),
        "open": int(open_reports.sum()),
        "critical_open": int((open_reports & priorities.eq("critical")).sum()),
        "high_or_critical": int(priorities.isin({"high", "critical"}).sum()),
    }


def render_admin_report_controls(
    report_storage_path: Path,
    filtered_reports: pd.DataFrame,
    saved_reports: pd.DataFrame,
    submitted_records_by_id: dict[str, dict],
    report_models,
    report_pps_data: pd.DataFrame,
    report_resource_inventory: pd.DataFrame,
    dashboard_users: list[dict],
    show_dispatch: bool = True,
) -> None:
    submitted_ids = set(submitted_records_by_id)

    reference_records_by_id: dict[str, dict] = {}
    if isinstance(saved_reports, pd.DataFrame) and not saved_reports.empty:
        for _, row in saved_reports.iterrows():
            rid = str(row.get("report_id") or "").strip()
            if not rid or rid in submitted_ids:
                continue
            reference_records_by_id[rid] = {
                "report_id": rid,
                "timestamp": str(row.get("timestamp") or row.get("submitted_at") or ""),
                "incident_type": str(row.get("incident_type") or row.get("incident") or "Unclassified"),
                "location": str(row.get("location") or ""),
                "source_message": str(row.get("report_text") or row.get("source_message") or ""),
                "urgency_rank": row.get("urgency_rank", ""),
                "reporter_phone": str(row.get("reporter_phone") or ""),
                "emergency_level": str(row.get("emergency_level") or row.get("priority") or "Medium"),
                "status": normalize_report_status(str(row.get("status") or "Pending")),
                "assigned_volunteer": str(row.get("assigned_volunteer") or ""),
                "assigned_volunteer_username": str(row.get("assigned_volunteer_username") or ""),
                "field_notes": str(row.get("field_notes") or ""),
            }

    all_manageable_ids = submitted_ids | set(reference_records_by_id)
    filtered_submitted = filtered_reports[
        filtered_reports["report_id"].astype(str).isin(all_manageable_ids)
    ].copy()

    if "assigned_volunteer" not in filtered_submitted.columns:
        filtered_submitted["assigned_volunteer"] = ""

    editable_columns = [
        "report_id",
        "timestamp",
        "incident_type",
        "location",
        "source_message",
        "urgency_rank",
        "reporter_phone",
        "emergency_level",
        "status",
    ]
    status_table = filtered_submitted[editable_columns].copy().reset_index(drop=True)
    status_table["timestamp"] = status_table["timestamp"].map(format_report_age)
    status_table["source_message"] = status_table["source_message"].map(
        lambda message: redact_report_text(str(message))
    )
    status_table["reporter_phone"] = [
        phone_value(phone)
        or demo_phone_placeholder("RPT", str(report_id))
        for report_id, phone in zip(
            status_table["report_id"],
            status_table["reporter_phone"],
        )
    ]

    st.markdown(f"### {t('Submitted reports', 'Laporan yang dihantar')}")
    if status_table.empty:
        st.info(
            t(
                "No submitted reports match this status filter.",
                "Tiada laporan dihantar yang sepadan dengan tapisan status ini.",
            )
        )
    else:
        edited_status_table = st.data_editor(
            status_table,
            column_config={
                "report_id": t("Report ID", "ID laporan"),
                "timestamp": t("Reported", "Dilaporkan"),
                "incident_type": t("Incident", "Kejadian"),
                "location": t("Location", "Lokasi"),
                "source_message": st.column_config.TextColumn(
                    t("Report details", "Butiran laporan"),
                    width="large",
                ),
                "urgency_rank": t("Urgency /100", "Kecemasan /100"),
                "reporter_phone": t("Reporter phone", "Telefon pelapor"),
                "emergency_level": t("Priority", "Keutamaan"),
                "status": st.column_config.SelectboxColumn(
                    t("Status", "Status"),
                    options=REPORT_STATUS_OPTIONS,
                    required=True,
                ),
                
            },
            disabled=[column for column in editable_columns if column != "status"],
            hide_index=True,
            key="admin_report_status_editor",
            alt=t("Submitted reports with editable status", "Laporan dihantar dengan status boleh diubah"),
        )

        status_updates = []
        for _, row in edited_status_table.iterrows():
            report_id = str(row["report_id"])
            record = submitted_records_by_id.get(report_id)
            if record is None:
                ref_rec = reference_records_by_id.get(report_id)
                if ref_rec is None:
                    continue
                record = dict(ref_rec)
                submitted_records_by_id[report_id] = record
            current_status = normalize_report_status(
                str(record.get("status") or "")
            )
            updated_status = str(row["status"])
            if updated_status in REPORT_STATUS_OPTIONS and updated_status != current_status:
                status_updates.append((report_id, record, updated_status))

        if status_updates and st.button(
            t("Save status changes", "Simpan perubahan status"),
            key="save_report_status_changes",
            icon=":material/save:",
        ):
            for report_id, record, updated_status in status_updates:
                updated_record = dict(record)
                updated_record["status"] = updated_status
                save_submitted_report(report_storage_path, updated_record)
                submitted_records_by_id[report_id] = updated_record
            st.rerun()

    if show_dispatch:
        merged_records_for_dispatch = dict(reference_records_by_id)
        merged_records_for_dispatch.update(submitted_records_by_id)
        render_admin_report_dispatch(
            report_storage_path,
            merged_records_for_dispatch,
            report_models,
            report_pps_data,
            report_resource_inventory,
            dashboard_users,
        )


def render_admin_report_dispatch(
    report_storage_path: Path,
    submitted_records_by_id: dict[str, dict],
    report_models,
    report_pps_data: pd.DataFrame,
    report_resource_inventory: pd.DataFrame,
    dashboard_users: list[dict],
) -> None:
    submitted_reports = [
        submitted_report_for_dashboard(record)
        for record in submitted_records_by_id.values()
    ]
    active_submitted_reports = [
        report
        for report in submitted_reports
        if report["status"] != "Resolved"
    ]
    if not active_submitted_reports:
        st.info(
            t(
                "There are no active submitted reports to assign.",
                "Tiada laporan aktif yang dihantar untuk ditugaskan.",
            )
        )
        return

    st.markdown(
        f"### {t('Assign a matching volunteer', 'Tugaskan sukarelawan yang sepadan')}"
    )
    reports_by_id = {
        report["report_id"]: report
        for report in active_submitted_reports
        if report["report_id"]
    }
    report_ids = list(reports_by_id)

    def _clean_report_label(report_id: str) -> str:
        rec = reports_by_id[report_id]
        raw_inc = str(rec.get("incident_type") or rec.get("incident") or "").strip()
        if not raw_inc or raw_inc.startswith(("{", "[")):
            raw_inc = t("Report", "Laporan")
        elif len(raw_inc) > 40:
            raw_inc = raw_inc[:37].rstrip() + "..."

        raw_loc = str(rec.get("location") or rec.get("reporter_area") or "").strip()
        if not raw_loc or raw_loc.startswith(("{", "[")):
            raw_loc = t("Location not recorded", "Lokasi tidak direkodkan")
        elif len(raw_loc) > 35:
            raw_loc = raw_loc[:32].rstrip() + "..."

        return f"{raw_inc} · {raw_loc} · {report_id}"

    selected_report_id = st.selectbox(
        t("Report to assign", "Laporan untuk ditugaskan"),
        report_ids,
        format_func=_clean_report_label,
        key="report_assignment_report",
    )

    selected_report = reports_by_id[selected_report_id]

    assigned_volunteer_name = str(
        submitted_records_by_id[selected_report_id].get("assigned_volunteer") or ""
    ).strip()
    assigned_volunteer_user = str(
        submitted_records_by_id[selected_report_id].get("assigned_volunteer_username")
        or ""
    ).strip()

    if assigned_volunteer_name or assigned_volunteer_user:
        display_assigned = (
            f"{assigned_volunteer_name} (@{assigned_volunteer_user})"
            if assigned_volunteer_name and assigned_volunteer_user
            else (assigned_volunteer_name or f"@{assigned_volunteer_user}")
        )
        st.success(
            f"**{t('Assigned volunteer', 'Sukarelawan ditugaskan')}:** {display_assigned}"
        )
    else:
        st.info(
            f"**{t('Assigned volunteer', 'Sukarelawan ditugaskan')}:** "
            f"{t('Unassigned', 'Belum ditugaskan')}"
        )

    matching_state = st.session_state.get("admin_report_matching")
    if (
        not matching_state
        or matching_state.get("report_id") != selected_report_id
    ):
        if st.button(
            t("Find matching volunteers", "Cari sukarelawan sepadan"),
            key=f"find_report_matches_{selected_report_id}",
            icon=":material/groups:",
        ):
            analysis = analyze_report(
                str(
                    selected_report.get("source_message")
                    or selected_report["incident_type"]
                ),
                report_models,
                volunteer_df_ready,
                st.session_state.get("registered_volunteers", []),
                st.session_state,
                report_pps_data,
                report_resource_inventory,
                str(selected_report.get("location") or ""),
            )
            matching_state = {
                "report_id": selected_report_id,
                "suggestions": (analysis or {}).get("volunteers", []),
                "analysis_failed": analysis is None,
            }
            st.session_state["admin_report_matching"] = matching_state
        else:
            st.info(
                t(
                    "Find matching volunteers for the selected report to see assignable accounts.",
                    "Cari sukarelawan sepadan untuk laporan yang dipilih bagi melihat akaun yang boleh ditugaskan.",
                )
            )
    else:
        active_volunteers = [
            user
            for user in dashboard_users
            if user["role"] == "volunteer" and user["active"]
        ]
        accounts_by_name: dict[str, list[dict]] = {}
        accounts_by_username = {
            user["username"].casefold(): user
            for user in active_volunteers
        }
        for user in active_volunteers:
            normalized_names = {
                " ".join(str(name or "").casefold().split())
                for name in (user.get("display_name"), user["username"])
            }
            for normalized_name in normalized_names - {""}:
                accounts_by_name.setdefault(normalized_name, []).append(user)

        matching_volunteers = {}
        for suggestion in matching_state["suggestions"]:
            normalized_name = " ".join(
                str(suggestion.get("name") or "").casefold().split()
            )
            matching_accounts = accounts_by_name.get(normalized_name, [])
            if len(matching_accounts) != 1:
                continue
            volunteer = matching_accounts[0]
            username = volunteer["username"]
            matching_volunteers[username] = {
                **suggestion,
                "username": username,
                "display_name": (
                    str(volunteer.get("display_name") or "").strip() or username
                ),
            }

        current_username = str(
            submitted_records_by_id[selected_report_id].get(
                "assigned_volunteer_username",
                "",
            )
        ).strip()
        current_username_key = current_username.casefold()
        if matching_state["analysis_failed"]:
            st.error(
                t(
                    "Volunteer matching could not be calculated for this report.",
                    "Padanan sukarelawan tidak dapat dikira untuk laporan ini.",
                )
            )
        elif not matching_state["suggestions"]:
            st.info(
                t(
                    "No available volunteer with a matching skill was found.",
                    "Tiada sukarelawan tersedia dengan kemahiran sepadan ditemui.",
                )
            )
        elif not matching_volunteers:
            st.info(
                t(
                    "Matching volunteers must have an active volunteer account before they can be assigned.",
                    "Sukarelawan yang sepadan perlu mempunyai akaun aktif sebelum boleh ditugaskan.",
                )
            )

        if matching_volunteers:
            volunteer_options = list(matching_volunteers)
            selected_volunteer_username = st.selectbox(
                t("Matching volunteer", "Sukarelawan sepadan"),
                volunteer_options,
                index=(
                    volunteer_options.index(
                        next(
                            username
                            for username in volunteer_options
                            if username.casefold() == current_username_key
                        )
                    )
                    if any(
                        username.casefold() == current_username_key
                        for username in volunteer_options
                    )
                    else 0
                ),
                format_func=lambda username: matching_volunteers[username]["display_name"],
                key="report_assignment_volunteer",
            )
            selected_volunteer = matching_volunteers[selected_volunteer_username]
            vol_name = (
                selected_volunteer.get("raw_display_name")
                or selected_volunteer.get("display_name")
                or selected_volunteer_username
            )
            vol_phone = (
                phone_value(selected_volunteer.get("phone"))
                or demo_phone_placeholder("VOL", selected_volunteer_username)
            )
            vol_loc = selected_volunteer.get("location") or "-"
            vol_skills = ", ".join(selected_volunteer.get("skills") or []) or "-"

            st.info(
                f"**{t('Contact check', 'Semakan hubungi')}:** {vol_name} · {vol_loc} · {vol_skills}\n\n"
                f"**{t('Phone', 'Telefon')}:** `{vol_phone}`"
            )

            st.caption(
                f"{t('Matching skills', 'Kemahiran sepadan')}: "
                + ", ".join(skill.title() for skill in selected_volunteer["skills"])
            )
            location_detail = str(selected_volunteer.get("location") or "").strip()
            if selected_volunteer.get("location_match"):
                location_detail += f" · {t('Same area', 'Kawasan sama')}"
            if selected_volunteer.get("distance_km") is not None:
                location_detail += f" · {selected_volunteer['distance_km']:.1f} km"
            st.caption(
                f"{t('Location match', 'Padanan lokasi')}: "
                f"{location_detail or t('Not listed', 'Tiada')}"
            )
            transport = str(selected_volunteer.get("transport") or "").strip()
            if transport:
                st.caption(f"{t('Vehicle', 'Kenderaan')}: {transport}")
            is_assigned = (
                selected_volunteer_username.casefold() == current_username_key
            )
            assignment_toggle_key = (
                f"report_assignment_toggle_{selected_report_id}_"
                f"{current_username_key}_{selected_volunteer_username.casefold()}"
            )
            should_assign = st.toggle(
                t("Assign this volunteer", "Tugaskan sukarelawan ini"),
                value=is_assigned,
                key=assignment_toggle_key,
            )
            if st.button(
                t("Save assignment", "Simpan tugasan"),
                key=f"save_report_assignment_{selected_report_id}",
                icon=":material/person_check:",
                disabled=should_assign == is_assigned,
            ):
                updated_report = dict(
                    submitted_records_by_id[selected_report_id]
                )
                updated_user = accounts_by_username.get(
                    selected_volunteer_username.casefold()
                )
                updated_report["assigned_volunteer_username"] = (
                    selected_volunteer_username if should_assign else ""
                )
                updated_report["assigned_volunteer"] = (
                    str(updated_user.get("display_name") or "").strip()
                    if should_assign and updated_user
                    else ""
                )
                try:
                    save_submitted_report(report_storage_path, updated_report)
                except (OSError, RuntimeError, ValueError) as error:
                    st.error(
                        t(
                            f"Could not save report assignment: {error}",
                            f"Tugasan laporan tidak dapat disimpan: {error}",
                        )
                    )
                else:
                    st.rerun()

        if current_username_key and current_username_key not in matching_volunteers:
            current_user = next(
                (
                    user
                    for user in dashboard_users
                    if user["username"].casefold() == current_username_key
                ),
                None,
            )
            current_display_name = (
                str(current_user.get("display_name") or "").strip()
                if current_user
                else current_username
            )
            st.caption(
                f"{t('Currently assigned to', 'Sedang ditugaskan kepada')}: "
                f"{current_display_name}"
            )
            if st.button(
                t("Unassign current volunteer", "Batalkan tugasan sukarelawan"),
                key=f"unassign_report_{selected_report_id}",
                icon=":material/person_remove:",
            ):
                updated_report = dict(
                    submitted_records_by_id[selected_report_id]
                )
                updated_report["assigned_volunteer_username"] = ""
                updated_report["assigned_volunteer"] = ""
                try:
                    save_submitted_report(report_storage_path, updated_report)
                except (OSError, RuntimeError, ValueError) as error:
                    st.error(
                        t(
                            f"Could not clear report assignment: {error}",
                            f"Tugasan laporan tidak dapat dibatalkan: {error}",
                        )
                    )
                else:
                    st.rerun()

    # Diletakkan di bawah `Report to assign`
    assigned_rows = []
    for rec in submitted_records_by_id.values():
        rec_status = normalize_report_status(str(rec.get("status") or ""))
        if rec_status == "Resolved":
            continue
        vol_n = str(rec.get("assigned_volunteer") or "").strip()
        vol_u = str(rec.get("assigned_volunteer_username") or "").strip()
        if (vol_n or vol_u) and not any(ch in (vol_n + vol_u) for ch in ('"', "{", "}")):
            raw_inc = str(rec.get("incident_type") or rec.get("incident") or "").strip()
            raw_loc = str(rec.get("location") or rec.get("reporter_area") or "").strip()
            assigned_rows.append({
                t("Volunteer", "Sukarelawan"): vol_n or f"@{vol_u}",
                t("Username", "Nama pengguna"): f"@{vol_u}" if vol_u else "-",
                t("Report ID", "ID laporan"): str(rec.get("report_id") or ""),
                t("Incident", "Kejadian"): raw_inc if raw_inc and not raw_inc.startswith(("{", "[")) else t("Report", "Laporan"),
                t("Location", "Lokasi"): raw_loc if raw_loc and not raw_loc.startswith(("{", "[")) else "-",
                t("Status", "Status"): rec_status,
            })

    with st.expander(
        t(
            f"Assigned volunteers ({len(assigned_rows)} active)",
            f"Sukarelawan yang ditugaskan ({len(assigned_rows)} aktif)",
        ),
        expanded=bool(assigned_rows),
    ):
        if not assigned_rows:
            st.caption(
                t(
                    "No volunteers are currently assigned to active reports.",
                    "Tiada sukarelawan yang sedang ditugaskan kepada laporan aktif buat masa ini.",
                )
            )
        else:
            st.dataframe(pd.DataFrame(assigned_rows), hide_index=True, use_container_width=True)

def load_submitted_report_records(report_storage_path: Path) -> list[dict]:
    if supabase_enabled:
        return load_records("submitted_reports")
    if not report_storage_path.is_file():
        return []
    with report_storage_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def combine_dashboard_reports(
    dataset_reports: pd.DataFrame,
    submitted_records: list[dict],
) -> pd.DataFrame:
    submitted_report_rows = [
        submitted_report_for_dashboard(report)
        for report in submitted_records
    ]
    reports = dataset_reports
    if submitted_report_rows:
        reports = pd.concat(
            [
                reports,
                pd.DataFrame(
                    submitted_report_rows,
                    columns=REPORT_DASHBOARD_COLUMNS,
                ),
            ],
            ignore_index=True,
        )
    if reports.empty:
        return reports
    return (
        reports.drop_duplicates(subset=["report_id"], keep="last")
        .assign(
            _sort_timestamp=pd.to_datetime(
                reports["timestamp"],
                errors="coerce",
                utc=True,
            )
        )
        .sort_values(
            "_sort_timestamp",
            ascending=False,
            na_position="last",
        )
        .drop(columns="_sort_timestamp")
        .reset_index(drop=True)
    )


def load_report_page_context():
    report_storage_path = Path(
        st.session_state.get(
            "report_storage_path",
            Path(__file__).resolve().with_name("muar_submitted_reports.csv"),
        )
    )
    report_dataset_path = Path(__file__).resolve().with_name(
        "muar_disaster_chatbot_dataset-v2.csv"
    )
    report_dataset = load_app_dataset("chatbot_reports", report_dataset_path)
    report_models = train_report_models(
        str(report_dataset_path),
        report_dataset_path.stat().st_mtime,
        report_dataset,
    )
    dashboard_report_dataset_path = Path(
        st.session_state.get("report_dashboard_dataset_path", report_dataset_path)
    )
    pps_dataset_path = Path(
        st.session_state.get(
            "pps_dataset_path",
            Path(__file__).resolve().with_name(
                "muar_location_to_pps_distances-v2.csv"
            ),
        )
    )
    report_pps_dataset = load_app_dataset("pps_distances", pps_dataset_path)
    report_pps_data = load_pps_data(
        str(pps_dataset_path),
        pps_dataset_path.stat().st_mtime,
        report_pps_dataset,
    )
    resources_dataset_path = Path(
        st.session_state.get(
            "resource_inventory_path",
            Path(__file__).resolve().with_name("muar_resources.csv"),
        )
    )
    if supabase_enabled or resources_dataset_path.exists():
        resource_dataset = load_app_dataset("resources", resources_dataset_path)
    else:
        resource_dataset = pd.DataFrame(columns=RESOURCE_INVENTORY_COLUMNS)
    resource_dataset_mtime = (
        resources_dataset_path.stat().st_mtime
        if resources_dataset_path.exists()
        else 0.0
    )
    report_resource_inventory = load_resource_data(
        str(resources_dataset_path),
        resource_dataset_mtime,
        resource_dataset,
    )
    return (
        report_storage_path,
        report_dataset_path,
        report_dataset,
        report_models,
        dashboard_report_dataset_path,
        report_pps_data,
        report_resource_inventory,
    )


@st.cache_data
def load_pps_data(
    dataset_path: str,
    dataset_mtime: float,
    dataset_data: pd.DataFrame | None = None,
) -> pd.DataFrame:
    data = dataset_data.copy() if dataset_data is not None else pd.read_csv(dataset_path)
    required_columns = {
        "origin_location",
        "nearest_rank",
        "pps_id",
        "pps_name",
        "pps_address",
        "pps_lat",
        "pps_lon",
        "distance_km",
        "est_travel_time_mins",
        "pps_status",
        "facilities",
    }
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        raise ValueError(
            "The PPS dataset is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    if data.empty:
        raise ValueError("The PPS dataset contains no relief-centre records.")

    text_columns = (
        "origin_location",
        "pps_id",
        "pps_name",
        "pps_address",
        "pps_status",
        "facilities",
    )
    for column in text_columns:
        data[column] = data[column].astype("string").str.strip()
        if data[column].isna().any() or data[column].eq("").any():
            raise ValueError(f"The PPS dataset contains blank values in {column}.")

    numeric_columns = (
        "nearest_rank",
        "pps_lat",
        "pps_lon",
        "distance_km",
        "est_travel_time_mins",
    )
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")
        if data[column].isna().any():
            raise ValueError(f"The PPS dataset contains invalid values in {column}.")

    if (data["distance_km"] < 0).any() or (data["est_travel_time_mins"] < 0).any():
        raise ValueError("PPS distance and travel-time estimates must not be negative.")
    if not data["pps_lat"].between(-90, 90).all() or not data["pps_lon"].between(-180, 180).all():
        raise ValueError("The PPS dataset contains coordinates outside valid ranges.")

    return data


volunteer_dataset_path = Path(
    st.session_state.get(
        "volunteer_dataset_path",
        Path(__file__).resolve().with_name("muar_volunteers_150-v3.csv"),
    )
)
try:
    volunteer_dataset = load_app_dataset("volunteers", volunteer_dataset_path)
    volunteer_df_ready = load_volunteer_data(
        str(volunteer_dataset_path),
        volunteer_dataset_path.stat().st_mtime,
        volunteer_dataset,
    )
    if supabase_enabled:
        st.session_state["registered_volunteers"] = [
            {
                "name": person["name"],
                "phone": person.get("phone", ""),
                "location": person["location"],
                "volunteer_interest": person.get("volunteer_interest", ""),
                "skills": person["skills"],
                "transport": person["transport"],
                "availability": person.get("availability", "Yes"),
            }
            for person in load_records("registered_volunteers")
        ]
except (OSError, RuntimeError, ValueError) as error:
    st.error(f"Could not load volunteer data: {error}")
    st.stop()

#  CSS 
st.markdown("""
    <style>
    .stApp { background-color: #ffffff; }   
    .eyebrow { font-size: 1.85rem; font-weight: 800; color: #374151; text-transform: uppercase; letter-spacing: 0.05em; margin: 0 0 0.15rem 0; }
    .hero-title { font-size: 3rem; font-weight: 900; color: #111827; line-height: 1.1; margin: 0 0 0.75rem 0; }
    .hero-subtitle { font-size: 1.3rem; font-weight: 600; color: #111827; margin-bottom: 1rem; }
    .stApp [data-testid="stCaptionContainer"] {
        color: #374151 !important;
        font-size: 1rem !important;
        font-weight: 600 !important;
    }
    .st-key-report_chat_panel,
    .st-key-report_contact_panel,
    .st-key-report_emergency_alert,
    .st-key-volunteer_registration_panel {
        outline: 2px solid #9ca8b5;
        outline-offset: -2px;
        border-radius: 0.75rem;
    }
    .st-key-report_chat_panel {
        background-color: #eff6ff !important;
        border-color: #60a5fa !important;
    }
    .st-key-report_chat_panel p,
    .st-key-volunteer_suggestions_content p {
        font-weight: 700 !important;
    }
    .st-key-report_chat_panel p,
    .st-key-report_chat_panel h1,
    .st-key-report_chat_panel h2,
    .st-key-report_chat_panel h3,
    .st-key-report_chat_panel h4,
    .st-key-report_chat_panel h5,
    .st-key-report_chat_panel h6 {
        color: #111827 !important;
    }
    .st-key-report_chat_panel h1,
    .st-key-report_chat_panel h2,
    .st-key-report_chat_panel h3,
    .st-key-report_chat_panel h4,
    .st-key-report_chat_panel h5,
    .st-key-report_chat_panel h6,
    .st-key-volunteer_suggestions_content strong {
        font-weight: 900 !important;
    }
    [role="dialog"] h2,
    [role="dialog"] h2 p {
        font-weight: 900 !important;
        color: #111827 !important;
    }
    .st-key-report_chat_panel pre {
        font-weight: 700 !important;
        color: #111827 !important;
    }
    .st-key-report_dashboard p {
        font-weight: 700 !important;
        color: #374151 !important;
    }
    .st-key-report_dashboard h1,
    .st-key-report_dashboard h2,
    .st-key-report_dashboard h3,
    .st-key-report_dashboard h4,
    .st-key-report_dashboard h5,
    .st-key-report_dashboard h6 {
        font-weight: 900 !important;
        color: #111827 !important;
    }
    .st-key-report_dashboard pre {
        font-weight: 600 !important;
        color: #1f2937 !important;
    }
    .st-key-report_dashboard_metrics *,
    .st-key-report_dashboard_metrics p {
        font-weight: 800 !important;
        color: #111827 !important;
    }
    div[data-testid="stButton"] button:not([kind="tertiary"]),
    div[data-testid="stFormSubmitButton"] button {
        min-height: 54px;
        font-size: 1.1rem;
        font-weight: 900;
        color: #ffffff !important;
        background: #6b0f1a;
        border: 2px solid #6b0f1a;
        border-radius: 10px;
        box-shadow: 0 5px 10px rgba(17,24,39,0.18);
    }
    div[data-testid="stButton"] button:not([kind="tertiary"]) p,
    div[data-testid="stFormSubmitButton"] button p {
        color: #ffffff !important;
    }
    div[data-testid="stButton"] button[kind="primary"] {
        background: #6b0f1a;
        color: #ffffff;
        border: 2px solid #6b0f1a;
    }
    div[data-testid="stButton"] button[kind="primary"]:hover {
        background: #4f0913;
        border-color: #4f0913;
        box-shadow: 0 7px 14px rgba(79,9,19,0.28);
    }
    div[data-testid="stButton"] button:not([kind="tertiary"]):hover,
    div[data-testid="stFormSubmitButton"] button:hover {
        background: #4f0913;
        border-color: #4f0913;
        color: #ffffff !important;
    }
    .top-brand { font-size: 1.2rem; font-weight: 900; color: #111827; margin: 0; line-height: 1.2; }
    .top-subtitle { font-size: 0.95rem; font-weight: 600; color: #4b5563; margin: 2px 0 0 0; }
    .st-key-top_navigation {
        background-color: #6b0f1a;
        padding: 0.5rem 1rem 0.25rem;
        border-radius: 0.65rem;
    }
    .st-key-top_navigation .top-brand { color: #ffffff; }
    .st-key-top_navigation .top-subtitle { color: #ffffff; }
    .st-key-top_navigation .st-key-nav_home button,
    .st-key-top_navigation .st-key-nav_report button,
    .st-key-top_navigation .st-key-nav_volunteers button,
    .st-key-top_navigation .st-key-nav_relief button,
    .st-key-top_navigation .st-key-nav_staff button,
    .st-key-top_navigation .st-key-nav_volunteer_info button,
    .st-key-top_navigation .st-key-nav_activities button {
        color: #ffffff;
        font-size: 1rem;
        font-weight: 900;
        border-radius: 0.35rem;
    }
    .st-key-top_navigation .st-key-nav_home button:hover,
    .st-key-top_navigation .st-key-nav_report button:hover,
    .st-key-top_navigation .st-key-nav_volunteers button:hover,
    .st-key-top_navigation .st-key-nav_relief button:hover,
    .st-key-top_navigation .st-key-nav_staff button:hover,
    .st-key-top_navigation .st-key-nav_volunteer_info button:hover,
    .st-key-top_navigation .st-key-nav_activities button:hover {
        background-color: #4f0913;
        color: #ffffff;
    }
    .st-key-top_navigation .st-key-nav_home button[kind="tertiary"],
    .st-key-top_navigation .st-key-nav_report button[kind="tertiary"],
    .st-key-top_navigation .st-key-nav_volunteers button[kind="tertiary"],
    .st-key-top_navigation .st-key-nav_relief button[kind="tertiary"],
    .st-key-top_navigation .st-key-nav_staff button[kind="tertiary"],
    .st-key-top_navigation .st-key-nav_volunteer_info button[kind="tertiary"],
    .st-key-top_navigation .st-key-nav_activities button[kind="tertiary"] {
        color: #ffffff;
        font-weight: 900;
    }
    .st-key-top_navigation .st-key-nav_home button p,
    .st-key-top_navigation .st-key-nav_report button p,
    .st-key-top_navigation .st-key-nav_volunteers button p,
    .st-key-top_navigation .st-key-nav_relief button p,
    .st-key-top_navigation .st-key-nav_staff button p,
    .st-key-top_navigation .st-key-nav_volunteer_info button p,
    .st-key-top_navigation .st-key-nav_activities button p {
        color: #ffffff !important;
    }
    .st-key-top_navigation .st-key-lang button {
        color: #ffffff;
        border-color: #fecaca;
        background-color: transparent;
        font-weight: 700;
    }
    .st-key-top_navigation .st-key-lang button[aria-checked="false"] {
        color: #ffffff;
        background-color: transparent;
    }
    .st-key-top_navigation .st-key-lang button[aria-checked="true"] {
        background-color: #ffffff;
        color: #6b0f1a;
        font-weight: 800;
    }
    .top-nav { display: flex; justify-content: flex-end; align-items: center; gap: 2rem; height: 52px; font-size: 1rem; }
    .top-nav a { color: #374151; text-decoration: none; font-weight: 700; }
    .top-nav a:hover { color: #111827; }
    div[data-testid="stSegmentedControl"] button { min-height: 34px; }
    div[data-testid="stButton"] button[kind="tertiary"] {
        min-height: 32px;
        height: 32px;
        padding: 0;
        border: 0;
        border-radius: 0;
        background: transparent;
        box-shadow: none;
        color: #374151;
        font-size: 1rem;
        font-weight: 800;
    }
    div[data-testid="stButton"] button[kind="tertiary"]:hover {
        background: transparent;
        color: #111827;
        box-shadow: none;
    }
    .how-eyebrow { font-size: 1rem; font-weight: 900; color: #111827; text-transform: uppercase; letter-spacing: 0.05em; margin: 0 0 0.15rem 0; }
    .how-title { font-size: 2.25rem; font-weight: 900; color: #111827; margin: 0 0 0.8rem 0; line-height: 1.15; }
    .how-row { display: flex; align-items: flex-start; gap: 0.75rem; margin-top: 0.55rem; }
    .how-number { background: #e5e7eb; color: #2563eb; width: 44px; height: 44px; border: 2px solid #d1d5db; border-radius: 8px; display: flex; align-items: center; justify-content: center; font-size: 1rem; font-weight: 900; flex-shrink: 0; }
    .how-step-title { margin: 0 0 3px 0; font-size: 1.15rem; font-weight: 900; color: #111827; }
    .how-step-body { margin: 0; font-size: 1.1rem; font-weight: 700; color: #1f2937; }
    .volunteer-name { font-size: 1.15rem; font-weight: 900; color: #111827; margin: 0; }
    .volunteer-meta { color: #374151; font-size: 0.95rem; font-weight: 600; margin-top: 3px; }
    .volunteer-skills { display: flex; flex-wrap: wrap; align-items: flex-start; gap: 5px; max-width: 100%; }
    .volunteer-chip { display: inline-flex; align-items: center; box-sizing: border-box; max-width: 100%; min-width: 0; background: #eef2ff; color: #111827; border: 1px solid #9ca3af; border-radius: 999px; padding: 4px 9px; font-size: 0.9rem; font-weight: 800; white-space: normal; overflow-wrap: anywhere; word-break: break-word; }
    .ready-label { color: #047857; font-weight: 900; }
    .busy-label { color: #b91c1c; font-weight: 900; }
    .volunteer-status-row { width: 100%; height: 24px; display: flex; align-items: center; justify-content: flex-end; gap: 6px; }
    .volunteer-status { white-space: nowrap; text-align: right; font-size: 0.9rem; font-weight: 800; line-height: 24px; }
    .roster-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; align-items: stretch; }
    </style>
""", unsafe_allow_html=True)

authenticated_user = st.session_state.get("auth_user")
if not is_authenticated_session(authenticated_user):
    authenticated_user = None
    st.session_state.auth_user = None
current_role = authenticated_user.get("role") if authenticated_user else None

# ================= ROLE ENTRY =================
if st.session_state.page == "welcome":
    st.segmented_control(
        "Language",
        ["EN", "BM"],
        key="lang",
        label_visibility="collapsed",
    )
    st.markdown(
        "<p class='eyebrow'>" + t("Welcome", "Selamat datang") + "</p>"
        "<h1 class='hero-title' style='font-size:2.6rem;'>"
        + t("How would you like to continue?", "Bagaimana anda ingin meneruskan?")
        + "</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        t(
            "Choose your access. Public users can use the main services without signing in.",
            "Pilih akses anda. Pengguna awam boleh menggunakan perkhidmatan utama tanpa log masuk.",
        )
    )
    role_columns = st.columns(3)
    role_choices = [
        (
            "user",
            t("User / new volunteer", "Pengguna / sukarelawan baharu"),
            t(
                "Submit reports, find nearby PPS, or apply to volunteer. No login required.",
                "Hantar laporan, cari PPS berdekatan atau mohon menjadi sukarelawan. Tidak perlu log masuk.",
            ),
            t("Continue as user", "Teruskan sebagai pengguna"),
        ),
        (
            "volunteer",
            t("Volunteer", "Sukarelawan"),
            t(
                "Access public services and your volunteer information and assigned tasks.",
                "Akses perkhidmatan awam, maklumat sukarelawan dan tugasan anda.",
            ),
            t("Volunteer sign in", "Log masuk sukarelawan"),
        ),
        (
            "admin",
            t("Administrator", "Pentadbir"),
            t(
                "Review reports and volunteer applications, assign tasks, and manage accounts.",
                "Semak laporan dan permohonan sukarelawan, agihkan tugasan dan urus akaun.",
            ),
            t("Administrator sign in", "Log masuk pentadbir"),
        ),
    ]
    for column, (role, title, description, button_label) in zip(
        role_columns,
        role_choices,
    ):
        with column:
            with st.container(border=True):
                st.subheader(title)
                st.write(description)
                if st.button(
                    button_label,
                    key=f"enter_as_{role}",
                    type="primary" if role == "user" else "secondary",
                    width="stretch",
                ):
                    st.session_state.entry_role = role
                    st.session_state.page = "home" if role == "user" else "portal"
                    st.rerun()
    st.stop()

# ================= COMMON TOP BAR =================
if st.session_state.page != "welcome":
    with st.container(key="top_navigation"):
        col_top1, col_nav, col_lang = st.columns([4, 6, 1.2])
        with col_top1:
            st.markdown(
                "<p class='top-brand'>MUAR Smart Volunteer</p>"
                "<p class='top-subtitle'> " + t("Southern Volunteers", "Sukarelawan Selatan") + "</p>",
                unsafe_allow_html=True
            )

        with col_nav:
            nav_columns = st.columns(5 if current_role == "admin" else 4)
            with nav_columns[0]:
                if st.button(t("Home", "Utama"), key="nav_home", type="tertiary"):
                    st.session_state.page = "home"
                    st.rerun()
            with nav_columns[1]:
                if st.button(t("Report", "Laporan"), key="nav_report", type="tertiary"):
                    st.session_state.page = "report"
                    st.rerun()
            with nav_columns[2]:
                if st.button(t("Volunteers", "Sukarelawan"), key="nav_volunteers", type="tertiary"):
                    st.session_state.page = "volunteers"
                    st.rerun()
            with nav_columns[3]:
                if st.button(t("Relief centres", "Pusat pemindahan (PPS)"), key="nav_relief", type="tertiary"):
                    st.session_state.page = "relief"
                    st.rerun()
            if current_role == "admin":
                with nav_columns[4]:
                    if st.button(
                        t("Staff portal", "Portal petugas"),
                        key="nav_staff",
                        type="tertiary",
                    ):
                        st.session_state.entry_role = None
                        st.session_state.page = "portal"
                        st.rerun()
            if current_role == "volunteer":
                with st.container(horizontal=True, gap="small"):
                    if st.button(
                        t("Volunteer activities", "Aktiviti sukarelawan"),
                        key="nav_activities",
                        type="tertiary",
                    ):
                        st.session_state.page = "community"
                        st.rerun()
                    if st.button(
                        t("Volunteer info", "Maklumat sukarelawan"),
                        key="nav_volunteer_info",
                        type="tertiary",
                    ):
                        st.session_state.page = "volunteer_info"
                        st.rerun()

        with col_lang:
            st.segmented_control("Language", ["EN", "BM"], key="lang", label_visibility="collapsed")

        st.markdown(
            "<hr style='margin: 0.25rem 0 0.5rem 0; border: 0; border-top: 1px solid #fca5a5;'>",
            unsafe_allow_html=True,
        )

# ================= VOLUNTEER COMMUNITY PAGE =================
if st.session_state.page == "community":
    if current_role != "volunteer":
        if current_role == "admin":
            st.error(
                t(
                    "This page is available to volunteers only.",
                    "Halaman ini hanya untuk sukarelawan.",
                )
            )
            st.stop()
        st.session_state.entry_role = "volunteer"
        st.session_state.page = "portal"
        st.rerun()

    community_users_path = auth_users_path()
    try:
        community_account = next(
            (
                user
                for user in load_auth_users(community_users_path)
                if user["role"] == "volunteer"
                and user["active"]
                and user["username"].casefold()
                == authenticated_user["username"].casefold()
            ),
            None,
        )
    except (OSError, RuntimeError, csv.Error) as error:
        st.error(
            t(
                f"Could not verify volunteer access: {error}",
                f"Akses sukarelawan tidak dapat disahkan: {error}",
            )
        )
        st.stop()
    if community_account is None:
        st.session_state.auth_user = None
        st.error(
            t(
                "This volunteer account is inactive or no longer exists. Sign in again or contact an administrator.",
                "Akaun sukarelawan ini tidak aktif atau tiada lagi. Log masuk semula atau hubungi pentadbir.",
            )
        )
        st.stop()

    st.markdown(
        "<p class='eyebrow'>"
        + t("Volunteer community", "Komuniti sukarelawan")
        + "</p><h1 class='hero-title' style='font-size:2.6rem;'>"
        + t("Volunteer activities", "Aktiviti sukarelawan")
        + "</h1>",
        unsafe_allow_html=True,
    )
    st.caption(
        t(
            "Suggest a volunteer activity and join activities approved by an administrator.",
            "Cadangkan aktiviti sukarelawan dan sertai aktiviti yang diluluskan pentadbir.",
        )
    )

    activity_tab = st.container()
    activities_path = community_records_path("volunteer_activities")
    volunteer_username = community_account["username"]
    volunteer_display_name = (
        community_account.get("display_name") or volunteer_username
    )

    with activity_tab:
        st.subheader(t("Suggest an activity", "Cadangkan aktiviti"))
        st.caption(
            t(
                "A meal together, volunteer meeting, or community event can be proposed here. It appears for everyone after admin approval.",
                "Makan bersama, mesyuarat sukarelawan atau aktiviti komuniti boleh dicadangkan di sini. Aktiviti akan dipaparkan selepas diluluskan admin.",
            )
        )
        with st.form("volunteer_activity_form"):
            activity_title = st.text_input(
                t("Activity name", "Nama aktiviti"),
                placeholder=t(
                    "e.g. Volunteer potluck lunch",
                    "cth. Makan tengah hari potluck sukarelawan",
                ),
                key="community_activity_title",
            )
            activity_type = st.segmented_control(
                t("Activity type", "Jenis aktiviti"),
                ["Meal together", "Volunteer meeting", "Community activity", "Other"],
                default="Meal together",
                required=True,
                format_func=lambda value: {
                    "Meal together": t("Meal together", "Makan bersama"),
                    "Volunteer meeting": t("Volunteer meeting", "Mesyuarat sukarelawan"),
                    "Community activity": t("Community activity", "Aktiviti komuniti"),
                    "Other": t("Other", "Lain-lain"),
                }[value],
                key="community_activity_type",
                width="stretch",
                wrap=True,
            )
            activity_date_col, activity_time_col = st.columns(2)
            activity_date = activity_date_col.date_input(
                t("Date", "Tarikh"),
                min_value=datetime.now().date(),
                key="community_activity_date",
            )
            activity_time = activity_time_col.time_input(
                t("Time", "Masa"),
                key="community_activity_time",
            )
            activity_location = st.text_input(
                t("Location", "Lokasi"),
                key="community_activity_location",
            )
            activity_description = st.text_area(
                t("Description and what to bring (optional)", "Penerangan dan barang perlu dibawa (pilihan)"),
                key="community_activity_description",
            )
            activity_submitted = st.form_submit_button(
                t("Submit activity proposal", "Hantar cadangan aktiviti"),
                key="submit_community_activity",
                type="primary",
            )

        if activity_submitted:
            if not activity_title.strip() or not activity_location.strip():
                st.error(
                    t(
                        "Enter the activity name and location.",
                        "Masukkan nama aktiviti dan lokasi.",
                    )
                )
            else:
                activity_record = {
                    "record_id": uuid.uuid4().hex,
                    "volunteer_username": volunteer_username,
                    "volunteer_name": volunteer_display_name,
                    "volunteer_phone": demo_phone_placeholder(
                        "VOL",
                        volunteer_username,
                    ),
                    "title": activity_title.strip(),
                    "title": activity_title.strip(),
                    "activity_type": activity_type,
                    "activity_date": activity_date.isoformat(),
                    "activity_time": activity_time.strftime("%H:%M"),
                    "location": activity_location.strip(),
                    "description": activity_description.strip(),
                    "status": "Pending",
                    "attendees": [],
                    "submitted_at": datetime.now().astimezone().isoformat(
                        timespec="seconds"
                    ),
                }
                try:
                    save_community_record(
                        "volunteer_activities",
                        activities_path,
                        activity_record,
                    )
                except (OSError, RuntimeError, ValueError, csv.Error) as error:
                    st.error(
                        t(
                            f"Could not submit activity proposal: {error}",
                            f"Cadangan aktiviti tidak dapat dihantar: {error}",
                        )
                    )
                else:
                    st.success(
                        t(
                            "Activity proposal sent for administrator approval.",
                            "Cadangan aktiviti dihantar untuk kelulusan pentadbir.",
                        )
                    )
                    st.rerun()

        try:
            activity_records = load_community_records(
                "volunteer_activities",
                activities_path,
            )
        except (OSError, RuntimeError, ValueError, csv.Error) as error:
            st.error(
                t(
                    f"Could not load activities: {error}",
                    f"Aktiviti tidak dapat dimuat: {error}",
                )
            )
            activity_records = []

        my_proposals = [
            record
            for record in activity_records
            if str(record.get("volunteer_username", "")).casefold()
            == volunteer_username.casefold()
        ]
        st.markdown(f"### {t('My activity proposals', 'Cadangan aktiviti saya')}")
        if not my_proposals:
            st.caption(t("You have not proposed an activity yet.", "Anda belum mencadangkan aktiviti."))
        for proposal in reversed(my_proposals):
            with st.container(border=True):
                st.markdown(f"#### {proposal.get('title', '')}")
                st.caption(
                    f"{proposal.get('activity_date', '')} · "
                    f"{proposal.get('location', '')} · "
                    f"{t('Status', 'Status')}: {proposal.get('status') or 'Pending'}"
                )

        approved_activities = [
            record
            for record in activity_records
            if str(record.get("status", "")).casefold() == "approved"
        ]
        st.markdown(f"### {t('Approved activities', 'Aktiviti diluluskan')}")
        if not approved_activities:
            st.info(
                t(
                    "No activities have been approved yet.",
                    "Belum ada aktiviti yang diluluskan.",
                )
            )
        for activity in approved_activities:
            activity_id = activity["record_id"]
            attendees = activity.get("attendees", [])
            is_attending = volunteer_username in attendees
            with st.container(border=True, key=f"approved_activity_{activity_id}"):
                st.markdown(f"#### {activity.get('title', '')}")
                st.caption(
                    f"{activity.get('activity_type', '')} · "
                    f"{activity.get('activity_date', '')} "
                    f"{activity.get('activity_time', '')} · "
                    f"{activity.get('location', '')}"
                )
                st.write(
                    f"{t('Organised by', 'Dianjurkan oleh')}: "
                    f"{activity.get('volunteer_name', '')}"
                )
                organiser_identity = (
                    str(activity.get("volunteer_username") or "").strip()
                    or str(activity.get("volunteer_name") or "").strip()
                )
                organiser_phone = (
                    phone_value(activity.get("volunteer_phone"))
                    or demo_phone_placeholder("VOL", organiser_identity)
                )
                st.caption(
                    f"{t('Organiser phone', 'Telefon penganjur')}: `{organiser_phone}`"
                )
                if activity.get("description"):
                    st.write(activity["description"])
                st.caption(
                    f"{len(attendees)} "
                    f"{t('volunteers attending', 'sukarelawan akan hadir')}"
                )
                if st.button(
                    t("Cancel RSVP", "Batalkan RSVP")
                    if is_attending
                    else t("Join activity", "Sertai aktiviti"),
                    key=f"rsvp_activity_{activity_id}",
                    type="primary" if not is_attending else "secondary",
                ):
                    updated_activity = dict(activity)
                    updated_attendees = list(attendees)
                    if is_attending:
                        updated_attendees.remove(volunteer_username)
                    else:
                        updated_attendees.append(volunteer_username)
                    updated_activity["attendees"] = updated_attendees
                    try:
                        save_community_record(
                            "volunteer_activities",
                            activities_path,
                            updated_activity,
                        )
                    except (OSError, RuntimeError, ValueError, csv.Error) as error:
                        st.error(
                            t(
                                f"Could not update your RSVP: {error}",
                                f"RSVP anda tidak dapat dikemas kini: {error}",
                            )
                        )
                    else:
                        st.rerun()

    st.stop()

# ================= RELIEF CENTRES PAGE =================
if st.session_state.page == "relief":
    pps_dataset_path = Path(
        st.session_state.get(
            "pps_dataset_path",
            Path(__file__).resolve().with_name(
                "muar_location_to_pps_distances-v2.csv"
            ),
        )
    )
    pps_data = load_pps_data(str(pps_dataset_path), pps_dataset_path.stat().st_mtime)

    st.markdown(
        "<p class='eyebrow'>" + t("Muar district · Johor", "Daerah Muar · Johor") + "</p>"
        "<h1 class='hero-title' style='font-size:2.6rem;'>"
        + t("Relief centres (PPS)", "Pusat pemindahan sementara (PPS)")
        + "</h1>",
        unsafe_allow_html=True
    )
    st.markdown(
        t(
            "Find listed PPS locations, facilities, and estimated distance from your area.",
            "Cari lokasi PPS, kemudahan dan anggaran jarak dari kawasan anda."
        )
    )
    st.warning(
        t(
            "Recorded status and travel times are reference data, not live occupancy or routing. "
            "Please confirm a centre is accepting evacuees before travelling. Call 999 for immediate danger.",
            "Status dan masa perjalanan ialah data rujukan, bukan maklumat kapasiti atau laluan langsung. "
            "Sahkan PPS menerima mangsa sebelum bergerak. Telefon 999 jika dalam bahaya segera."
        ),
        icon=":material/info:"
    )

    selected_location = st.selectbox(
        t("Choose your area", "Pilih kawasan anda"),
        sorted(pps_data["origin_location"].unique()),
        key="pps_origin_location",
    )
    centres = pps_data[
        pps_data["origin_location"] == selected_location
    ].sort_values(["nearest_rank", "distance_km"])

    if centres.empty:
        st.info(t("No PPS records are listed for this area.", "Tiada rekod PPS untuk kawasan ini."))
    else:
        nearest = centres.iloc[0]
        metric_cols = st.columns(3)
        metric_cols[0].metric(
            t("Listed centres", "PPS disenaraikan"),
            int(centres["pps_id"].nunique()),
        )
        metric_cols[1].metric(
            t("Nearest listed PPS", "PPS terdekat"),
            f"{nearest['distance_km']:.1f} km",
        )
        metric_cols[2].metric(
            t("Estimated travel time", "Anggaran masa perjalanan"),
            f"{nearest['est_travel_time_mins']:.0f} min",
        )


        st.markdown("### " + t("PPS Location Map", "Peta Lokasi PPS"))

        selected_pps_names = st.multiselect(
            t("Choose PPS to display on the map", "Pilih PPS untuk dipaparkan pada peta"),
            options=centres["pps_name"].tolist(),
            default=centres["pps_name"].tolist(),
            key="selected_pps_map",
        )

        map_data = centres[
            centres["pps_name"].isin(selected_pps_names)
        ].copy()

        if map_data.empty:
            st.info(t("Please select at least one PPS.", "Sila pilih sekurang-kurangnya satu PPS."))
        else:
            pps_map = folium.Map(
                location=[
                    map_data["pps_lat"].mean(),
                    map_data["pps_lon"].mean()
                ],
                zoom_start=11,
                tiles="OpenStreetMap",
            )

            for _, centre in map_data.iterrows():
                popup_text = (
                    f"<b>{centre['pps_name']}</b><br>"
                    f"{centre['pps_address']}<br>"
                    f"Status: {centre['pps_status']}<br>"
                    f"Distance: {centre['distance_km']:.1f} km"
                )

                folium.Marker(
                    location=[
                        centre["pps_lat"],
                        centre["pps_lon"]
                    ],
                    tooltip=centre["pps_name"],
                    popup=folium.Popup(popup_text, max_width=300),
                    icon=folium.Icon(color="red", icon="home"),
                ).add_to(pps_map)

            st_folium(
                pps_map,
                width=None,
                height=550,
                returned_objects=[],
            )


        st.markdown("### " + t("Nearby PPS", "PPS berhampiran"))
        card_columns = st.columns(2)
        for index, (_, centre) in enumerate(centres.iterrows()):
            with card_columns[index % 2]:
                with st.container(border=True, key=f"pps_card_{selected_location}_{centre['pps_id']}"):
                    st.markdown(f"#### {centre['pps_name']}")
                    st.caption(f"{centre['pps_id']} · {t('Recorded status', 'Status direkodkan')}: {centre['pps_status']}")
                    st.write(centre["pps_address"])

                    distance_col, time_col = st.columns(2)
                    distance_col.metric(
                        t("Distance", "Jarak"),
                        f"{centre['distance_km']:.1f} km",
                    )
                    time_col.metric(
                        t("Est. travel time", "Anggaran masa"),
                        f"{centre['est_travel_time_mins']:.0f} min",
                    )
                    st.markdown("*" + t("Facilities", "Kemudahan") + "*")
                    st.write(centre["facilities"])

    st.stop()
# ================= REPORT PAGE =================
if (
    st.session_state.page == "volunteer_report_submission"
    and current_role != "volunteer"
):
    if current_role is None:
        st.session_state.entry_role = "volunteer"
        st.session_state.page = "portal"
    else:
        st.session_state.page = "report"
    st.rerun()

if (
    st.session_state.page == "report"
    and current_role != "volunteer"
) or st.session_state.page == "volunteer_report_submission":
    st.session_state.setdefault("report_messages", [])
    st.session_state.setdefault("report_analysis", None)
    st.session_state.setdefault("report_text", "")
    st.session_state.setdefault("report_sent_id", None)
    st.session_state.setdefault("report_ai_error", None)
    (
        report_storage_path,
        report_dataset_path,
        report_dataset,
        report_models,
        dashboard_report_dataset_path,
        report_pps_data,
        report_resource_inventory,
    ) = load_report_page_context()

    if st.session_state.page == "volunteer_report_submission":
        if st.button(
            t("Back to reports dashboard", "Kembali ke papan pemuka laporan"),
            key="back_to_volunteer_reports",
            icon=":material/arrow_back:",
        ):
            st.session_state.page = "report"
            st.rerun()
        st.markdown(
            "<h1 class='hero-title' style='font-size:2.6rem;'>"
            + t("Submit a report", "Hantar laporan")
            + "</h1>",
            unsafe_allow_html=True,
        )

    with st.container(key="report_emergency_alert"):
        st.error(
            t(
                "Life in danger? Call 999. Then send your report here too.",
                "Nyawa dalam bahaya? Telefon 999. Kemudian hantar laporan anda di sini juga."
            ),
            icon=":material/emergency:"
        )

    st.markdown(
        f"<p class='how-eyebrow'>{t('REPORTING GUIDE', 'PANDUAN LAPORAN')}</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<h2 class='how-title'>{t('Send a report', 'Hantar laporan')}</h2>",
        unsafe_allow_html=True,
    )
    render_report_step(
        "01",
        t("Fill in your reporter information", "Isi maklumat pengadu anda"),
        t(
            "Enter your name and phone number. Add your location if you know it.",
            "Masukkan nama dan nombor telefon. Tambah lokasi jika anda mengetahuinya."
        ),
    )
    with st.container(border=True, key="report_contact_panel"):
        st.markdown(
            "#### :material/person: "
            + t("Reporter information", "Maklumat pengadu")
        )
        st.caption(
            t(
                "Name and phone number are required. Location is optional. Your details are saved only when you send the report.",
                "Nama dan nombor telefon wajib diisi. Lokasi tidak wajib. Maklumat anda hanya disimpan apabila laporan dihantar."
            )
        )
        st.text_input(
            t("Name *", "Nama *"),
            key="reporter_name",
            placeholder=t("e.g. Nur Aisyah", "cth. Nur Aisyah")
        )
        st.text_input(
            t("Phone number *", "Nombor telefon *"),
            key="reporter_phone",
            placeholder="012-345 6789"
        )
        st.text_input(
            t("Location / area", "Lokasi / kawasan"),
            key="reporter_area",
            placeholder=t("e.g. Pagoh, Panchor, Muar", "cth. Pagoh, Panchor, Muar")
        )

    render_report_step(
        "02",
        t("Describe what happened", "Terangkan apa yang berlaku"),
        t(
            "Tell the assistant what happened, where it happened, and who needs help.",
            "Beritahu pembantu apa yang berlaku, lokasi kejadian dan siapa yang memerlukan bantuan."
        ),
    )

    report_col = st.container()
    with report_col:
        with st.container(border=True, key="report_chat_panel"):
            st.markdown(
                "### :material/support_agent: "
                + t("MUAR Rescue AI Assistant", "Pembantu AI MUAR Rescue")
            )
            st.caption(
                t(
                    "Report support in Malay or English. Type your message below.",
                    "Bantuan laporan dalam Bahasa Melayu atau English. Taip mesej anda di bawah."
                )
            )

            with st.container(height=390):
                if not st.session_state.report_messages:
                    with st.chat_message(
                        "assistant",
                        avatar=":material/support_agent:",
                    ):
                        st.write(
                            t(
                                "Hello! I'm MUAR Rescue AI Assistant. How can I help you today?",
                                "Hai! Saya Pembantu AI MUAR Rescue. Apa yang boleh saya bantu hari ini?",
                            )
                        )
                    st.markdown(
                        t(
                            "Tell me your location, what happened, and who needs help. For immediate danger, call 999.",
                            "Beritahu lokasi, apa yang berlaku dan siapa yang perlukan bantuan. Jika bahaya segera, telefon 999.",
                        ),
                        text_alignment="center"
                    )
                    
                    st.caption(
                        t(
                            "What type of assistance do you need?",
                            "Apakah jenis bantuan yang anda perlukan?"
                        )
                    )

                    emergency_col, special_tasks_col = st.columns(2)

                    if emergency_col.button(
                        t("Request Emergency Help", "Mohon Bantuan Kecemasan"),
                        key="request_emergency_help",
                        type="primary",
                        icon=":material/emergency:",
                    ):
                        st.session_state["report_category"] = "Emergency"
                        st.session_state.report_messages.append({
                            "role": "assistant",
                            "content": t(
                                "You selected Emergency Assistance. Please describe the emergency, location, number of people affected and the type of help needed.",
                                "Anda memilih Bantuan Kecemasan. Sila terangkan kejadian, lokasi, jumlah mangsa yang terjejas dan jenis bantuan yang diperlukan."
                            )
                        })
                        st.rerun()

                    if special_tasks_col.button(
                        t("Request Special Task Help", "Mohon Bantuan Tugas Khas"),
                        key="request_special_task_help",
                        icon=":material/volunteer_activism:",
                    ):
                        st.session_state["report_category"] = "Special Tasks"
                        st.session_state.report_messages.append({
                            "role": "assistant",
                            "content": t(
                                "You selected Special Task Assistance. Please provide the activity name, date, location, number of people needed and type of assistance required.",
                                "Anda memilih Bantuan Tugas Khas. Sila berikan nama aktiviti, tarikh, lokasi, jumlah individu yang diperlukan dan jenis bantuan yang diperlukan."
                            )
                        })
                        st.rerun()

                    st.caption(
                        t(
                            ":material/location_on: Location  ·  :material/groups: People affected  ·  :material/medical_services: Special needs",
                            ":material/location_on: Lokasi  ·  :material/groups: Orang terjejas  ·  :material/medical_services: Keperluan khas"
                        )
                    )

                for message_index, message in enumerate(
                    st.session_state.report_messages
                ):
                    avatar = ":material/support_agent:" if message["role"] == "assistant" else ":material/person:"
                    with st.chat_message(message["role"], avatar=avatar):
                        st.write(message["content"])
                        if message["role"] == "assistant" and message.get("analysis"):
                            render_report_triage(
                                message["analysis"],
                                message_index,
                            )

            typed_prompt = st.chat_input(
                t("Type what happened here...", "Taip apa yang berlaku di sini..."),
                key="report_chat_input"
            )
            prompt = typed_prompt

            if prompt:
                if st.session_state.report_sent_id:
                    st.session_state.report_messages = []
                    st.session_state.report_analysis = None
                    st.session_state.report_text = ""
                    st.session_state.report_sent_id = None
                previous_reports = [
                    message["content"]
                    for message in st.session_state.report_messages
                    if message["role"] == "user"
                ]
                report_context = "\n".join(previous_reports + [prompt])
                reporter_area = st.session_state.get("reporter_area", "").strip()
                analysis_context = (
                    f"{report_context}\nReported area: {reporter_area}"
                    if reporter_area
                    else report_context
                )
                report_analysis = analyze_report(
                    analysis_context,
                    report_models,
                    volunteer_df_ready,
                    st.session_state.get("registered_volunteers", []),
                    st.session_state,
                    report_pps_data,
                    report_resource_inventory,
                    reporter_area,
                )
                st.session_state.report_analysis = report_analysis
                st.session_state.report_text = analysis_context
                st.session_state.report_sent_id = None
                st.session_state.report_ai_error = None
                try:
                    assistant_reply = generate_ai_reply(analysis_context, report_analysis)
                except RuntimeError as error:
                    st.session_state.report_ai_error = str(error)
                    assistant_reply = report_conversational_reply(report_analysis)
                st.session_state.report_messages.extend([
                    {"role": "user", "content": prompt},
                    {
                        "role": "assistant",
                        "content": assistant_reply,
                        "analysis": report_analysis,
                    }
                ])
                st.rerun()

            report_analysis = st.session_state.report_analysis
            sent_report_id = st.session_state.report_sent_id
            if st.session_state.report_ai_error:
                st.error(
                    t(
                        f"AI reply unavailable: {st.session_state.report_ai_error} "
                        "The local analysis is still available and the report can still be saved.",
                        f"Balasan AI tidak tersedia: {st.session_state.report_ai_error} "
                        "Analisis setempat masih tersedia dan laporan masih boleh disimpan."
                    )
                )
            if sent_report_id:
                st.success(
                    t(
                        f"Report submitted successfully. Reference ID: {sent_report_id}. It has been saved for coordinator review.",
                        f"Laporan berjaya dihantar. Nombor rujukan: {sent_report_id}. Laporan telah disimpan untuk semakan penyelaras."
                    )
                )
            elif st.session_state.report_text:
                st.warning(
                    t(
                        "Not submitted yet. The assistant has only analyzed your message. Submit the report below to send it for coordinator review.",
                        "Belum dihantar. Pembantu hanya menganalisis mesej anda. Hantar laporan di bawah supaya penyelaras boleh menyemaknya."
                    ),
                    icon=":material/pending_actions:",
                )
                render_report_step(
                    "03",
                    t("Submit your report", "Hantar laporan anda"),
                    t(
                        "Check the assistant's response, then submit it for coordinator review.",
                        "Semak balasan pembantu, kemudian hantar laporan untuk semakan penyelaras."
                    ),
                )
                if st.button(
                    t("Submit report to coordinator", "Hantar laporan kepada penyelaras"),
                    key="send_report",
                    type="primary",
                    icon=":material/send:",
                ):
                    reporter_name = st.session_state.get("reporter_name", "").strip()
                    reporter_phone = st.session_state.get("reporter_phone", "").strip()
                    phone_digits = re.sub(r"\D", "", reporter_phone)
                    if not reporter_name or not reporter_phone:
                        st.error(
                            t(
                                "Enter your name and phone number before sending the report.",
                                "Masukkan nama dan nombor telefon sebelum menghantar laporan.",
                            )
                        )
                    elif (
                        not re.fullmatch(r"[+\d\s().-]+", reporter_phone)
                        or not 7 <= len(phone_digits) <= 15
                    ):
                        st.error(
                            t(
                                "Enter a valid phone number containing 7–15 digits.",
                                "Masukkan nombor telefon yang sah dengan 7–15 digit.",
                            )
                        )
                    else:
                        report_record = create_report_record(
                            st.session_state.report_text,
                            report_analysis,
                            reporter_name,
                            reporter_phone,
                            st.session_state.get("reporter_area", ""),
                        )
                        try:
                            if supabase_enabled:
                                save_record(
                                    "submitted_reports",
                                    report_record["report_id"],
                                    report_record,
                                )
                            else:
                                append_report_to_csv(report_storage_path, report_record)
                        except (OSError, RuntimeError, ValueError) as error:
                            st.error(
                                t(
                                    f"Could not save the report: {error}",
                                    f"Laporan tidak dapat disimpan: {error}"
                                )
                            )
                        else:
                            st.session_state.report_sent_id = report_record["report_id"]
                            st.rerun()

    st.stop()

def load_report_dashboard_data(read_only: bool = False) -> dict:
    (
        report_storage_path,
        report_dataset_path,
        report_dataset,
        report_models,
        dashboard_report_dataset_path,
        report_pps_data,
        report_resource_inventory,
    ) = load_report_page_context()
    try:
        dashboard_dataset_mtime = (
            dashboard_report_dataset_path.stat().st_mtime
            if dashboard_report_dataset_path.exists()
            else 0.0
        )
        saved_reports = load_dataset_reports(
            str(dashboard_report_dataset_path),
            dashboard_dataset_mtime,
            report_models[7],
            report_dataset
            if dashboard_report_dataset_path == report_dataset_path
            else None,
        )
    except (OSError, UnicodeError, ValueError, pd.errors.ParserError) as error:
        st.error(
            t(
                f"Could not load reports from the chatbot dataset: {error}",
                f"Laporan daripada dataset chatbot tidak dapat dimuat: {error}",
            )
        )
        saved_reports = pd.DataFrame(columns=REPORT_DASHBOARD_COLUMNS)

    try:
        submitted_records = load_submitted_report_records(report_storage_path)
    except (OSError, UnicodeError, RuntimeError, csv.Error) as error:
        st.error(
            t(
                f"Could not load submitted reports: {error}",
                f"Laporan yang dihantar tidak dapat dimuat: {error}",
            )
        )
        submitted_records = []

    submitted_records_by_id = {
        str(report.get("report_id") or "").strip(): report
        for report in submitted_records
        if str(report.get("report_id") or "").strip()
    }
    if read_only:
        dashboard_users = []
    else:
        try:
            dashboard_users = load_auth_users(auth_users_path())
        except (OSError, RuntimeError, csv.Error) as error:
            st.error(
                t(
                    f"Could not load volunteer accounts: {error}",
                    f"Akaun sukarelawan tidak dapat dimuat: {error}",
                )
            )
            dashboard_users = []

    return {
        "report_storage_path": report_storage_path,
        "report_models": report_models,
        "report_pps_data": report_pps_data,
        "report_resource_inventory": report_resource_inventory,
        "saved_reports": combine_dashboard_reports(
            saved_reports,
            submitted_records,
        ),
        "submitted_records": submitted_records,
        "submitted_records_by_id": submitted_records_by_id,
        "dashboard_users": dashboard_users,
    }


def render_admin_report_metrics(dashboard_data: dict) -> None:
    report_metrics = summarize_report_metrics(dashboard_data["saved_reports"])
    ready_volunteer_count = int(
        volunteer_df_ready["Availability"].apply(is_available).sum()
    )
    ready_volunteer_count += sum(
        str(person.get("availability", "Yes")).strip().casefold() == "yes"
        for person in st.session_state.get("registered_volunteers", [])
    )

    with st.container(
        horizontal=True,
        gap="medium",
        key="report_dashboard_metrics",
    ):
        st.metric(
            t("Total reports", "Jumlah laporan"),
            report_metrics["total"],
            border=True,
        )
        st.metric(
            t("Open reports", "Laporan aktif"),
            report_metrics["open"],
            border=True,
        )
        st.metric(
            t("High / critical", "Tinggi / kritikal"),
            report_metrics["high_or_critical"],
            border=True,
        )
        st.metric(
            t("Critical now", "Kritikal kini"),
            report_metrics["critical_open"],
            border=True,
        )
        st.metric(
            t("Volunteers ready", "Sukarelawan sedia"),
            ready_volunteer_count,
            border=True,
        )


def sort_reports_by_urgency(reports: pd.DataFrame) -> pd.DataFrame:
    if reports.empty:
        return reports
    priority_order = {
        "critical": 0,
        "high": 1,
        "medium": 2,
        "low": 3,
    }
    return (
        reports.assign(
            _priority_order=(
                reports["emergency_level"]
                .fillna("")
                .astype(str)
                .str.casefold()
                .map(priority_order)
                .fillna(4)
            ),
            _urgency_order=pd.to_numeric(
                reports["urgency_rank"],
                errors="coerce",
            ).fillna(-1),
            _timestamp_order=pd.to_datetime(
                reports["timestamp"],
                errors="coerce",
                utc=True,
            ),
        )
        .sort_values(
            ["_priority_order", "_urgency_order", "_timestamp_order"],
            ascending=[True, False, False],
            na_position="last",
        )
        .drop(columns=["_priority_order", "_urgency_order", "_timestamp_order"])
        .reset_index(drop=True)
    )


def render_admin_report_dashboard(
    read_only: bool = False,
    dashboard_data: dict | None = None,
    show_metrics: bool = True,
    show_dispatch: bool = True,
):
    if dashboard_data is None:
        dashboard_data = load_report_dashboard_data(read_only)
    report_storage_path = dashboard_data["report_storage_path"]
    report_models = dashboard_data["report_models"]
    report_pps_data = dashboard_data["report_pps_data"]
    report_resource_inventory = dashboard_data["report_resource_inventory"]
    saved_reports = dashboard_data["saved_reports"]
    submitted_records = dashboard_data["submitted_records"]
    submitted_records_by_id = dashboard_data["submitted_records_by_id"]
    dashboard_users = dashboard_data["dashboard_users"]

    with st.container(border=True, key="report_dashboard"):
        st.markdown(
            "### :material/monitoring: "
            + t("Report dashboard", "Papan pemuka laporan")
        )
        st.caption(
            t(
                "All reports are shown here. Reporter contact details are not included.",
                "Semua laporan dipaparkan di sini. Maklumat hubungan pelapor tidak disertakan.",
            )
            if read_only
            else t(
                "Full operational dashboard of chatbot dataset cases and submitted reports. "
                "Priority bands are relative to the chatbot dataset. Reporter phone "
                "numbers are visible to administrators only.",
                "Papan pemuka operasi penuh untuk kes dataset chatbot dan laporan dihantar. "
                "Tahap keutamaan adalah relatif kepada dataset chatbot. Nombor telefon "
                "pelapor hanya boleh dilihat oleh pentadbir.",
            )
        )

        if show_metrics:
            render_admin_report_metrics(dashboard_data)

        with st.container(
            key="report_dashboard_content",
        ):
            if saved_reports.empty:
                st.info(
                    t(
                        "No reports were found in the chatbot dataset.",
                        "Tiada laporan ditemukan dalam dataset chatbot.",
                    )
                )
                return

            if not read_only:
                saved_reports = sort_reports_by_urgency(saved_reports)
            status_filter_label = t("Filter by status", "Tapis mengikut status")
            all_statuses_label = t("All statuses", "Semua status")
            active_reports_label = t("Active reports", "Laporan aktif")
            all_priorities_label = t("All priorities", "Semua tahap keutamaan")
            status_options = list(REPORT_STATUS_OPTIONS)
            filter_options = (
                [all_statuses_label] + status_options
                if read_only
                else [active_reports_label, all_statuses_label] + status_options
            )
            status_col, priority_col = st.columns(2)
            selected_status = status_col.selectbox(
                status_filter_label,
                filter_options,
                format_func=lambda value: {
                    "Pending": t("Pending", "Menunggu"),
                    "In Progress": t("In progress", "Sedang berjalan"),
                    "Resolved": t("Resolved", "Selesai"),
                }.get(value, value),
                key="report_dashboard_status_filter",
            )
            priority_options = [all_priorities_label] + sorted(
                {
                    str(priority).strip()
                    for priority in saved_reports["emergency_level"]
                    if str(priority).strip()
                }
            )
            priority_labels = {
                "Critical": t("Critical", "Kritikal"),
                "High": t("High", "Tinggi"),
                "Medium": t("Medium", "Sederhana"),
                "Low": t("Low", "Rendah"),
            }
            selected_priority = priority_col.selectbox(
                t("Filter by priority", "Tapis mengikut keutamaan"),
                priority_options,
                format_func=lambda value: priority_labels.get(value, value),
                key="report_dashboard_priority_filter",
            )
            if not read_only and selected_status == active_reports_label:
                filtered_reports = saved_reports[
                    saved_reports["status"] != "Resolved"
                ]
            elif selected_status == all_statuses_label:
                filtered_reports = saved_reports
            else:
                filtered_reports = saved_reports[
                    saved_reports["status"] == selected_status
                ]
            if selected_priority != all_priorities_label:
                filtered_reports = filtered_reports[
                    filtered_reports["emergency_level"] == selected_priority
                ]

            report_cards = filtered_reports
            if not read_only:
                render_admin_report_controls(
                    report_storage_path,
                    filtered_reports,
                    saved_reports,
                    submitted_records_by_id,
                    report_models,
                    report_pps_data,
                    report_resource_inventory,
                    dashboard_users,
                    show_dispatch=show_dispatch,
                )
                report_cards = filtered_reports.iloc[0:0]

            with st.container(
                height=620 if read_only else "content",
                key="report_dashboard_list",
            ):
                for report_index, report in report_cards.iterrows():
                    report_id = str(report["report_id"]).strip()
                    report_key = report_id or f"row_{report_index}"
                    incident = str(report["incident_type"]).strip() or t(
                        "Report",
                        "Laporan",
                    )
                    location = str(report["location"]).strip() or t(
                        "Location not recorded",
                        "Lokasi tidak direkodkan",
                    )
                    priority = str(report["emergency_level"]).strip() or t(
                        "Unclassified",
                        "Belum diklasifikasikan",
                    )
                    status = str(report["status"]).strip() or t(
                        "Status not recorded",
                        "Status tidak direkodkan",
                    )

                    with st.container(
                        border=True,
                        key=f"report_dashboard_card_{report_key}",
                    ):
                        incident_col, status_col = st.columns(
                            [3, 2],
                            vertical_alignment="center",
                        )
                        with incident_col:
                            st.markdown(f"#### {incident}")
                            st.caption(location)
                            affected_people = str(report["affected_people"]).strip()
                            if affected_people:
                                st.caption(
                                    t(
                                        f"{affected_people} people affected",
                                        f"{affected_people} orang terjejas",
                                    )
                                )
                            report_summary = redact_report_text(
                                str(report["source_message"])
                            ).strip()
                            if report_summary:
                                if len(report_summary) > 260:
                                    report_summary = (
                                        report_summary[:257].rsplit(" ", 1)[0] + "..."
                                    )
                                st.markdown(
                                    f"**{t('Report details', 'Butiran laporan')}**"
                                )
                                st.text(report_summary)
                            field_notes = str(report["field_notes"]).strip()
                            if field_notes:
                                st.markdown(
                                    f"**{t('Field notes', 'Catatan lapangan')}**"
                                )
                                st.text(field_notes)
                        with status_col:
                            st.markdown(
                                f"**{t('Priority', 'Keutamaan')}:** {priority}"
                            )
                            st.caption(
                                f"{t('Urgency score', 'Skor kecemasan')}: "
                                f"{report['urgency_rank']}/100"
                            )
                            st.caption(f"{t('Status', 'Status')}: {status}")

                        report_time = format_report_age(str(report["timestamp"]))
                        report_label = report_id or t(
                            "Report ID unavailable",
                            "ID laporan tidak tersedia",
                        )
                        st.caption(f"{report_label} · {report_time}")
                        if not read_only:
                            reporter_phone = phone_value(
                                report.get("reporter_phone")
                            )
                            if not reporter_phone:
                                reporter_phone = demo_phone_placeholder(
                                    "RPT",
                                    report_id or report_key,
                                )
                            st.caption(
                                f"{t('Reporter phone', 'Telefon pelapor')}: "
                                f"{reporter_phone}"
                            )

                        assigned_username = str(
                            report.get("assigned_volunteer_username") or ""
                        ).strip()
                        if assigned_username:
                            assigned_name = str(
                                report.get("assigned_volunteer") or assigned_username
                            ).strip()
                            st.caption(
                                f"{t('Assigned to', 'Ditugaskan kepada')}: "
                                f"{assigned_name} ({assigned_username})"
                            )

                        if not read_only and status != "Resolved" and st.button(
                            t("View volunteer suggestions", "Lihat cadangan sukarelawan"),
                            key=f"report_dashboard_suggestions_{report_key}",
                            icon=":material/groups:",
                            type="primary",
                        ):
                            report_analysis = analyze_report(
                                str(report["source_message"]),
                                report_models,
                                volunteer_df_ready,
                                st.session_state.get("registered_volunteers", []),
                                st.session_state,
                                report_pps_data,
                                report_resource_inventory,
                                str(report["location"]),
                            )
                            if report_analysis is None:
                                show_volunteer_suggestions(report_id, None)
                            else:
                                show_volunteer_suggestions(
                                    report_id,
                                    report_analysis["volunteers"],
                                )

                        submitted_record = submitted_records_by_id.get(report_id)
                        if not read_only and submitted_record is not None:
                            if status == "Pending" and st.button(
                                t("Approve report", "Luluskan laporan"),
                                key=f"approve_report_{report_key}",
                                icon=":material/task_alt:",
                                type="primary",
                            ):
                                approved_report = dict(submitted_record)
                                approved_report["status"] = "In Progress"
                                try:
                                    save_submitted_report(
                                        report_storage_path,
                                        approved_report,
                                    )
                                except (OSError, RuntimeError, ValueError) as error:
                                    st.error(
                                        t(
                                            f"Could not approve report: {error}",
                                            f"Laporan tidak dapat diluluskan: {error}",
                                        )
                                    )
                                else:
                                    st.rerun()

                            assignment_users = [
                                user
                                for user in dashboard_users
                                if user["role"] == "volunteer" and user["active"]
                            ]
                            selected_assignment = str(
                                submitted_record.get(
                                    "assigned_volunteer_username", ""
                                )
                            ).strip().casefold()
                            selected_users_by_name = {
                                user["username"].casefold(): user
                                for user in assignment_users
                            }
                            if (
                                selected_assignment
                                and selected_assignment not in selected_users_by_name
                            ):
                                previous_user = next(
                                    (
                                        user
                                        for user in dashboard_users
                                        if user["username"].casefold()
                                        == selected_assignment
                                    ),
                                    None,
                                )
                                if previous_user is not None:
                                    assignment_users.append(previous_user)
                                    selected_users_by_name[
                                        selected_assignment
                                    ] = previous_user

                            unassigned_label = "-- Unassigned --"
                            assignment_options = [unassigned_label] + [
                                user["username"] for user in assignment_users
                            ]
                            current_assignment = next(
                                (
                                    username
                                    for username in assignment_options
                                    if username.casefold() == selected_assignment
                                ),
                                unassigned_label,
                            )
                            selected_index = assignment_options.index(
                                current_assignment
                            )
                            selected_volunteer = st.selectbox(
                                t("Assign volunteer", "Tugaskan sukarelawan"),
                                assignment_options,
                                index=selected_index,
                                key=f"report_assignment_{report_key}",
                            )
                            if st.button(
                                t("Save assignment", "Simpan tugasan"),
                                key=f"save_report_assignment_{report_key}",
                                icon=":material/person_check:",
                            ):
                                updated_report = dict(submitted_record)
                                updated_user = selected_users_by_name.get(
                                    selected_volunteer.casefold()
                                )
                                updated_report["assigned_volunteer_username"] = (
                                    ""
                                    if selected_volunteer == unassigned_label
                                    else selected_volunteer
                                )
                                updated_report["assigned_volunteer"] = (
                                    updated_user.get("display_name", "")
                                    if updated_user
                                    else ""
                                )
                                try:
                                    save_submitted_report(
                                        report_storage_path,
                                        updated_report,
                                    )
                                except (OSError, RuntimeError, ValueError) as error:
                                    st.error(
                                        t(
                                            f"Could not save report assignment: {error}",
                                            f"Tugasan laporan tidak dapat disimpan: {error}",
                                        )
                                    )
                                else:
                                    st.rerun()


def render_activity_assignment_tab(
    authenticated_user: dict,
    users_path: Path,
) -> None:
    st.subheader(
        t(
            "Assign volunteers to activities",
            "Tugaskan sukarelawan kepada aktiviti",
        )
    )
    st.caption(
        t(
            "Activity assignments are separate from RSVP; assigned volunteers still confirm whether they will attend.",
            "Tugasan aktiviti berasingan daripada RSVP; sukarelawan yang ditugaskan masih perlu mengesahkan kehadiran.",
        )
    )

    activity_path = community_records_path("volunteer_activities")
    try:
        activity_records = load_community_records(
            "volunteer_activities",
            activity_path,
        )
    except (OSError, RuntimeError, ValueError, csv.Error) as error:
        st.error(
            t(
                f"Could not load approved activities: {error}",
                f"Aktiviti yang diluluskan tidak dapat dimuat: {error}",
            )
        )
        return

    approved_activities = sorted(
        (
            activity
            for activity in activity_records
            if str(activity.get("status") or "").casefold() == "approved"
            and str(activity.get("record_id") or "").strip()
        ),
        key=lambda activity: (
            str(activity.get("activity_date") or ""),
            str(activity.get("activity_time") or ""),
            str(activity.get("title") or ""),
        ),
    )
    if not approved_activities:
        st.info(
            t(
                "Approve an activity proposal before assigning volunteers to it.",
                "Luluskan cadangan aktiviti sebelum menugaskan sukarelawan.",
            )
        )
        return

    try:
        assignment_users = [
            user
            for user in load_auth_users(users_path)
            if user["role"] == "volunteer" and user["active"]
        ]
    except (OSError, RuntimeError, csv.Error) as error:
        st.error(
            t(
                f"Could not load active volunteer accounts: {error}",
                f"Akaun sukarelawan aktif tidak dapat dimuat: {error}",
            )
        )
        return
    if not assignment_users:
        st.info(
            t(
                "Create active volunteer accounts before assigning them to activities.",
                "Cipta akaun sukarelawan aktif sebelum menugaskan mereka kepada aktiviti.",
            )
        )
        return

    assignment_path = community_records_path(
        "volunteer_activity_assignments"
    )
    try:
        existing_assignments = load_community_records(
            "volunteer_activity_assignments",
            assignment_path,
        )
    except (OSError, RuntimeError, ValueError, csv.Error) as error:
        st.error(
            t(
                f"Could not load activity assignments: {error}",
                f"Tugasan aktiviti tidak dapat dimuat: {error}",
            )
        )
        return

    activities_by_id = {
        str(activity["record_id"]): activity
        for activity in approved_activities
    }
    activity_ids = list(activities_by_id)
    selected_activity_id = st.selectbox(
        t("Activity", "Aktiviti"),
        activity_ids,
        format_func=lambda activity_id: (
            f"{activities_by_id[activity_id].get('title') or activity_id} · "
            f"{activities_by_id[activity_id].get('activity_date') or ''}"
        ),
        key="activity_assignment_activity",
    )
    selected_activity = activities_by_id[selected_activity_id]
    existing_assignment = next(
        (
            assignment
            for assignment in existing_assignments
            if str(assignment.get("activity_id") or "")
            == selected_activity_id
        ),
        {},
    )
    current_usernames = {
        str(username).strip().casefold()
        for username in existing_assignment.get("volunteer_usernames") or []
    }
    users_by_username = {
        user["username"]: user
        for user in assignment_users
    }
    active_usernames = [
        username
        for username in users_by_username
    ]
    selected_usernames = st.multiselect(
        t("Volunteers", "Sukarelawan"),
        active_usernames,
        default=[
            username
            for username in active_usernames
            if username.casefold() in current_usernames
        ],
        format_func=lambda username: (
            f"{users_by_username[username].get('display_name') or username} "
            f"(@{username})"
        ),
        key=f"activity_assignment_volunteers_{selected_activity_id}",
    )
    st.caption(
        f"{selected_activity.get('activity_date') or ''} "
        f"{selected_activity.get('activity_time') or ''} · "
        f"{selected_activity.get('location') or ''}"
    )
    if st.button(
        t("Save activity assignment", "Simpan tugasan aktiviti"),
        key=f"save_activity_assignment_{selected_activity_id}",
        type="primary",
    ):
        assignment = {
            "record_id": selected_activity_id,
            "activity_id": selected_activity_id,
            "volunteer_usernames": selected_usernames,
            "assigned_by_username": authenticated_user["username"],
            "assigned_at": datetime.now().astimezone().isoformat(
                timespec="seconds"
            ),
        }
        try:
            save_community_record(
                "volunteer_activity_assignments",
                assignment_path,
                assignment,
            )
        except (OSError, RuntimeError, ValueError, csv.Error) as error:
            st.error(
                t(
                    f"Could not save activity assignment: {error}",
                    f"Tugasan aktiviti tidak dapat disimpan: {error}",
                )
            )
        else:
            st.rerun()


def render_admin_volunteer_applications(applications_path: Path) -> None:
    st.subheader(
        t("Pending volunteer applications", "Permohonan sukarelawan menunggu")
    )
    try:
        pending_applications = load_volunteer_applications(applications_path)
    except (OSError, RuntimeError, ValueError, csv.Error) as error:
        st.error(
            t(
                f"Could not load volunteer applications: {error}",
                f"Permohonan sukarelawan tidak dapat dimuat: {error}",
            )
        )
        pending_applications = []

    if not pending_applications:
        st.caption(t("No pending applications.", "Tiada permohonan tertunda."))
    for application in pending_applications:
        application_id = application["application_id"]
        with st.container(
            border=True,
            key=f"volunteer_application_{application_id}",
        ):
            st.markdown(f"#### {application['name']}")
            application_phone = phone_value(application.get("phone"))
            st.write(application["location"])
            if application_phone:
                st.caption(
                    f"{t('Phone', 'Telefon')}: {application_phone}"
                )
            st.write(
                f"{t('Skills', 'Kemahiran')}: {application['skills']} · "
                f"{t('Vehicle', 'Kenderaan')}: {application['transport']}"
            )
            st.caption(
                f"{t('Volunteer interest', 'Minat sukarelawan')}: "
                f"{volunteer_interest_label(application['volunteer_interest'])}"
            )
            approve_col, reject_col = st.columns(2)
            if approve_col.button(
                t("Approve", "Luluskan"),
                key=f"approve_volunteer_{application_id}",
                type="primary",
            ):
                approved_volunteer = {
                    "name": application["name"],
                    "phone": application_phone,
                    "location": application["location"],
                    "volunteer_interest": application["volunteer_interest"],
                    "skills": application["skills"],
                    "transport": application["transport"],
                    "availability": application["availability"],
                }
                try:
                    if supabase_enabled:
                        save_record(
                            "registered_volunteers",
                            application_id,
                            approved_volunteer,
                        )
                    else:
                        append_volunteer_to_csv(
                            volunteer_dataset_path,
                            approved_volunteer,
                            application_id,
                        )
                    save_volunteer_application(
                        applications_path,
                        {**application, "status": "Approved"},
                    )
                except (OSError, RuntimeError, ValueError, csv.Error) as error:
                    st.error(
                        t(
                            f"Could not approve volunteer: {error}",
                            f"Sukarelawan tidak dapat diluluskan: {error}",
                        )
                    )
                else:
                    st.success(
                        t(
                            f"{application['name']} has been approved.",
                            f"{application['name']} telah diluluskan.",
                        )
                    )
                    st.rerun()
            if reject_col.button(
                t("Reject", "Tolak"),
                key=f"reject_volunteer_{application_id}",
            ):
                try:
                    save_volunteer_application(
                        applications_path,
                        {**application, "status": "Rejected"},
                    )
                except (OSError, RuntimeError, ValueError, csv.Error) as error:
                    st.error(
                        t(
                            f"Could not reject volunteer application: {error}",
                            f"Permohonan sukarelawan tidak dapat ditolak: {error}",
                        )
                    )
                else:
                    st.success(
                        t(
                            f"{application['name']}'s application was rejected.",
                            f"Permohonan {application['name']} telah ditolak.",
                        )
                    )
                    st.rerun()


def render_admin_pps_assignments(
    authenticated_user: dict,
    users_path: Path,
) -> None:
    st.subheader(t("Assign volunteers to PPS", "Tugaskan sukarelawan ke PPS"))
    st.caption(
        t(
            "Choose a volunteer and the relief centre they should report to.",
            "Pilih sukarelawan dan pusat pemindahan yang perlu mereka tuju.",
        )
    )
    pps_assignments_path = community_records_path("volunteer_pps_assignments")
    try:
        pps_assignments = load_community_records(
            "volunteer_pps_assignments",
            pps_assignments_path,
        )
    except (OSError, RuntimeError, ValueError, csv.Error) as error:
        st.error(
            t(
                f"Could not load PPS assignments: {error}",
                f"Tugasan PPS tidak dapat dimuat: {error}",
            )
        )
        pps_assignments = []

    try:
        assignment_users = [
            user
            for user in load_auth_users(users_path)
            if user["role"] == "volunteer" and user["active"]
        ]
    except (OSError, RuntimeError, csv.Error) as error:
        st.error(
            t(
                f"Could not load volunteer accounts for PPS assignment: {error}",
                f"Akaun sukarelawan untuk tugasan PPS tidak dapat dimuat: {error}",
            )
        )
        assignment_users = []

    pps_dataset_path = Path(
        st.session_state.get(
            "pps_dataset_path",
            Path(__file__).resolve().with_name(
                "muar_location_to_pps_distances-v2.csv"
            ),
        )
    )
    try:
        pps_dataset = load_app_dataset("pps_distances", pps_dataset_path)
        pps_centres = load_pps_data(
            str(pps_dataset_path),
            pps_dataset_path.stat().st_mtime,
            pps_dataset,
        )
        pps_centres = pps_centres.drop_duplicates(subset=["pps_id"]).sort_values(
            ["pps_name", "pps_id"]
        )
    except (
        OSError,
        RuntimeError,
        UnicodeError,
        ValueError,
        pd.errors.ParserError,
    ) as error:
        st.error(
            t(
                f"Could not load PPS centres for assignment: {error}",
                f"Pusat PPS untuk tugasan tidak dapat dimuat: {error}",
            )
        )
        pps_centres = pd.DataFrame()

    if not assignment_users:
        st.info(
            t(
                "Create an active volunteer account before assigning a PPS.",
                "Cipta akaun sukarelawan aktif sebelum menugaskan PPS.",
            )
        )
    elif pps_centres.empty:
        st.info(
            t(
                "No PPS centres are available to assign.",
                "Tiada pusat PPS tersedia untuk ditugaskan.",
            )
        )
    else:
        users_by_username = {user["username"]: user for user in assignment_users}
        centres_by_id = {
            str(centre["pps_id"]): centre
            for centre in pps_centres.to_dict("records")
        }
        with st.form("assign_volunteer_to_pps"):
            selected_username = st.selectbox(
                t("Volunteer", "Sukarelawan"),
                list(users_by_username),
                format_func=lambda username: (
                    f"{users_by_username[username].get('display_name') or username} "
                    f"(@{username})"
                ),
                key="pps_assignment_volunteer",
            )
            selected_pps_id = st.selectbox(
                t("PPS centre", "Pusat PPS"),
                list(centres_by_id),
                format_func=lambda pps_id: (
                    f"{pps_id} · {centres_by_id[pps_id]['pps_name']}"
                ),
                key="pps_assignment_centre",
            )
            assignment_submitted = st.form_submit_button(
                t("Assign to PPS", "Tugaskan ke PPS"),
                key="save_pps_assignment",
                type="primary",
            )

        if assignment_submitted:
            assigned_user = users_by_username[selected_username]
            selected_centre = centres_by_id[selected_pps_id]
            pps_assignment = {
                "record_id": f"{selected_username.casefold()}::{selected_pps_id}",
                "volunteer_username": selected_username,
                "volunteer_name": (
                    assigned_user.get("display_name") or selected_username
                ),
                "pps_id": selected_pps_id,
                "pps_name": selected_centre["pps_name"],
                "pps_address": selected_centre["pps_address"],
                "status": "Assigned",
                "assigned_by_username": authenticated_user["username"],
                "assigned_at": datetime.now().astimezone().isoformat(
                    timespec="seconds"
                ),
            }
            try:
                save_community_record(
                    "volunteer_pps_assignments",
                    pps_assignments_path,
                    pps_assignment,
                )
            except (OSError, RuntimeError, ValueError, csv.Error) as error:
                st.error(
                    t(
                        f"Could not save PPS assignment: {error}",
                        f"Tugasan PPS tidak dapat disimpan: {error}",
                    )
                )
            else:
                st.success(
                    t(
                        f"{pps_assignment['volunteer_name']} was assigned to "
                        f"{pps_assignment['pps_name']}.",
                        f"{pps_assignment['volunteer_name']} ditugaskan ke "
                        f"{pps_assignment['pps_name']}.",
                    )
                )
                st.rerun()

    active_pps_assignments = [
        assignment
        for assignment in pps_assignments
        if str(assignment.get("status") or "").casefold() == "assigned"
    ]
    st.subheader(
        t("Active PPS assignments", "Tugasan PPS aktif")
    )
    if not active_pps_assignments:
        st.caption(t("No active PPS assignments.", "Tiada tugasan PPS aktif."))
        return

    column_labels = [
        t("Volunteer", "Sukarelawan"),
        t("PPS centre", "Pusat PPS"),
        t("Address", "Alamat"),
        t("Action", "Tindakan"),
    ]
    for column, label in zip(st.columns([1.2, 1.4, 2.2, 0.8]), column_labels):
        column.markdown(f"**{label}**")
    for assignment in active_pps_assignments:
        assignment_id = str(assignment["record_id"])
        volunteer_col, centre_col, address_col, action_col = st.columns(
            [1.2, 1.4, 2.2, 0.8],
            vertical_alignment="center",
        )
        volunteer_col.write(
            f"{assignment.get('volunteer_name', '')} "
            f"(@{assignment.get('volunteer_username', '')})"
        )
        centre_col.write(
            f"{assignment.get('pps_name', '')} · {assignment.get('pps_id', '')}"
        )
        address_col.write(assignment.get("pps_address", ""))
        if action_col.button(
            t("Unassign", "Batalkan tugasan"),
            key=f"unassign_pps_{assignment_id}",
            icon=":material/person_off:",
        ):
            updated_assignment = dict(assignment)
            updated_assignment["status"] = "Unassigned"
            try:
                save_community_record(
                    "volunteer_pps_assignments",
                    pps_assignments_path,
                    updated_assignment,
                )
            except (OSError, RuntimeError, ValueError, csv.Error) as error:
                st.error(
                    t(
                        f"Could not unassign volunteer from PPS: {error}",
                        f"Sukarelawan tidak dapat dikeluarkan daripada tugasan PPS: {error}",
                    )
                )
            else:
                st.rerun()


def render_admin_activity_workflow(
    authenticated_user: dict,
    users_path: Path,
) -> None:
    activity_path = community_records_path("volunteer_activities")
    st.subheader(t("Activity proposals", "Cadangan aktiviti"))
    try:
        activity_records = load_community_records(
            "volunteer_activities",
            activity_path,
        )
    except (OSError, RuntimeError, ValueError, csv.Error) as error:
        st.error(
            t(
                f"Could not load activity proposals: {error}",
                f"Cadangan aktiviti tidak dapat dimuat: {error}",
            )
        )
        activity_records = []

    proposals = [
        activity
        for activity in activity_records
        if str(activity.get("status") or "Pending") == "Pending"
    ]
    if not proposals:
        st.caption(t("No pending proposals.", "Tiada cadangan tertunda."))
    for activity in proposals:
        activity_id = activity["record_id"]
        proposer_name = str(activity.get("volunteer_name") or "").strip()
        proposer_identity = (
            str(activity.get("volunteer_username") or "").strip()
            or proposer_name
        )
        proposer_account = next(
            (
                u
                for u in load_auth_users(users_path)
                if normalized_name(u.get("display_name"))
                == normalized_name(proposer_name)
                or str(u.get("username") or "").strip()
                == str(activity.get("volunteer_username") or "").strip()
            ),
            {},
        )
        proposer_phone = (
            phone_value(activity.get("volunteer_phone"))
            or phone_value(proposer_account.get("phone"))
            or demo_phone_placeholder(
                "VOL",
                str(proposer_account.get("username") or proposer_identity).strip(),
            )
        )

        with st.container(
            border=True,
            key=f"community_activity_proposal_{activity_id}",
        ):
            st.markdown(f"#### {activity.get('title', '')}")
            st.caption(
                f"{activity.get('activity_type', '')} · "
                f"{activity.get('activity_date', '')} "
                f"{activity.get('activity_time', '')} · "
                f"{activity.get('location', '')}"
            )
            st.markdown(
                f"**{t('Proposed by', 'Dicadangkan oleh')}:** {proposer_name or '-'} · "
                f"**{t('Contact phone', 'No. telefon')}:** `{proposer_phone}`"
            )
            if activity.get("description"):
                st.write(activity["description"])
            approve_col, reject_col = st.columns(2)
            for column, status, label, button_type in (
                (
                    approve_col,
                    "Approved",
                    t("Approve and publish", "Luluskan dan terbitkan"),
                    "primary",
                ),
                (
                    reject_col,
                    "Declined",
                    t("Decline", "Tolak"),
                    "secondary",
                ),
            ):
                if column.button(
                    label,
                    key=f"{status.casefold()}_activity_{activity_id}",
                    type=button_type,
                ):
                    updated_activity = dict(activity)
                    updated_activity["status"] = status
                    try:
                        save_community_record(
                            "volunteer_activities",
                            activity_path,
                            updated_activity,
                        )
                    except (OSError, RuntimeError, ValueError, csv.Error) as error:
                        st.error(
                            t(
                                f"Could not update activity: {error}",
                                f"Aktiviti tidak dapat dikemas kini: {error}",
                            )
                        )
                    else:
                        st.rerun()

    render_activity_assignment_tab(authenticated_user, users_path)

    approved_activities = [
        activity
        for activity in activity_records
        if str(activity.get("status") or "").casefold() == "approved"
    ]
    st.subheader(
        t(
            "Approved activity attendance",
            "Kehadiran aktiviti diluluskan",
        )
    )
    if not approved_activities:
        st.caption(
            t(
                "No approved activities yet.",
                "Belum ada aktiviti yang diluluskan.",
            )
        )
        return

    try:
        attendee_users = {
            user["username"].casefold(): user.get("display_name")
            or user["username"]
            for user in load_auth_users(users_path)
            if user["role"] == "volunteer"
        }
    except (OSError, RuntimeError, csv.Error) as error:
        st.error(
            t(
                f"Could not load volunteer names for activity attendance: {error}",
                f"Nama sukarelawan untuk kehadiran aktiviti tidak dapat dimuat: {error}",
            )
        )
        attendee_users = {}

    try:
        activity_assignments = load_community_records(
            "volunteer_activity_assignments",
            community_records_path("volunteer_activity_assignments"),
        )
    except (OSError, RuntimeError, ValueError, csv.Error) as error:
        st.error(
            t(
                f"Could not load activity assignments: {error}",
                f"Tugasan aktiviti tidak dapat dimuat: {error}",
            )
        )
        activity_assignments = []
    assigned_usernames_by_activity = {
        str(assignment.get("activity_id") or ""): (
            assignment.get("volunteer_usernames") or []
        )
        for assignment in activity_assignments
    }

    for activity in approved_activities:
        with st.container(
            border=True,
            key=f"approved_activity_attendance_{activity['record_id']}",
        ):
            st.markdown(f"#### {activity.get('title', '')}")
            st.caption(
                f"{activity.get('activity_date', '')} "
                f"{activity.get('activity_time', '')} · "
                f"{activity.get('location', '')}"
            )
            activity_id = str(activity.get("record_id") or "")
            assigned_usernames = assigned_usernames_by_activity.get(
                activity_id,
                [],
            )
            st.markdown(f"**{t('Assigned volunteers', 'Sukarelawan ditugaskan')}**")
            if assigned_usernames:
                assigned_names = [
                    str(attendee_users.get(username.casefold(), username))
                    for username in assigned_usernames
                ]
                st.write(
                    f"{t('Assigned', 'Ditugaskan')}: "
                    + ", ".join(assigned_names)
                )
            else:
                st.caption(
                    t(
                        "No volunteers assigned.",
                        "Tiada sukarelawan ditugaskan.",
                    )
                )
            attendees = activity.get("attendees") or []
            st.markdown(f"**{t('Attendance / RSVP', 'Kehadiran / RSVP')}**")
            if attendees:
                attendee_names = [
                    str(attendee_users.get(username.casefold(), username))
                    for username in attendees
                ]
                st.write(
                    f"{t('Attending', 'Hadir')}: "
                    + ", ".join(attendee_names)
                )
            else:
                st.caption(
                    t(
                        "No volunteers have RSVP'd yet.",
                        "Belum ada sukarelawan yang mengesahkan kehadiran.",
                    )
                )


def render_admin_roster_account_provisioning(users_path: Path) -> None:
    st.subheader(
        t("Roster portal access", "Akses portal senarai sukarelawan")
    )
    try:
        volunteer_users = [
            user
            for user in load_auth_users(users_path)
            if user["role"] == "volunteer"
        ]
    except (OSError, RuntimeError, csv.Error) as error:
        st.error(
            t(
                f"Could not load volunteer accounts: {error}",
                f"Akaun sukarelawan tidak dapat dimuat: {error}",
            )
        )
        return

    users_by_name = {
        normalized_name(user.get("display_name")): user
        for user in volunteer_users
        if normalized_name(user.get("display_name"))
    }
    roster_profiles = []
    missing_profiles = []
    seen_names = set()
    for _, row in volunteer_df_ready.iterrows():
        display_name = str(row.get("Name") or "").strip()
        name_key = normalized_name(display_name)
        if not name_key or name_key in seen_names:
            continue
        seen_names.add(name_key)
        account = users_by_name.get(name_key)
        access_status = (
            t("Active", "Aktif")
            if account and account["active"]
            else t("Disabled", "Dilumpuhkan")
            if account
            else t("No portal account", "Tiada akaun portal")
        )
        roster_profile = {
            "name": display_name,
            "location": str(row.get("Location") or "").strip(),
            "volunteer_interest": volunteer_interest_label(
                row.get("Volunteer Interest", "")
            ),
            "skills": str(row.get("Skills") or "").strip(),
            "transport": str(row.get("Transport") or "").strip(),
            "availability": str(row.get("Availability") or "").strip(),
            "account": account,
            "access_status": access_status,
        }
        roster_profiles.append(roster_profile)
        if account is None:
            missing_profiles.append(roster_profile)

    active_count = sum(
        profile["account"] is not None and profile["account"]["active"]
        for profile in roster_profiles
    )
    account_count = sum(profile["account"] is not None for profile in roster_profiles)
    with st.container(horizontal=True, gap="medium"):
        st.metric(
            t("Roster volunteers", "Sukarelawan dalam senarai"),
            len(roster_profiles),
            border=True,
        )
        st.metric(
            t("With portal accounts", "Mempunyai akaun portal"),
            account_count,
            border=True,
        )
        st.metric(
            t("Active accounts", "Akaun aktif"),
            active_count,
            border=True,
        )

    roster_table = pd.DataFrame(
        [
            {
                t("Volunteer", "Sukarelawan"): profile["name"],
                t("Area", "Kawasan"): profile["location"],
                t("Volunteer interest", "Minat sukarelawan"): (
                    profile["volunteer_interest"]
                ),
                t("Skills", "Kemahiran"): profile["skills"],
                t("Vehicle", "Kenderaan"): profile["transport"],
                t("Availability", "Ketersediaan"): profile["availability"],
                t("Portal access", "Akses portal"): profile["access_status"],
                t("Username", "Nama pengguna"): (
                    profile["account"]["username"] if profile["account"] else ""
                ),
            }
            for profile in roster_profiles
        ]
    )
    credentials = st.session_state.get("bulk_volunteer_credentials", [])
    if credentials:
        with st.expander(
            t("One-time temporary credentials", "Kelayakan sementara sekali sahaja"),
            expanded=True,
        ):
            st.warning(
                t(
                    "These temporary passwords are shown only in this admin session. Download and share them securely; hiding them or signing out permanently clears this list.",
                    "Kata laluan sementara ini hanya dipaparkan dalam sesi pentadbir ini. Muat turun dan kongsikannya dengan selamat; menyembunyikan atau log keluar akan memadam senarai ini secara kekal.",
                )
            )
            st.dataframe(
                pd.DataFrame(credentials),
                hide_index=True,
                alt=t(
                    "New volunteer usernames and temporary passwords",
                    "Nama pengguna dan kata laluan sementara sukarelawan baharu",
                ),
            )
            credential_buffer = io.StringIO()
            credential_writer = csv.DictWriter(
                credential_buffer,
                fieldnames=("display_name", "username", "temporary_password"),
            )
            credential_writer.writeheader()
            credential_writer.writerows(credentials)
            st.download_button(
                t("Download temporary credentials", "Muat turun kelayakan sementara"),
                data=credential_buffer.getvalue(),
                file_name="volunteer_temporary_credentials.csv",
                mime="text/csv",
                key="download_bulk_volunteer_credentials",
            )
            if st.button(
                t("Hide and discard credentials", "Sembunyikan dan padam kelayakan"),
                key="hide_bulk_volunteer_credentials",
            ):
                st.session_state.pop("bulk_volunteer_credentials", None)
                st.rerun()

    result_message = st.session_state.pop(
        "bulk_volunteer_provision_message",
        None,
    )
    result_is_error = st.session_state.pop(
        "bulk_volunteer_provision_error",
        False,
    )
    if result_message:
        if result_is_error:
            st.error(result_message)
        else:
            st.success(result_message)

    if not missing_profiles:
        st.caption(
            t(
                "Every roster volunteer already has a portal account.",
                "Semua sukarelawan dalam senarai sudah mempunyai akaun portal.",
            )
        )
        st.dataframe(
            roster_table,
            hide_index=True,
            alt=t(
                "Volunteer roster and portal account status",
                "Senarai sukarelawan dan status akaun portal",
            ),
        )
        return

    st.caption(
        t(
            f"{len(missing_profiles)} roster volunteers do not have portal accounts yet.",
            f"{len(missing_profiles)} sukarelawan belum mempunyai akaun portal.",
        )
    )
    with st.form("bulk_provision_roster_accounts"):
        confirm_bulk_creation = st.checkbox(
            t(
                "I will distribute the generated temporary passwords securely.",
                "Saya akan mengagihkan kata laluan sementara yang dijana dengan selamat.",
            ),
            key="confirm_bulk_account_creation",
        )
        create_accounts_submitted = st.form_submit_button(
            t(
                "Create accounts for all missing volunteers",
                "Cipta akaun untuk semua sukarelawan yang belum mempunyai akaun",
            ),
            type="primary",
            key="provision_missing_volunteer_accounts",
        )

    if create_accounts_submitted:
        if not confirm_bulk_creation:
            st.error(
                t(
                    "Confirm secure password distribution before creating accounts.",
                    "Sahkan pengagihan kata laluan yang selamat sebelum mencipta akaun.",
                )
            )
            return

        reserved_usernames = {
            user["username"].casefold()
            for user in volunteer_users
            if user.get("username")
        }
        created_credentials = []
        for profile in missing_profiles:
            username = volunteer_account_username(
                profile["name"],
                reserved_usernames,
            )
            temporary_password = secrets.token_urlsafe(16)
            try:
                save_auth_user(
                    users_path,
                    {
                        "username": username,
                        "display_name": profile["name"],
                        "role": "volunteer",
                        "password_hash": hash_password(temporary_password),
                        "active": True,
                        "phone": "",
                    },
                )
            except (OSError, RuntimeError, ValueError, csv.Error) as error:
                st.session_state["bulk_volunteer_credentials"] = (
                    created_credentials
                )
                st.session_state["bulk_volunteer_provision_message"] = t(
                    f"Created {len(created_credentials)} accounts before an error: {error}",
                    f"{len(created_credentials)} akaun dicipta sebelum ralat berlaku: {error}",
                )
                st.session_state["bulk_volunteer_provision_error"] = True
                st.rerun()
            created_credentials.append(
                {
                    "display_name": profile["name"],
                    "username": username,
                    "temporary_password": temporary_password,
                }
            )

        st.session_state["bulk_volunteer_credentials"] = created_credentials
        st.session_state["bulk_volunteer_provision_message"] = t(
            f"Created {len(created_credentials)} active volunteer accounts.",
            f"{len(created_credentials)} akaun sukarelawan aktif telah dicipta.",
        )
        st.session_state["bulk_volunteer_provision_error"] = False
        st.rerun()

    st.dataframe(
        roster_table,
        hide_index=True,
        alt=t(
            "Volunteer roster and portal account status",
            "Senarai sukarelawan dan status akaun portal",
        ),
    )


def render_admin_volunteer_accounts(users_path: Path) -> None:
    st.subheader(t("Manage volunteer accounts", "Urus akaun sukarelawan"))
    st.caption(
        t(
            "Create or reset portal access on the left; review and activate accounts on the right.",
            "Cipta atau tetapkan semula akses portal di sebelah kiri; semak dan aktifkan akaun di sebelah kanan.",
        )
    )
    render_admin_roster_account_provisioning(users_path)
    account_form_col, account_list_col = st.columns([1, 1.3], gap="large")
    with account_form_col:
        with st.container(border=True):
            st.subheader(
                t(
                    "Create or reset volunteer access",
                    "Cipta atau tetapkan semula akses sukarelawan",
                )
            )
            with st.form("manage_volunteer_account"):
                new_username = st.text_input(
                    t("Volunteer username", "Nama pengguna sukarelawan"),
                    key="new_volunteer_username",
                )
                display_name = st.text_input(
                    t("Volunteer name", "Nama sukarelawan"),
                    key="new_volunteer_display_name",
                )
                new_password = st.text_input(
                    t(
                        "Temporary password (at least 10 characters)",
                        "Kata laluan sementara (sekurang-kurangnya 10 aksara)",
                    ),
                    type="password",
                    key="new_volunteer_password",
                )
                volunteer_phone = st.text_input(
                    t("Volunteer phone", "Telefon sukarelawan"),
                    key="new_volunteer_phone",
                )
                account_submitted = st.form_submit_button(
                    t("Save volunteer account", "Simpan akaun sukarelawan"),
                    type="primary",
                    key="save_volunteer_account",
                )

            if account_submitted:
                normalized_username = new_username.strip().casefold()
                if not re.fullmatch(r"[a-z0-9_.-]{3,64}", normalized_username):
                    st.error(
                        t(
                            "Use 3–64 characters: lowercase letters, numbers, dots, underscores, or hyphens.",
                            "Gunakan 3–64 aksara: huruf kecil, nombor, titik, garis bawah atau sempang.",
                        )
                    )
                elif not display_name.strip():
                    st.error(t("Enter the volunteer's name.", "Masukkan nama sukarelawan."))
                elif len(new_password) < 10:
                    st.error(
                        t(
                            "The temporary password must contain at least 10 characters.",
                            "Kata laluan sementara mesti mempunyai sekurang-kurangnya 10 aksara.",
                        )
                    )
                else:
                    try:
                        save_auth_user(
                            users_path,
                            {
                                "username": normalized_username,
                                "display_name": display_name,
                                "role": "volunteer",
                                "password_hash": hash_password(new_password),
                                "active": True,
                                "phone": volunteer_phone,
                            },
                        )
                    except (OSError, RuntimeError, ValueError, csv.Error) as error:
                        st.error(
                            t(
                                f"Could not save volunteer account: {error}",
                                f"Akaun sukarelawan tidak dapat disimpan: {error}",
                            )
                        )
                    else:
                        st.success(
                            t(
                                f"Volunteer account '{normalized_username}' is ready.",
                                f"Akaun sukarelawan '{normalized_username}' telah disediakan.",
                            )
                        )
                        st.rerun()

    try:
        volunteer_users = [
            user
            for user in load_auth_users(users_path)
            if user["role"] == "volunteer"
        ]
    except (OSError, RuntimeError, csv.Error) as error:
        st.error(
            t(
                f"Could not load volunteer accounts: {error}",
                f"Akaun sukarelawan tidak dapat dimuat: {error}",
            )
        )
        volunteer_users = []

    with account_list_col:
        st.markdown(f"#### {t('Volunteer accounts', 'Akaun sukarelawan')}")
        if not volunteer_users:
            st.caption(t("No volunteer accounts yet.", "Belum ada akaun sukarelawan."))
        for user in volunteer_users:
            user_col, status_col, action_col = st.columns([3, 1, 1])
            account_name = user.get("display_name") or user["username"]
            user_col.write(f"{account_name} (@{user['username']})")
            matching_roster = volunteer_df_ready[
                volunteer_df_ready["Name"]
                .fillna("")
                .astype(str)
                .map(normalized_name)
                == normalized_name(account_name)
            ]
            roster_location = (
                phone_value(matching_roster.iloc[0]["Location"])
                if not matching_roster.empty
                else ""
            )
            roster_phone = (
                phone_value(matching_roster.iloc[0]["Phone"])
                if not matching_roster.empty
                else ""
            )
            registered_profile = next(
                (
                    person
                    for person in st.session_state.get("registered_volunteers", [])
                    if normalized_name(person.get("name"))
                    == normalized_name(account_name)
                ),
                None,
            )
            if not roster_location and registered_profile is not None:
                roster_location = phone_value(
                    registered_profile.get("location")
                )
            account_phone = (
                phone_value(user.get("phone"))
                or roster_phone
                or (
                    phone_value(registered_profile.get("phone"))
                    if registered_profile is not None
                    else ""
                )
            )
            if account_phone:
                user_col.caption(f"{t('Phone', 'Telefon')}: {account_phone}")
            status_col.write(
                t("Active", "Aktif")
                if user["active"]
                else t("Disabled", "Dilumpuhkan")
            )
            if action_col.button(
                t("Disable", "Lumpuhkan")
                if user["active"]
                else t("Activate", "Aktifkan"),
                key=f"toggle_user_{user['username']}",
            ):
                updated_user = dict(user)
                updated_user["active"] = not user["active"]
                try:
                    save_auth_user(users_path, updated_user)
                except (OSError, RuntimeError, ValueError, csv.Error) as error:
                    st.error(
                        t(
                            f"Could not update volunteer account: {error}",
                            f"Akaun sukarelawan tidak dapat dikemas kini: {error}",
                        )
                    )
                else:
                    st.rerun()


if st.session_state.page == "report" and current_role == "volunteer":
    st.markdown(
        "<p class='eyebrow'>"
        + t("Volunteer operations", "Operasi sukarelawan")
        + "</p><h1 class='hero-title' style='font-size:2.6rem;'>"
        + t("Reports dashboard", "Papan pemuka laporan")
        + "</h1>",
        unsafe_allow_html=True,
    )
    if st.button(
        t("Submit a new report", "Hantar laporan baharu"),
        key="volunteer_new_report",
        type="primary",
        icon=":material/add:",
    ):
        st.session_state.page = "volunteer_report_submission"
        st.rerun()
    render_admin_report_dashboard(read_only=True)
    st.stop() 


# ================= STAFF PORTAL =================
if st.session_state.page in {"portal", "volunteer_info"}:
    users_path = auth_users_path()
    if current_role is None:
        selected_login_role = st.session_state.get("entry_role")
        role_title = (
            t("Volunteer sign in", "Log masuk sukarelawan")
            if selected_login_role == "volunteer"
            else t("Administrator sign in", "Log masuk pentadbir")
            if selected_login_role == "admin"
            else t("Staff portal", "Portal petugas")
        )
        st.markdown(
            "<p class='eyebrow'>" + t("Staff access", "Akses petugas") + "</p>"
            "<h1 class='hero-title' style='font-size:2.6rem;'>"
            + role_title
            + "</h1>",
            unsafe_allow_html=True,
        )
        st.caption(
            t(
                "Public reports need no account. Volunteer accounts are created by an administrator; contact your coordinator for access.",
                "Laporan awam tidak memerlukan akaun. Akaun sukarelawan disediakan oleh pentadbir; hubungi penyelaras untuk mendapatkan akses.",
            )
        )
        login_error = None
        with st.form("staff_login"):
            username_input = st.text_input(t("Username", "Nama pengguna"))
            password_input = st.text_input(
                t("Password", "Kata laluan"),
                type="password",
            )
            login_submitted = st.form_submit_button(
                t("Sign in", "Log masuk"),
                type="primary",
            )

        if login_submitted:
            login_username = username_input.strip().casefold()
            credentials = auth_config()
            admin_username = str(credentials.get("admin_username", "")).strip()
            admin_password = str(credentials.get("admin_password", ""))
            if (
                selected_login_role in {None, "admin"}
                and
                admin_username
                and admin_password
                and hmac.compare_digest(
                    login_username,
                    admin_username.casefold(),
                )
                and hmac.compare_digest(password_input, admin_password)
            ):
                st.session_state.auth_user = authenticated_session(
                    admin_username,
                    "admin",
                )
                st.rerun()
            elif selected_login_role in {None, "volunteer"}:
                try:
                    users = load_auth_users(users_path)
                except (OSError, RuntimeError, csv.Error) as error:
                    login_error = t(
                        f"Could not load staff accounts: {error}",
                        f"Akaun petugas tidak dapat dimuat: {error}",
                    )
                else:
                    matched_user = next(
                        (
                            user
                            for user in users
                            if user["role"] == "volunteer"
                            and user["active"]
                            and user["username"].casefold() == login_username
                        ),
                        None,
                    )
                    if (
                        matched_user
                        and verify_password(
                            password_input,
                            str(matched_user.get("password_hash", "")),
                        )
                    ):
                        try:
                            st.session_state.auth_user = authenticated_session(
                                matched_user["username"],
                                "volunteer",
                            )
                        except ValueError as error:
                            login_error = str(error)
                        else:
                            st.rerun()
                    else:
                        login_error = t(
                            "Invalid username or password.",
                            "Nama pengguna atau kata laluan tidak sah.",
                        )
            else:
                login_error = t(
                    "Invalid administrator username or password.",
                    "Nama pengguna atau kata laluan pentadbir tidak sah.",
                )
        if login_error:
            st.error(login_error)
        if not auth_config().get("admin_username") or not auth_config().get(
            "admin_password"
        ):
            st.info(
                t(
                    "Configure auth.admin_username and auth.admin_password in Streamlit secrets to enable administrator access.",
                    "Tetapkan auth.admin_username dan auth.admin_password dalam Streamlit secrets untuk mengaktifkan akses pentadbir.",
                )
            )
        st.stop()

    if st.button(t("Sign out", "Log keluar"), key="staff_sign_out"):
        st.session_state.auth_user = None
        st.session_state.entry_role = None
        st.session_state.page = "welcome"
        st.session_state.pop("bulk_volunteer_credentials", None)
        st.session_state.pop("bulk_volunteer_provision_message", None)
        st.session_state.pop("bulk_volunteer_provision_error", None)
        st.rerun()

    if current_role == "admin":
        credentials = auth_config()
        configured_admin = str(credentials.get("admin_username", "")).strip()
        if (
            not configured_admin
            or authenticated_user["username"].casefold()
            != configured_admin.casefold()
        ):
            st.session_state.auth_user = None
            st.session_state.pop("bulk_volunteer_credentials", None)
            st.error(t("Administrator access is no longer valid.", "Akses pentadbir tidak lagi sah."))
            st.stop()

        st.markdown(
            "<p class='eyebrow'>" + t("System administration", "Pentadbiran sistem") + "</p>"
            "<h1 class='hero-title' style='font-size:2.6rem;'>"
            + t("Staff portal", "Portal petugas")
            + "</h1>",
            unsafe_allow_html=True,
        )
        dashboard_data = load_report_dashboard_data()
        render_admin_report_metrics(dashboard_data)
        st.caption(
            t(
                "Manage incident response, relief-centre assignments, volunteer accounts, and activities.",
                "Urus tindak balas insiden, tugasan pusat pemindahan, akaun sukarelawan dan aktiviti.",
            )
        )
        reports_tab, dispatch_tab, volunteer_tab, activities_tab = st.tabs(
            [
                t("Reports & triage", "Laporan dan triage"),
                t("Dispatch & PPS assignment", "Penghantaran dan tugasan PPS"),
                t("Volunteer applications & accounts", "Permohonan dan akaun sukarelawan"),
                t("Activities", "Aktiviti"),
            ]
        )
        with reports_tab:
            render_admin_report_dashboard(
                dashboard_data=dashboard_data,
                show_metrics=False,
                show_dispatch=False,
            )
        with dispatch_tab:
            render_admin_report_dispatch(
                dashboard_data["report_storage_path"],
                dashboard_data["submitted_records_by_id"],
                dashboard_data["report_models"],
                dashboard_data["report_pps_data"],
                dashboard_data["report_resource_inventory"],
                dashboard_data["dashboard_users"],
            )
            st.divider()
            render_admin_pps_assignments(authenticated_user, users_path)
        with volunteer_tab:
            applications_path = Path(
                st.session_state.get(
                    "volunteer_applications_path",
                    Path(__file__).resolve().with_name(
                        "muar_volunteer_applications.csv"
                    ),
                )
            )
            render_admin_volunteer_applications(applications_path)
            st.divider()
            render_admin_volunteer_accounts(users_path)
        with activities_tab:
            render_admin_activity_workflow(authenticated_user, users_path)
    elif current_role == "volunteer":
        try:
            current_account = next(
                (
                    user
                    for user in load_auth_users(users_path)
                    if user["username"].casefold()
                    == authenticated_user["username"].casefold()
                    and user["role"] == "volunteer"
                    and user["active"]
                ),
                None,
            )
        except (OSError, RuntimeError, csv.Error) as error:
            st.error(
                t(
                    f"Could not verify volunteer access: {error}",
                    f"Akses sukarelawan tidak dapat disahkan: {error}",
                )
            )
            st.stop()
        if current_account is None:
            st.session_state.auth_user = None
            st.error(
                t(
                    "This volunteer account is inactive or no longer exists. Sign in again or contact an administrator.",
                    "Akaun sukarelawan ini tidak aktif atau tiada lagi. Log masuk semula atau hubungi pentadbir.",
                )
            )
            st.stop()

        page_title = (
            t("Volunteer information", "Maklumat sukarelawan")
            if st.session_state.page == "volunteer_info"
            else t("My assigned reports", "Laporan yang ditugaskan kepada saya")
        )
        st.markdown(
            "<p class='eyebrow'>" + t("Volunteer operations", "Operasi sukarelawan") + "</p>"
            "<h1 class='hero-title' style='font-size:2.6rem;'>"
            + page_title
            + "</h1>",
            unsafe_allow_html=True,
        )
        st.caption(
            f"{t('Signed in as', 'Log masuk sebagai')}: "
            f"{current_account.get('display_name') or current_account['username']}"
        )
        if current_role == "volunteer":
            with st.container(horizontal=True, gap="small"):
                if st.session_state.page == "volunteer_info":
                    if st.button(
                        t("View my assigned reports", "Lihat laporan tugasan saya"),
                        key="volunteer_info_to_tasks",
                        icon=":material/assignment:",
                    ):
                        st.session_state.page = "portal"
                        st.rerun()
                elif st.button(
                    t("View volunteer information", "Lihat maklumat sukarelawan"),
                    key="volunteer_tasks_to_info",
                    icon=":material/person:",
                ):
                    st.session_state.page = "volunteer_info"
                    st.rerun()
                if st.session_state.page != "volunteer_info" and st.button(
                    t("Volunteer activities", "Aktiviti sukarelawan"),
                    key="volunteer_tasks_to_community",
                    icon=":material/volunteer_activism:",
                ):
                    st.session_state.page = "community"
                    st.rerun()

        if st.session_state.page == "volunteer_info":
            account_name = (
                current_account.get("display_name")
                or current_account["username"]
            )
            account_name_key = normalized_name(account_name)
            roster_names = (
                volunteer_df_ready["Name"]
                .fillna("")
                .astype(str)
                .map(normalized_name)
            )
            matching_roster = volunteer_df_ready[
                roster_names == account_name_key
            ]
            profile_details = None
            if not matching_roster.empty:
                row = matching_roster.iloc[0]
                profile_details = {
                    "location": row["Location"],
                    "skills": row["Skills"],
                    "transport": row["Transport"],
                    "availability": row["Availability"],
                    "phone": row["Phone"],
                }
            else:
                profile_details = next(
                    (
                        person
                        for person in st.session_state.get(
                            "registered_volunteers", []
                        )
                        if normalized_name(person.get("name"))
                        == account_name_key
                    ),
                    None,
                )

            volunteer_phone = (
                phone_value(current_account.get("phone"))
                or (
                    phone_value(profile_details.get("phone"))
                    if profile_details is not None
                    else ""
                )
                or demo_phone_placeholder("VOL", current_account["username"])
            )

            with st.container(border=True, key="volunteer_profile_card"):
                st.subheader(t("My volunteer profile", "Profil sukarelawan saya"))
                name_column, status_column = st.columns(
                    [4, 1],
                    vertical_alignment="center",
                )
                with name_column:
                    st.markdown(f"### {account_name}")
                    st.caption(f"@{current_account['username']}")
                with status_column:
                    if profile_details is None:
                        st.badge(
                            t("Profile not found", "Profil tidak ditemukan"),
                            icon=":material/info:",
                            color="orange",
                        )
                    else:
                        ready = is_available(
                            profile_details.get("availability", "")
                        )
                        st.badge(
                            t("Ready", "Sedia")
                            if ready
                            else t("Unavailable", "Tidak tersedia"),
                            icon=":material/check_circle:"
                            if ready
                            else ":material/pause_circle:",
                            color="green" if ready else "red",
                        )

                if profile_details is None:
                    st.info(
                        t(
                            "No matching volunteer roster profile was found.",
                            "Profil sukarelawan yang sepadan tidak ditemukan dalam senarai.",
                        )
                    )
                    st.caption(
                        f"{t('Phone', 'Telefon')}: {volunteer_phone}"
                    )
                else:
                    current_ready = is_available(
                        profile_details.get("availability", "")
                    )
                    details = [
                        (
                            t("Area", "Kawasan"),
                            profile_details.get("location")
                            or t("Not listed", "Tiada"),
                        ),
                        (
                            t("Vehicle", "Kenderaan"),
                            profile_details.get("transport")
                            or t("Not listed", "Tiada"),
                        ),
                        (
                            t("Phone", "Telefon"),
                            volunteer_phone,
                        ),
                        (
                            t("Availability", "Ketersediaan"),
                            t("Ready", "Sedia")
                            if current_ready
                            else t("Unavailable", "Tidak tersedia"),
                        ),
                    ]
                    detail_columns = st.columns(len(details))
                    for column, (label, value) in zip(detail_columns, details):
                        column.caption(label)
                        column.markdown(f"**{value}**")

                    if current_role == "volunteer":
                        new_ready = st.toggle(
                            t(
                                "Available for dispatch (Ready)",
                                "Sedia untuk tugasan (Ready)",
                            ),
                            value=current_ready,
                            key=f"volunteer_self_avail_{current_account['username']}",
                        )
                        if new_ready != current_ready:
                            if update_volunteer_availability(
                                volunteer_dataset_path,
                                account_name,
                                new_ready,
                            ):
                                for person in st.session_state.get(
                                    "registered_volunteers", []
                                ):
                                    if (
                                        normalized_name(person.get("name"))
                                        == account_name_key
                                    ):
                                        person["availability"] = (
                                            "Yes" if new_ready else "No"
                                        )
                                st.rerun()
                            else:
                                st.error(
                                    t(
                                        "Could not update availability status.",
                                        "Status ketersediaan tidak dapat dikemas kini.",
                                    )
                                )

                    raw_skills = profile_details.get("skills")
                    skill_text = (
                        ""
                        if raw_skills is None or pd.isna(raw_skills)
                        else str(raw_skills).strip()
                    )
                    skills = [
                        skill.strip()
                        for skill in skill_text.split(",")
                        if skill.strip()
                    ]
                    st.markdown(f"**{t('Skills', 'Kemahiran')}**")
                    if skills:
                        with st.container(
                            horizontal=True,
                            gap="small",
                            wrap=True,
                            key="volunteer_profile_skills",
                        ):
                            for skill in skills:
                                st.badge(
                                    skill,
                                    icon=":material/verified:",
                                    color="blue",
                                )
                    else:
                        st.caption(
                            t(
                                "No skills listed.",
                                "Tiada kemahiran disenaraikan.",
                            )
                        )
            st.caption(
                t(
                    "Contact an administrator to update your account or roster details.",
                    "Hubungi pentadbir untuk mengemas kini akaun atau maklumat senarai anda.",
                )
            )
            st.stop()
        report_storage_path = Path(
            st.session_state.get(
                "report_storage_path",
                Path(__file__).resolve().with_name("muar_submitted_reports.csv"),
            )
        )
        try:
            if supabase_enabled:
                assigned_reports = load_records("submitted_reports")
            elif report_storage_path.is_file():
                with report_storage_path.open(
                    "r",
                    encoding="utf-8-sig",
                    newline="",
                ) as csv_file:
                    assigned_reports = list(csv.DictReader(csv_file))
            else:
                assigned_reports = []
        except (OSError, RuntimeError, csv.Error) as error:
            st.error(
                t(
                    f"Could not load assigned reports: {error}",
                    f"Laporan yang ditugaskan tidak dapat dimuat: {error}",
                )
            )
            st.stop()

        assigned_reports = [
            report
            for report in assigned_reports
            if str(report.get("assigned_volunteer_username", "")).strip().casefold()
            == current_account["username"].casefold()
        ]
        if not assigned_reports:
            st.info(
                t(
                    "No reports have been assigned to you yet.",
                    "Tiada laporan ditugaskan kepada anda buat masa ini.",
                )
            )
        for report in assigned_reports:
            report_id = str(report.get("report_id") or "").strip()
            report_status = normalize_report_status(str(report.get("status") or ""))
            with st.container(border=True, key=f"volunteer_task_{report_id}"):
                st.markdown(
                    f"### {report.get('incident_type') or report.get('incident') or t('Report', 'Laporan')}"
                )
                st.caption(
                    f"{report_id} · {report.get('location') or report.get('reporter_area') or t('Location not recorded', 'Lokasi tidak direkodkan')}"
                )
                st.write(
                    f"**{t('Priority', 'Keutamaan')}:** "
                    f"{report.get('emergency_level') or report.get('priority') or t('Unclassified', 'Belum diklasifikasikan')}"
                )
                reporter_name = str(report.get("reporter_name") or "").strip()
                if reporter_name:
                    st.caption(reporter_name)
                st.text(str(report.get("report_text") or ""))
                with st.form(f"update_task_{report_id}"):
                    selected_status = st.selectbox(
                        t("Task status", "Status tugasan"),
                        REPORT_STATUS_OPTIONS,
                        index=REPORT_STATUS_OPTIONS.index(report_status),
                    )
                    field_notes = st.text_area(
                        t("Field notes", "Catatan lapangan"),
                        value=str(report.get("field_notes") or ""),
                    )
                    update_submitted = st.form_submit_button(
                        t("Save task update", "Simpan kemas kini tugasan"),
                        type="primary",
                    )
                if update_submitted:
                    if selected_status not in REPORT_STATUS_OPTIONS:
                        st.error(t("Select a valid task status.", "Pilih status tugasan yang sah."))
                    else:
                        updated_report = dict(report)
                        updated_report["status"] = selected_status
                        updated_report["field_notes"] = field_notes.strip()
                        try:
                            save_submitted_report(
                                report_storage_path,
                                updated_report,
                            )
                        except (OSError, RuntimeError, ValueError) as error:
                            st.error(
                                t(
                                    f"Could not save task update: {error}",
                                    f"Kemas kini tugasan tidak dapat disimpan: {error}",
                                )
                            )
                        else:
                            st.success(t("Task update saved.", "Kemas kini tugasan disimpan."))
                            st.rerun()

        st.subheader(t("My PPS duties", "Tugasan PPS saya"))
        pps_assignments_path = community_records_path(
            "volunteer_pps_assignments"
        )
        try:
            pps_assignments = load_community_records(
                "volunteer_pps_assignments",
                pps_assignments_path,
            )
        except (OSError, RuntimeError, ValueError, csv.Error) as error:
            st.error(
                t(
                    f"Could not load your PPS assignments: {error}",
                    f"Tugasan PPS anda tidak dapat dimuat: {error}",
                )
            )
            pps_assignments = []

        my_pps_assignments = [
            assignment
            for assignment in pps_assignments
            if str(assignment.get("status") or "").casefold() == "assigned"
            and str(
                assignment.get("volunteer_username") or ""
            ).strip().casefold()
            == current_account["username"].casefold()
        ]
        if not my_pps_assignments:
            st.caption(t("No active PPS duties assigned.", "Tiada tugasan PPS aktif."))
        for assignment in my_pps_assignments:
            with st.container(
                border=True,
                key=f"volunteer_pps_duty_{assignment.get('record_id', '')}",
            ):
                st.markdown(
                    f"#### {assignment.get('pps_name') or t('PPS centre', 'Pusat PPS')}"
                )
                st.caption(
                    f"{assignment.get('pps_id') or ''} · "
                    f"{t('Assigned', 'Ditugaskan')}"
                )
                st.write(assignment.get("pps_address") or "")

        st.subheader(
            t("Volunteer activities", "Aktiviti sukarelawan")
        )
        activities_path = community_records_path("volunteer_activities")
        try:
            activity_records = load_community_records(
                "volunteer_activities",
                activities_path,
            )
        except (OSError, RuntimeError, ValueError, csv.Error) as error:
            st.error(
                t(
                    f"Could not load volunteer activities: {error}",
                    f"Aktiviti sukarelawan tidak dapat dimuat: {error}",
                )
            )
            activity_records = []

        activity_assignments_path = community_records_path(
            "volunteer_activity_assignments"
        )
        try:
            activity_assignments = load_community_records(
                "volunteer_activity_assignments",
                activity_assignments_path,
            )
        except (OSError, RuntimeError, ValueError, csv.Error) as error:
            st.error(
                t(
                    f"Could not load activity assignments: {error}",
                    f"Tugasan aktiviti tidak dapat dimuat: {error}",
                )
            )
            activity_assignments = []
        my_assigned_activity_ids = {
            str(assignment.get("activity_id") or "")
            for assignment in activity_assignments
            if any(
                str(username).casefold()
                == current_account["username"].casefold()
                for username in assignment.get("volunteer_usernames") or []
            )
        }

        approved_activities = [
            activity
            for activity in activity_records
            if str(activity.get("status") or "").casefold() == "approved"
        ]
        if not approved_activities:
            st.info(
                t(
                    "No volunteer activities have been approved yet.",
                    "Belum ada aktiviti sukarelawan yang diluluskan.",
                )
            )
        for activity in sorted(
            approved_activities,
            key=lambda record: (
                str(record.get("activity_date") or ""),
                str(record.get("activity_time") or ""),
            ),
        ):
            activity_id = str(activity.get("record_id") or uuid.uuid4().hex)
            with st.container(
                border=True,
                key=f"volunteer_dashboard_activity_{activity_id}",
            ):
                attendees = activity.get("attendees") or []
                username_key = current_account["username"].casefold()
                is_attending = any(
                    str(attendee).casefold() == username_key
                    for attendee in attendees
                )
                is_assigned = activity_id in my_assigned_activity_ids
                st.markdown(
                    f"#### {activity.get('title') or t('Volunteer activity', 'Aktiviti sukarelawan')}"
                )
                st.caption(
                    f"{activity.get('activity_type') or ''} · "
                    f"{activity.get('activity_date') or ''} · "
                    f"{activity.get('activity_time') or ''} · "
                    f"{activity.get('location') or ''}"
                )
                if activity.get("description"):
                    st.write(activity["description"])
                st.caption(
                    f"{len(activity.get('attendees') or [])} "
                    f"{t('volunteers attending', 'sukarelawan akan hadir')}"
                )
                assignment_col, attendance_col = st.columns(2)
                assignment_col.caption(
                    t("Assignment status", "Status tugasan")
                )
                assignment_col.badge(
                    t("Assigned", "Ditugaskan")
                    if is_assigned
                    else t("Not assigned", "Tidak ditugaskan"),
                    icon=":material/assignment_turned_in:"
                    if is_assigned
                    else ":material/assignment_late:",
                    color="blue" if is_assigned else "gray",
                )
                attendance_col.caption(
                    t("Attendance status", "Status kehadiran")
                )
                attendance_col.badge(
                    t("Attending", "Akan hadir")
                    if is_attending
                    else t("Not attending", "Tidak hadir"),
                    icon=":material/event_available:"
                    if is_attending
                    else ":material/event_busy:",
                    color="green" if is_attending else "gray",
                )
                st.caption(
                    t(
                        "Being assigned does not confirm attendance; use the RSVP button below.",
                        "Tugasan tidak mengesahkan kehadiran; gunakan butang RSVP di bawah.",
                    )
                )
                if st.button(
                    t("No, I won't attend", "Tidak, saya tidak akan hadir")
                    if is_attending
                    else t("Yes, I'll attend", "Ya, saya akan hadir"),
                    key=f"volunteer_dashboard_rsvp_{activity_id}",
                    type="primary",
                ):
                    updated_activity = dict(activity)
                    updated_attendees = list(attendees)
                    if is_attending:
                        updated_attendees.remove(current_account["username"])
                    else:
                        updated_attendees.append(current_account["username"])
                    updated_activity["attendees"] = updated_attendees
                    try:
                        save_community_record(
                            "volunteer_activities",
                            activities_path,
                            updated_activity,
                        )
                    except (OSError, RuntimeError, ValueError, csv.Error) as error:
                        st.error(
                            t(
                                f"Could not update your RSVP: {error}",
                                f"RSVP anda tidak dapat dikemas kini: {error}",
                            )
                        )
                    else:
                        st.rerun()

    st.stop()

# ================= VOLUNTEER PAGE =================
if st.session_state.page == "volunteers":
    st.markdown(
        "<p class='eyebrow'>" + t("Southern Volunteers", "SUKARELAWAN SELATAN") + "</p>"
        "<h1 class='hero-title' style='font-size:2.6rem;'>" + t("Volunteers", "Sukarelawan") + "</h1>",
        unsafe_allow_html=True
    )

    volunteer_intro = (
        t(
            "Register for emergency response or special tasks such as helping at schools and community activities.",
            "Daftar untuk tindak balas kecemasan atau tugas khas seperti membantu di sekolah dan aktiviti komuniti.",
        )
        if current_role is None
        else t(
            "Browse volunteer profiles and see who is available to help.",
            "Lihat profil sukarelawan dan semak siapa yang sedia membantu.",
        )
    )
    st.markdown(
        "<p class='hero-subtitle'>" + volunteer_intro + "</p>",
        unsafe_allow_html=True
    )

    volunteer_df = volunteer_df_ready.copy()
    skill_labels = {
        "First Aid": t("First Aid", "Pertolongan Cemas"),
        "Medical Aid": t("Medical Aid", "Bantuan Perubatan"),
        "Boat": t("Boat", "Bot"),
        "Swimming": t("Swimming", "Renang"),
        "Driving": t("Driving", "Memandu"),
        "Logistics": t("Logistics", "Logistik"),
        "Cooking": t("Cooking", "Memasak"),
        "Counselling": t("Counselling", "Kaunseling"),
        "Shelter Management": t("Shelter Management", "Pengurusan Tempat Perlindungan")
    }
    transport_labels = {
        "None": t("None", "Tiada"),
        "Motorcycle": t("Motorcycle", "Motosikal"),
        "Car": t("Car", "Kereta"),
        "4WD": "4WD",
        "Boat": t("Boat", "Bot"),
        "Bicycle": t("Bicycle", "Basikal"),
        "Van": t("Van", "Van"),
        "Pickup Truck": t("Pickup Truck", "Trak Ambil")
    }

    if current_role is None:
        registration_col, roster_col = st.columns([0.85, 1.5], gap="large")
        with registration_col:
            with st.container(border=True, key="volunteer_registration_panel"):
                st.markdown("### " + t("Join as a volunteer", "Sertai sebagai sukarelawan"))
                with st.form("volunteer_registration"):
                    full_name = st.text_input(
                        t("Full name", "Nama penuh"),
                        key="volunteer_registration_name",
                    )
                    volunteer_interest = st.selectbox(
                        t("Volunteer interest", "Minat sukarelawan"),
                        VOLUNTEER_INTEREST_OPTIONS,
                        format_func=volunteer_interest_label,
                        key="volunteer_registration_interest",
                    )
                    st.caption(
                        t(
                            "Special tasks can include helping at schools and other community activities.",
                            "Tugas khas termasuk membantu di sekolah dan aktiviti komuniti lain.",
                        )
                    )
                    area = st.selectbox(
                        t("Area", "Kawasan"),
                        sorted(volunteer_df["Location"].unique())
                    )
                    selected_skills = st.multiselect(
                        t("Skills", "Kemahiran"),
                        list(skill_labels),
                        format_func=lambda value: skill_labels.get(value, value),
                        key="volunteer_registration_skills",
                    )
                    other_skill = st.text_input(
                        t("Other skill", "Kemahiran lain"),
                        placeholder=t("For example: Translation", "Contoh: Terjemahan"),
                        key="volunteer_registration_other_skill",
                    )
                    vehicle = st.selectbox(
                        t("Vehicle", "Kenderaan"),
                        list(transport_labels),
                        format_func=lambda value: transport_labels.get(value, value),
                        key="volunteer_registration_vehicle",
                    )
                    other_vehicle = st.text_input(
                        t("Other vehicle", "Kenderaan lain"),
                        placeholder=t("For example: Ambulance", "Contoh: Ambulans"),
                        key="volunteer_registration_other_vehicle",
                    )
                    st.caption(
                        t(
                            "Your application is shared with the administrator for review before your profile is published.",
                            "Permohonan anda dikongsi dengan pentadbir untuk semakan sebelum profil diterbitkan.",
                        )
                    )
                    submitted = st.form_submit_button(
                        t("Register", "Daftar"),
                        width="stretch"
                    )

            if submitted:
                if full_name.strip():
                    skill_values = list(selected_skills)
                    if other_skill.strip():
                        skill_values.append(other_skill.strip())
                    vehicle_value = other_vehicle.strip() if other_vehicle.strip() else vehicle
                    if "registered_volunteers" not in st.session_state:
                        st.session_state.registered_volunteers = []
                    registered_volunteer = {
                        "name": full_name.strip(),
                        "phone": "",
                        "location": area,
                        "volunteer_interest": volunteer_interest,
                        "skills": ", ".join(skill_values)
                        if skill_values
                        else t("none", "tiada"),
                        "transport": vehicle_value,
                        "availability": "Yes"
                    }
                    application = {
                        "application_id": uuid.uuid4().hex,
                        **registered_volunteer,
                        "status": "Pending",
                    }
                    applications_path = Path(
                        st.session_state.get(
                            "volunteer_applications_path",
                            Path(__file__).resolve().with_name(
                                "muar_volunteer_applications.csv"
                            ),
                        )
                    )
                    try:
                        save_volunteer_application(applications_path, application)
                    except (OSError, RuntimeError, ValueError, csv.Error) as error:
                        st.error(
                            t(
                                f"Registration could not be saved: {error}",
                                f"Pendaftaran tidak dapat disimpan: {error}",
                            )
                        )
                    else:
                        st.success(
                            t(
                                "Application received. An administrator will review it before your profile appears in the volunteer roster.",
                                "Permohonan diterima. Pentadbir akan menyemaknya sebelum profil anda dipaparkan dalam senarai sukarelawan.",
                            )
                        )
                else:
                    st.error(
                        t(
                                "Please enter your full name.",
                                "Sila masukkan nama penuh."
                        )
                    )
    else:
        roster_col = st.container()

    with roster_col:
        areas = [t("All areas", "Semua kawasan")] + sorted(volunteer_df["Location"].unique())
        filter_area = st.selectbox(t("Filter by area", "Tapis mengikut kawasan"), areas)
        ready_only = st.toggle(t("Ready only", "Sedia sahaja"), value=False)

        filtered_df = volunteer_df.copy()
        all_areas_label = t("All areas", "Semua kawasan")
        if filter_area != all_areas_label:
            filtered_df = filtered_df[filtered_df["Location"] == filter_area]
        if ready_only:
            filtered_df = filtered_df[
                filtered_df["Availability"].apply(
                    is_available
                )
            ]

        registered = st.session_state.get("registered_volunteers", [])
        visible_registered = [
            (index, person) for index, person in enumerate(registered)
            if filter_area == all_areas_label or person["location"] == filter_area
        ]
        st.markdown(
            f"### {len(filtered_df) + len(visible_registered)} "
            + t("volunteers", "sukarelawan")
        )

        roster_entries = [
            {
                "name": person["name"],
                "meta": f"{person['location']} · {person['transport']}",
                "skills": person["skills"],
                "ready": person["availability"].lower() == "yes",
                **(
                    {
                        "volunteer_interest": volunteer_interest_label(
                            person.get("volunteer_interest")
                        )
                    }
                    if person.get("volunteer_interest")
                    else {}
                ),
                **(
                    {"phone": phone_value(person.get("phone"))}
                    if current_role == "admin" and phone_value(person.get("phone"))
                    else {}
                ),
            }
            for index, person in visible_registered
        ]

        for row_index, row in filtered_df.iterrows():
            availability_value = "" if pd.isna(row["Availability"]) else str(row["Availability"]).strip().lower()
            skill_value = str(row["Skills"]) if pd.notna(row["Skills"]) else ""
            transport_value = (
                transport_labels.get(str(row["Transport"]), str(row["Transport"]))
                if pd.notna(row["Transport"]) else ""
            )
            location_value = str(row["Location"]) if pd.notna(row["Location"]) else ""
            roster_entry = {
                "name": str(row["Name"]),
                "meta": " · ".join(
                    part for part in (location_value, transport_value)
                    if part and part.lower() != "nan"
                ),
                "skills": skill_labels.get(skill_value, skill_value),
                "ready": availability_value == "yes",
            }
            volunteer_interest = str(
                row.get("Volunteer Interest", "") or ""
            ).strip()
            if volunteer_interest:
                roster_entry["volunteer_interest"] = volunteer_interest_label(
                    volunteer_interest
                )
            if current_role == "admin" and phone_value(row["Phone"]):
                roster_entry["phone"] = phone_value(row["Phone"])
            roster_entries.append(roster_entry)

        if roster_entries:
            card_selectors = ", ".join(
                f".st-key-volunteer_card_{index}"
                for index in range(len(roster_entries))
            )
            st.html(f"""
                <style>
                {card_selectors} {{
                    outline: 2px solid #9ca8b5;
                    outline-offset: -2px;
                    border-radius: 0.75rem;
                    min-height: 210px;
                    height: auto !important;
                    overflow: visible !important;
                    box-sizing: border-box;
                }}
                </style>
            """)

        with st.container(height=620):
            card_columns = st.columns(2)
            for index, person in enumerate(roster_entries):
                with card_columns[index % 2]:
                    with st.container(border=True, key=f"volunteer_card_{index}"):
                        skill_values = [
                            skill.strip()
                            for skill in str(person["skills"]).split(",")
                            if skill.strip()
                            and skill.strip().casefold() not in {"none", "tiada"}
                        ]
                        if not skill_values:
                            skill_values = [
                                t("No skills listed", "Kemahiran tidak disenaraikan")
                            ]
                        skill_markup = "".join(
                            "<span class='volunteer-chip'>"
                            + html.escape(skill)
                            + "</span>"
                            for skill in skill_values
                        )
                        name_col, status_col = st.columns([2, 1])
                        with name_col:
                            st.markdown(
                                "<p class='volunteer-name'>"
                                + html.escape(str(person["name"]))
                                + "</p>",
                                unsafe_allow_html=True
                            )
                        with status_col:
                            is_ready = person["ready"]
                            status_text = t("Ready", "Sedia") if is_ready else t("Unavailable", "Tidak tersedia")
                            status_class = "ready-label" if is_ready else "busy-label"
                            st.markdown(
                                f"<div class='{status_class}'>{status_text}</div>",
                                unsafe_allow_html=True
                            )
                        st.markdown(
                            "<p class='volunteer-meta'>"
                            + html.escape(str(person["meta"]))
                            + "</p>"
                            + f"<div class='volunteer-skills'>{skill_markup}</div>",
                            unsafe_allow_html=True
                        )
                        if person.get("volunteer_interest"):
                            st.caption(
                                f"{t('Volunteer interest', 'Minat sukarelawan')}: "
                                f"{person['volunteer_interest']}"
                            )
                        if current_role == "admin" and person.get("phone"):
                            st.caption(
                                f"{t('Phone', 'Telefon')}: {person['phone']}"
                            )

    st.stop()

# ================= HERO SECTION =================
col_left, col_right = st.columns([1.1, 1], gap="small")

with col_left:
    st.markdown(f"<p class='eyebrow'>{t('Muar district · Johor', 'Daerah Muar · Johor')}</p>", unsafe_allow_html=True)
    st.markdown(f"<h1 class='hero-title'>{t('MUAR Smart Volunteer System', 'Sistem Sukarelawan Pintar Muar')}</h1>", unsafe_allow_html=True)
    st.markdown(f"<p class='hero-subtitle'>{t('Tell us what is happening. Our report chat helps gather details so coordinators can respond.', 'Beritahu kami apa yang berlaku. Chat laporan membantu mengumpul maklumat untuk tindakan penyelaras.')}</p>", unsafe_allow_html=True)
    
    # Action Buttons
    b1, b2 = st.columns(2)
    with b1:
        if st.button(t("Need help →", "Memerlukan bantuan →"), type="primary", use_container_width=True):
            st.session_state.page = (
                "volunteer_report_submission"
                if current_role == "volunteer"
                else "report"
            )
            st.rerun()
    with b2:
        if st.button(t("Join as volunteer", "Sertai sebagai sukarelawan"), use_container_width=True):
            st.session_state.page = "volunteers"
            st.rerun()
            
with col_right:
    home_page_image_path = (
        Path(__file__).resolve().with_name("assets")
        / "southernvolunteers13.png"
    )
    with Image.open(home_page_image_path) as source_image:
        home_page_image = ImageOps.fit(
            source_image,
            (576, 330),
            centering=(0.5, 1.0),
        )

    st.image(
        home_page_image,
        alt="Southern Volunteers members gathered behind their team banner.",
        caption="Photo: Southern Volunteers",
        width="stretch",
    )

with st.container(border=True, key="public_report_dashboard"):
    st.markdown(
        "### :material/monitoring: "
        + t("Report dashboard", "Papan pemuka laporan")
    )
    st.caption(
        t(
            "Public summary only. Report details, assignments, and contact information remain restricted to authorized staff.",
            "Ringkasan awam sahaja. Butiran laporan, tugasan dan maklumat hubungan kekal terhad kepada petugas yang dibenarkan.",
        )
    )
    try:
        report_dataset_path = Path(__file__).resolve().with_name(
            "muar_disaster_chatbot_dataset-v2.csv"
        )
        report_dataset_mtime = (
            report_dataset_path.stat().st_mtime
            if report_dataset_path.exists()
            else 0.0
        )
        report_dataset = load_app_dataset("chatbot_reports", report_dataset_path)
        report_models = train_report_models(
            str(report_dataset_path),
            report_dataset_mtime,
            report_dataset,
        )
        dashboard_report_dataset_path = Path(
            st.session_state.get("report_dashboard_dataset_path", report_dataset_path)
        )
        dashboard_dataset_mtime = (
            dashboard_report_dataset_path.stat().st_mtime
            if dashboard_report_dataset_path.exists()
            else 0.0
        )
        public_reports = load_dataset_reports(
            str(dashboard_report_dataset_path),
            dashboard_dataset_mtime,
            report_models[7],
            report_dataset
            if dashboard_report_dataset_path == report_dataset_path
            else None,
        )
        report_storage_path = Path(
            st.session_state.get(
                "report_storage_path",
                Path(__file__).resolve().with_name("muar_submitted_reports.csv"),
            )
        )
        public_reports = combine_dashboard_reports(
            public_reports,
            load_submitted_report_records(report_storage_path),
        )
        public_report_metrics = summarize_report_metrics(public_reports)
    except (
        OSError,
        UnicodeError,
        RuntimeError,
        ValueError,
        csv.Error,
        pd.errors.ParserError,
    ) as error:
        st.error(
            t(
                f"Public report summary is unavailable: {error}",
                f"Ringkasan laporan awam tidak tersedia: {error}",
            )
        )
    else:
        ready_volunteer_count = int(
            volunteer_df_ready["Availability"].apply(is_available).sum()
        )
        ready_volunteer_count += sum(
            str(person.get("availability", "Yes")).strip().casefold() == "yes"
            for person in st.session_state.get("registered_volunteers", [])
        )
        with st.container(
            horizontal=True,
            gap="medium",
            key="public_report_dashboard_metrics",
        ):
            st.metric(
                t("Total reports", "Jumlah laporan"),
                public_report_metrics["total"],
                border=True,
            )
            st.metric(
                t("Open reports", "Laporan aktif"),
                public_report_metrics["open"],
                border=True,
            )
            st.metric(
                t("High / critical", "Tinggi / kritikal"),
                public_report_metrics["high_or_critical"],
                border=True,
            )
            st.metric(
                t("Critical now", "Kritikal kini"),
                public_report_metrics["critical_open"],
                border=True,
            )
            st.metric(
                t("Volunteers ready", "Sukarelawan sedia"),
                ready_volunteer_count,
                border=True,
            )

st.markdown(
    "<hr style='margin: 0.5rem 0 0.75rem 0; border: 0; border-top: 1px solid #e5e7eb;'>",
    unsafe_allow_html=True
)

# ================= HOW IT WORKS SECTION =================
st.markdown(f"<p class='how-eyebrow'>{t('How it works', 'Cara ia berfungsi')}</p>", unsafe_allow_html=True)
st.markdown(f"<h2 class='how-title'>{t('From one message to a boat at your door', 'Dari satu mesej ke bot di depan rumah')}</h2>", unsafe_allow_html=True)
    
steps = [
    ("01", t("Send a message", "Hantar mesej"), t("Describe what's happening in your own words, Malay or English.", "Terangkan keadaan dengan perkataan anda sendiri, BM atau English.")),
    ("02", t("Assistant gathers details", "Pembantu mengumpul maklumat"), t("The chat asks for location, conditions, people affected and special needs.", "Chat meminta lokasi, keadaan, jumlah orang terjejas dan keperluan khas.")),
    ("03", t("Coordinator reviews & matches", "Penyelaras menyemak & memadankan"), t("A coordinator can match the report with a nearby volunteer who has the right skills and vehicle.", "Penyelaras boleh memadankan laporan dengan sukarelawan berdekatan yang mempunyai kemahiran dan kenderaan sesuai."))
]
    
for num, title, body in steps:
    st.markdown(f"""
        <div class='how-row'>
            <div class='how-number'>{num}</div>
            <div>
                <h4 class='how-step-title'>{title}</h4>
                <p class='how-step-body'>{body}</p>
            </div>
        </div>
    """, unsafe_allow_html=True)