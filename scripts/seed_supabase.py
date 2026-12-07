import csv
import hashlib
import json
import os
from pathlib import Path

from supabase import create_client


ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "chatbot_reports": (
        "muar_disaster_chatbot_dataset-v2.csv",
        "report_id",
    ),
    "volunteers": ("muar_volunteers_150-v3.csv", None),
    "resources": ("muar_resources.csv", "resource_id"),
    "pps_distances": ("muar_location_to_pps_distances-v2.csv", None),
    "submitted_reports": ("muar_submitted_reports.csv", "report_id"),
}


def record_id(dataset: str, row_number: int, row: dict[str, str], key: str | None) -> str:
    if key and row.get(key):
        return row[key].strip()
    stable_content = json.dumps(row, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(stable_content.encode("utf-8")).hexdigest()[:20]
    return f"{row_number:06d}-{digest}"


def main() -> None:
    url = os.environ.get("SUPABASE_URL", "").strip()
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    if not url or not key:
        raise SystemExit(
            "Set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY in the environment."
        )

    client = create_client(url, key)
    for dataset, (filename, id_column) in DATASETS.items():
        path = ROOT / filename
        if dataset == "resources" and not path.exists():
            print("Skipping optional resources dataset; its CSV is not present.")
            continue
        with path.open(encoding="utf-8-sig", newline="") as source:
            rows = list(csv.DictReader(source))
        if not rows and dataset != "resources":
            raise ValueError(f"{filename} contains no data rows.")

        payload = [
            {
                "dataset": dataset,
                "record_id": record_id(dataset, index, row, id_column),
                "data": row,
            }
            for index, row in enumerate(rows, start=1)
        ]
        for start in range(0, len(payload), 500):
            client.table("app_data").upsert(
                payload[start : start + 500],
                on_conflict="dataset,record_id",
            ).execute()
        print(f"Imported {len(payload)} rows into {dataset}.")


if __name__ == "__main__":
    main()
