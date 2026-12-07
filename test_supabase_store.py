import unittest
from unittest.mock import Mock, patch

import supabase_store


class FakeResponse:
    def __init__(self, data):
        self.data = data


class FakeTable:
    def __init__(self, rows=None):
        self.rows = rows or []
        self.upsert_payload = None

    def select(self, columns):
        return self

    def eq(self, column, value):
        return self

    def order(self, column):
        return self

    def upsert(self, payload, on_conflict):
        self.upsert_payload = payload
        return self

    def execute(self):
        return FakeResponse(self.rows)


class SupabaseStoreTest(unittest.TestCase):
    def test_empty_resource_dataset_retains_schema(self):
        client = Mock()
        client.table.return_value = FakeTable()
        supabase_store._load_dataset.clear()

        with patch("supabase_store._client", return_value=client):
            dataset = supabase_store._load_dataset("resources", "url", "key")

        self.assertEqual(
            list(dataset.columns),
            [
                "resource_id",
                "item_name",
                "category",
                "quantity_available",
                "location",
                "status",
            ],
        )

    def test_load_records_returns_dataset_rows(self):
        table = FakeTable([{"record_id": "vol-1", "data": {"name": "Aina"}}])
        client = Mock()
        client.table.return_value = table

        with (
            patch("supabase_store._credentials", return_value=("url", "key")),
            patch("supabase_store._client", return_value=client),
        ):
            records = supabase_store.load_records("registered_volunteers")

        self.assertEqual(
            records,
            [{"record_id": "vol-1", "name": "Aina"}],
        )

    def test_save_record_upserts_by_dataset_and_record_id(self):
        table = FakeTable()
        client = Mock()
        client.table.return_value = table

        with (
            patch("supabase_store._credentials", return_value=("url", "key")),
            patch("supabase_store._client", return_value=client),
        ):
            supabase_store.save_record(
                "submitted_reports",
                "RPT-1",
                {"report_text": "Flood in Pagoh"},
            )

        self.assertEqual(
            table.upsert_payload,
            {
                "dataset": "submitted_reports",
                "record_id": "RPT-1",
                "data": {"report_text": "Flood in Pagoh"},
            },
        )
