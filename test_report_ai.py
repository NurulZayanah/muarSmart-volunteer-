import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class ReportAiTest(unittest.TestCase):
    def sign_in_as_admin(self, app):
        app.secrets["supabase"] = {}
        app.secrets["auth"] = {
            "admin_username": "test-admin",
            "admin_password": "test-password-for-test",
        }
        app.session_state["page"] = "portal"
        app.run()
        self.assertFalse(app.exception)
        app.text_input[0].set_value("test-admin")
        app.text_input[1].set_value("test-password-for-test")
        app.form_submit_button[0].click().run()
        self.assertFalse(app.exception)

    def test_admin_report_dashboard_remains_in_admin_staff_portal(self):
        app_path = Path(__file__).with_name("app.py")
        with tempfile.TemporaryDirectory() as temp_dir:
            resource_path = Path(temp_dir) / "resources.csv"
            submitted_path = Path(temp_dir) / "submitted_reports.csv"
            app = AppTest.from_file(str(app_path), default_timeout=45)
            app.session_state["page"] = "report"
            app.session_state["resource_inventory_path"] = str(resource_path)
            app.session_state["report_storage_path"] = str(submitted_path)
            app.run()
            self.assertFalse(app.exception)
            with self.assertRaises(KeyError):
                app.get_by_key("report_dashboard")
            self.assertEqual(len(app.chat_input), 1)

            self.sign_in_as_admin(app)
            self.assertIsNotNone(app.get_by_key("report_dashboard_list"))
            self.assertNotIn(
                "MUAR Rescue AI Assistant",
                "\n".join(str(element.value) for element in app.markdown),
            )

            app.session_state["page"] = "report"
            app.run()
            self.assertFalse(app.exception)
            with self.assertRaises(KeyError):
                app.get_by_key("report_dashboard")
            rendered_markdown = [str(element.value) for element in app.markdown]
            assistant_position = next(
                index for index, value in enumerate(rendered_markdown)
                if "MUAR Rescue AI Assistant" in value
            )
            self.assertIn(
                "Hello! I'm MUAR Rescue AI Assistant.",
                rendered_markdown[assistant_position + 1],
            )
            self.assertEqual(len(app.chat_input), 1)

    def test_chatbot_routes_special_task_volunteers_to_registration(self):
        app_path = Path(__file__).with_name("app.py")
        app = AppTest.from_file(str(app_path), default_timeout=45)
        app.secrets["supabase"] = {}
        app.session_state["page"] = "report"
        app.run()
        self.assertFalse(app.exception)

        app.button(key="chat_volunteer_special_tasks").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["page"], "volunteers")
        self.assertEqual(
            app.selectbox(key="volunteer_registration_interest").value,
            "Special tasks",
        )

    def run_report(self, message):
        app_path = Path(__file__).with_name("app.py")
        app = AppTest.from_file(str(app_path), default_timeout=30)
        app.session_state["page"] = "report"
        app.run()
        self.assertFalse(app.exception)

        app.chat_input(key="report_chat_input").set_value(message).run()
        self.assertFalse(app.exception)
        return app

    def test_extracts_report_details_without_showing_volunteer_matches_to_reporter(self):
        app = self.run_report(
            "Pokok tumbang block jalan keluar Sungai Balang, tiang TNB pun condong bahaya. "
            "Please send rescue team. 6 people are affected, one elderly person is injured."
        )
        analysis = app.session_state["report_messages"][-1]["analysis"]

        self.assertEqual(analysis["incident_type"], "Storm / Fallen Tree")
        self.assertEqual(analysis["location"], "Sungai Balang")
        self.assertEqual(analysis["people_count"], 6)
        self.assertIn("older adults / OKU", analysis["injuries_or_special_needs"])
        self.assertTrue(analysis["volunteers"])
        self.assertTrue(analysis["volunteers"][0]["location_match"])
        self.assertTrue(analysis["pps_suggestions"])
        rendered = "\n".join(str(element.value) for element in app.markdown)
        self.assertIn("Report summary", rendered)
        self.assertNotIn("Nearby volunteer suggestions", rendered)
        self.assertNotIn("Cadangan sukarelawan berhampiran", rendered)
        self.assertNotIn("Local model urgency rank", rendered)
        for volunteer in analysis["volunteers"]:
            self.assertNotIn(volunteer["name"], rendered)
        self.assertIn("SK Parit Bulat", rendered)
        self.assertIn("Call 999", "\n".join(str(element.value) for element in app.error))

    def test_special_task_volunteers_are_not_matched_to_emergency_reports(self):
        app_path = Path(__file__).with_name("app.py")
        app = AppTest.from_file(str(app_path), default_timeout=30)
        app.secrets["supabase"] = {}
        app.session_state["page"] = "report"
        app.session_state["registered_volunteers"] = [
            {
                "name": "School Task Volunteer",
                "location": "Sungai Balang",
                "skills": "Teaching",
                "transport": "None",
                "volunteer_interest": "Special tasks",
            }
        ]
        app.run()
        self.assertFalse(app.exception)

        app.chat_input(key="report_chat_input").set_value(
            "Flood at Sungai Balang, water entered several homes."
        ).run()
        self.assertFalse(app.exception)
        suggested_names = [
            volunteer["name"]
            for volunteer in app.session_state["report_messages"][-1]["analysis"][
                "volunteers"
            ]
        ]
        self.assertNotIn("School Task Volunteer", suggested_names)

    def test_estimates_demand_when_report_has_no_headcount(self):
        app = self.run_report(
            "Pokok tumbang block jalan keluar Sungai Balang, tiang TNB pun condong bahaya. "
            "Please send rescue team."
        )
        analysis = app.session_state["report_messages"][-1]["analysis"]

        self.assertIsNone(analysis["people_count"])
        self.assertIsNotNone(analysis["estimated_demand"])
        self.assertTrue(
            any(str(metric.value).startswith("~") for metric in app.metric)
        )

    def test_report_dashboard_uses_chatbot_dataset_and_filters_by_status(self):
        app_path = Path(__file__).with_name("app.py")
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = Path(temp_dir) / "chatbot_reports.csv"
            submitted_path = Path(temp_dir) / "submitted_reports.csv"
            columns = [
                "report_id", "timestamp", "raw_message", "language", "location_raw",
                "location_std", "natural_disaster", "people_count", "special_needs",
                "urgency_rank", "phone_norm", "is_duplicate_of", "report_status",
            ]
            with dataset_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=columns)
                writer.writeheader()
                writer.writerows([
                    {
                        "report_id": "RPT-1",
                        "timestamp": "2026-11-27T12:00:00+08:00",
                        "raw_message": (
                            "Pokok tumbang block jalan keluar Sungai Balang, "
                            "tiang TNB pun condong bahaya. Please send rescue team. "
                            "4 people are affected, one elderly person is injured. "
                            "My name is Aisyah. Call 012-3456789."
                        ),
                        "language": "mixed",
                        "location_raw": "Sungai Balang",
                        "location_std": "Sungai Balang",
                        "natural_disaster": "Storm / Fallen Tree",
                        "people_count": "4",
                        "special_needs": "elderly (1)",
                        "urgency_rank": "99",
                        "phone_norm": "60182780640",
                        "report_status": "Team Dispatched",
                    },
                    {
                        "report_id": "RPT-2",
                        "timestamp": "2026-11-28T12:00:00+08:00",
                        "raw_message": "Banjir di Pagoh, air masuk rumah.",
                        "language": "ms",
                        "location_raw": "Pagoh",
                        "location_std": "Pagoh",
                        "natural_disaster": "Flood",
                        "people_count": "9",
                        "special_needs": "none",
                        "urgency_rank": "60",
                        "phone_norm": "60173629542",
                        "report_status": "Resolved",
                    },
                    {
                        "report_id": "RPT-3",
                        "timestamp": "2026-11-26T12:00:00+08:00",
                        "raw_message": "Duplicate report.",
                        "language": "en",
                        "location_raw": "Muar",
                        "location_std": "Muar",
                        "natural_disaster": "Flood",
                        "people_count": "2",
                        "special_needs": "none",
                        "urgency_rank": "50",
                        "phone_norm": "60126803771",
                        "report_status": "Merged (Duplicate)",
                    },
                    {
                        "report_id": "RPT-4",
                        "timestamp": "2026-11-25T12:00:00+08:00",
                        "raw_message": "Flood report awaiting review in Muar.",
                        "language": "en",
                        "location_raw": "Muar",
                        "location_std": "Muar",
                        "natural_disaster": "Flood",
                        "people_count": "1",
                        "special_needs": "none",
                        "urgency_rank": "30",
                        "phone_norm": "60123456789",
                        "report_status": "Pending Triage",
                    },
                ])

            with submitted_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
                writer = csv.DictWriter(
                    csv_file,
                    fieldnames=[
                        "report_id", "timestamp", "report_text", "incident_type",
                        "location", "affected_people", "urgency_rank",
                        "emergency_level", "reporter_phone", "status",
                    ],
                )
                writer.writeheader()
                writer.writerows([
                    {
                        "report_id": "SUBMITTED-ONLY",
                        "timestamp": "2026-11-29T12:00:00+08:00",
                        "report_text": "New submitted flood report in Pagoh.",
                        "incident_type": "Flood",
                        "location": "Pagoh",
                        "affected_people": "3",
                        "urgency_rank": "40",
                        "emergency_level": "Low",
                        "reporter_phone": "012-9998888",
                        "status": "Pending coordinator review",
                    },
                    {
                        "report_id": "SUBMITTED-MISSING-PHONE",
                        "timestamp": "2026-11-29T13:00:00+08:00",
                        "report_text": "A second flood report in Muar.",
                        "incident_type": "Flood",
                        "location": "Muar",
                        "affected_people": "1",
                        "urgency_rank": "30",
                        "emergency_level": "Low",
                        "reporter_phone": "",
                        "status": "Pending coordinator review",
                    },
                ])

            app = AppTest.from_file(str(app_path), default_timeout=30)
            app.session_state["report_dashboard_dataset_path"] = str(dataset_path)
            app.session_state["report_storage_path"] = str(submitted_path)
            self.sign_in_as_admin(app)
            app.session_state["page"] = "portal"
            app.run()
            self.assertFalse(app.exception)
            self.assertIsNotNone(app.get_by_key("report_dashboard_list"))
            status_filter = app.selectbox(key="report_dashboard_status_filter")
            self.assertEqual(status_filter.value, "Active reports")
            self.assertEqual(
                status_filter.options,
                [
                    "Active reports",
                    "All statuses",
                    "Pending",
                    "In progress",
                    "Resolved",
                ],
            )
            active_submitted = app.data_editor(
                key="admin_report_status_editor"
            ).value
            self.assertEqual(
                active_submitted["report_id"].tolist(),
                ["SUBMITTED-ONLY", "SUBMITTED-MISSING-PHONE"],
            )
            priority_filter = app.selectbox(
                key="report_dashboard_priority_filter"
            )
            self.assertIn("Critical", priority_filter.options)
            priority_filter.set_value("Critical").run()
            self.assertFalse(app.exception)
            self.assertTrue(
                any(
                    "No submitted reports match this status filter."
                    in element.value
                    for element in app.info
                )
            )
            app.selectbox(
                key="report_dashboard_priority_filter"
            ).set_value("All priorities").run()
            self.assertFalse(app.exception)
            app.selectbox(
                key="report_dashboard_status_filter"
            ).set_value("All statuses").run()
            self.assertFalse(app.exception)

            rendered = "\n".join(
                str(element.value)
                for elements in (app.markdown, app.caption, app.text, app.button)
                for element in elements
            )
            rendered += "\n" + "\n".join(
                str(element.value) for element in app.dataframe
            )
            rendered += "\n" + "\n".join(
                str(element.value) for element in app.data_editor
            )
            self.assertIn("RPT-1", rendered)
            self.assertIn("RPT-2", rendered)
            self.assertIn("RPT-3", rendered)
            self.assertIn("Storm / Fallen Tree", rendered)
            self.assertIn(
                "Reporter phone numbers are visible to administrators only.",
                rendered,
            )
            self.assertNotIn("Aisyah", rendered)
            self.assertNotIn("012-3456789", rendered)
            self.assertNotIn("+60182780640", rendered)
            self.assertNotIn("+60173629542", rendered)
            self.assertNotIn("+60126803771", rendered)
            reference_table = next(
                dataframe.value
                for dataframe in app.dataframe
                if "Reporter phone" in dataframe.value.columns
            )
            self.assertIn("60182780640", reference_table["Reporter phone"].tolist())
            submitted_table = app.data_editor(key="admin_report_status_editor").value
            self.assertIn("012-9998888", submitted_table["reporter_phone"].tolist())
            self.assertRegex(
                "\n".join(submitted_table["reporter_phone"]),
                r"000-\d{7}",
            )
            self.assertIn("SUBMITTED-ONLY", rendered)
            self.assertIn(
                "New submitted flood report in Pagoh.",
                submitted_table.loc[
                    submitted_table["report_id"] == "SUBMITTED-ONLY",
                    "source_message",
                ].iloc[0],
            )
            self.assertEqual(
                {metric.label: metric.value for metric in app.metric}["Total reports"],
                "6",
            )
            self.assertEqual(
                {metric.label: metric.value for metric in app.metric}["Open reports"],
                "4",
            )
            report_metrics = {metric.label: metric.value for metric in app.metric}
            self.assertEqual(report_metrics["Critical now"], "1")
            self.assertGreaterEqual(int(report_metrics["Volunteers ready"]), 0)

            app.selectbox(key="report_dashboard_status_filter").set_value(
                "Resolved"
            ).run()
            self.assertFalse(app.exception)
            rendered = "\n".join(
                str(element.value)
                for elements in (app.markdown, app.caption, app.text, app.button)
                for element in elements
            )
            rendered += "\n" + "\n".join(
                str(element.value) for element in app.dataframe
            )
            rendered += "\n" + "\n".join(
                str(element.value) for element in app.data_editor
            )
            self.assertIn("RPT-2", rendered)
            self.assertIn("RPT-3", rendered)
            self.assertNotIn("RPT-1", rendered)
            self.assertNotIn("RPT-4", rendered)

            app.selectbox(key="report_dashboard_status_filter").set_value(
                "In progress"
            ).run()
            self.assertFalse(app.exception)
            rendered = "\n".join(
                str(element.value)
                for elements in (app.markdown, app.caption, app.text, app.button)
                for element in elements
            )
            rendered += "\n" + "\n".join(
                str(element.value) for element in app.dataframe
            )
            rendered += "\n" + "\n".join(
                str(element.value) for element in app.data_editor
            )
            self.assertIn("RPT-1", rendered)
            self.assertNotIn("RPT-2", rendered)
            self.assertNotIn("RPT-3", rendered)
            self.assertNotIn("RPT-4", rendered)

            app.selectbox(key="report_dashboard_status_filter").set_value(
                "Pending"
            ).run()
            self.assertFalse(app.exception)
            rendered = "\n".join(
                str(element.value)
                for elements in (app.markdown, app.caption, app.text, app.button)
                for element in elements
            )
            rendered += "\n" + "\n".join(
                str(element.value) for element in app.dataframe
            )
            rendered += "\n" + "\n".join(
                str(element.value) for element in app.data_editor
            )
            self.assertIn("RPT-4", rendered)
            self.assertNotIn("RPT-1", rendered)
            self.assertNotIn("RPT-2", rendered)
            self.assertNotIn("RPT-3", rendered)
            self.assertIn("SUBMITTED-ONLY", rendered)
            self.assertNotIn(
                "report_dashboard_new_report",
                {button.key for button in app.button},
            )
            status_editor = app.data_editor(key="admin_report_status_editor").value
            submitted_row = status_editor.index[
                status_editor["report_id"] == "SUBMITTED-ONLY"
            ][0]
            app.session_state["admin_report_status_editor"] = {
                "edited_rows": {int(submitted_row): {"status": "In Progress"}},
                "added_rows": [],
                "deleted_rows": [],
            }
            app.run()
            self.assertFalse(app.exception)
            app.button(key="save_report_status_changes").click().run()
            self.assertFalse(app.exception)
            with submitted_path.open(encoding="utf-8-sig", newline="") as csv_file:
                updated_report = next(
                    report
                    for report in csv.DictReader(csv_file)
                    if report["report_id"] == "SUBMITTED-ONLY"
                )
            self.assertEqual(updated_report["status"], "In Progress")

    def test_admin_assignment_candidates_are_matching_active_accounts_only(self):
        app_path = Path(__file__).with_name("app.py")
        with tempfile.TemporaryDirectory() as temp_dir:
            users_path = Path(temp_dir) / "users.csv"
            submitted_path = Path(temp_dir) / "submitted_reports.csv"
            dataset_path = Path(temp_dir) / "chatbot_reports.csv"
            with users_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
                writer = csv.DictWriter(
                    csv_file,
                    fieldnames=[
                        "username",
                        "display_name",
                        "role",
                        "password_hash",
                        "active",
                    ],
                )
                writer.writeheader()
                writer.writerows([
                    {
                        "username": "matching.user",
                        "display_name": "matching.user",
                        "role": "volunteer",
                        "password_hash": "",
                        "active": "true",
                    },
                    {
                        "username": "other.user",
                        "display_name": "Nonmatching Volunteer",
                        "role": "volunteer",
                        "password_hash": "",
                        "active": "true",
                    },
                ])
            with submitted_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
                writer = csv.DictWriter(
                    csv_file,
                    fieldnames=[
                        "report_id",
                        "timestamp",
                        "report_text",
                        "incident_type",
                        "location",
                        "status",
                        "assigned_volunteer_username",
                        "assigned_volunteer",
                    ],
                )
                writer.writeheader()
                writer.writerow({
                    "report_id": "MATCH-1",
                    "timestamp": "2026-12-01T12:00:00+08:00",
                    "report_text": "Flood in Pagoh; water rescue support is needed.",
                    "incident_type": "Flood",
                    "location": "Pagoh",
                    "status": "Pending",
                    "assigned_volunteer_username": "",
                    "assigned_volunteer": "",
                })
            with dataset_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow([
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
                ])

            app = AppTest.from_file(str(app_path), default_timeout=45)
            app.session_state["user_accounts_path"] = str(users_path)
            app.session_state["report_storage_path"] = str(submitted_path)
            app.session_state["report_dashboard_dataset_path"] = str(dataset_path)
            app.session_state["registered_volunteers"] = [
                {
                    "name": "matching.user",
                    "location": "Pagoh",
                    "skills": "Water Rescue, Boat Operation, First Aid",
                    "availability": "Yes",
                },
                {
                    "name": "Nonmatching Volunteer",
                    "location": "Pagoh",
                    "skills": "Logistics",
                    "availability": "Yes",
                },
            ]
            self.sign_in_as_admin(app)
            app.session_state["page"] = "portal"
            app.run()
            self.assertFalse(app.exception)

            app.button(key="find_report_matches_MATCH-1").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(
                app.selectbox(key="report_assignment_volunteer").options,
                ["matching.user"],
            )
            app.toggle(
                key="report_assignment_toggle_MATCH-1__matching.user"
            ).set_value(True).run()
            self.assertFalse(app.exception)
            app.button(key="save_report_assignment_MATCH-1").click().run()
            self.assertFalse(app.exception)

            with submitted_path.open(encoding="utf-8-sig", newline="") as csv_file:
                assigned_report = next(csv.DictReader(csv_file))
            self.assertEqual(
                assigned_report["assigned_volunteer_username"],
                "matching.user",
            )
            self.assertEqual(
                assigned_report["assigned_volunteer"],
                "matching.user",
            )

    def test_volunteer_can_update_only_assigned_report(self):
        app_path = Path(__file__).with_name("app.py")

        username = "field-volunteer"
        signing_password = "test-admin-session-secret"
        volunteer_password = "test-volunteer-password"
        salt = b"test-salt"
        password_hash = hashlib.pbkdf2_hmac(
            "sha256",
            volunteer_password.encode("utf-8"),
            salt,
            310_000,
        ).hex()

        with tempfile.TemporaryDirectory() as temp_dir:
            users_path = Path(temp_dir) / "users.csv"
            report_path = Path(temp_dir) / "submitted_reports.csv"
            report_fields = [
                "report_id",
                "timestamp",
                "report_text",
                "incident_type",
                "location",
                "status",
                "reporter_name",
                "reporter_phone",
                "assigned_volunteer_username",
                "assigned_volunteer",
                "field_notes",
            ]
            with report_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=report_fields)
                writer.writeheader()
                writer.writerow({
                    "report_id": "TASK-1",
                    "timestamp": "2026-11-29T12:00:00+08:00",
                    "report_text": "Flood water entered a home in Pagoh.",
                    "incident_type": "Flood",
                    "location": "Pagoh",
                    "status": "Pending",
                    "reporter_name": "Aina",
                    "reporter_phone": "012-3456789",
                    "assigned_volunteer_username": username,
                    "assigned_volunteer": "Aina Responder",
                    "field_notes": "",
                })
                writer.writerow({
                    "report_id": "TASK-OTHER",
                    "timestamp": "2026-11-29T12:01:00+08:00",
                    "report_text": "This task belongs to another account.",
                    "incident_type": "Flood",
                    "location": "Muar",
                    "status": "Pending",
                    "reporter_name": "Bakar",
                    "reporter_phone": "012-9876543",
                    "assigned_volunteer_username": "another-volunteer",
                    "assigned_volunteer": "Another Volunteer",
                    "field_notes": "",
                })
            with users_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
                writer = csv.DictWriter(
                    csv_file,
                    fieldnames=[
                        "username",
                        "display_name",
                        "role",
                        "password_hash",
                        "active",
                    ],
                )
                writer.writeheader()
                writer.writerow({
                    "username": username,
                    "display_name": "Aina Responder",
                    "role": "volunteer",
                    "password_hash": f"{salt.hex()}${password_hash}",
                    "active": "true",
                })

            try:
                app = AppTest.from_file(str(app_path), default_timeout=45)
                app.secrets["supabase"] = {}
                app.secrets["auth"] = {
                    "admin_username": "test-admin",
                    "admin_password": signing_password,
                }
                app.session_state["page"] = "portal"
                app.session_state["user_accounts_path"] = str(users_path)
                app.session_state["report_storage_path"] = str(report_path)
                app.run()
                self.assertFalse(app.exception)
                with self.assertRaises(KeyError):
                    app.get_by_key("report_dashboard")
                app.text_input[0].set_value(username)
                app.text_input[1].set_value(volunteer_password)
                app.form_submit_button[0].click().run()
                self.assertFalse(app.exception)
                with self.assertRaises(KeyError):
                    app.get_by_key("report_dashboard")
                self.assertFalse(
                    any(
                        editor.key == "admin_report_status_editor"
                        for editor in app.data_editor
                    )
                )
                task_content = "\n".join(
                    str(item.value)
                    for items in (app.markdown, app.caption, app.text)
                    for item in items
                )
                self.assertIn("TASK-1", task_content)
                self.assertNotIn("TASK-OTHER", task_content)
                self.assertNotIn("012-3456789", task_content)
                self.assertNotIn("012-9876543", task_content)

                app.selectbox[0].set_value("In Progress")
                app.text_area[0].set_value("Checked the property; residents are safe.")
                app.form_submit_button[0].click().run()
                self.assertFalse(app.exception)

                with report_path.open(encoding="utf-8-sig", newline="") as csv_file:
                    updated_report = next(csv.DictReader(csv_file))
                self.assertEqual(updated_report["status"], "In Progress")
                self.assertEqual(
                    updated_report["field_notes"],
                    "Checked the property; residents are safe.",
                )
                self.assertEqual(
                    updated_report["assigned_volunteer_username"],
                    username,
                )

                with users_path.open(
                    "w",
                    encoding="utf-8-sig",
                    newline="",
                ) as csv_file:
                    writer = csv.DictWriter(
                        csv_file,
                        fieldnames=[
                            "username",
                            "display_name",
                            "role",
                            "password_hash",
                            "active",
                        ],
                    )
                    writer.writeheader()
                    writer.writerow({
                        "username": username,
                        "display_name": "Aina Responder",
                        "role": "volunteer",
                        "password_hash": f"{salt.hex()}${password_hash}",
                        "active": "false",
                    })
                app.run()
                self.assertFalse(app.exception)
                self.assertTrue(
                    any(
                        "inactive or no longer exists" in str(item.value)
                        for item in app.error
                    )
                )
            finally:
                users_path.unlink(missing_ok=True)

    def test_volunteer_accounts_are_admin_provisioned(self):
        app_path = Path(__file__).with_name("app.py")
        app = AppTest.from_file(str(app_path), default_timeout=45)
        app.secrets["supabase"] = {}
        app.secrets["auth"] = {
            "admin_username": "test-admin",
            "admin_password": "test-admin-session-secret",
        }
        app.session_state["page"] = "portal"
        app.run()
        self.assertFalse(app.exception)

        rendered = "\n".join(
            str(element.value)
            for elements in (app.markdown, app.caption, app.text)
            for element in elements
        )
        self.assertIn("Volunteer accounts are created by an administrator", rendered)
        self.assertNotIn("Volunteer? Create an account", rendered)
        self.assertNotIn(
            "volunteer_self_signup",
            {element.key for element in app.text_input if element.key},
        )

    def test_home_shows_only_aggregate_report_metrics(self):
        app_path = Path(__file__).with_name("app.py")
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = Path(temp_dir) / "chatbot_reports.csv"
            submitted_path = Path(temp_dir) / "submitted_reports.csv"
            dataset_columns = [
                "report_id",
                "timestamp",
                "raw_message",
                "location_raw",
                "location_std",
                "natural_disaster",
                "people_count",
                "urgency_rank",
                "phone_norm",
                "report_status",
            ]
            with dataset_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=dataset_columns)
                writer.writeheader()
                writer.writerows([
                    {
                        "report_id": "PUBLIC-1",
                        "timestamp": "2026-12-01T10:00:00+08:00",
                        "raw_message": "PRIVATE-DATASET-REPORT-DETAIL",
                        "location_raw": "Pagoh",
                        "location_std": "Pagoh",
                        "natural_disaster": "Flood",
                        "people_count": "2",
                        "urgency_rank": "99",
                        "phone_norm": "60123456789",
                        "report_status": "Pending Triage",
                    },
                    {
                        "report_id": "PUBLIC-2",
                        "timestamp": "2026-12-01T11:00:00+08:00",
                        "raw_message": "Another private report detail.",
                        "location_raw": "Muar",
                        "location_std": "Muar",
                        "natural_disaster": "Flood",
                        "people_count": "1",
                        "urgency_rank": "60",
                        "phone_norm": "60123456780",
                        "report_status": "Resolved",
                    },
                ])
            with submitted_path.open(
                "w",
                encoding="utf-8-sig",
                newline="",
            ) as csv_file:
                writer = csv.DictWriter(
                    csv_file,
                    fieldnames=[
                        "report_id",
                        "timestamp",
                        "report_text",
                        "incident_type",
                        "location",
                        "status",
                        "reporter_phone",
                    ],
                )
                writer.writeheader()
                writer.writerow({
                    "report_id": "PUBLIC-SUBMITTED",
                    "timestamp": "2026-12-01T12:00:00+08:00",
                    "report_text": "PRIVATE-SUBMITTED-REPORT-DETAIL",
                    "incident_type": "Flood",
                    "location": "Muar",
                    "status": "Pending",
                    "reporter_phone": "012-9998888",
                })

            app = AppTest.from_file(str(app_path), default_timeout=45)
            app.secrets["supabase"] = {}
            app.session_state["report_dashboard_dataset_path"] = str(dataset_path)
            app.session_state["report_storage_path"] = str(submitted_path)
            app.run()
            self.assertFalse(app.exception)
            app.button(key="enter_as_user").click().run()
            self.assertFalse(app.exception)

            self.assertIsNotNone(app.get_by_key("public_report_dashboard"))
            self.assertEqual(
                {metric.label: metric.value for metric in app.metric}["Total reports"],
                "3",
            )
            self.assertEqual(
                {metric.label: metric.value for metric in app.metric}["Open reports"],
                "2",
            )
            rendered = "\n".join(
                str(element.value)
                for elements in (app.markdown, app.caption, app.text)
                for element in elements
            )
            self.assertNotIn("PRIVATE-DATASET-REPORT-DETAIL", rendered)
            self.assertNotIn("PRIVATE-SUBMITTED-REPORT-DETAIL", rendered)
            self.assertNotIn("012-9998888", rendered)
            with self.assertRaises(KeyError):
                app.get_by_key("report_dashboard_list")

    def test_admin_can_create_and_disable_volunteer_accounts(self):
        app_path = Path(__file__).with_name("app.py")
        users_path = app_path.with_name("muar_users.csv")
        if users_path.exists():
            self.skipTest("An existing local volunteer account file must be preserved.")

        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                report_path = Path(temp_dir) / "submitted_reports.csv"
                dataset_path = Path(temp_dir) / "chatbot_reports.csv"
                with report_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
                    writer = csv.DictWriter(
                        csv_file,
                        fieldnames=[
                            "report_id",
                            "timestamp",
                            "report_text",
                            "incident_type",
                            "location",
                            "status",
                        ],
                    )
                    writer.writeheader()
                    writer.writerow({
                        "report_id": "ADMIN-TASK",
                        "timestamp": "2026-11-29T12:00:00+08:00",
                        "report_text": "Flood report awaiting assignment.",
                        "incident_type": "Flood",
                        "location": "Pagoh",
                        "status": "Pending",
                    })
                with dataset_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
                    writer = csv.writer(csv_file)
                    writer.writerow([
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
                    ])

                app = AppTest.from_file(str(app_path), default_timeout=45)
                app.session_state["report_storage_path"] = str(report_path)
                app.session_state["report_dashboard_dataset_path"] = str(dataset_path)
                self.sign_in_as_admin(app)
                app.text_input(key="new_volunteer_username").set_value("new.volunteer")
                app.text_input(key="new_volunteer_display_name").set_value(
                    "New Volunteer"
                )
                app.text_input(key="new_volunteer_password").set_value(
                    "a-long-test-password"
                )
                app.form_submit_button(key="save_volunteer_account").click().run()
                self.assertFalse(app.exception)

                with users_path.open(encoding="utf-8-sig", newline="") as csv_file:
                    saved_user = next(csv.DictReader(csv_file))
                self.assertEqual(saved_user["username"], "new.volunteer")
                self.assertEqual(saved_user["role"], "volunteer")
                self.assertNotEqual(saved_user["password_hash"], "a-long-test-password")
                self.assertTrue(saved_user["active"])

                app.session_state["registered_volunteers"] = [
                    {
                        "name": "New Volunteer",
                        "location": "Pagoh",
                        "skills": "Water Rescue, Boat Operation, First Aid",
                        "availability": "Yes",
                    },
                    {
                        "name": "Unclaimed Responder",
                        "location": "Pagoh",
                        "skills": "Water Rescue, Boat Operation, First Aid",
                        "availability": "Yes",
                    },
                ]
                app.session_state["page"] = "portal"
                app.run()
                self.assertFalse(app.exception)
                app.button(key="find_report_matches_ADMIN-TASK").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(
                    app.selectbox(key="report_assignment_volunteer").options,
                    ["new.volunteer"],
                )
                app.toggle(
                    key="report_assignment_toggle_ADMIN-TASK__new.volunteer"
                ).set_value(True).run()
                self.assertFalse(app.exception)
                app.button(key="save_report_assignment_ADMIN-TASK").click().run()
                self.assertFalse(app.exception)

                with report_path.open(encoding="utf-8-sig", newline="") as csv_file:
                    assigned_report = next(csv.DictReader(csv_file))
                self.assertEqual(
                    assigned_report["assigned_volunteer_username"],
                    "new.volunteer",
                )
                self.assertEqual(
                    assigned_report["assigned_volunteer"],
                    "New Volunteer",
                )

                app.session_state["page"] = "portal"
                app.run()
                app.button(key="toggle_user_new.volunteer").click().run()
                self.assertFalse(app.exception)
                with users_path.open(encoding="utf-8-sig", newline="") as csv_file:
                    saved_user = next(csv.DictReader(csv_file))
                self.assertEqual(saved_user["active"], "False")
        finally:
            users_path.unlink(missing_ok=True)

    def test_home_shows_public_report_metrics(self):
        app_path = Path(__file__).with_name("app.py")
        app = AppTest.from_file(str(app_path), default_timeout=30)
        app.run()
        self.assertFalse(app.exception)
        app.button(key="enter_as_user").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.image), 1)
        self.assertTrue(
            (app_path.parent / "assets" / "southernvolunteers13.png").is_file()
        )

        self.assertIsNotNone(app.get_by_key("public_report_dashboard"))
        self.assertTrue({
            "Total reports",
            "Open reports",
            "High / critical",
            "Critical now",
            "Volunteers ready",
        }.issubset({metric.label for metric in app.metric}))
        with self.assertRaises(KeyError):
            app.get_by_key("report_dashboard")

    def test_relief_centres_keep_details_without_map_links(self):
        app_path = Path(__file__).with_name("app.py")
        app = AppTest.from_file(str(app_path), default_timeout=30)
        app.session_state["page"] = "relief"
        app.run()
        self.assertFalse(app.exception)

        self.assertFalse(app.link_button)
        self.assertGreaterEqual(len(app.metric), 3)

    def test_volunteer_skills_render_as_wrapping_escaped_chips(self):
        app_path = Path(__file__).with_name("app.py")
        app = AppTest.from_file(str(app_path), default_timeout=30)
        app.session_state["page"] = "volunteers"
        app.session_state["registered_volunteers"] = [
            {
                "name": "<Responder>",
                "location": "Muar",
                "transport": "Car",
                "phone": "012-3456789",
                "skills": "First Aid, <script>alert(1)</script>",
                "availability": "Yes",
            }
        ]
        app.run()
        self.assertFalse(app.exception)

        skill_cards = [
            str(element.value)
            for element in app.markdown
            if "<div class='volunteer-skills'>" in str(element.value)
        ]
        self.assertTrue(skill_cards)
        self.assertEqual(skill_cards[0].count("volunteer-chip"), 2)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", skill_cards[0])
        self.assertNotIn("<script>", skill_cards[0])
        public_rendering = "\n".join(
            str(element.value)
            for elements in (app.markdown, app.caption, app.text)
            for element in elements
        )
        self.assertNotIn("012-3456789", public_rendering)

    def test_formats_fire_report_as_malay_triage_cards(self):
        app = self.run_report(
            "Terdapat kebaran di kedai di Muar. Asap tebal, lima orang terjejas, "
            "seorang cedera."
        )
        message = app.session_state["report_messages"][-1]
        analysis = message["analysis"]
        requested_keys = {
            item["resource_key"] for item in analysis["requested_resources"]
        }
        fire_match = next(
            item for item in analysis["matched_resources"]
            if item["resource_key"] == "fire_response"
        )
        rendered = "\n".join(str(element.value) for element in app.markdown)
        captions = "\n".join(str(element.value) for element in app.caption)

        self.assertEqual(analysis["incident_type"], "Fire / Smoke")
        self.assertEqual(analysis["emergency_level"], "High")
        self.assertEqual(analysis["response_language"], "Bahasa Melayu")
        self.assertIn("fire_response", requested_keys)
        self.assertEqual(fire_match["available_quantity"], 0)
        self.assertEqual(fire_match["shortfall"], 1)
        self.assertIn("Ringkasan laporan", rendered)
        self.assertNotIn("Cadangan sukarelawan berhampiran", rendered)
        self.assertNotIn("Nearby volunteer suggestions", rendered)
        self.assertNotIn("Local model urgency rank", rendered)
        self.assertNotIn("Padanan sumber", rendered)
        self.assertNotIn("Resource matching", rendered)
        self.assertIn("Telefon 999", "\n".join(str(element.value) for element in app.error))
        self.assertIn("bukan penilaian kecemasan rasmi", captions)

    def test_loads_localized_volunteer_columns_and_ranks_by_distance(self):
        app_path = Path(__file__).with_name("app.py")
        pps_path = Path(__file__).with_name("muar_location_to_pps_distances-v2.csv")
        with pps_path.open(encoding="utf-8-sig", newline="") as csv_file:
            pps_rows = csv.DictReader(csv_file)
            origin = next(row for row in pps_rows if row["origin_location"] == "Sungai Balang")

        with tempfile.TemporaryDirectory() as temp_dir:
            volunteer_path = Path(temp_dir) / "volunteers.csv"
            with volunteer_path.open("w", encoding="utf-8", newline="") as csv_file:
                writer = csv.DictWriter(
                    csv_file,
                    fieldnames=[
                        "name", "area", "lat", "lon", "skills",
                        "availability_status", "phone",
                    ],
                )
                writer.writeheader()
                writer.writerows([
                    {
                        "name": "Nearest responder",
                        "area": "Sungai Balang",
                        "lat": origin["origin_lat"],
                        "lon": origin["origin_lon"],
                        "skills": "Rescue Support, First Aid, Logistics",
                        "availability_status": "Available",
                        "phone": "012-1111111",
                    },
                    {
                        "name": "Far responder",
                        "area": "Sungai Balang",
                        "lat": float(origin["origin_lat"]) + 0.2,
                        "lon": origin["origin_lon"],
                        "skills": "Rescue Support, First Aid, Logistics",
                        "availability_status": "Yes",
                        "phone": "012-2222222",
                    },
                    {
                        "name": "Unavailable responder",
                        "area": "Sungai Balang",
                        "lat": origin["origin_lat"],
                        "lon": origin["origin_lon"],
                        "skills": "Rescue Support, First Aid, Logistics",
                        "availability_status": "Unavailable",
                        "phone": "012-3333333",
                    },
                    {
                        "name": "Area specialist",
                        "area": "Sungai Balang",
                        "lat": float(origin["origin_lat"]) + 0.2,
                        "lon": origin["origin_lon"],
                        "skills": "Rescue Support, First Aid, Elderly & OKU Care",
                        "availability_status": "Available",
                        "phone": "012-4444444",
                    },
                    {
                        "name": "Wrong-skill responder",
                        "area": "Sungai Balang",
                        "lat": origin["origin_lat"],
                        "lon": origin["origin_lon"],
                        "skills": "Water Rescue, Boat Operation",
                        "availability_status": "Available",
                        "phone": "012-5555555",
                    },
                ])

            app = AppTest.from_file(str(app_path), default_timeout=30)
            app.session_state["page"] = "report"
            app.session_state["volunteer_dataset_path"] = str(volunteer_path)
            app.session_state["reporter_area"] = "Sungai Balang"
            app.run()
            self.assertFalse(app.exception)

            app.chat_input(key="report_chat_input").set_value(
                "Pokok tumbang block jalan keluar Sungai Balang, tiang TNB pun condong bahaya. "
                "Please send rescue team. 6 people are affected, one elderly person is injured."
            ).run()
            self.assertFalse(app.exception)

        volunteers = app.session_state["report_messages"][-1]["analysis"]["volunteers"]
        volunteer_names = [volunteer["name"] for volunteer in volunteers]
        self.assertEqual(volunteer_names[0], "Area specialist")
        self.assertLess(
            volunteer_names.index("Nearest responder"),
            volunteer_names.index("Far responder"),
        )
        self.assertEqual(
            next(
                volunteer["phone"]
                for volunteer in volunteers
                if volunteer["name"] == "Area specialist"
            ),
            "012-4444444",
        )
        self.assertNotIn("Wrong-skill responder", volunteer_names)
        self.assertNotIn("Unavailable responder", volunteer_names)
        public_rendering = "\n".join(
            str(element.value)
            for elements in (app.markdown, app.caption, app.text)
            for element in elements
        )
        self.assertNotIn("012-1111111", public_rendering)
        self.assertNotIn("012-2222222", public_rendering)
        self.assertNotIn("012-4444444", public_rendering)

    def test_send_report_saves_ai_analysis_and_matches_to_csv(self):
        app_path = Path(__file__).with_name("app.py")
        with tempfile.TemporaryDirectory() as temp_dir:
            report_path = Path(temp_dir) / "reports.csv"
            resource_path = Path(temp_dir) / "resources.csv"
            old_columns = [
                "report_id", "submitted_at", "reporter_name", "reporter_phone",
                "report_text", "incident", "priority", "urgency_rank", "location",
                "people_count", "demand_source", "special_needs",
                "volunteer_suggestions", "pps_suggestions", "status",
            ]
            with report_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=old_columns)
                writer.writeheader()
                writer.writerow({
                    "report_id": "LEGACY-1",
                    "submitted_at": "2026-11-27T12:00:00+08:00",
                    "report_text": "Existing saved report",
                    "incident": "Flood",
                    "priority": "High",
                    "people_count": "3",
                    "demand_source": "reported",
                    "status": "Resolved",
                })
            with resource_path.open("w", encoding="utf-8", newline="") as csv_file:
                writer = csv.DictWriter(
                    csv_file,
                    fieldnames=[
                        "resource_id", "item_name", "category",
                        "quantity_available", "location", "status",
                    ],
                )
                writer.writeheader()
                writer.writerow({
                    "resource_id": "CLR-1",
                    "item_name": "Chainsaw / clearing crew",
                    "category": "clearing",
                    "quantity_available": "1",
                    "location": "Sungai Balang",
                    "status": "Available",
                })
                writer.writerow({
                    "resource_id": "MED-1",
                    "item_name": "First aid kit",
                    "category": "medical",
                    "quantity_available": "0",
                    "location": "Sungai Balang",
                    "status": "Available",
                })
            app = AppTest.from_file(str(app_path), default_timeout=30)
            app.session_state["report_storage_path"] = str(report_path)
            app.session_state["resource_inventory_path"] = str(resource_path)
            app.session_state["reporter_name"] = "Test Reporter"
            app.session_state["reporter_phone"] = "0123456789"
            app.session_state["reporter_area"] = "Sungai Balang"
            app.secrets["supabase"] = {}
            app.session_state["page"] = "report"
            app.run()
            self.assertFalse(app.exception)

            app.chat_input(key="report_chat_input").set_value(
                "Pokok tumbang block jalan keluar Sungai Balang, tiang TNB pun condong bahaya. "
                "Please send rescue team. 6 people are affected, one elderly person is injured."
            ).run()
            self.assertFalse(app.exception)

            app.button(key="send_report").click().run()
            self.assertFalse(app.exception)
            self.assertTrue(app.success)
            self.assertIn(
                "Report submitted successfully",
                "\n".join(str(element.value) for element in app.success),
            )
            self.assertFalse(
                any(button.key == "send_report" for button in app.button)
            )

            with report_path.open(encoding="utf-8-sig", newline="") as csv_file:
                saved_reports = list(csv.DictReader(csv_file))
            legacy_report, report = saved_reports
            self.assertEqual(legacy_report["report_id"], "LEGACY-1")
            self.assertEqual(legacy_report["incident_type"], "Flood")
            self.assertEqual(legacy_report["affected_people"], "3")
            self.assertIn("Pokok tumbang", report["report_text"])
            self.assertEqual(report["reporter_name"], "Test Reporter")
            self.assertEqual(report["reporter_phone"], "0123456789")
            self.assertEqual(report["reporter_area"], "Sungai Balang")
            self.assertEqual(report["incident"], "Storm / Fallen Tree")
            self.assertEqual(report["incident_type"], "Storm / Fallen Tree")
            self.assertEqual(report["emergency_level"], "High")
            self.assertEqual(report["demand_source"], "reported")
            self.assertEqual(report["status"], "Pending coordinator review")
            rendered = "\n".join(
                str(element.value)
                for elements in (
                    app.markdown,
                    app.caption,
                    app.text,
                    app.success,
                )
                for element in elements
            )
            self.assertIn(report["report_id"], rendered)
            self.assertNotIn("0123456789", rendered)
            self.assertTrue(report["timestamp"])
            requested_resources = json.loads(report["requested_resources"])
            self.assertIn("tree_clearing", [item["resource_key"] for item in requested_resources])
            matched_resources = json.loads(report["matched_resources"])
            clearing = next(
                item for item in matched_resources
                if item["resource_key"] == "tree_clearing"
            )
            medical = next(
                item for item in matched_resources
                if item["resource_key"] == "medical_kit"
            )
            self.assertEqual(clearing["available_quantity"], 1)
            self.assertEqual(clearing["shortfall"], 0)
            self.assertEqual(medical["shortfall"], 1)
            pps_matches = json.loads(report["pps_suggestions"])
            self.assertTrue(pps_matches)
            self.assertIn("OKU Access", pps_matches[0]["matched_facilities"])

    def test_send_report_is_allowed_when_local_classification_is_uncertain(self):
        app_path = Path(__file__).with_name("app.py")
        with tempfile.TemporaryDirectory() as temp_dir:
            report_path = Path(temp_dir) / "reports.csv"
            app = AppTest.from_file(str(app_path), default_timeout=30)
            app.session_state["page"] = "report"
            app.session_state["report_storage_path"] = str(report_path)
            app.session_state["reporter_name"] = "Test Reporter"
            app.session_state["reporter_phone"] = "0123456789"
            app.run()
            self.assertFalse(app.exception)

            app.chat_input(key="report_chat_input").set_value(
                "Please help, there is an unexpected problem at the local area."
            ).run()
            self.assertFalse(app.exception)
            self.assertEqual(
                app.session_state["report_analysis"]["incident_type"],
                "Unclassified",
            )
            self.assertEqual(
                app.session_state["report_analysis"]["emergency_level"],
                "Unclassified",
            )

            app.button(key="send_report").click().run()
            self.assertFalse(app.exception)
            with report_path.open(encoding="utf-8-sig", newline="") as csv_file:
                report = next(csv.DictReader(csv_file))
            self.assertEqual(report["priority"], "Unclassified")
            self.assertEqual(report["incident"], "Unclassified")

    def test_send_report_requires_reporter_name_and_phone(self):
        app_path = Path(__file__).with_name("app.py")
        with tempfile.TemporaryDirectory() as temp_dir:
            report_path = Path(temp_dir) / "reports.csv"
            app = AppTest.from_file(str(app_path), default_timeout=30)
            app.session_state["page"] = "report"
            app.session_state["report_storage_path"] = str(report_path)
            app.run()
            self.assertFalse(app.exception)
            report_guidance = "\n".join(
                str(element.value)
                for elements in (app.markdown, app.caption, app.button)
                for element in elements
            )
            self.assertIn("REPORTING GUIDE", report_guidance)
            self.assertIn("Fill in your reporter information", report_guidance)
            self.assertIn("Describe what happened", report_guidance)
            self.assertIn("Location is optional", report_guidance)
            self.assertNotIn("Try this example", report_guidance)
            self.assertNotIn("Not sure what to write", report_guidance)
            self.assertNotIn("Stay safe", report_guidance)
            self.assertFalse(
                any(
                    button.key in {"report_example_flood", "report_example_trapped"}
                    for button in app.button
                )
            )
            page_markdown = "\n".join(
                str(element.value) for element in app.markdown
            )
            contact_panel_title = ":material/person: Reporter information"
            self.assertIn(contact_panel_title, page_markdown)
            self.assertLess(
                page_markdown.index("Fill in your reporter information"),
                page_markdown.index(contact_panel_title),
            )
            self.assertLess(
                page_markdown.index(contact_panel_title),
                page_markdown.index("Describe what happened"),
            )

            app.chat_input(key="report_chat_input").set_value(
                "Flood in Pagoh; our family needs help."
            ).run()
            report_guidance = "\n".join(
                str(element.value)
                for elements in (app.markdown, app.caption, app.warning)
                for element in elements
            )
            self.assertIn("Not submitted yet", report_guidance)
            self.assertIn("Submit your report", report_guidance)
            app.button(key="send_report").click().run()
            self.assertFalse(app.exception)
            self.assertFalse(report_path.exists())
            self.assertIn(
                "Enter your name and phone number",
                "\n".join(str(error.value) for error in app.error),
            )

            app.text_input(key="reporter_name").set_value("Test Reporter").run()
            app.button(key="send_report").click().run()
            self.assertFalse(app.exception)
            self.assertFalse(report_path.exists())

            app.text_input(key="reporter_phone").set_value("not a phone").run()
            app.button(key="send_report").click().run()
            self.assertFalse(app.exception)
            self.assertFalse(report_path.exists())

            app.text_input(key="reporter_phone").set_value("012-345 6789").run()
            app.button(key="send_report").click().run()
            self.assertFalse(app.exception)
            self.assertIn(
                "Report submitted successfully",
                "\n".join(str(element.value) for element in app.success),
            )
            self.assertFalse(
                any(button.key == "send_report" for button in app.button)
            )
            with report_path.open(encoding="utf-8-sig", newline="") as csv_file:
                report = next(csv.DictReader(csv_file))
            self.assertEqual(report["reporter_name"], "Test Reporter")
            self.assertEqual(report["reporter_phone"], "012-345 6789")


if __name__ == "__main__":
    unittest.main()
