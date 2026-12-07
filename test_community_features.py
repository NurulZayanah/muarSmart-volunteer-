import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


VOLUNTEER_USERNAME = "demo-volunteer"
VOLUNTEER_PASSWORD = "test-volunteer-password"
ADMIN_USERNAME = "test-admin"
ADMIN_PASSWORD = "test-admin-session-secret"
COMMUNITY_COLUMNS = {
    "volunteer_activities": [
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
    ],
    "volunteer_pps_assignments": [
        "record_id",
        "volunteer_username",
        "volunteer_name",
        "pps_id",
        "pps_name",
        "pps_address",
        "status",
        "assigned_by_username",
        "assigned_at",
    ],
}


def write_records(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


class VolunteerCommunityFeaturesTest(unittest.TestCase):
    def create_app(self, temp_dir, role):
        app_path = Path(__file__).with_name("app.py")
        temp_path = Path(temp_dir)
        users_path = temp_path / "users.csv"
        salt = b"community-test-salt"
        password_hash = hashlib.pbkdf2_hmac(
            "sha256",
            VOLUNTEER_PASSWORD.encode("utf-8"),
            salt,
            310_000,
        ).hex()
        write_records(
            users_path,
            [
                "username",
                "display_name",
                "role",
                "password_hash",
                "active",
                "claimed",
                "phone",
            ],
            [{
                "username": VOLUNTEER_USERNAME,
                "display_name": "Demo Volunteer",
                "role": "volunteer",
                "password_hash": f"{salt.hex()}${password_hash}",
                "active": "true",
                "claimed": "true",
                "phone": "",
            }],
        )

        app = AppTest.from_file(str(app_path), default_timeout=60)
        app.secrets["supabase"] = {}
        app.secrets["auth"] = {
            "admin_username": ADMIN_USERNAME,
            "admin_password": ADMIN_PASSWORD,
        }
        app.session_state["page"] = "portal"
        app.session_state["entry_role"] = role
        app.session_state["user_accounts_path"] = str(users_path)
        app.session_state["volunteer_activities_path"] = str(
            temp_path / "activities.csv"
        )
        app.session_state["volunteer_activity_assignments_path"] = str(
            temp_path / "activity_assignments.csv"
        )
        app.session_state["volunteer_applications_path"] = str(
            temp_path / "applications.csv"
        )
        app.session_state["volunteer_pps_assignments_path"] = str(
            temp_path / "pps_assignments.csv"
        )
        return app, temp_path

    def sign_in(self, app, role):
        app.run()
        self.assertFalse(app.exception)
        username = ADMIN_USERNAME if role == "admin" else VOLUNTEER_USERNAME
        password = ADMIN_PASSWORD if role == "admin" else VOLUNTEER_PASSWORD
        app.text_input[0].set_value(username)
        app.text_input[1].set_value(password)
        app.form_submit_button[0].click().run()
        self.assertFalse(app.exception)

    def test_volunteer_can_propose_activity_and_rsvp(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            app, temp_path = self.create_app(temp_dir, "volunteer")
            activities_path = temp_path / "activities.csv"
            write_records(
                activities_path,
                COMMUNITY_COLUMNS["volunteer_activities"],
                [{
                    "record_id": "approved-event",
                    "volunteer_username": "event-organizer",
                    "volunteer_name": "Event Organizer",
                    "title": "Community lunch",
                    "activity_type": "Meal together",
                    "activity_date": "2027-01-01",
                    "activity_time": "12:00",
                    "location": "Muar",
                    "description": "Bring a dish to share.",
                    "status": "Approved",
                    "attendees": "[]",
                    "submitted_at": "2026-12-01T10:00:00+08:00",
                }],
            )
            self.sign_in(app, "volunteer")
            with self.assertRaises(KeyError):
                app.get_by_key("nav_staff")
            app.button(key="nav_activities").click().run()
            self.assertFalse(app.exception)
            with self.assertRaises(KeyError):
                app.get_by_key("community_donation_item")

            app.get_by_key("community_activity_title").set_value("Volunteer lunch")
            app.get_by_key("community_activity_location").set_value("Muar")
            app.get_by_key("submit_community_activity").click().run()
            self.assertFalse(app.exception)

            with activities_path.open(encoding="utf-8-sig", newline="") as csv_file:
                saved_activities = list(csv.DictReader(csv_file))
            proposal = next(
                row for row in saved_activities if row["title"] == "Volunteer lunch"
            )
            self.assertEqual(proposal["status"], "Pending")
            self.assertEqual(proposal["activity_type"], "Meal together")

            app.button(key="rsvp_activity_approved-event").click().run()
            self.assertFalse(app.exception)
            with activities_path.open(encoding="utf-8-sig", newline="") as csv_file:
                saved_event = next(
                    row
                    for row in csv.DictReader(csv_file)
                    if row["record_id"] == "approved-event"
                )
            self.assertEqual(
                json.loads(saved_event["attendees"]),
                [VOLUNTEER_USERNAME],
            )

            app.button(key="nav_volunteers").click().run()
            self.assertFalse(app.exception)
            with self.assertRaises(KeyError):
                app.get_by_key("volunteer_registration_panel")

    def test_admin_can_moderate_activity_proposals(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            app, temp_path = self.create_app(temp_dir, "admin")
            activities_path = temp_path / "activities.csv"
            write_records(
                activities_path,
                COMMUNITY_COLUMNS["volunteer_activities"],
                [{
                    "record_id": "activity-1",
                    "volunteer_username": VOLUNTEER_USERNAME,
                    "volunteer_name": "Demo Volunteer",
                    "title": "Volunteer meal",
                    "activity_type": "Meal together",
                    "activity_date": "2027-01-01",
                    "activity_time": "12:00",
                    "location": "Muar",
                    "description": "",
                    "status": "Pending",
                    "attendees": "[]",
                    "submitted_at": "2026-12-01T10:00:00+08:00",
                }],
            )

            self.sign_in(app, "admin")
            self.assertIsNotNone(app.get_by_key("nav_staff"))
            with self.assertRaises(KeyError):
                app.get_by_key("accept_donation_donation-1")
            app.get_by_key("approved_activity_activity-1").click().run()
            self.assertFalse(app.exception)

            with activities_path.open(encoding="utf-8-sig", newline="") as csv_file:
                activity = next(csv.DictReader(csv_file))
            self.assertEqual(activity["status"], "Approved")
            activity["attendees"] = json.dumps([VOLUNTEER_USERNAME])
            write_records(
                activities_path,
                COMMUNITY_COLUMNS["volunteer_activities"],
                [activity],
            )
            app.run()
            self.assertFalse(app.exception)
            admin_activity_text = "\n".join(
                str(element.value)
                for elements in (
                    app.subheader,
                    app.markdown,
                    app.caption,
                    app.text,
                )
                for element in elements
            )
            self.assertIn("Approved activity attendance", admin_activity_text)
            self.assertIn("Attending: Demo Volunteer", admin_activity_text)

    def test_admin_can_assign_volunteers_to_activities(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            admin_app, temp_path = self.create_app(temp_dir, "admin")
            activities_path = temp_path / "activities.csv"
            write_records(
                activities_path,
                COMMUNITY_COLUMNS["volunteer_activities"],
                [{
                    "record_id": "approved-activity",
                    "volunteer_username": VOLUNTEER_USERNAME,
                    "volunteer_name": "Demo Volunteer",
                    "title": "Community lunch",
                    "activity_type": "Meal together",
                    "activity_date": "2027-01-01",
                    "activity_time": "12:00",
                    "location": "Muar",
                    "description": "",
                    "status": "Approved",
                    "attendees": "[]",
                    "submitted_at": "2026-12-01T10:00:00+08:00",
                }],
            )

            self.sign_in(admin_app, "admin")
            self.assertFalse(admin_app.exception)
            admin_app.multiselect(
                key="activity_assignment_volunteers_approved-activity"
            ).set_value([VOLUNTEER_USERNAME])
            admin_app.button(
                key="save_activity_assignment_approved-activity"
            ).click().run()
            self.assertFalse(admin_app.exception)

            assignments_path = temp_path / "activity_assignments.csv"
            with assignments_path.open(
                encoding="utf-8-sig",
                newline="",
            ) as csv_file:
                assignment = next(csv.DictReader(csv_file))
            self.assertEqual(
                json.loads(assignment["volunteer_usernames"]),
                [VOLUNTEER_USERNAME],
            )
            with activities_path.open(
                encoding="utf-8-sig",
                newline="",
            ) as csv_file:
                activity = next(csv.DictReader(csv_file))
            self.assertEqual(json.loads(activity["attendees"]), [])

            volunteer_app, _ = self.create_app(temp_dir, "volunteer")
            self.sign_in(volunteer_app, "volunteer")
            volunteer_text = "\n".join(
                str(element.value)
                for elements in (
                    volunteer_app.info,
                    volunteer_app.markdown,
                    volunteer_app.caption,
                    volunteer_app.text,
                )
                for element in elements
            )
            self.assertIn("Assignment status", volunteer_text)
            self.assertIn("Assigned", volunteer_text)
            self.assertIn("Attendance status", volunteer_text)
            self.assertIn("Not attending", volunteer_text)

    def test_volunteer_report_tab_shows_all_reports_read_only(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            app, temp_path = self.create_app(temp_dir, "volunteer")
            dataset_path = temp_path / "chatbot_reports.csv"
            submitted_path = temp_path / "submitted_reports.csv"
            write_records(
                dataset_path,
                [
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
                ],
                [
                    {
                        "report_id": "DATASET-REPORT-1",
                        "timestamp": "2026-12-01T10:00:00+08:00",
                        "raw_message": "Flood in Pagoh. Call 012-3456789.",
                        "phone_norm": "60123456789",
                        "location_raw": "Pagoh",
                        "location_std": "Pagoh",
                        "natural_disaster": "Flood",
                        "people_count": "3",
                        "urgency_rank": "85",
                        "report_status": "Pending Triage",
                    },
                    {
                        "report_id": "DATASET-REPORT-2",
                        "timestamp": "2026-12-02T10:00:00+08:00",
                        "raw_message": "Storm report in Muar.",
                        "phone_norm": "60123456780",
                        "location_raw": "Muar",
                        "location_std": "Muar",
                        "natural_disaster": "Storm",
                        "people_count": "2",
                        "urgency_rank": "45",
                        "report_status": "Resolved",
                    },
                ],
            )
            write_records(
                submitted_path,
                [
                    "report_id",
                    "timestamp",
                    "report_text",
                    "incident_type",
                    "location",
                    "status",
                    "reporter_phone",
                ],
                [{
                    "report_id": "SUBMITTED-REPORT-1",
                    "timestamp": "2026-12-03T10:00:00+08:00",
                    "report_text": "Emergency near Bakri.",
                    "incident_type": "Flood",
                    "location": "Bakri",
                    "status": "Pending",
                    "reporter_phone": "012-3456788",
                }],
            )
            app.session_state["report_dashboard_dataset_path"] = str(dataset_path)
            app.session_state["report_storage_path"] = str(submitted_path)

            self.sign_in(app, "volunteer")
            app.button(key="nav_report").click().run()
            self.assertFalse(app.exception)
            self.assertIsNotNone(app.get_by_key("report_dashboard_list"))
            self.assertEqual(
                {metric.label: metric.value for metric in app.metric}["Total reports"],
                "3",
            )
            visible_text = "\n".join(
                str(element.value)
                for elements in (app.markdown, app.caption, app.text)
                for element in elements
            )
            self.assertIn("DATASET-REPORT-1", visible_text)
            self.assertIn("DATASET-REPORT-2", visible_text)
            self.assertIn("SUBMITTED-REPORT-1", visible_text)
            self.assertNotIn("012-3456789", visible_text)
            self.assertNotIn("012-3456788", visible_text)
            self.assertNotIn("000-", visible_text)
            self.assertFalse(app.chat_input)
            action_keys = {button.key for button in app.button}
            self.assertFalse(any(key and key.startswith("approve_report_") for key in action_keys))
            self.assertFalse(any(key and key.startswith("save_report_assignment_") for key in action_keys))
            app.button(key="volunteer_new_report").click().run()
            self.assertFalse(app.exception)
            self.assertTrue(app.chat_input)
            app.button(key="back_to_volunteer_reports").click().run()
            self.assertFalse(app.exception)
            self.assertIsNotNone(app.get_by_key("report_dashboard_list"))

    def test_volunteer_sees_only_own_phone_number(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            app, temp_path = self.create_app(temp_dir, "volunteer")
            roster_path = temp_path / "volunteers.csv"
            write_records(
                roster_path,
                ["Name", "Location", "Skills", "Transport", "Availability", "Phone"],
                [{
                    "Name": "Demo Volunteer",
                    "Location": "Muar",
                    "Skills": "First aid",
                    "Transport": "Car",
                    "Availability": "Yes",
                    "Phone": "",
                }],
            )
            app.session_state["volunteer_dataset_path"] = str(roster_path)
            self.sign_in(app, "volunteer")
            app.button(key="volunteer_tasks_to_info").click().run()
            self.assertFalse(app.exception)

            profile_text = "\n".join(
                str(element.value)
                for elements in (app.markdown, app.caption, app.text)
                for element in elements
            )
            self.assertNotIn("000-", profile_text)
            self.assertNotIn("Phone", profile_text)

            app.button(key="nav_volunteers").click().run()
            self.assertFalse(app.exception)
            roster_text = "\n".join(
                str(element.value)
                for elements in (app.markdown, app.caption, app.text)
                for element in elements
            )
            self.assertNotRegex(roster_text, r"\b000-\d{7}\b")

    def test_admin_can_see_saved_volunteer_phone_number(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            app, temp_path = self.create_app(temp_dir, "admin")
            roster_path = temp_path / "volunteers.csv"
            write_records(
                roster_path,
                ["Name", "Location", "Skills", "Transport", "Availability", "Phone"],
                [{
                    "Name": "Demo Volunteer",
                    "Location": "Muar",
                    "Skills": "First aid",
                    "Transport": "Car",
                    "Availability": "Yes",
                    "Phone": "012-1112222",
                }],
            )
            app.session_state["volunteer_dataset_path"] = str(roster_path)
            self.sign_in(app, "admin")
            admin_text = "\n".join(
                str(element.value)
                for elements in (app.markdown, app.caption, app.text)
                for element in elements
            )
            self.assertIn("012-1112222", admin_text)

            app.button(key="nav_volunteers").click().run()
            self.assertFalse(app.exception)

            roster_text = "\n".join(
                str(element.value)
                for elements in (app.markdown, app.caption, app.text)
                for element in elements
            )
            self.assertIn("012-1112222", roster_text)
            self.assertNotRegex(roster_text, r"\b000-\d{7}\b")

    def test_assigned_reports_page_shows_activities_without_volunteer_roster(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            app, temp_path = self.create_app(temp_dir, "volunteer")
            roster_path = temp_path / "volunteers.csv"
            write_records(
                roster_path,
                ["Name", "Location", "Skills", "Transport", "Availability", "Phone"],
                [
                    {
                        "Name": "Demo Volunteer",
                        "Location": "Muar",
                        "Skills": "First aid",
                        "Transport": "Car",
                        "Availability": "Yes",
                        "Phone": "012-3456789",
                    },
                    {
                        "Name": "Teammate Volunteer",
                        "Location": "Pagoh",
                        "Skills": "Logistics",
                        "Transport": "Van",
                        "Availability": "No",
                        "Phone": "012-9998888",
                    },
                ],
            )
            app.session_state["volunteer_dataset_path"] = str(roster_path)
            activities_path = temp_path / "activities.csv"
            write_records(
                activities_path,
                COMMUNITY_COLUMNS["volunteer_activities"],
                [
                    {
                        "record_id": "approved-event",
                        "volunteer_username": "event-organizer",
                        "volunteer_name": "Event Organizer",
                        "title": "Volunteer lunch",
                        "activity_type": "Meal together",
                        "activity_date": "2027-01-01",
                        "activity_time": "12:00",
                        "location": "Muar Hall",
                        "description": "Bring a dish to share.",
                        "status": "Approved",
                        "attendees": "[]",
                        "submitted_at": "2026-12-01T10:00:00+08:00",
                    },
                    {
                        "record_id": "pending-event",
                        "volunteer_username": "event-organizer",
                        "volunteer_name": "Event Organizer",
                        "title": "Unapproved event",
                        "activity_type": "Community activity",
                        "activity_date": "2027-01-02",
                        "activity_time": "12:00",
                        "location": "Muar Hall",
                        "description": "",
                        "status": "Pending",
                        "attendees": "[]",
                        "submitted_at": "2026-12-01T11:00:00+08:00",
                    },
                ],
            )
            assignments_path = temp_path / "activity_assignments.csv"
            write_records(
                assignments_path,
                [
                    "record_id",
                    "activity_id",
                    "volunteer_usernames",
                    "assigned_by_username",
                    "assigned_at",
                ],
                [{
                    "record_id": "approved-event",
                    "activity_id": "approved-event",
                    "volunteer_usernames": json.dumps([VOLUNTEER_USERNAME]),
                    "assigned_by_username": ADMIN_USERNAME,
                    "assigned_at": "2026-12-01T10:00:00+08:00",
                }],
            )
            self.sign_in(app, "volunteer")
            self.assertFalse(app.exception)

            rendered = "\n".join(
                str(element.value)
                for elements in (
                    app.markdown,
                    app.caption,
                    app.text,
                    app.dataframe,
                    app.button,
                )
                for element in elements
            )
            dashboard_headings = "\n".join(
                str(element.value) for element in app.subheader
            )
            self.assertIn("Volunteer activities", dashboard_headings)
            self.assertNotIn("My assigned PPS", dashboard_headings)
            self.assertIn("Volunteer lunch", rendered)
            self.assertIn("Meal together", rendered)
            self.assertNotIn("Unapproved event", rendered)
            self.assertNotIn("No PPS assignments have been made to you yet.", rendered)
            self.assertNotIn("Current volunteer information", dashboard_headings)
            self.assertNotIn("Teammate Volunteer", rendered)
            self.assertNotIn("Event Organizer", rendered)
            self.assertNotIn("012-3456789", rendered)
            self.assertNotIn("012-9998888", rendered)
            self.assertIn("Assignment status", rendered)
            self.assertIn("Attendance status", rendered)
            self.assertIn("Assigned", rendered)
            self.assertIn("Not attending", rendered)
            self.assertIn(
                "Being assigned does not confirm attendance; use the RSVP button below.",
                rendered,
            )
            button_labels = {button.label for button in app.button}
            self.assertIn("Yes, I'll attend", button_labels)
            self.assertNotIn("No, I won't attend", button_labels)
            self.assertIn("volunteer_tasks_to_community", {
                button.key for button in app.button
            })

            app.button(key="volunteer_dashboard_rsvp_approved-event").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(
                app.button(key="volunteer_dashboard_rsvp_approved-event").label,
                "No, I won't attend",
            )
            with activities_path.open(encoding="utf-8-sig", newline="") as csv_file:
                saved_activity = next(csv.DictReader(csv_file))
            self.assertEqual(
                json.loads(saved_activity["attendees"]),
                [VOLUNTEER_USERNAME],
            )

            app.button(key="volunteer_dashboard_rsvp_approved-event").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(
                app.button(key="volunteer_dashboard_rsvp_approved-event").label,
                "Yes, I'll attend",
            )
            with activities_path.open(encoding="utf-8-sig", newline="") as csv_file:
                saved_activity = next(csv.DictReader(csv_file))
            self.assertEqual(json.loads(saved_activity["attendees"]), [])

            app.button(key="volunteer_tasks_to_community").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["page"], "community")
            self.assertIn(
                "community_activity_title",
                {widget.key for widget in app.text_input},
            )

    def test_admin_assigns_volunteers_to_pps(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            app, temp_path = self.create_app(temp_dir, "admin")
            pps_path = temp_path / "pps.csv"
            write_records(
                pps_path,
                [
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
                ],
                [
                    {
                        "origin_location": "Muar",
                        "nearest_rank": "1",
                        "pps_id": "PPS-TEST-1",
                        "pps_name": "Muar Community Hall",
                        "pps_address": "1 Test Street, Muar",
                        "pps_lat": "2.0",
                        "pps_lon": "102.5",
                        "distance_km": "1.0",
                        "est_travel_time_mins": "5",
                        "pps_status": "Open",
                        "facilities": "Water",
                    },
                    {
                        "origin_location": "Muar",
                        "nearest_rank": "2",
                        "pps_id": "PPS-PRIVATE",
                        "pps_name": "Private Test Centre",
                        "pps_address": "2 Test Street, Muar",
                        "pps_lat": "2.1",
                        "pps_lon": "102.6",
                        "distance_km": "2.0",
                        "est_travel_time_mins": "10",
                        "pps_status": "Open",
                        "facilities": "Water",
                    },
                ],
            )
            assignments_path = temp_path / "pps_assignments.csv"
            app.session_state["pps_dataset_path"] = str(pps_path)
            self.sign_in(app, "admin")
            app.selectbox(key="pps_assignment_volunteer").set_value(
                VOLUNTEER_USERNAME
            )
            app.selectbox(key="pps_assignment_centre").set_value("PPS-TEST-1")
            app.form_submit_button(key="save_pps_assignment").click().run()
            self.assertFalse(app.exception)

            with assignments_path.open(
                encoding="utf-8-sig",
                newline="",
            ) as csv_file:
                saved_assignments = list(csv.DictReader(csv_file))
            self.assertEqual(len(saved_assignments), 1)
            self.assertEqual(
                saved_assignments[0]["volunteer_username"],
                VOLUNTEER_USERNAME,
            )
            self.assertEqual(saved_assignments[0]["pps_id"], "PPS-TEST-1")

            saved_assignments.append({
                "record_id": "other-volunteer::PPS-PRIVATE",
                "volunteer_username": "other-volunteer",
                "volunteer_name": "Other Volunteer",
                "pps_id": "PPS-PRIVATE",
                "pps_name": "Private Test Centre",
                "pps_address": "2 Test Street, Muar",
                "status": "Assigned",
                "assigned_by_username": ADMIN_USERNAME,
                "assigned_at": "2026-12-05T00:00:00+08:00",
            })
            write_records(
                assignments_path,
                COMMUNITY_COLUMNS["volunteer_pps_assignments"],
                saved_assignments,
            )

            volunteer_app, _ = self.create_app(temp_dir, "volunteer")
            volunteer_app.session_state["pps_dataset_path"] = str(pps_path)
            self.sign_in(volunteer_app, "volunteer")
            self.assertFalse(volunteer_app.exception)
            volunteer_text = "\n".join(
                str(element.value)
                for elements in (
                    volunteer_app.markdown,
                    volunteer_app.caption,
                    volunteer_app.text,
                )
                for element in elements
            )
            self.assertIn("PPS-TEST-1", volunteer_text)
            self.assertIn("1 Test Street, Muar", volunteer_text)
            self.assertNotIn("PPS-PRIVATE", volunteer_text)

            app.session_state["page"] = "portal"
            app.run()
            app.button(
                key="unassign_pps_demo-volunteer::PPS-TEST-1"
            ).click().run()
            self.assertFalse(app.exception)
            with assignments_path.open(
                encoding="utf-8-sig",
                newline="",
            ) as csv_file:
                updated_assignments = list(csv.DictReader(csv_file))
            own_assignment = next(
                assignment
                for assignment in updated_assignments
                if assignment["record_id"] == "demo-volunteer::PPS-TEST-1"
            )
            self.assertEqual(own_assignment["status"], "Unassigned")

    def test_unauthenticated_user_is_redirected_from_community_page(self):
        app_path = Path(__file__).with_name("app.py")
        app = AppTest.from_file(str(app_path), default_timeout=60)
        app.secrets["supabase"] = {}
        app.secrets["auth"] = {
            "admin_username": ADMIN_USERNAME,
            "admin_password": ADMIN_PASSWORD,
        }
        app.session_state["page"] = "community"
        app.session_state["entry_role"] = "user"
        app.run()

        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["page"], "portal")
        self.assertTrue(app.text_input)
        with self.assertRaises(KeyError):
            app.get_by_key("community_activity_title")


if __name__ == "__main__":
    unittest.main()
