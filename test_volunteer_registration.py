import csv
import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class VolunteerRegistrationTest(unittest.TestCase):
    def test_first_visit_prompts_for_a_role(self):
        app_path = Path(__file__).with_name("app.py")
        app = AppTest.from_file(str(app_path), default_timeout=45)
        app.run()
        self.assertFalse(app.exception)
        self.assertIsNotNone(app.get_by_key("enter_as_user"))
        self.assertIsNotNone(app.get_by_key("enter_as_volunteer"))
        self.assertIsNotNone(app.get_by_key("enter_as_admin"))
        self.assertEqual(len(app.text_input), 0)

        app.button(key="enter_as_user").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["page"], "home")
        self.assertEqual(app.session_state["entry_role"], "user")
        self.assertEqual(len(app.text_input), 0)

    def test_volunteer_entry_does_not_accept_admin_credentials(self):
        app_path = Path(__file__).with_name("app.py")
        app = AppTest.from_file(str(app_path), default_timeout=45)
        app.secrets["auth"] = {
            "admin_username": "test-admin",
            "admin_password": "test-password-for-test",
        }
        app.secrets["supabase"] = {}
        app.run()
        app.button(key="enter_as_volunteer").click().run()
        self.assertFalse(app.exception)

        app.text_input[0].set_value("test-admin")
        app.text_input[1].set_value("test-password-for-test")
        app.form_submit_button[0].click().run()
        self.assertFalse(app.exception)
        self.assertIsNone(app.session_state["auth_user"])
        self.assertTrue(app.error)

    def test_registration_is_saved_as_pending_application(self):
        app_path = Path(__file__).with_name("app.py")
        with tempfile.TemporaryDirectory() as temp_dir:
            volunteer_path = Path(temp_dir) / "volunteers.csv"
            with volunteer_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
                writer = csv.DictWriter(
                    csv_file,
                    fieldnames=["Name", "Location", "Skills", "Transport", "Availability"],
                )
                writer.writeheader()
                writer.writerow({
                    "Name": "Existing Volunteer",
                    "Location": "Pagoh",
                    "Skills": "First Aid",
                    "Transport": "None",
                    "Availability": "Yes",
                })

            app = AppTest.from_file(str(app_path), default_timeout=45)
            app.secrets["supabase"] = {}
            app.session_state["page"] = "volunteers"
            app.session_state["volunteer_dataset_path"] = str(volunteer_path)
            applications_path = Path(temp_dir) / "applications.csv"
            app.session_state["volunteer_applications_path"] = str(applications_path)
            app.run()
            self.assertFalse(app.exception)

            app.text_input(key="volunteer_registration_name").set_value(
                "New Volunteer"
            )
            app.selectbox(key="volunteer_registration_interest").select(
                "Special tasks"
            )
            with self.assertRaises(KeyError):
                app.get_by_key("volunteer_registration_phone")
            app.form_submit_button[0].click().run()
            self.assertFalse(app.exception)
            self.assertTrue(app.success)

            with applications_path.open(encoding="utf-8-sig", newline="") as csv_file:
                reader = csv.DictReader(csv_file)
                applications = list(reader)
            self.assertEqual(len(applications), 1)
            self.assertEqual(applications[0]["name"], "New Volunteer")
            self.assertEqual(applications[0]["phone"], "")
            self.assertEqual(
                applications[0]["volunteer_interest"],
                "Special tasks",
            )
            self.assertEqual(applications[0]["status"], "Pending")

            with volunteer_path.open(encoding="utf-8-sig", newline="") as csv_file:
                saved_volunteers = list(csv.DictReader(csv_file))
            self.assertEqual(len(saved_volunteers), 1)
            self.assertEqual(saved_volunteers[0]["Name"], "Existing Volunteer")

            reopened_app = AppTest.from_file(str(app_path), default_timeout=45)
            reopened_app.secrets["supabase"] = {}
            reopened_app.session_state["page"] = "volunteers"
            reopened_app.session_state["volunteer_dataset_path"] = str(volunteer_path)
            reopened_app.session_state["volunteer_applications_path"] = str(
                applications_path
            )
            reopened_app.run()
            self.assertFalse(reopened_app.exception)
            roster = "\n".join(str(element.value) for element in reopened_app.markdown)
            self.assertNotIn("New Volunteer", roster)

    def test_admin_can_approve_a_pending_volunteer_application(self):
        app_path = Path(__file__).with_name("app.py")
        with tempfile.TemporaryDirectory() as temp_dir:
            volunteer_path = Path(temp_dir) / "volunteers.csv"
            with volunteer_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
                writer = csv.DictWriter(
                    csv_file,
                    fieldnames=[
                        "Name", "Location", "Skills", "Transport", "Availability",
                    ],
                )
                writer.writeheader()
                writer.writerow({
                    "Name": "Existing Volunteer",
                    "Location": "Pagoh",
                    "Skills": "First Aid",
                    "Transport": "None",
                    "Availability": "Yes",
                })

            applications_path = Path(temp_dir) / "applications.csv"
            with applications_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
                writer = csv.DictWriter(
                    csv_file,
                    fieldnames=[
                        "application_id", "name", "phone", "location", "skills",
                        "transport", "volunteer_interest", "availability", "status",
                    ],
                )
                writer.writeheader()
                writer.writerows(
                    [
                        {
                            "application_id": "application-1",
                            "name": "New Volunteer",
                            "phone": "012-3456789",
                            "location": "Pagoh",
                            "skills": "First Aid",
                            "transport": "Car",
                            "volunteer_interest": "Special tasks",
                            "availability": "Yes",
                            "status": "Pending",
                        },
                        {
                            "application_id": "application-2",
                            "name": "Rejected Applicant",
                            "phone": "0000000000",
                            "location": "Muar",
                            "skills": "Driving",
                            "transport": "None",
                            "volunteer_interest": "Emergency response",
                            "availability": "Yes",
                            "status": "Pending",
                        },
                    ]
                )

            app = AppTest.from_file(str(app_path), default_timeout=60)
            app.secrets["supabase"] = {}
            app.secrets["auth"] = {
                "admin_username": "test-admin",
                "admin_password": "test-password-for-test",
            }
            app.session_state["page"] = "portal"
            app.session_state["entry_role"] = "admin"
            app.session_state["volunteer_dataset_path"] = str(volunteer_path)
            app.session_state["volunteer_applications_path"] = str(applications_path)
            app.run()
            self.assertFalse(app.exception)
            app.text_input[0].set_value("test-admin")
            app.text_input[1].set_value("test-password-for-test")
            app.form_submit_button[0].click().run()
            self.assertFalse(app.exception)
            admin_text = "\n".join(
                str(element.value)
                for elements in (app.markdown, app.caption, app.text)
                for element in elements
            )
            self.assertNotIn("0000000000", admin_text)

            app.button(key="approve_volunteer_application-1").click().run()
            self.assertFalse(app.exception)
            app.button(key="reject_volunteer_application-2").click().run()
            self.assertFalse(app.exception)
            with volunteer_path.open(encoding="utf-8-sig", newline="") as csv_file:
                approved_volunteers = list(csv.DictReader(csv_file))
            self.assertEqual(len(approved_volunteers), 2)
            self.assertEqual(approved_volunteers[1]["Name"], "New Volunteer")
            self.assertEqual(
                approved_volunteers[1]["Application ID"],
                "application-1",
            )
            self.assertEqual(
                approved_volunteers[1]["Volunteer Interest"],
                "Special tasks",
            )
            with applications_path.open(encoding="utf-8-sig", newline="") as csv_file:
                saved_applications = list(csv.DictReader(csv_file))
            self.assertEqual(saved_applications[0]["status"], "Approved")
            self.assertEqual(saved_applications[1]["status"], "Rejected")

    def test_admin_can_bulk_create_accounts_for_missing_roster_volunteers(self):
        app_path = Path(__file__).with_name("app.py")
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            volunteer_path = temp_path / "volunteers.csv"
            with volunteer_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
                writer = csv.DictWriter(
                    csv_file,
                    fieldnames=[
                        "Name",
                        "Location",
                        "Skills",
                        "Transport",
                        "Availability",
                    ],
                )
                writer.writeheader()
                writer.writerows(
                    [
                        {
                            "Name": "Existing Volunteer",
                            "Location": "Pagoh",
                            "Skills": "First Aid",
                            "Transport": "None",
                            "Availability": "Yes",
                        },
                        {
                            "Name": "New Roster Volunteer",
                            "Location": "Muar",
                            "Skills": "Driving",
                            "Transport": "Car",
                            "Availability": "Yes",
                        },
                    ]
                )

            users_path = temp_path / "users.csv"
            with users_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
                writer = csv.DictWriter(
                    csv_file,
                    fieldnames=[
                        "username",
                        "display_name",
                        "role",
                        "password_hash",
                        "active",
                        "claimed",
                        "phone",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "username": "existing.volunteer",
                        "display_name": "Existing Volunteer",
                        "role": "volunteer",
                        "password_hash": "salt$hash",
                        "active": "true",
                        "claimed": "true",
                        "phone": "",
                    }
                )

            app = AppTest.from_file(str(app_path), default_timeout=60)
            app.secrets["supabase"] = {}
            app.secrets["auth"] = {
                "admin_username": "test-admin",
                "admin_password": "test-password-for-test",
            }
            app.session_state["page"] = "portal"
            app.session_state["entry_role"] = "admin"
            app.session_state["user_accounts_path"] = str(users_path)
            app.session_state["volunteer_dataset_path"] = str(volunteer_path)
            app.run()
            self.assertFalse(app.exception)
            app.text_input[0].set_value("test-admin")
            app.text_input[1].set_value("test-password-for-test")
            app.form_submit_button[0].click().run()
            self.assertFalse(app.exception)

            app.checkbox(key="confirm_bulk_account_creation").set_value(True)
            app.form_submit_button(
                key="provision_missing_volunteer_accounts"
            ).click().run()
            self.assertFalse(app.exception)

            with users_path.open(encoding="utf-8-sig", newline="") as csv_file:
                users = list(csv.DictReader(csv_file))
            self.assertEqual(len(users), 2)
            created_user = next(
                user for user in users if user["display_name"] == "New Roster Volunteer"
            )
            self.assertTrue(created_user["active"])
            self.assertNotEqual(created_user["password_hash"], "")
            self.assertNotIn(
                app.session_state["bulk_volunteer_credentials"][0][
                    "temporary_password"
                ],
                created_user["password_hash"],
            )
            self.assertEqual(
                app.session_state["bulk_volunteer_credentials"][0]["username"],
                created_user["username"],
            )
            self.assertIsNotNone(
                app.get_by_key("download_bulk_volunteer_credentials")
            )
            app.button(key="staff_sign_out").click().run()
            self.assertFalse(app.exception)
            self.assertNotIn(
                "bulk_volunteer_credentials",
                app.session_state,
            )


if __name__ == "__main__":
    unittest.main()
