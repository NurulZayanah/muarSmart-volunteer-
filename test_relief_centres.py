import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class ReliefCentresTest(unittest.TestCase):
    def test_relief_navigation_shows_filtered_pps_details(self):
        app_path = Path(__file__).with_name("app.py")
        app = AppTest.from_file(str(app_path), default_timeout=30).run()
        self.assertFalse(app.exception)
        app.button(key="enter_as_user").click().run()
        self.assertFalse(app.exception)

        app.button(key="nav_relief").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(
            any("Dewan Maharani Muar" in element.value for element in app.markdown)
        )
        self.assertTrue(
            any("PPS Location Map" in element.value for element in app.markdown)
        )
        self.assertTrue(app.get("component_instance"))

        app.selectbox(key="pps_origin_location").select("Pekan Pagoh").run()
        self.assertFalse(app.exception)
        self.assertTrue(
            any(
                "SMK Sultan Alauddin Riayat Shah 1" in element.value
                for element in app.markdown
            )
        )


if __name__ == "__main__":
    unittest.main()
