import json
import unittest
from unittest.mock import patch

from gemini_api import generate_content


class GeminiApiTest(unittest.TestCase):
    def test_sends_gemini_request_and_returns_text(self):
        response_body = {
            "candidates": [
                {"content": {"parts": [{"text": "Please stay safe."}]}}
            ]
        }
        with patch("gemini_api.urllib.request.urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = (
                json.dumps(response_body).encode("utf-8")
            )
            reply = generate_content(
                "You are a helpful assistant.",
                '{"report":"Flood in Muar"}',
                "test-api-key",
                "gemini-3.5-flash-lite",
            )

        self.assertEqual(reply, "Please stay safe.")
        request = urlopen.call_args.args[0]
        self.assertIn(
            "/models/gemini-3.5-flash-lite:generateContent",
            request.full_url,
        )
        self.assertEqual(request.get_header("X-goog-api-key"), "test-api-key")
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(
            payload["systemInstruction"]["parts"][0]["text"],
            "You are a helpful assistant.",
        )
        self.assertEqual(
            payload["contents"][0]["parts"][0]["text"],
            '{"report":"Flood in Muar"}',
        )

    def test_rejects_response_without_generated_text(self):
        with patch("gemini_api.urllib.request.urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = (
                b'{"candidates":[]}'
            )
            with self.assertRaisesRegex(RuntimeError, "unexpected response"):
                generate_content("system", "prompt", "test-api-key", "gemini-model")


if __name__ == "__main__":
    unittest.main()
