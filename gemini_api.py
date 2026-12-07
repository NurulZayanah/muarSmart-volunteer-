import json
import urllib.error
import urllib.parse
import urllib.request


def generate_content(
    system_instruction: str,
    user_content: str,
    api_key: str,
    model: str,
) -> str:
    api_key = api_key.strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is empty.")
    model = model.strip()
    if not model:
        raise RuntimeError("GEMINI_MODEL is empty.")

    endpoint = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{urllib.parse.quote(model, safe='')}:generateContent"
    )
    payload = {
        "systemInstruction": {"parts": [{"text": system_instruction}]},
        "contents": [{"role": "user", "parts": [{"text": user_content}]}],
        "generationConfig": {"maxOutputTokens": 256},
    }
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"Gemini API returned HTTP {error.code}.") from error
    except urllib.error.URLError as error:
        raise RuntimeError(
            f"Could not connect to the Gemini API: {error.reason}"
        ) from error
    except TimeoutError as error:
        raise RuntimeError("Gemini API request timed out.") from error
    except json.JSONDecodeError as error:
        raise RuntimeError("Gemini API returned an invalid response.") from error

    try:
        parts = result["candidates"][0]["content"]["parts"]
        reply = "".join(
            part["text"]
            for part in parts
            if isinstance(part.get("text"), str)
        ).strip()
    except (KeyError, IndexError, AttributeError, TypeError) as error:
        raise RuntimeError("Gemini API returned an unexpected response.") from error
    if not reply:
        raise RuntimeError("Gemini API returned an empty reply.")
    return reply
