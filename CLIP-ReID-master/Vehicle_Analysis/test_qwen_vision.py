
import base64
import requests
from pathlib import Path

image_path = Path(__file__).parent / "test_last_failed.jpg"

with open(image_path, "rb") as f:
    image_data = base64.b64encode(f.read()).decode("utf-8")

payload = {
    "model": "qwen2.5vl:3b",
    "prompt": "Describe the visible vehicle, its color, and viewpoint.",
    "images": [image_data],
    "stream": False
}

try:
    response = requests.post(
        "http://127.0.0.1:11434/api/generate",
        json=payload,
        timeout=(30, 900)
    )

    print("HTTP status:", response.status_code)
    print(response.text)

    response.raise_for_status()

except Exception as error:
    print("TEST FAILED:", error)
