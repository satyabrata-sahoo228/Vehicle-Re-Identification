
import base64
import json
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image

from run_batch import PROMPT, IMAGE_DIR

filename = "0065_c004_00060115_0.jpg"
image_path = Path(IMAGE_DIR) / filename
output_file = Path(__file__).parent / "qwen_results" / (
    Path(filename).stem + ".json"
)

if output_file.exists():
    print("Result already exists. Nothing overwritten.")
    raise SystemExit

with Image.open(image_path) as original:
    image = original.convert("RGB")
    image.thumbnail((256, 256))

    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    image_data = base64.b64encode(buffer.getvalue()).decode("utf-8")

payload = {
    "model": "qwen2.5vl:3b",
    "prompt": PROMPT,
    "images": [image_data],
    "stream": False,
    "format": "json",
    "options": {"temperature": 0}
}

response = requests.post(
    "http://127.0.0.1:11434/api/generate",
    json=payload,
    timeout=(30, 900)
)
response.raise_for_status()

answer = json.loads(response.json()["response"])

result = {
    "image": filename,
    "model": "qwen2.5vl:3b",
    "analysis": answer
}

output_file.write_text(
    json.dumps(result, indent=4, ensure_ascii=False),
    encoding="utf-8"
)

print("SUCCESS:", filename)
print("Saved:", output_file)
