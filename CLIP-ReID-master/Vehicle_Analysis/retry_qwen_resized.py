
import base64
import json
import time
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image

from run_batch import IMAGE_DIR, PROMPT, MODELS

PROJECT_DIR = Path(__file__).parent
FAILED_LIST = PROJECT_DIR / "evaluation" / "qwen_failed_images.txt"
OUTPUT_DIR = PROJECT_DIR / "qwen_results"

MODEL = "qwen2.5vl:3b"
API_URL = "http://127.0.0.1:11434/api/generate"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

failed_images = [
    line.strip()
    for line in FAILED_LIST.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

print("Images to recover:", len(failed_images))

for index, filename in enumerate(failed_images, start=1):
    output_file = OUTPUT_DIR / f"{Path(filename).stem}.json"
    image_path = Path(IMAGE_DIR) / filename

    if output_file.exists():
        print(f"[{index}/{len(failed_images)}] Already exists: {filename}")
        continue

    if not image_path.exists():
        print(f"[{index}/{len(failed_images)}] IMAGE NOT FOUND: {filename}")
        continue

    print(f"\n[{index}/{len(failed_images)}] Processing: {filename}")

    success = False

    for attempt in range(1, 6):
        try:
            # Resize in memory; original image remains unchanged.
            with Image.open(image_path) as original:
                image = original.convert("RGB")
                image.thumbnail((256, 256))

                buffer = BytesIO()
                image.save(buffer, format="JPEG", quality=90)
                image_data = base64.b64encode(
                    buffer.getvalue()
                ).decode("utf-8")

            payload = {
                "model": MODEL,
                "prompt": PROMPT,
                "images": [image_data],
                "stream": False,
                "format": "json",
                "options": {
                    "temperature": 0
                }
            }

            response = requests.post(
                API_URL,
                json=payload,
                timeout=(30, 900)
            )

            response.raise_for_status()
            result = response.json()

            answer = json.loads(result["response"])

            output = {
                "image": filename,
                "model": MODEL,
                "analysis": answer
            }

            output_file.write_text(
                json.dumps(output, indent=4, ensure_ascii=False),
                encoding="utf-8"
            )

            print(f"SUCCESS: {filename}")
            success = True
            break

        except Exception as error:
            print(f"Attempt {attempt}/5 failed: {error}")

            if attempt < 5:
                time.sleep(10)

    if not success:
        print(f"FAILED AFTER 5 ATTEMPTS: {filename}")

print("\nQWEN RECOVERY FINISHED.")
