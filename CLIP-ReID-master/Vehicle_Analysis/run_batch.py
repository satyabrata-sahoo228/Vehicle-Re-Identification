
import base64
import json
import time
from pathlib import Path

import requests

# --------------------------------------------------
# PATHS AND MODEL SETTINGS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

IMAGE_DIR = Path(r"C:\Users\Admin\VeRi\VeRi\image_train")

QWEN_DIR = PROJECT_DIR / "qwen_results" / "train"
LLAMA_DIR = PROJECT_DIR / "llama_results" / "train"

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"

MODELS = {
    "qwen": {
        "name": "qwen2.5vl:3b",
        "output_dir": QWEN_DIR,
    },
    "llama": {
        "name": "llama3.2-vision:latest",
        "output_dir": LLAMA_DIR,
    },
}

IMAGE_LIMIT = 1000

# --------------------------------------------------
# COMMON PROMPT FOR BOTH MODELS
# --------------------------------------------------

PROMPT = """
Analyze the vehicle visible in this image.

Return only one valid JSON object. Do not include Markdown,
explanations, or text outside the JSON object.

Use exactly these fields:

{
  "vehicle_type": "vehicle category",
  "primary_color": "main visible body color",
  "visible_features": [
    "feature 1",
    "feature 2"
  ],
  "viewpoint": "front / rear / side / front-side / rear-side / top / unclear",
  "image_quality_or_occlusion": "good / moderate / poor / occluded",
  "uncertainties": [
    "uncertain observation"
  ]
}

Rules:
- Describe only what is visually observable.
- Do not guess the manufacturer or model.
- Use "unclear" when an attribute cannot be determined.
- Use [] when there are no notable uncertainties.
- Keep feature descriptions short and specific.
"""

# --------------------------------------------------
# IMAGE SELECTION
# --------------------------------------------------

def get_images():
    extensions = {".jpg", ".jpeg", ".png", ".bmp"}

    images = [
        path for path in IMAGE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in extensions
    ]

    images.sort(key=lambda path: path.name.lower())

    return images[:IMAGE_LIMIT]


# --------------------------------------------------
# CALL OLLAMA
# --------------------------------------------------

def analyze_image(model_name, image_path):

    with open(image_path, "rb") as image_file:
        image_base64 = base64.b64encode(
            image_file.read()
        ).decode("utf-8")

    payload = {
        "model": model_name,
        "prompt": PROMPT,
        "images": [image_base64],
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0
        }
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=(30, 900)
    )

    # Check HTTP response
    if response.status_code != 200:
        raise RuntimeError(
            f"Ollama HTTP error {response.status_code}: "
            f"{response.text[:1000]}"
        )

    # Check whether Ollama returned valid JSON
    try:
        result = response.json()
    except ValueError:
        raise RuntimeError(
            f"Ollama returned invalid or empty JSON. "
            f"Response: {response.text[:1000]}"
        )

    # Check the generated response
    answer = result.get("response", "")

    if not answer.strip():
        raise RuntimeError(
            f"Ollama returned an empty model response. "
            f"Details: {str(result)[:1000]}"
        )

    return answer

# --------------------------------------------------
# PROCESS ONE IMAGE
# --------------------------------------------------


def process_one(model_key, model_info, image_path):

    output_dir = model_info["output_dir"]
    output_path = output_dir / f"{image_path.stem}.json"

    # Do not repeat completed work
    if output_path.exists():
        return "SKIPPED"

    resized_path = output_dir / f"{image_path.stem}_retry.jpg"

    try:
        # First, try the original image three times
        for attempt in range(1, 4):
            try:
                answer = analyze_image(
                    model_info["name"],
                    image_path
                )

                parsed_answer = json.loads(answer)

                output_data = {
                    "image": image_path.name,
                    "model": model_info["name"],
                    "analysis": parsed_answer
                }

                with open(output_path, "w", encoding="utf-8") as file:
                    json.dump(
                        output_data,
                        file,
                        indent=4,
                        ensure_ascii=False
                    )

                return "SUCCESS"

            except Exception as error:
                print(f"  Original attempt {attempt}/3 failed: {error}")

                if attempt < 3:
                    time.sleep(5)

        # If original attempts fail, resize the image
        print("  Trying resized image...")

        from PIL import Image

        with Image.open(image_path) as img:
            img = img.convert("RGB")
            img.thumbnail((256, 256))
            img.save(resized_path, "JPEG", quality=90)

        # Retry once with the resized image
        answer = analyze_image(
            model_info["name"],
            resized_path
        )

        parsed_answer = json.loads(answer)

        output_data = {
            "image": image_path.name,
            "model": model_info["name"],
            "analysis": parsed_answer
        }

        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(
                output_data,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("  Resized-image recovery successful!")
        return "SUCCESS"

    except Exception as error:
        print(f"  Resized-image recovery failed: {error}")
        return "FAILED"

    finally:
        if resized_path.exists():
            resized_path.unlink()



# --------------------------------------------------
# MAIN BATCH PROCESS
# --------------------------------------------------

def main():

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"Image folder not found: {IMAGE_DIR}"
        )

    for model_info in MODELS.values():
        model_info["output_dir"].mkdir(
            parents=True,
            exist_ok=True
        )

    images = get_images()

    if len(images) != IMAGE_LIMIT:
        raise RuntimeError(
            f"Expected {IMAGE_LIMIT} images, found {len(images)}."
        )

    print("=" * 55)
    print("VEHICLE IMAGE BATCH ANALYSIS")
    print("=" * 55)

    print(f"Images selected: {len(images)}")
    print(f"First image: {images[0].name}")
    print(f"Last image:  {images[-1].name}")

    print("\nModels:")
    for key, info in MODELS.items():
        print(f"{key}: {info['name']}")

    print("\nProcessing will start in 5 seconds...")
    time.sleep(5)

    for model_key, model_info in MODELS.items():

        print("\n" + "=" * 55)
        print(f"STARTING MODEL: {model_info['name']}")
        print("=" * 55)

        success = 0
        skipped = 0
        failed = 0

        for index, image_path in enumerate(images, start=1):

            print(
                f"[{index}/{len(images)}] "
                f"{image_path.name}",
                end=" ... ",
                flush=True
            )

            status = process_one(
                model_key,
                model_info,
                image_path
            )

            print(status)

            if status == "SUCCESS":
                success += 1
            elif status == "SKIPPED":
                skipped += 1
            else:
                failed += 1

        print(f"\n{model_key.upper()} SUMMARY")
        print(f"Successful: {success}")
        print(f"Skipped:    {skipped}")
        print(f"Failed:     {failed}")

    print("\n" + "=" * 55)
    print("BATCH PROCESSING FINISHED")
    print("=" * 55)


if __name__ == "__main__":
    main()
