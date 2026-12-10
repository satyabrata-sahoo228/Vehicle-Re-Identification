
import json
import time
from pathlib import Path

from run_batch import (
    IMAGE_DIR,
    MODELS,
    analyze_image,
)

PROJECT_DIR = Path(__file__).resolve().parent

FAILED_LIST = PROJECT_DIR / "evaluation" / "qwen_failed_images.txt"
OUTPUT_DIR = PROJECT_DIR / "qwen_results"

MODEL_NAME = MODELS["qwen"]["name"]


def main():

    failed_images = [
        name.strip()
        for name in FAILED_LIST.read_text(
            encoding="utf-8"
        ).splitlines()
        if name.strip()
    ]

    print("Qwen recovery process")
    print("Images to retry:", len(failed_images))

    success = 0
    failed = 0

    for index, image_name in enumerate(failed_images, start=1):

        image_path = IMAGE_DIR / image_name
        output_path = OUTPUT_DIR / f"{image_path.stem}.json"

        # Preserve any result that already exists
        if output_path.exists():
            print(f"[{index}] SKIPPED: {image_name}")
            continue

        if not image_path.exists():
            print(f"[{index}] IMAGE NOT FOUND: {image_name}")
            failed += 1
            continue

        completed = False

        for attempt in range(1, 6):

            try:
                print(
                    f"[{index}/{len(failed_images)}] "
                    f"{image_name} - attempt {attempt}/5"
                )

                answer = analyze_image(
                    MODEL_NAME,
                    image_path
                )

                parsed_answer = json.loads(answer)

                output_data = {
                    "image": image_name,
                    "model": MODEL_NAME,
                    "analysis": parsed_answer
                }

                with open(
                    output_path,
                    "w",
                    encoding="utf-8"
                ) as file:
                    json.dump(
                        output_data,
                        file,
                        indent=4,
                        ensure_ascii=False
                    )

                print("SUCCESS")
                success += 1
                completed = True
                break

            except Exception as error:
                print("ERROR:", error)
                time.sleep(10)

        if not completed:
            print("FAILED:", image_name)
            failed += 1

    print("\nRECOVERY SUMMARY")
    print("Recovered:", success)
    print("Still failed:", failed)


if __name__ == "__main__":
    main()
