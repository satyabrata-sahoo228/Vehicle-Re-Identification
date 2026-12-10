
import json
from pathlib import Path

import pandas as pd
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

BASE_DIR = Path(__file__).parent
QWEN_DIR = BASE_DIR / "qwen_results"
LLAMA_DIR = BASE_DIR / "llama_results"
EVAL_DIR = BASE_DIR / "evaluation"

EVAL_DIR.mkdir(exist_ok=True)

smooth = SmoothingFunction().method1

# Convert structured JSON into a consistent text description.
def make_description(analysis):
    vehicle_type = str(analysis.get("vehicle_type", ""))
    color = str(analysis.get("primary_color", ""))
    viewpoint = str(analysis.get("viewpoint", ""))
    quality = str(analysis.get("image_quality_or_occlusion", ""))

    features = analysis.get("visible_features", [])
    if not isinstance(features, list):
        features = []

    features = sorted(str(x) for x in features)

    uncertainties = analysis.get("uncertainties", [])
    if not isinstance(uncertainties, list):
        uncertainties = []

    uncertainties = sorted(str(x) for x in uncertainties)

    description = (
        f"vehicle type {vehicle_type} "
        f"primary color {color} "
        f"visible features {' '.join(features)} "
        f"viewpoint {viewpoint} "
        f"image quality or occlusion {quality} "
        f"uncertainties {' '.join(uncertainties)}"
    )

    return description.lower().split()


def load_analysis(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return data["analysis"]


qwen_files = {p.stem: p for p in QWEN_DIR.glob("*.json")}
llama_files = {p.stem: p for p in LLAMA_DIR.glob("*.json")}

common_names = sorted(set(qwen_files) & set(llama_files))

print("Matched images:", len(common_names))

if len(common_names) != 1000:
    raise ValueError(
        f"Expected 1000 matched images, found {len(common_names)}"
    )

weights = {
    "BLEU_1": (1, 0, 0, 0),
    "BLEU_2": (0.5, 0.5, 0, 0),
    "BLEU_3": (1/3, 1/3, 1/3, 0),
    "BLEU_4": (0.25, 0.25, 0.25, 0.25),
}

rows = []

for index, name in enumerate(common_names, start=1):
    qwen_analysis = load_analysis(qwen_files[name])
    llama_analysis = load_analysis(llama_files[name])

    qwen_tokens = make_description(qwen_analysis)
    llama_tokens = make_description(llama_analysis)

    # Calculate both reference directions.
    # Average the two directional scores for each image.
    scores = {}

    for metric, weight in weights.items():
        qwen_hypothesis = sentence_bleu(
            [llama_tokens],
            qwen_tokens,
            weights=weight,
            smoothing_function=smooth
        )

        llama_hypothesis = sentence_bleu(
            [qwen_tokens],
            llama_tokens,
            weights=weight,
            smoothing_function=smooth
        )

        scores[metric] = (qwen_hypothesis + llama_hypothesis) / 2

    rows.append({
        "image": name + ".jpg",
        **scores
    })

    if index % 100 == 0:
        print(f"Processed {index}/1000 images")

# Save individual image scores.
df = pd.DataFrame(rows)

per_image_file = EVAL_DIR / "bleu_per_image.csv"
df.to_csv(per_image_file, index=False)

# Calculate arithmetic mean across all 1000 images.
summary = {
    "matched_images": len(df),
    "method": (
        "Per-image sentence BLEU; average of Qwen-as-hypothesis "
        "and Llama-as-hypothesis directions; NLTK method1 smoothing"
    ),
    "average_bleu_scores": {
        metric: float(df[metric].mean())
        for metric in weights
    }
}

summary_file = EVAL_DIR / "bleu_summary.json"

with open(summary_file, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

print("\nAVERAGE BLEU SCORES")
for metric, score in summary["average_bleu_scores"].items():
    print(f"{metric}: {score:.6f}")

print("\nSaved per-image results:", per_image_file)
print("Saved summary:", summary_file)
