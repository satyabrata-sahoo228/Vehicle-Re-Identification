
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

BASE_DIR = Path(__file__).parent
QWEN_DIR = BASE_DIR / "qwen_results"
LLAMA_DIR = BASE_DIR / "llama_results"
EVAL_DIR = BASE_DIR / "evaluation"

EVAL_DIR.mkdir(exist_ok=True)

CATEGORICAL_FIELDS = [
    "vehicle_type",
    "primary_color",
    "viewpoint",
    "image_quality_or_occlusion",
]

def load_result(path):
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

categorical_rows = []
feature_rows = []

# Load all paired observations.
paired_data = []

for name in common_names:
    qwen = load_result(qwen_files[name])
    llama = load_result(llama_files[name])

    paired_data.append((name, qwen, llama))

# Cohen's Kappa for each categorical attribute.
for field in CATEGORICAL_FIELDS:
    qwen_values = []
    llama_values = []

    for name, qwen, llama in paired_data:
        q = qwen.get(field)
        l = llama.get(field)

        if q is None or l is None:
            continue

        qwen_values.append(str(q).strip().lower())
        llama_values.append(str(l).strip().lower())

    if len(qwen_values) == 0:
        score = None
    else:
        score = cohen_kappa_score(qwen_values, llama_values)

    categorical_rows.append({
        "attribute": field,
        "paired_images": len(qwen_values),
        "cohens_kappa": score
    })

# Binary Cohen's Kappa for each visible feature.
all_features = set()

for name, qwen, llama in paired_data:
    all_features.update(
        str(x).strip().lower()
        for x in qwen.get("visible_features", [])
    )
    all_features.update(
        str(x).strip().lower()
        for x in llama.get("visible_features", [])
    )

for feature in sorted(all_features):
    qwen_values = []
    llama_values = []

    for name, qwen, llama in paired_data:
        q_features = {
            str(x).strip().lower()
            for x in qwen.get("visible_features", [])
        }
        l_features = {
            str(x).strip().lower()
            for x in llama.get("visible_features", [])
        }

        qwen_values.append(int(feature in q_features))
        llama_values.append(int(feature in l_features))

    # Kappa is undefined if both systems have no variation
    # for this feature.
    if len(set(qwen_values)) == 1 and len(set(llama_values)) == 1:
        score = None
    else:
        score = cohen_kappa_score(qwen_values, llama_values)

    feature_rows.append({
        "feature": feature,
        "cohens_kappa": score,
        "qwen_present": sum(qwen_values),
        "llama_present": sum(llama_values),
    })

categorical_df = pd.DataFrame(categorical_rows)
features_df = pd.DataFrame(feature_rows)

categorical_df.to_csv(
    EVAL_DIR / "cohens_kappa_categorical.csv",
    index=False
)

features_df.to_csv(
    EVAL_DIR / "cohens_kappa_visible_features.csv",
    index=False
)

valid_categorical = categorical_df["cohens_kappa"].dropna()
valid_features = features_df["cohens_kappa"].dropna()

summary = {
    "matched_images": len(common_names),
    "categorical_results": categorical_rows,
    "average_categorical_kappa": (
        float(valid_categorical.mean())
        if len(valid_categorical) else None
    ),
    "visible_feature_results": feature_rows,
    "average_visible_feature_kappa": (
        float(valid_features.mean())
        if len(valid_features) else None
    ),
}

with open(
    EVAL_DIR / "cohens_kappa_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4, ensure_ascii=False)

print("\nCOHEN'S KAPPA RESULTS")
print(categorical_df.to_string(index=False))
print("\nAverage categorical Kappa:",
      summary["average_categorical_kappa"])
print("Average visible-feature Kappa:",
      summary["average_visible_feature_kappa"])

print("\nSaved reports in:", EVAL_DIR)
