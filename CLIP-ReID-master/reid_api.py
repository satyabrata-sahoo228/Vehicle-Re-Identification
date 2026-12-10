import os
import threading
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms as T
from PIL import Image

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

from config import cfg
from datasets.make_dataloader_clipreid import __factory
from datasets.bases import ImageDataset
from model.make_model_clipreid import make_model
from analysis_api import register_analysis


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

CONFIG_FILE = BASE_DIR / "configs" / "veri" / "vit_prom_a2000.yml"

CHECKPOINT = (
    BASE_DIR
    / "outputs"
    / "veri_vit_prom_a2000"
    / "ViT-B-16_60.pth"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = Flask(__name__)
CORS(app)
register_analysis(app)

inference_lock = threading.Lock()

model = None
gallery_features = None
gallery_paths = []
dataset = None


# --------------------------------------------------
# 2. LOAD MODEL AND DATASET
# --------------------------------------------------

def initialize_model():

    global model
    global gallery_features
    global gallery_paths
    global dataset

    print("\nLoading CLIP-ReID configuration...")

    if not CONFIG_FILE.exists():
        raise FileNotFoundError(f"Config not found: {CONFIG_FILE}")

    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

    cfg.merge_from_file(str(CONFIG_FILE))

    print("Configuration loaded.")

    print("\nLoading VeRi dataset...")

    dataset_factory = __factory[cfg.DATASETS.NAMES]

    dataset = dataset_factory(root=cfg.DATASETS.ROOT_DIR)

    gallery_paths = [item[0] for item in dataset.gallery]

    print(f"Gallery images found: {len(gallery_paths)}")

    print("\nCreating CLIP-ReID model...")

    model = make_model(
        cfg,
        num_class=dataset.num_train_pids,
        camera_num=dataset.num_train_cams,
        view_num=dataset.num_train_vids
    )

    print("\nLoading checkpoint...")

    model.load_param(str(CHECKPOINT))

    model.to(DEVICE)
    model.eval()

    print(f"Model loaded on: {DEVICE}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # --------------------------------------------------
    # 3. PREPARE GALLERY IMAGE TRANSFORM
    # --------------------------------------------------

    transform = T.Compose([
        T.Resize(cfg.INPUT.SIZE_TEST),
        T.ToTensor(),
        T.Normalize(
            mean=cfg.INPUT.PIXEL_MEAN,
            std=cfg.INPUT.PIXEL_STD
        )
    ])

    gallery_dataset = ImageDataset(
        dataset.gallery,
        transform=transform
    )

    gallery_loader = DataLoader(
        gallery_dataset,
        batch_size=cfg.TEST.IMS_PER_BATCH,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    # --------------------------------------------------
    # 4. EXTRACT FEATURES FOR ALL GALLERY IMAGES
    # --------------------------------------------------

    print("\nExtracting gallery features...")
    print("Please wait. This may take some time on first startup.\n")

    feature_list = []

    with torch.inference_mode():

        for batch_index, batch in enumerate(gallery_loader):

            images = batch[0].to(DEVICE)

            features = model(images)

            features = F.normalize(
                features,
                p=2,
                dim=1
            )

            feature_list.append(features)

            if (batch_index + 1) % 100 == 0:
                print(
                    f"Processed batches: "
                    f"{batch_index + 1}/{len(gallery_loader)}"
                )

    gallery_features = torch.cat(feature_list, dim=0)

    print("\nGallery feature extraction completed.")
    print(f"Total gallery features: {gallery_features.shape[0]}")
    print(f"Feature dimension: {gallery_features.shape[1]}")
    print("\nCLIP-ReID is ready for inference.")


# --------------------------------------------------
# 5. HEALTH CHECK API
# --------------------------------------------------

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "online",
        "model": "CLIP-ReID ViT-B-16",
        "device": str(DEVICE),
        "gpu": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else "CPU"
        ),
        "gallery_images": len(gallery_paths),
        "ready": model is not None and gallery_features is not None
    })


# --------------------------------------------------
# 6. VEHICLE RE-IDENTIFICATION API
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    if model is None or gallery_features is None:
        return jsonify({"error": "Model is not ready"}), 503

    if "image" not in request.files:
        return jsonify({
            "error": "Please upload an image using the 'image' field."
        }), 400

    uploaded_file = request.files["image"]

    if not uploaded_file.filename:
        return jsonify({"error": "No image selected"}), 400

    try:

        top_k = int(request.form.get("top_k", 10))
        top_k = max(1, min(top_k, 50))

        image = Image.open(uploaded_file.stream).convert("RGB")

        transform = T.Compose([
            T.Resize(cfg.INPUT.SIZE_TEST),
            T.ToTensor(),
            T.Normalize(
                mean=cfg.INPUT.PIXEL_MEAN,
                std=cfg.INPUT.PIXEL_STD
            )
        ])

        image_tensor = transform(image).unsqueeze(0).to(DEVICE)

        with inference_lock:

            with torch.inference_mode():

                query_feature = model(image_tensor)

                query_feature = F.normalize(
                    query_feature,
                    p=2,
                    dim=1
                )

                # Squared Euclidean distance, matching
                # the repository's ranking method.
                distances = torch.cdist(
                    query_feature,
                    gallery_features,
                    p=2
                ).squeeze(0).pow(2)

                k = min(top_k, len(gallery_paths))

                values, indices = torch.topk(
                    distances,
                    k=k,
                    largest=False
                )

        matches = []

        for rank, (distance, index) in enumerate(
            zip(values.tolist(), indices.tolist()),
            start=1
        ):

            image_path = gallery_paths[index]

            matches.append({
                "rank": rank,
                "image": Path(image_path).name,
                "image_url": (
                    request.host_url.rstrip("/")
                    + f"/gallery/{index}"
                ),
                "distance": round(float(distance), 6)
            })

        return jsonify({
            "success": True,
            "query_image": uploaded_file.filename,
            "total_matches": len(matches),
            "matches": matches
        })

    except Exception as error:

        print("Prediction error:", str(error))

        return jsonify({
            "success": False,
            "error": str(error)
        }), 500


# --------------------------------------------------
# 7. SERVE GALLERY IMAGES
# --------------------------------------------------

@app.route("/gallery/<int:index>", methods=["GET"])
def gallery_image(index):

    if index < 0 or index >= len(gallery_paths):
        return jsonify({"error": "Image not found"}), 404

    image_path = gallery_paths[index]

    if not os.path.isfile(image_path):
        return jsonify({"error": "Image file does not exist"}), 404

    return send_file(image_path)


# --------------------------------------------------
# 8. START SERVER
# --------------------------------------------------

if __name__ == "__main__":

    initialize_model()

    print("\n----------------------------------------")
    print("CLIP-ReID API SERVER")
    print("----------------------------------------")
    print("Local URL: http://127.0.0.1:8000")
    print("Health:    http://127.0.0.1:8000/health")
    print("Predict:   http://127.0.0.1:8000/predict")
    print("----------------------------------------\n")

    app.run(
        host="0.0.0.0",
        port=8000,
        debug=False,
        threaded=True
    )