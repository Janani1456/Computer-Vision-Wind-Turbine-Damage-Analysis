# ╔══════════════════════════════════════════════════════════════════╗
# ║   Wind Turbine Damage Classifier — Google Colab Version         ║
# ║   Copy each cell block into a separate Colab cell               ║
# ╚══════════════════════════════════════════════════════════════════╝

# ─────────────────────────────────────────────────────────────────────
# CELL 1 — Install dependencies
# ─────────────────────────────────────────────────────────────────────
# !pip install -q ultralytics open-clip-torch


# ─────────────────────────────────────────────────────────────────────
# CELL 2 — CONFIG  (edit these values)
# ─────────────────────────────────────────────────────────────────────
# Paste the direct download URL to your best.pt
MODEL_URL    = "https://your-download-link/best.pt"   # <-- CHANGE THIS
MODEL_PATH   = "best.pt"

# Folder of test images (upload to Colab or point to Drive)
SOURCE_DIR   = "/content/test_images"                 # <-- CHANGE THIS

# Output folder
OUTPUT_DIR   = "/content/results"

# YOLO confidence threshold
CONF         = 0.25

# Device
DEVICE       = "cuda"   # or "cpu"

# Reference images dir (set to None to use zero-shot text mode)
# If you have reference images, upload them and set the path here.
# Expected structure:
#   /content/damage_refs/crack/img.jpg
#   /content/damage_refs/erosion/img.jpg  ... etc.
REF_DIR      = None     # e.g. "/content/damage_refs"


# ─────────────────────────────────────────────────────────────────────
# CELL 3 — Download model weights
# ─────────────────────────────────────────────────────────────────────
import urllib.request, os

if not os.path.exists(MODEL_PATH):
    print(f"Downloading model from {MODEL_URL} ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Download complete.")
else:
    print(f"Model already exists at {MODEL_PATH}")


# ─────────────────────────────────────────────────────────────────────
# CELL 4 — Imports
# ─────────────────────────────────────────────────────────────────────
import os, json
from pathlib import Path

import cv2
import torch
import numpy as np
from PIL import Image
from ultralytics import YOLO
import open_clip
from IPython.display import display
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

YOLO_CLASS_NAMES = {0: "dirt", 1: "damage"}

print("Imports OK  |  CUDA available:", torch.cuda.is_available())


# ─────────────────────────────────────────────────────────────────────
# CELL 5 — CLIP engines
# ─────────────────────────────────────────────────────────────────────

# ── Option A: Reference-image similarity ─────────────────────────────
class CLIPSimilarityEngine:
    def __init__(self, device="cpu"):
        self.device = device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="openai"
        )
        self.model.eval().to(device)
        self.ref_embeddings = {}

    def register_reference_images(self, ref_dir):
        ref_path = Path(ref_dir)
        found = {}
        for folder in ref_path.iterdir():
            if folder.is_dir():
                label = folder.name.lower().replace(" ", "_")
                imgs = list(folder.glob("*.jpg")) + list(folder.glob("*.png"))
                if imgs:
                    found[label] = imgs
        if not found:          # flat layout fallback
            for f in ref_path.glob("*"):
                if f.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    found.setdefault(f.stem.lower().replace(" ", "_"), []).append(f)
        if not found:
            raise FileNotFoundError(f"No reference images found in {ref_dir}")
        print(f"Registering {len(found)} damage categories:")
        for label, imgs in found.items():
            embs = [self._encode(p) for p in imgs]
            self.ref_embeddings[label] = torch.stack(embs).mean(0)
            print(f"  {label:30s} ({len(imgs)} image(s))")

    def _encode(self, src):
        img = Image.open(src).convert("RGB") if isinstance(src, (str, Path)) else \
              Image.fromarray(cv2.cvtColor(src, cv2.COLOR_BGR2RGB))
        t = self.preprocess(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            e = self.model.encode_image(t)
            e = e / e.norm(dim=-1, keepdim=True)
        return e.squeeze(0).cpu()

    def classify(self, crop_bgr):
        q = self._encode(crop_bgr)
        scores = {lbl: round(float(torch.dot(q, ref)), 4)
                  for lbl, ref in self.ref_embeddings.items()}
        best = max(scores, key=scores.get)
        return best, scores[best], scores


# ── Option B: Zero-shot text ──────────────────────────────────────────
class CLIPTextClassifier:
    PROMPTS = {
        "crack":                "a crack or fracture on a wind turbine blade surface",
        "erosion":              "surface erosion or material loss on a wind turbine blade",
        "mechanical_failure":   "severe mechanical failure or structural breakage of a wind turbine blade",
        "discoloration":        "discoloration or paint peeling on a wind turbine blade",
        "scratch":              "surface scratch or abrasion on a wind turbine blade",
        "leading_edge_erosion": "leading edge erosion on a wind turbine blade tip",
        "delamination":         "delamination or layer separation on a composite wind turbine blade",
        "lightning_strike":     "lightning strike damage or burn marks on a wind turbine blade",
        "dirt":                 "dirt, dust, or contamination on a wind turbine blade",
    }

    def __init__(self, device="cpu"):
        self.device = device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="openai"
        )
        self.tokenizer = open_clip.get_tokenizer("ViT-B-32")
        self.model.eval().to(device)
        tokens = self.tokenizer(list(self.PROMPTS.values())).to(device)
        with torch.no_grad():
            embs = self.model.encode_text(tokens)
            embs = embs / embs.norm(dim=-1, keepdim=True)
        self.text_embeddings = embs.cpu()
        self.labels = list(self.PROMPTS.keys())

    def classify(self, crop_bgr):
        img = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        t = self.preprocess(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            e = self.model.encode_image(t)
            e = e / e.norm(dim=-1, keepdim=True)
        e = e.squeeze(0).cpu()
        sims = (self.text_embeddings @ e).tolist()
        scores = {lbl: round(float(s), 4) for lbl, s in zip(self.labels, sims)}
        best = max(scores, key=scores.get)
        return best, scores[best], scores

print("CLIP engines defined.")


# ─────────────────────────────────────────────────────────────────────
# CELL 6 — Load YOLO + CLIP
# ─────────────────────────────────────────────────────────────────────

yolo_model = YOLO(MODEL_PATH)
print("YOLO loaded.")

if REF_DIR and os.path.isdir(REF_DIR):
    clip_engine = CLIPSimilarityEngine(DEVICE)
    clip_engine.register_reference_images(REF_DIR)
else:
    print("Using zero-shot text mode (no REF_DIR set).")
    clip_engine = CLIPTextClassifier(DEVICE)

print("Ready.")


# ─────────────────────────────────────────────────────────────────────
# CELL 7 — Core functions
# ─────────────────────────────────────────────────────────────────────

COLORS = {
    "dirt":   (200, 180,   0),
    "damage": (  0,   0, 220),
}

def analyze_image(image_path):
    """Run YOLO + CLIP on one image, return detections dict."""
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read: {image_path}")

    yolo_results = yolo_model(image_path, conf=CONF, verbose=False)[0]
    detections = []

    for box in yolo_results.boxes:
        cls_id   = int(box.cls.item())
        yolo_lbl = YOLO_CLASS_NAMES.get(cls_id, f"class_{cls_id}")
        conf_val = round(float(box.conf.item()), 3)
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        crop = img_bgr[max(0, y1):y2, max(0, x1):x2]

        det = {
            "yolo_label":  yolo_lbl,
            "yolo_conf":   conf_val,
            "bbox":        [x1, y1, x2, y2],
            "damage_type": None,
            "clip_conf":   None,
            "all_scores":  None,
        }

        if yolo_lbl == "damage" and crop.size > 0:
            damage_type, clip_conf, all_scores = clip_engine.classify(crop)
            det["damage_type"] = damage_type
            det["clip_conf"]   = round(clip_conf, 4)
            det["all_scores"]  = all_scores

        detections.append(det)

    return {"image": image_path, "detections": detections}


def draw_and_save(image_path, result, output_path):
    """Draw bounding boxes + labels and save annotated image."""
    img = cv2.imread(image_path)

    for det in result["detections"]:
        x1, y1, x2, y2 = det["bbox"]
        color = COLORS.get(det["yolo_label"], (128, 128, 128))

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        if det["damage_type"]:
            label = f"{det['damage_type']} ({det['clip_conf']:.2f})"
        else:
            label = f"{det['yolo_label']} ({det['yolo_conf']:.2f})"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    cv2.imwrite(output_path, img)
    return output_path


def show_image(path, figsize=(12, 8)):
    """Display an image inline in Colab."""
    img_rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    plt.figure(figsize=figsize)
    plt.imshow(img_rgb)
    plt.axis("off")
    plt.tight_layout()
    plt.show()


print("Functions defined.")


# ─────────────────────────────────────────────────────────────────────
# CELL 8 — Run on a SINGLE image  (quick test)
# ─────────────────────────────────────────────────────────────────────

SINGLE_IMAGE = "/content/test_images/your_image.jpg"   # <-- CHANGE THIS

os.makedirs(OUTPUT_DIR, exist_ok=True)
result = analyze_image(SINGLE_IMAGE)

out_path = os.path.join(OUTPUT_DIR, "annotated_" + Path(SINGLE_IMAGE).name)
draw_and_save(SINGLE_IMAGE, result, out_path)

# Show inline
show_image(out_path)

# Print detections
for det in result["detections"]:
    if det["damage_type"]:
        print(f"  DAMAGE → {det['damage_type']}  (CLIP: {det['clip_conf']})  YOLO conf: {det['yolo_conf']}")
    else:
        print(f"  DIRT   (YOLO conf: {det['yolo_conf']})")


# ─────────────────────────────────────────────────────────────────────
# CELL 9 — Run on ALL images in SOURCE_DIR
# ─────────────────────────────────────────────────────────────────────

os.makedirs(OUTPUT_DIR, exist_ok=True)
exts = {".jpg", ".jpeg", ".png", ".bmp"}
image_paths = [p for p in Path(SOURCE_DIR).rglob("*") if p.suffix.lower() in exts]

print(f"Found {len(image_paths)} image(s) in {SOURCE_DIR}\n")

all_results = []
for img_path in image_paths:
    print(f"→ {img_path.name}", end="  ")
    try:
        result   = analyze_image(str(img_path))
        out_path = os.path.join(OUTPUT_DIR, f"annotated_{img_path.name}")
        draw_and_save(str(img_path), result, out_path)

        n = len(result["detections"])
        print(f"{n} detection(s)")

        # Show each annotated image inline
        show_image(out_path, figsize=(10, 6))

        all_results.append(result)
    except Exception as e:
        print(f"ERROR: {e}")

# Save JSON summary
json_path = os.path.join(OUTPUT_DIR, "results.json")
with open(json_path, "w") as f:
    json.dump(all_results, f, indent=2)

print(f"\n✅ Done. Annotated images + results.json saved to: {OUTPUT_DIR}")
