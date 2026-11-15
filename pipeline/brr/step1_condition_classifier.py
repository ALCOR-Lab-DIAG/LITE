"""
Pipeline step 1 on B-RRDataset: DINOv3 Image-Condition Classifier.
Computes the softmax over the three conditions for every test image and saves it.

The test images are sampled per condition and class, excluding the images used for
training (training.train_images in configs/paths.yaml).

Usage:
    python pipeline/brr/step1_condition_classifier.py --gpu 0

Output:
    <output_dir>/pipeline/detector_results.json
"""

import os
import sys
import json
import random
import argparse
import numpy as np
from pathlib import Path
from PIL import Image
Image.MAX_IMAGE_PIXELS = None

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from transformers import AutoImageProcessor, AutoModel
from transformers.modeling_outputs import SequenceClassifierOutput
from safetensors.torch import load_file

from utils import Config, add_config_arg, save_json


# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

CATEGORIES     = ["original", "transfer", "redigital"]
LABEL2ID       = {"original": 0, "transfer": 1, "redigital": 2}
ID2LABEL       = {v: k for k, v in LABEL2ID.items()}
SAMPLES_PER_CLASS = 1000
EXTENSIONS     = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SEED           = 42
DROPOUT        = 0.05


# ─────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────

class DINOv3Classifier(nn.Module):
    def __init__(self, model_name, num_classes=3):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        hidden_size   = self.backbone.config.hidden_size
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(DROPOUT),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, pixel_values, labels=None):
        outputs   = self.backbone(pixel_values=pixel_values)
        cls_token = outputs.last_hidden_state[:, 0, :]
        logits    = self.classifier(cls_token)
        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)
        return SequenceClassifierOutput(loss=loss, logits=logits)


# ─────────────────────────────────────────────
# TEST SET
# ─────────────────────────────────────────────

def load_test_samples(dataset_root, excluded_file, categories,
                      samples_per_class, seed=SEED):
    random.seed(seed)

    with open(excluded_file) as f:
        excluded = set(json.load(f))
    print(f"[INFO] Paths excluded (used for training): {len(excluded)}")

    samples = []
    for category in categories:
        cat_dir = Path(dataset_root) / category

        real_imgs = [
            str(p) for p in (cat_dir / "real").rglob("*")
            if p.suffix.lower() in EXTENSIONS and str(p) not in excluded
        ]
        fake_imgs = [
            str(p) for p in (cat_dir / "ai").rglob("*")
            if p.suffix.lower() in EXTENSIONS and str(p) not in excluded
        ]

        random.shuffle(real_imgs)
        random.shuffle(fake_imgs)

        if len(real_imgs) < samples_per_class:
            print(f"[WARN] {category}/real: only {len(real_imgs)} available")
        if len(fake_imgs) < samples_per_class:
            print(f"[WARN] {category}/ai: only {len(fake_imgs)} available")

        for path in real_imgs[:samples_per_class]:
            samples.append({"path": path, "category": category, "label_gt": "REAL"})
        for path in fake_imgs[:samples_per_class]:
            samples.append({"path": path, "category": category, "label_gt": "FAKE"})

        print(f"[{category}] real={min(len(real_imgs), samples_per_class)} | "
              f"fake={min(len(fake_imgs), samples_per_class)}")

    print(f"\nTotal test images: {len(samples)}")
    return samples


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, default="0")
    add_config_arg(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config(args.config)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["CUDA_VISIBLE_DEVICES"]    = args.gpu

    detector_path = cfg.path_of("checkpoints.classifier")
    model_name    = cfg.path_of("base_models.classifier")
    output_file   = cfg.output_dir("pipeline") / "detector_results.json"

    device = torch.device("cuda:0")

    # --- Test images ---
    samples = load_test_samples(
        cfg.path_of("datasets.brr"), cfg.path_of("training.train_images"),
        CATEGORIES, SAMPLES_PER_CLASS,
    )

    # --- DINOv3 ---
    print(f"\n[INFO] Loading DINOv3 from: {detector_path}")
    processor = AutoImageProcessor.from_pretrained(model_name)

    model = DINOv3Classifier(model_name, num_classes=3)
    state_dict = load_file(os.path.join(detector_path, "model.safetensors"))
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device)
    model.eval()

    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=processor.image_mean, std=processor.image_std),
    ])

    # --- Inference ---
    results = []
    print(f"\n[INFO] DINOv3 inference on {len(samples)} images...")

    with torch.no_grad():
        for i, sample in enumerate(samples):
            try:
                image = Image.open(sample["path"])
                if image.format == "JPEG":
                    image.draft("RGB", (256, 256))
                image = image.convert("RGB")
                pixel_values = val_transform(image).unsqueeze(0).to(device)

                outputs = model(pixel_values=pixel_values)
                probs   = F.softmax(outputs.logits, dim=-1)[0].cpu().numpy()

                pred_category = ID2LABEL[int(np.argmax(probs))]

                results.append({
                    "path":        sample["path"],
                    "category_gt": sample["category"],
                    "label_gt":    sample["label_gt"],
                    "detector": {
                        "predicted_category": pred_category,
                        "weights": {
                            "original":  round(float(probs[0]), 4),
                            "transfer":  round(float(probs[1]), 4),
                            "redigital": round(float(probs[2]), 4),
                        }
                    }
                })

            except Exception as e:
                print(f"[ERROR] {sample['path']}: {e}")
                results.append({
                    "path":        sample["path"],
                    "category_gt": sample["category"],
                    "label_gt":    sample["label_gt"],
                    "detector":    None,
                    "error":       str(e),
                })

            if (i + 1) % 500 == 0:
                acc = sum(
                    1 for r in results
                    if r["detector"] and
                    r["detector"]["predicted_category"] == r["category_gt"]
                ) / len(results)
                print(f"  [{i+1}/{len(samples)}] classifier accuracy so far: {acc:.3f}")

    # Final classifier accuracy
    valid = [r for r in results if r["detector"]]
    acc   = sum(1 for r in valid if r["detector"]["predicted_category"] == r["category_gt"]) / len(valid)
    print(f"\n[INFO] Classifier accuracy: {acc:.4f} ({len(valid)}/{len(results)} valid)")

    save_json(results, output_file)


if __name__ == "__main__":
    main()
