"""
Pipeline step 1 on SID-Set — Image-Condition Classifier (DINOv3, 3 classes).
Uses the SAME classifier trained on B-RRDataset (no fine-tuning on SID-Set).
SID-Set contains no re-digitized images: the "redigital" output is discarded and each
image is assigned to the more likely of "original" and "transfer".
All images have category_gt = "original" (neither shared nor re-digitized).

Expected layout (datasets.sidset in configs/paths.yaml):
    SID-Set/test/
    ├── real/
    └── full_synthetic/

Usage:
    python pipeline/sidset/step1_condition_classifier.py --gpu 0

Output:
    <output_dir>/pipeline/detector_results_sidset.json
"""

import os
import sys
import argparse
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

LABEL2ID   = {"original": 0, "transfer": 1, "redigital": 2}
ID2LABEL   = {v: k for k, v in LABEL2ID.items()}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DROPOUT    = 0.05


# ─────────────────────────────────────────────
# MODEL — same as pipeline/brr/step1_condition_classifier.py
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
# SID-SET
# ─────────────────────────────────────────────

def load_samples(dataset_root):
    """
    Loads real/ and full_synthetic/ of SID-Set.
    category_gt = "original" for all images (neither shared nor re-digitized).
    """
    samples = []

    real_dir = Path(dataset_root) / "real"
    fake_dir = Path(dataset_root) / "full_synthetic"

    for path in sorted(real_dir.rglob("*")):
        if path.suffix.lower() in EXTENSIONS:
            samples.append({
                "path":        str(path),
                "category":    "original",
                "label_gt":    "REAL",
            })

    for path in sorted(fake_dir.rglob("*")):
        if path.suffix.lower() in EXTENSIONS:
            samples.append({
                "path":        str(path),
                "category":    "original",
                "label_gt":    "FAKE",
            })

    real_count = sum(1 for s in samples if s["label_gt"] == "REAL")
    fake_count = sum(1 for s in samples if s["label_gt"] == "FAKE")
    print(f"[SID-Set] real={real_count} | fake={fake_count} | total={len(samples)}")
    return samples


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu",        type=str, default="0")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Classifier checkpoint folder. Default: checkpoints.classifier in configs/paths.yaml")
    add_config_arg(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config(args.config)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["CUDA_VISIBLE_DEVICES"]    = args.gpu

    checkpoint  = args.checkpoint or cfg.path_of("checkpoints.classifier")
    model_name  = cfg.path_of("base_models.classifier")
    output_file = cfg.output_dir("pipeline") / "detector_results_sidset.json"

    device = torch.device("cuda:0")

    # --- Samples ---
    samples = load_samples(cfg.path_of("datasets.sidset"))

    # --- DINOv3 --- same as on B-RRDataset
    print(f"\n[INFO] Loading DINOv3 from: {checkpoint}")
    processor = AutoImageProcessor.from_pretrained(model_name)

    model = DINOv3Classifier(model_name, num_classes=3)
    state_dict = load_file(os.path.join(checkpoint, "model.safetensors"))
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device)
    model.eval()

    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=processor.image_mean, std=processor.image_std),
    ])

    # --- Inference --- same as on B-RRDataset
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

                # No re-digitized images in SID-Set: the "redigital" output is discarded
                # and the more likely of original and transfer is selected.
                pred_category = "original" if probs[0] >= probs[1] else "transfer"

                results.append({
                    "path":        sample["path"],
                    "category_gt": sample["category"],
                    "label_gt":    sample["label_gt"],
                    "detector": {
                        "predicted_category": pred_category,
                        "weights": {
                            "original":  round(float(probs[0]), 4),
                            "transfer":  round(float(probs[1]), 4),
                            "redigital": round(float(probs[2]), 4),  # not used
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
                valid_so_far = [r for r in results if r["detector"]]
                acc = sum(
                    1 for r in valid_so_far
                    if r["detector"]["predicted_category"] == r["category_gt"]
                ) / len(valid_so_far)
                print(f"  [{i+1}/{len(samples)}] classifier accuracy so far: {acc:.3f}")

    # --- Final accuracy ---
    valid = [r for r in results if r["detector"]]
    acc   = sum(
        1 for r in valid
        if r["detector"]["predicted_category"] == r["category_gt"]
    ) / len(valid)
    print(f"\n[INFO] Classifier accuracy (gt=original): {acc:.4f} ({len(valid)}/{len(results)} valid)")

    # Distribution per label
    for label in ["REAL", "FAKE"]:
        subset = [r for r in valid if r["label_gt"] == label]
        if subset:
            c = sum(1 for r in subset if r["detector"]["predicted_category"] == "original")
            print(f"  {label}: {c}/{len(subset)} → 'original' ({c/len(subset):.3f})")

    # Full distribution of predicted_category
    cat_counts = {}
    for r in valid:
        c = r["detector"]["predicted_category"]
        cat_counts[c] = cat_counts.get(c, 0) + 1
    print(f"\n  Distribution: {cat_counts}")

    save_json(results, output_file)


if __name__ == "__main__":
    main()
