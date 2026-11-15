"""
Pipeline step 1 on TrueFake — Image-Condition Classifier (DINOv3, 3 classes).
Uses the SAME classifier trained on B-RRDataset (no fine-tuning on TrueFake).
TrueFake contains no re-digitized images: the "redigital" output is discarded and each
image is assigned to the more likely of "original" and "transfer".
Uses ALL images shared on social media (Facebook, Telegram, X/Twitter), without sampling.
The PreSocial folder (images never shared) is not used.

Expected layout (datasets.truefake in configs/paths.yaml):
    TrueFake/
    ├── PreSocial/     (not used)
    ├── Facebook/
    │   ├── Real/
    │   └── Fake/
    ├── Telegram/
    │   ├── Real/
    │   └── Fake/
    └── Twitter/
        ├── Real/
        └── Fake/
    Real/ contains the real sources (FFHQ, FORLAB), Fake/ the generators
    (StyleGAN, StyleGAN2, StyleGAN3, SD1.5, SD2, SD3, SDXL, FLUX.1).

Usage:
    python pipeline/truefake/step1_condition_classifier.py --gpu 0

Output:
    <output_dir>/pipeline/detector_results_truefake.json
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

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DROPOUT    = 0.05

LABEL2ID = {"original": 0, "transfer": 1, "redigital": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

SOCIAL_PLATFORMS = ["Facebook", "Telegram", "Twitter"]


# ─────────────────────────────────────────────
# MODEL — same as pipeline/brr/step1_condition_classifier.py
# ─────────────────────────────────────────────

class DINOv3Classifier(nn.Module):
    def __init__(self, model_name, num_classes=3):
        super().__init__()
        self.backbone   = AutoModel.from_pretrained(model_name)
        hidden_size     = self.backbone.config.hidden_size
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
# IMAGES — all of them
# ─────────────────────────────────────────────

def collect_imgs(directory):
    d = Path(directory)
    if not d.exists():
        return []
    return [str(p) for p in d.rglob("*")
            if p.suffix.lower() in EXTENSIONS]


def load_all_samples(dataset_root):
    base    = Path(dataset_root)
    samples = []

    # ── SOCIAL (Facebook / Telegram / Twitter) ─
    for platform in SOCIAL_PLATFORMS:
        for label, label_gt in [("Real", "REAL"), ("Fake", "FAKE")]:
            folder = base / platform / label
            if not folder.exists():
                print(f"[WARN] Not found: {folder}")
                continue
            # May contain one sub-folder per source / generator
            subdirs = [d for d in folder.iterdir() if d.is_dir()]
            if subdirs:
                for subdir in sorted(subdirs):
                    imgs = collect_imgs(subdir)
                    print(f"[{platform}/{label}/{subdir.name}]  {len(imgs)} images")
                    for p in imgs:
                        samples.append({
                            "path":     p,
                            "split":    platform,
                            "source":   subdir.name,
                            "label_gt": label_gt,
                        })
            else:
                imgs = collect_imgs(folder)
                print(f"[{platform}/{label}]  {len(imgs)} images")
                for p in imgs:
                    samples.append({
                        "path":     p,
                        "split":    platform,
                        "source":   label,
                        "label_gt": label_gt,
                    })

    # ── Summary ───────────────────────────────
    print(f"\n{'─'*50}")
    total_real = sum(1 for s in samples if s["label_gt"] == "REAL")
    total_fake = sum(1 for s in samples if s["label_gt"] == "FAKE")
    print(f"Total images: {len(samples)}  (REAL: {total_real}, FAKE: {total_fake})")

    for split in SOCIAL_PLATFORMS:
        sub = [s for s in samples if s["split"] == split]
        if sub:
            r = sum(1 for s in sub if s["label_gt"] == "REAL")
            f = sum(1 for s in sub if s["label_gt"] == "FAKE")
            print(f"  {split:<12}  {len(sub):>7}  (REAL: {r}, FAKE: {f})")
    print(f"{'─'*50}\n")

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

    detector_path = cfg.path_of("checkpoints.classifier")   # same checkpoint as on B-RRDataset
    model_name    = cfg.path_of("base_models.classifier")
    output_file   = cfg.output_dir("pipeline") / "detector_results_truefake.json"

    device = torch.device("cuda:0")

    samples = load_all_samples(cfg.path_of("datasets.truefake"))

    print(f"[INFO] Loading DINOv3 (B-RRDataset) from: {detector_path}")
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

    results = []
    print(f"[INFO] DINOv3 inference on {len(samples)} images...\n")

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
                # No re-digitized images in TrueFake: the "redigital" output is discarded
                # and the more likely of original and transfer is selected.
                pred_category = "original" if probs[0] >= probs[1] else "transfer"

                results.append({
                    "path":        sample["path"],
                    "split":       sample["split"],
                    "source":      sample["source"],
                    "category_gt": "transfer",   # all images are shared on social media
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
                    "split":       sample["split"],
                    "source":      sample["source"],
                    "category_gt": "transfer",
                    "label_gt":    sample["label_gt"],
                    "detector":    None,
                    "error":       str(e),
                })

            if (i + 1) % 1000 == 0:
                valid_so_far = [r for r in results if r["detector"]]
                acc = sum(
                    1 for r in valid_so_far
                    if r["detector"]["predicted_category"] == "transfer"
                ) / len(valid_so_far)
                print(f"  [{i+1}/{len(samples)}] accuracy so far: {acc:.3f}")

    # ── Final classifier accuracy ─────────────
    valid = [r for r in results if r["detector"]]
    print(f"\n{'='*50}")
    print(f"Final results — {len(valid)}/{len(results)} valid")
    print(f"{'='*50}")

    for split in SOCIAL_PLATFORMS:
        sub = [r for r in valid if r["split"] == split]
        if not sub:
            continue
        expected_cat = "transfer"
        acc = sum(1 for r in sub if r["detector"]["predicted_category"] == expected_cat) / len(sub)

        real_sub = [r for r in sub if r["label_gt"] == "REAL"]
        fake_sub = [r for r in sub if r["label_gt"] == "FAKE"]
        real_acc = sum(1 for r in real_sub if r["detector"]["predicted_category"] == expected_cat) / len(real_sub) if real_sub else 0
        fake_acc = sum(1 for r in fake_sub if r["detector"]["predicted_category"] == expected_cat) / len(fake_sub) if fake_sub else 0

        print(f"\n  [{split}]  n={len(sub)}  acc={acc:.4f}")
        print(f"    REAL: {real_acc:.4f} ({len(real_sub)} img)")
        print(f"    FAKE: {fake_acc:.4f} ({len(fake_sub)} img)")

        # Breakdown per source / generator
        sources = sorted(set(r["source"] for r in sub))
        for src in sources:
            src_sub = [r for r in sub if r["source"] == src]
            src_acc = sum(1 for r in src_sub if r["detector"]["predicted_category"] == expected_cat) / len(src_sub)
            print(f"      {src:<20} n={len(src_sub):>6}  acc={src_acc:.4f}")

    save_json(results, output_file)


if __name__ == "__main__":
    main()
