"""
Fine-tuning of DINOv3 (ViT-L) as the Image-Condition Classifier on RRDataset.
Classes: original | transfer | redigital

Expected dataset layout (datasets.brr in configs/paths.yaml):
    RRDataset/
    ├── original/
    │   ├── real/
    │   └── ai/
    ├── transfer/
    │   ├── real/
    │   └── ai/
    └── redigital/
        ├── real/
        └── ai/

Usage:
    python training/train_classifier.py \
        --real_per_category 3000 \
        --fake_per_category 3000 \
        --gpu 0

Output (training.classifier_output in configs/paths.yaml):
    final/                      → model weights
    eval_metrics_phase1.json    → validation metrics after linear probing
    eval_metrics.json           → final validation metrics
    excluded_from_vlm_eval.json → all images used for training/validation, which the
                                  expert fine-tuning reads and the evaluation must not use
"""

import os
import sys
import json
import random
import argparse
import numpy as np
from pathlib import Path
from PIL import Image
Image.MAX_IMAGE_PIXELS = None  # disable DecompressionBombWarning

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision import transforms

from transformers import (
    AutoImageProcessor,
    AutoModel,
    TrainingArguments,
    Trainer,
)
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)

from utils import Config, add_config_arg


# ─────────────────────────────────────────────
# 1. CONFIGURATION
# ─────────────────────────────────────────────

LABEL2ID = {"original": 0, "transfer": 1, "redigital": 2}
ID2LABEL  = {v: k for k, v in LABEL2ID.items()}
NUM_CLASSES = 3

# Split ratio
TRAIN_RATIO = 0.85
# VAL_RATIO  = 0.15 → the rest


# Hyperparameters
BATCH_SIZE        = 32
LR_HEAD           = 3e-3   # high, for linear probing
LR_BACKBONE       = 1e-5   # low, for partial fine-tuning
WARMUP_RATIO      = 0.1
WEIGHT_DECAY      = 0.01
EPOCHS_PHASE1     = 5      # linear probing
EPOCHS_PHASE2     = 10     # partial fine-tuning
DROPOUT           = 0.05   # low, because few parameters are trainable
SEED              = 42

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


# ─────────────────────────────────────────────
# 2. ARGUMENTS
# ─────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--real_per_category", type=int, default=None,
        help="Number of REAL images per category. Default: all."
    )
    parser.add_argument(
        "--fake_per_category", type=int, default=None,
        help="Number of FAKE images per category. Default: all."
    )
    parser.add_argument(
        "--dataset_root", type=str, default=None,
        help="Dataset root. Default: datasets.brr in configs/paths.yaml"
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Where to save the results. Default: training.classifier_output in configs/paths.yaml"
    )
    parser.add_argument(
        "--gpu", type=str, default="0",
        help="GPU to use. Default: 0"
    )
    parser.add_argument(
        "--skip_phase2", action="store_true",
        help="Run only phase 1 (linear probing)"
    )
    add_config_arg(parser)
    return parser.parse_args()


# ─────────────────────────────────────────────
# 3. AUTOMATIC SPLIT
# ─────────────────────────────────────────────

def make_splits(dataset_root, real_per_category=None, fake_per_category=None,
                output_dir=None, seed=SEED):
    """
    Reads images from <dataset_root>/<category>/<real|ai>/
    and makes a stratified 85/15 (train/val) split — no internal test set.
    All selected images are saved to excluded_from_vlm_eval.json, so that the
    VLM fine-tuning knows which images were used by the classifier.
    """
    random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    all_train, all_val = [], []

    for category, label_id in LABEL2ID.items():
        cat_dir = Path(dataset_root) / category

        real_imgs, fake_imgs = [], []
        for path in (cat_dir / "real").rglob("*"):
            if path.suffix.lower() in EXTENSIONS:
                real_imgs.append(str(path))
        for path in (cat_dir / "ai").rglob("*"):
            if path.suffix.lower() in EXTENSIONS:
                fake_imgs.append(str(path))

        random.shuffle(real_imgs)
        random.shuffle(fake_imgs)

        if real_per_category is not None:
            if real_per_category > len(real_imgs):
                print(f"[WARN] {category}/real: requested {real_per_category} "
                      f"but only {len(real_imgs)} available → using all")
            real_imgs = real_imgs[:real_per_category]

        if fake_per_category is not None:
            if fake_per_category > len(fake_imgs):
                print(f"[WARN] {category}/ai: requested {fake_per_category} "
                      f"but only {len(fake_imgs)} available → using all")
            fake_imgs = fake_imgs[:fake_per_category]

        def split_list(lst, sublabel):
            n       = len(lst)
            n_train = int(n * TRAIN_RATIO)
            train   = [(p, label_id, sublabel) for p in lst[:n_train]]
            val     = [(p, label_id, sublabel) for p in lst[n_train:]]
            return train, val

        r_train, r_val = split_list(real_imgs, "real")
        f_train, f_val = split_list(fake_imgs, "fake")

        print(f"\n[{category}]")
        print(f"  real: {len(real_imgs)} | fake: {len(fake_imgs)}")
        print(f"  train: {len(r_train)+len(f_train)} | val: {len(r_val)+len(f_val)}")

        all_train += r_train + f_train
        all_val   += r_val   + f_val

    random.shuffle(all_train)
    random.shuffle(all_val)

    train_samples = [(p, l) for p, l, _ in all_train]
    val_samples   = [(p, l) for p, l, _ in all_val]

    # Save excluded_from_vlm_eval.json — all selected images of every category.
    # The VLM fine-tuning reads its images from this file.
    excluded = [p for p, _ in train_samples] + [p for p, _ in val_samples]
    with open(os.path.join(output_dir, "excluded_from_vlm_eval.json"), "w") as f:
        json.dump(excluded, f, indent=2)

    print(f"\n{'='*50}")
    print(f"TOTAL SPLIT")
    print(f"  Train: {len(train_samples)} | Val: {len(val_samples)}")
    print(f"  excluded_from_vlm_eval.json → {len(excluded)} paths (all used by the classifier)")
    print(f"{'='*50}\n")

    return train_samples, val_samples


# ─────────────────────────────────────────────
# 4. DATASET
# ─────────────────────────────────────────────

class RRDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples   = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return {"pixel_values": image, "labels": label}


# ─────────────────────────────────────────────
# 5. MODEL: DINOv3 + linear head
# ─────────────────────────────────────────────

class DINOv3Classifier(nn.Module):
    def __init__(self, model_name, num_classes, freeze_backbone=True):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        hidden_size   = self.backbone.config.hidden_size

        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(DROPOUT),
            nn.Linear(hidden_size, num_classes),
        )

        if freeze_backbone:
            self.freeze_backbone()

    def freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
        n_train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[INFO] Backbone frozen — trainable parameters: {n_train:,}")

    def unfreeze_last_blocks(self, n=4):
        """Unfreeze the last N blocks of the DINOv3 backbone.
        Structure: backbone.model.layer (ModuleList)
        """
        for param in self.backbone.parameters():
            param.requires_grad = False

        # DINOv3: the transformer blocks are in backbone.model.layer
        layers = self.backbone.model.layer
        print(f"[INFO] Found {len(layers)} blocks in backbone.model.layer")

        for block in layers[-n:]:
            for param in block.parameters():
                param.requires_grad = True

        # Unfreeze the final layer norm (backbone.norm)
        for param in self.backbone.norm.parameters():
            param.requires_grad = True

        n_train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[INFO] Unfrozen last {n} blocks + norm — trainable parameters: {n_train:,}")

    def forward(self, pixel_values, labels=None):
        outputs   = self.backbone(pixel_values=pixel_values)
        cls_token = outputs.last_hidden_state[:, 0, :]
        logits    = self.classifier(cls_token)

        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)

        from transformers.modeling_outputs import SequenceClassifierOutput
        return SequenceClassifierOutput(loss=loss, logits=logits)


# ─────────────────────────────────────────────
# 6. METRICS
# ─────────────────────────────────────────────

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds          = np.argmax(logits, axis=-1)
    acc            = accuracy_score(labels, preds)
    print(f"\nConfusion Matrix (original / transfer / redigital):")
    print(confusion_matrix(labels, preds))
    print(classification_report(labels, preds, target_names=list(LABEL2ID.keys())))
    return {"accuracy": acc}


# ─────────────────────────────────────────────
# 7. MAIN
# ─────────────────────────────────────────────

def main():
    args = parse_args()
    cfg = Config(args.config)
    dataset_root = args.dataset_root or str(cfg.path_of("datasets.brr"))
    output_dir   = args.output_dir or str(cfg.path_of("training.classifier_output"))
    model_name   = cfg.path_of("base_models.classifier")

    # GPU environment variables
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["CUDA_VISIBLE_DEVICES"]    = args.gpu

    torch.manual_seed(SEED)
    os.makedirs(output_dir, exist_ok=True)

    print(f"Dataset:       {dataset_root}")
    print(f"Real per cat.: {args.real_per_category or 'all'}")
    print(f"Fake per cat.: {args.fake_per_category or 'all'}")
    print(f"GPU:           {args.gpu}")
    print(f"Output:        {output_dir}\n")

    # --- Split ---
    train_samples, val_samples = make_splits(
        dataset_root      = dataset_root,
        real_per_category = args.real_per_category,
        fake_per_category = args.fake_per_category,
        output_dir        = output_dir,
    )

    # --- Transforms ---
    processor = AutoImageProcessor.from_pretrained(model_name)

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=processor.image_mean, std=processor.image_std),
    ])
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=processor.image_mean, std=processor.image_std),
    ])

    train_dataset = RRDataset(train_samples, transform=train_transform)
    val_dataset   = RRDataset(val_samples,   transform=val_transform)
    print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)}\n")

    # ─────────────────────────────────────────
    # PHASE 1: frozen backbone, linear head only
    # ─────────────────────────────────────────
    print("=" * 50)
    print("PHASE 1 — Linear probing (frozen backbone)")
    print(f"  LR: {LR_HEAD} | Epochs: {EPOCHS_PHASE1} | Dropout: {DROPOUT}")
    print("=" * 50)

    model = DINOv3Classifier(model_name, NUM_CLASSES, freeze_backbone=True)

    trainer1 = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir                  = f"{output_dir}/phase1",
            num_train_epochs            = EPOCHS_PHASE1,
            per_device_train_batch_size = BATCH_SIZE,
            per_device_eval_batch_size  = BATCH_SIZE,
            learning_rate               = LR_HEAD,
            weight_decay                = WEIGHT_DECAY,
            warmup_ratio                = WARMUP_RATIO,
            eval_strategy               = "epoch",
            save_strategy               = "epoch",
            load_best_model_at_end      = True,
            metric_for_best_model       = "accuracy",
            greater_is_better           = True,
            fp16                        = True,
            dataloader_num_workers      = 4,
            logging_steps               = 50,
            seed                        = SEED,
            report_to                   = "none",
        ),
        train_dataset   = train_dataset,
        eval_dataset    = val_dataset,
        compute_metrics = compute_metrics,
    )
    trainer1.train()

    # Save phase 1 metrics
    metrics_phase1 = trainer1.evaluate()
    with open(os.path.join(output_dir, "eval_metrics_phase1.json"), "w") as f:
        json.dump({k: str(v) for k, v in metrics_phase1.items()}, f, indent=2)
    print(f"[INFO] Phase 1 metrics saved")

    if args.skip_phase2:
        print("\n[INFO] --skip_phase2 set, training finished.")
        return

    # ─────────────────────────────────────────
    # PHASE 2: unfreeze the last 4 blocks
    # ─────────────────────────────────────────
    print("\n" + "=" * 50)
    print("PHASE 2 — Partial fine-tuning (last 4 blocks)")
    print(f"  LR: {LR_BACKBONE} | Epochs: {EPOCHS_PHASE2}")
    print("=" * 50)

    model.unfreeze_last_blocks(n=4)

    trainer2 = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir                  = f"{output_dir}/phase2",
            num_train_epochs            = EPOCHS_PHASE2,
            per_device_train_batch_size = BATCH_SIZE,
            per_device_eval_batch_size  = BATCH_SIZE,
            learning_rate               = LR_BACKBONE,
            weight_decay                = WEIGHT_DECAY,
            warmup_ratio                = WARMUP_RATIO,
            eval_strategy               = "epoch",
            save_strategy               = "epoch",
            load_best_model_at_end      = True,
            metric_for_best_model       = "accuracy",
            greater_is_better           = True,
            fp16                        = True,
            dataloader_num_workers      = 4,
            logging_steps               = 50,
            seed                        = SEED,
            report_to                   = "none",
        ),
        train_dataset   = train_dataset,
        eval_dataset    = val_dataset,
        compute_metrics = compute_metrics,
    )
    trainer2.train()

    # Save phase 2 metrics
    metrics_phase2 = trainer2.evaluate()
    with open(os.path.join(output_dir, "eval_metrics.json"), "w") as f:
        json.dump({k: str(v) for k, v in metrics_phase2.items()}, f, indent=2)
    print(f"[INFO] Phase 2 metrics saved")

    # Save the final model
    final_path = f"{output_dir}/final"
    trainer2.save_model(final_path)

    print("\n" + "=" * 50)
    print("FINAL SUMMARY")
    print(f"  Model saved in: {final_path}")
    print("=" * 50)


if __name__ == "__main__":
    main()
