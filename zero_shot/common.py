"""Shared logic of the zero-shot benchmark: arguments, image list, evaluation loop, outputs.

Each model script defines a class with a `predict(image_path) -> "REAL" | "FAKE" | "UNKNOWN"`
method and calls `run()`.
"""

import argparse
import csv
import random
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from tqdm import tqdm
from transformers import LogitsProcessor

from utils import Config, add_config_arg, metrics_by_group, save_json

warnings.filterwarnings("ignore")

SEED = 42
SAMPLES_PER_CLASS = 1000
ZERO_SHOT_CONDITIONS = ["original", "redigital", "transfer"]
LABEL_DIRS = {"FAKE": "ai", "REAL": "real"}


def parse_args(default_model):
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="structured", choices=["structured", "unstructured"])
    parser.add_argument("--model", default=default_model, help="Hugging Face model id.")
    parser.add_argument("--split_file", default=None,
                        help="CSV file list of the zero-shot benchmark (overrides configs/paths.yaml).")
    add_config_arg(parser)
    args, _ = parser.parse_known_args()   # tolerate extra arguments added by launchers (e.g. vLLM)
    return args


# ─────────────────────────────────────────────
# Image list
# ─────────────────────────────────────────────

def read_split_csv(csv_file, dataset_root):
    """CSV with columns path,category,label (path relative to the dataset root)."""
    with open(csv_file, newline="") as f:
        rows = list(csv.DictReader(f))
    samples = [{"path": str(Path(dataset_root) / r["path"]), "category": r["category"], "label": r["label"]}
               for r in rows]
    print(f"[data] {len(samples)} images from split file {csv_file}")
    return samples


def sample_images(dataset_root, samples_per_class=SAMPLES_PER_CLASS, seed=SEED):
    """`samples_per_class` images per (condition, label), with a fixed seed."""
    rng = random.Random(seed)
    root = Path(dataset_root)
    samples = []
    for category in ZERO_SHOT_CONDITIONS:
        for label in ["FAKE", "REAL"]:
            folder = root / category / LABEL_DIRS[label]
            images = sorted(list(folder.glob("*.jpg")) + list(folder.glob("*.png"))
                            + list(folder.glob("*.jpeg")))
            if not images:
                print(f"[data] WARNING: no images in {folder}")
                continue
            for p in rng.sample(images, min(samples_per_class, len(images))):
                samples.append({"path": str(p), "category": category, "label": label})
    print(f"[data] zero-shot benchmark: {len(samples)} images")
    return samples


def load_samples(cfg, split_file=None):
    """Uses the split CSV when it exists, otherwise samples the images."""
    root = cfg.path_of("datasets.brr_zero_shot")
    csv_file = Path(split_file) if split_file else cfg.path_of("splits.brr_zero_shot")
    if csv_file is not None and csv_file.exists():
        return read_split_csv(csv_file, root)
    print(f"[data] split file not found ({csv_file}): sampling with seed {SEED}")
    return sample_images(root)


# ─────────────────────────────────────────────
# Answer parsing and constrained decoding
# ─────────────────────────────────────────────

def parse_answer(text, first="REAL"):
    """Map a generated answer to REAL / FAKE / UNKNOWN.
    `first` is the label checked first when the text contains both words."""
    t = text.upper()
    order = ["REAL", "FAKE"] if first == "REAL" else ["FAKE", "REAL"]
    for label in order:
        if label in t:
            return label
    return "UNKNOWN"


class BinaryLogitsProcessor(LogitsProcessor):
    """Constrained decoding: only the given token ids can be generated."""

    def __init__(self, allowed_ids):
        self.allowed = sorted(set(allowed_ids))

    def __call__(self, input_ids, scores):
        mask = torch.full_like(scores, float("-inf"))
        mask[:, self.allowed] = scores[:, self.allowed]
        return mask


# ─────────────────────────────────────────────
# Evaluation loop
# ─────────────────────────────────────────────

def run(name, model, args):
    """Evaluate `model` on the zero-shot benchmark and write
    <output_dir>/zero_shot/<name>_<prompt>_results.csv and ..._metrics.json."""
    torch.manual_seed(SEED)
    cfg = Config(args.config)
    samples = load_samples(cfg, args.split_file)

    results = []
    progress = tqdm(samples, desc=f"{name} ({args.prompt})", dynamic_ncols=True)
    for sample in progress:
        try:
            prediction = model.predict(sample["path"])
        except Exception as e:
            progress.write(f"[ERROR] {sample['path']}: {type(e).__name__}: {e}")
            prediction = "ERROR"
        results.append({**sample, "prediction": prediction, "correct": prediction == sample["label"]})

    out_dir = cfg.output_dir("zero_shot")
    prefix = f"{name}_{args.prompt}"
    with open(out_dir / f"{prefix}_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "category", "label", "prediction", "correct"])
        writer.writeheader()
        writer.writerows(results)
    print(f"[saved] {out_dir / f'{prefix}_results.csv'}")

    metrics = metrics_by_group(results, "category", ZERO_SHOT_CONDITIONS,
                               f"Zero-shot {name} — {args.prompt} prompt")
    save_json(metrics, out_dir / f"{prefix}_metrics.json")
