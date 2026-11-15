"""
Pipeline step 4 on B-RRDataset: routing to the expert with the highest weight.
For every image, the condition with the highest probability according to the DINOv3
classifier (original / transfer / redigital) is selected, and the final prediction is
the answer of the corresponding expert:
    original  → Qwen2.5-VL-7B   (qwen_results.json)
    transfer  → Pixtral-12B     (pixtral_transfer_results.json)
    redigital → Pixtral-12B     (pixtral_redigital_results.json)

Usage:
    python pipeline/brr/step4_merge.py

Output:
    <output_dir>/pipeline/merge_results.json
    <output_dir>/pipeline/merge_metrics.json
"""

import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from utils import Config, add_config_arg, metrics_by_group, save_json


# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

DETECTOR_FILE          = "detector_results.json"
QWEN_FILE              = "qwen_results.json"
PIXTRAL_TRANSFER_FILE  = "pixtral_transfer_results.json"
PIXTRAL_REDIGITAL_FILE = "pixtral_redigital_results.json"
OUTPUT_FILE            = "merge_results.json"
METRICS_FILE           = "merge_metrics.json"

CATEGORIES = ["original", "transfer", "redigital"]


# ─────────────────────────────────────────────
# ROUTING
# ─────────────────────────────────────────────

def route(weights, expert_preds):
    """
    Selects the expert with the highest weight and returns its prediction.
    Returns (selected_condition, prediction).
    """
    chosen = max(CATEGORIES, key=lambda c: weights.get(c, 0.0))
    return chosen, expert_preds[chosen]


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser()
    add_config_arg(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config(args.config)
    out_dir = cfg.output_dir("pipeline")

    with open(out_dir / DETECTOR_FILE) as f:
        detector_results = json.load(f)
    with open(out_dir / QWEN_FILE) as f:
        qwen_results = json.load(f)
    with open(out_dir / PIXTRAL_TRANSFER_FILE) as f:
        pixtral_transfer_results = json.load(f)
    with open(out_dir / PIXTRAL_REDIGITAL_FILE) as f:
        pixtral_redigital_results = json.load(f)

    print(f"[INFO] Classifier:        {len(detector_results)} images")
    print(f"[INFO] Qwen original:     {len(qwen_results)} images")
    print(f"[INFO] Pixtral transfer:  {len(pixtral_transfer_results)} images")
    print(f"[INFO] Pixtral redigital: {len(pixtral_redigital_results)} images")

    results = []
    skipped = 0

    for sample in detector_results:
        path = sample["path"]

        if sample["detector"] is None:
            skipped += 1
            continue

        weights = sample["detector"]["weights"]
        expert_preds = {
            "original":  qwen_results.get(path, "UNKNOWN"),
            "transfer":  pixtral_transfer_results.get(path, "UNKNOWN"),
            "redigital": pixtral_redigital_results.get(path, "UNKNOWN"),
        }
        routed_to, final_pred = route(weights, expert_preds)

        results.append({
            "path":        path,
            "category_gt": sample["category_gt"],
            "label_gt":    sample["label_gt"],
            "routed_to":   routed_to,
            "prediction":  final_pred,
            "experts":     expert_preds,
            "weights":     weights,
        })

    print(f"\n[INFO] Valid samples: {len(results)} | Skipped (classifier error): {skipped}")

    metrics = metrics_by_group(results, "category_gt", CATEGORIES, "METRICS — LITE on B-RRDataset",
                               ignore_unknown=True, label_key="label_gt")

    # Routing matrix: true condition → selected expert
    print(f"\n{'='*60}")
    print("ROUTING (rows: true condition, columns: selected expert)")
    print(f"{'='*60}")
    print(f"{'':12}" + "".join(f"{c:>12}" for c in CATEGORIES))
    routing = {}
    for gt in CATEGORIES:
        row = {c: sum(1 for r in results
                      if r["category_gt"] == gt and r["routed_to"] == c)
               for c in CATEGORIES}
        routing[gt] = row
        print(f"{gt:12}" + "".join(f"{row[c]:>12}" for c in CATEGORIES))
    correct_routing = sum(routing[c][c] for c in CATEGORIES)
    routing_acc = correct_routing / len(results) if results else 0
    print(f"\nRouting accuracy: {routing_acc:.4f}")
    metrics["routing"] = {"matrix": routing, "accuracy": round(routing_acc, 4)}

    save_json(results, out_dir / OUTPUT_FILE)
    save_json(metrics, out_dir / METRICS_FILE)


if __name__ == "__main__":
    main()
