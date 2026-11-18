"""
Pipeline step 4 on SID-Set: routing to the expert with the highest weight (same as B-RRDataset).
For every image, the condition with the highest probability according to the DINOv3
classifier (original / transfer) is selected (the "redigital" output is ignored), and the
final prediction is the answer of the corresponding expert:
    original  → Qwen2.5-VL-7B
    transfer  → Pixtral-12B

Usage:
    python pipeline/sidset/step4_merge.py

Output:
    <output_dir>/pipeline/merge_results_sidset.json
    <output_dir>/pipeline/merge_metrics_sidset.json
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

DETECTOR_FILE = "detector_results_sidset.json"
QWEN_FILE     = "qwen_results_sidset.json"
PIXTRAL_FILE  = "pixtral_transfer_results_sidset.json"
OUTPUT_FILE   = "merge_results_sidset.json"
METRICS_FILE  = "merge_metrics_sidset.json"

CATEGORIES = ["original", "transfer"]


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
    with open(out_dir / PIXTRAL_FILE) as f:
        pixtral_results = json.load(f)

    print(f"[INFO] Classifier: {len(detector_results)} images")
    print(f"[INFO] Qwen:       {len(qwen_results)} images")
    print(f"[INFO] Pixtral:    {len(pixtral_results)} images")

    results = []
    skipped = 0
    for sample in detector_results:
        path        = sample["path"]
        category_gt = sample["category_gt"]
        label_gt    = sample["label_gt"]

        if sample["detector"] is None:
            skipped += 1
            continue

        weights      = sample["detector"]["weights"]
        qwen_pred    = qwen_results.get(path, "UNKNOWN")
        pixtral_pred = pixtral_results.get(path, "UNKNOWN")
        routed_to, final_pred = route(weights, {"original": qwen_pred, "transfer": pixtral_pred})

        results.append({
            "path":        path,
            "category_gt": category_gt,
            "label_gt":    label_gt,
            "routed_to":   routed_to,
            "prediction":  final_pred,
            "qwen":        qwen_pred,
            "pixtral":     pixtral_pred,
            "weights":     weights,
        })

    metrics = metrics_by_group(results, "category_gt", CATEGORIES, "METRICS — LITE on SID-Set",
                               ignore_unknown=True, label_key="label_gt")

    print(f"\n[INFO] Valid samples: {len(results)} | Skipped (classifier error): {skipped}")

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

    # Expert agreement
    print(f"\n{'='*60}")
    print("EXPERT AGREEMENT")
    print(f"{'='*60}")
    concordant = sum(1 for r in results
                     if r["qwen"] == r["pixtral"]
                     and r["qwen"] in ["REAL", "FAKE"])
    discordant = sum(1 for r in results
                     if r["qwen"] != r["pixtral"]
                     and r["qwen"] in ["REAL", "FAKE"]
                     and r["pixtral"] in ["REAL", "FAKE"])
    total_valid = concordant + discordant
    print(f"Agree:     {concordant}/{total_valid} ({concordant/total_valid*100:.1f}%)")
    print(f"Disagree:  {discordant}/{total_valid} ({discordant/total_valid*100:.1f}%)")

    disc_results = [r for r in results
                    if r["qwen"] != r["pixtral"]
                    and r["qwen"] in ["REAL", "FAKE"]
                    and r["pixtral"] in ["REAL", "FAKE"]]
    if disc_results:
        acc_disc = sum(1 for r in disc_results
                       if r["prediction"] == r["label_gt"]) / len(disc_results)
        print(f"Accuracy when the experts disagree: {acc_disc:.3f}")

    save_json(results, out_dir / OUTPUT_FILE)
    save_json(metrics, out_dir / METRICS_FILE)


if __name__ == "__main__":
    main()
