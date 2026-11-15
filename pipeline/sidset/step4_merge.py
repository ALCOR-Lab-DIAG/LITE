"""
Pipeline step 4 on SID-Set: routing between the 2 experts (original / transfer).
Uses the original/transfer probabilities of the B-RRDataset classifier; the "redigital"
output is ignored. After normalizing the two weights, the weighted vote is equivalent to
taking the answer of the expert with the higher probability.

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
# WEIGHTED VOTING
# ─────────────────────────────────────────────

def weighted_voting(qwen_pred, pixtral_pred, weights):
    """
    Weighted vote between the 2 experts with the original/transfer weights (redigital ignored).
    Weighted FAKE score: if > 0.5 → FAKE, otherwise → REAL.
    """
    if qwen_pred not in ["REAL", "FAKE"] and pixtral_pred not in ["REAL", "FAKE"]:
        return "UNKNOWN"

    w_orig = weights.get("original", 0.0)
    w_tran = weights.get("transfer", 0.0)
    total  = w_orig + w_tran

    if total == 0:
        return "UNKNOWN"

    w_orig /= total
    w_tran /= total

    score_fake = 0.0
    if qwen_pred == "FAKE":
        score_fake += w_orig
    if pixtral_pred == "FAKE":
        score_fake += w_tran

    return "FAKE" if score_fake > 0.5 else "REAL"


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
    for sample in detector_results:
        path        = sample["path"]
        category_gt = sample["category_gt"]
        label_gt    = sample["label_gt"]
        weights     = sample["detector"]["weights"] if sample["detector"] else {}

        qwen_pred    = qwen_results.get(path, "UNKNOWN")
        pixtral_pred = pixtral_results.get(path, "UNKNOWN")
        final_pred   = weighted_voting(qwen_pred, pixtral_pred, weights)

        results.append({
            "path":        path,
            "category_gt": category_gt,
            "label_gt":    label_gt,
            "prediction":  final_pred,
            "qwen":        qwen_pred,
            "pixtral":     pixtral_pred,
            "weights":     weights,
        })

    metrics = metrics_by_group(results, "category_gt", CATEGORIES, "METRICS — LITE on SID-Set",
                               ignore_unknown=True, label_key="label_gt")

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
