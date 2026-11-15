"""
Pipeline step 4 on TrueFake: routing between the 2 experts (original / transfer).
Uses the original/transfer probabilities of the B-RRDataset classifier; the "redigital"
output is ignored. After normalizing the two weights, the weighted vote is equivalent to
taking the answer of the expert with the higher probability.

Usage:
    python pipeline/truefake/step4_merge.py

Output:
    <output_dir>/pipeline/merge_results_truefake.json
    <output_dir>/pipeline/merge_metrics_truefake.json
"""

import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from utils import Config, add_config_arg, binary_metrics, metrics_by_group, save_json


# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

DETECTOR_FILE = "detector_results_truefake.json"
QWEN_FILE     = "qwen_results_truefake.json"
PIXTRAL_FILE  = "pixtral_transfer_results_truefake.json"
OUTPUT_FILE   = "merge_results_truefake.json"
METRICS_FILE  = "merge_metrics_truefake.json"

CATEGORIES = ["original", "transfer"]
PLATFORMS  = ["Facebook", "Telegram", "Twitter"]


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
# PER-PLATFORM METRICS
# ─────────────────────────────────────────────

def compute_per_platform_metrics(results):
    """
    For each platform (split) and each source:
      - real sources (FFHQ, FORLAB, ...)  → TNR
      - generators (StyleGAN, SD, FLUX, ...) → TPR
    Class-balanced accuracy of the platform:
      0.5 * mean(TNR over real sources) + 0.5 * mean(TPR over generators)
    UNKNOWN/ERROR predictions are excluded from the denominator.
    """
    splits = [s for s in PLATFORMS if any(r["split"] == s for r in results)]

    print(f"\n{'='*60}")
    print("METRICS PER PLATFORM AND SOURCE")
    print(f"{'='*60}")

    out = {}
    for split in splits:
        sub = [r for r in results if r["split"] == split]
        sources = sorted(set((r["label_gt"], r["source"]) for r in sub))

        tnr_by_source, tpr_by_source = {}, {}
        print(f"\n[{split}]")
        for label, source in sources:
            src = [r for r in sub if r["source"] == source and r["label_gt"] == label]
            m = binary_metrics([r["label_gt"] for r in src], [r["prediction"] for r in src],
                               ignore_unknown=True)
            if m["total"] == 0:
                continue
            # Single-class subset: accuracy = TNR (real source) or TPR (generator)
            rate = m["accuracy"]
            unk = m["unknown"] + m["errors"]
            if label == "REAL":
                tnr_by_source[source] = {"tnr": rate, "n": m["total"], "unknown": unk}
                print(f"  REAL  {source:<20} n={m['total']:>6} (unk/err={unk})  TNR={rate:.3f}")
            else:
                tpr_by_source[source] = {"tpr": rate, "n": m["total"], "unknown": unk}
                print(f"  FAKE  {source:<20} n={m['total']:>6} (unk/err={unk})  TPR={rate:.3f}")

        mean_tnr = (sum(v["tnr"] for v in tnr_by_source.values()) / len(tnr_by_source)
                    if tnr_by_source else None)
        mean_tpr = (sum(v["tpr"] for v in tpr_by_source.values()) / len(tpr_by_source)
                    if tpr_by_source else None)
        bal_acc = (0.5 * mean_tnr + 0.5 * mean_tpr
                   if mean_tnr is not None and mean_tpr is not None else None)

        if bal_acc is not None:
            print(f"  → mean TNR={mean_tnr:.3f} | mean TPR={mean_tpr:.3f} | "
                  f"class-balanced acc={bal_acc:.3f}")

        out[split] = {
            "real_sources":      tnr_by_source,
            "generators":        tpr_by_source,
            "mean_tnr":          round(mean_tnr, 4) if mean_tnr is not None else None,
            "mean_tpr":          round(mean_tpr, 4) if mean_tpr is not None else None,
            "balanced_accuracy": round(bal_acc, 4) if bal_acc is not None else None,
        }

    return out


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
            "split":       sample["split"],
            "source":      sample["source"],
            "category_gt": category_gt,
            "label_gt":    label_gt,
            "prediction":  final_pred,
            "qwen":        qwen_pred,
            "pixtral":     pixtral_pred,
            "weights":     weights,
        })

    metrics = metrics_by_group(results, "category_gt", CATEGORIES, "METRICS — LITE on TrueFake",
                               ignore_unknown=True, label_key="label_gt")
    metrics["per_platform"] = compute_per_platform_metrics(results)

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
