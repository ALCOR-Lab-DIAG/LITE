"""Code shared by all scripts: paths from configs/paths.yaml and REAL/FAKE metrics."""

import json
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "paths.yaml"


# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────

class Config:
    """Reads configs/paths.yaml. Entries are accessed with dotted keys, e.g. cfg.path_of("datasets.brr")."""

    def __init__(self, path=DEFAULT_CONFIG):
        with open(path) as f:
            self._data = yaml.safe_load(f) or {}

    def get(self, key, default=None):
        node = self._data
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def path_of(self, key):
        """Config entry as a Path; relative paths are resolved against the repository root.
        Hugging Face model ids (e.g. "Qwen/Qwen2.5-VL-7B-Instruct") are returned unchanged
        when no local folder with that name exists."""
        value = self.get(key)
        if value is None:
            return None
        p = Path(value).expanduser()
        if not p.is_absolute():
            local = REPO_ROOT / p
            if key.startswith("base_models.") and not local.exists():
                return str(value)
            p = local
        return p

    def output_dir(self, *parts):
        out = self.path_of("output_dir").joinpath(*parts)
        out.mkdir(parents=True, exist_ok=True)
        return out


def add_config_arg(parser):
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG),
                        help="YAML file with dataset, checkpoint and output paths.")


# ─────────────────────────────────────────────
# Metrics (FAKE is the positive class)
# ─────────────────────────────────────────────

def binary_metrics(labels, preds, ignore_unknown=False):
    """Predictions are "REAL", "FAKE", "UNKNOWN" (the model answered something else)
    or "ERROR" (the image could not be processed).
      - ERROR predictions are always excluded.
      - UNKNOWN predictions are excluded if ignore_unknown=True, otherwise they count
        as wrong answers (in the accuracy denominator, but neither TP, FP, TN nor FN).
    """
    skip = {"ERROR", "UNKNOWN"} if ignore_unknown else {"ERROR"}
    pairs = [(l, p) for l, p in zip(labels, preds) if p not in skip]
    tp = sum(1 for l, p in pairs if l == "FAKE" and p == "FAKE")
    fp = sum(1 for l, p in pairs if l == "REAL" and p == "FAKE")
    tn = sum(1 for l, p in pairs if l == "REAL" and p == "REAL")
    fn = sum(1 for l, p in pairs if l == "FAKE" and p == "REAL")
    total = len(pairs)

    def ratio(a, b):
        return a / b if b > 0 else 0.0

    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    m = {
        "total":     total,
        "accuracy":  ratio(tp + tn, total),
        "precision": precision,
        "recall":    recall,
        "f1":        ratio(2 * precision * recall, precision + recall),
        "tpr":       recall,
        "tnr":       ratio(tn, tn + fp),
        "fpr":       ratio(fp, fp + tn),
        "fnr":       ratio(fn, fn + tp),
    }
    m = {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}
    m.update({
        "unknown": sum(1 for p in preds if p == "UNKNOWN"),
        "errors":  sum(1 for p in preds if p == "ERROR"),
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
    })
    return m


def metrics_by_group(records, group_key, groups, title, ignore_unknown=False,
                     label_key="label", pred_key="prediction"):
    """Metrics for each value of `group_key` in `groups`, plus "overall". Prints a table."""
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")
    out = {}
    for group in list(groups) + ["overall"]:
        subset = records if group == "overall" else [r for r in records if r[group_key] == group]
        if not subset:
            continue
        m = binary_metrics([r[label_key] for r in subset], [r[pred_key] for r in subset],
                           ignore_unknown=ignore_unknown)
        out[group] = m
        print(f"[{group.upper():10}] n={m['total']:<6} unk={m['unknown']:<4} err={m['errors']:<4} "
              f"Acc={m['accuracy']:.3f} F1={m['f1']:.3f} "
              f"TPR={m['tpr']:.3f} TNR={m['tnr']:.3f} FPR={m['fpr']:.3f} FNR={m['fnr']:.3f}")
    return out


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    print(f"[saved] {path}")
