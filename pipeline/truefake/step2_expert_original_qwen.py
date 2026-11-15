"""
Pipeline step 2 on TrueFake: Qwen2.5-VL-7B fine-tuned on the original condition.
Reads detector_results_truefake.json and adds the answer of the original expert for every image.

Usage:
    python pipeline/truefake/step2_expert_original_qwen.py --gpu 0

Output:
    <output_dir>/pipeline/qwen_results_truefake.json
    <output_dir>/pipeline/qwen_results_truefake_metrics.json
"""

import os
import sys
import json
import argparse
import time
from pathlib import Path
from PIL import Image
Image.MAX_IMAGE_PIXELS = None

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from tqdm import tqdm
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import PeftModel
from qwen_vl_utils import process_vision_info

from utils import Config, add_config_arg, metrics_by_group, save_json


# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

DETECTOR_FILE  = "detector_results_truefake.json"
OUTPUT_FILE    = "qwen_results_truefake.json"
CATEGORIES     = ["original", "transfer"]   # no re-digitized images
MAX_NEW_TOKENS = 5

PROMPT = """You are an expert in visual forensics specialized in detecting AI-generated and manipulated images under real-world conditions (including compression and re-digitization artifacts).
Carefully analyze the image using the following criteria:

1. Texture and Fine Details
   - Look for unnatural smoothness, over-sharpening, or inconsistent noise.
   - Check for missing or distorted fine structures (edges, text, small objects).

2. Global Lighting and Physical Consistency
   - Verify consistent lighting direction across the entire scene.
   - Check shadows, reflections, and illumination coherence between objects.

3. Structural and Semantic Coherence
   - Analyze whether objects, people, and scene elements are physically and logically plausible.
   - Look for distorted shapes, impossible structures, or inconsistent geometry.

4. Background and Scene Integrity
   - Detect repeating patterns, warped regions, unnatural transitions, or blending artifacts.
   - Check text, signs, and detailed areas for corruption or inconsistency.

5. Robustness to Real-World Degradation
   - Consider whether artifacts could come from compression or re-capturing.
   - Distinguish between real degradation and synthetic generation artifacts.

6. Overall Realism
   - Evaluate whether the image looks like a natural photograph captured in the real world.

After analyzing the image internally, provide your judgment using only one word:
- Output REAL if the image is a natural photograph.
- Output FAKE if the image appears AI-generated."""


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, default="0")
    add_config_arg(parser)
    return parser.parse_args()


def load_model(base_model_path, adapter_path, device):
    # A local Hugging Face cache folder ".../snapshots" is resolved to its first snapshot.
    snapshots_dir = Path(base_model_path)
    if snapshots_dir.exists():
        snapshots = list(snapshots_dir.iterdir())
        if snapshots:
            base_model_path = str(snapshots[0])
    print(f"[INFO] Base model: {base_model_path}")
    print(f"[INFO] Adapter:    {adapter_path}")

    processor = AutoProcessor.from_pretrained(
        adapter_path,
        trust_remote_code=True,
        min_pixels=256 * 28 * 28,
        max_pixels=512 * 28 * 28,
    )

    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        device_map=device,
        attn_implementation="flash_attention_2",
        trust_remote_code=True,
    )

    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()
    return model, processor


def run_inference(model, processor, samples, device):
    results = {}
    start   = time.time()

    for i, sample in enumerate(tqdm(samples, desc="Qwen original", dynamic_ncols=True)):
        try:
            image = Image.open(sample["path"])
            if image.format == "JPEG":
                image.draft("RGB", (512, 512))
            image = image.convert("RGB")

            messages = [{"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text",  "text":  PROMPT},
            ]}]

            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info([messages])
            inputs = processor(
                text=[text], images=image_inputs,
                videos=video_inputs, return_tensors="pt",
            ).to(device)

            with torch.no_grad():
                outputs = model.generate(
                    **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                )

            generated = outputs[0][inputs["input_ids"].shape[1]:]
            response  = processor.decode(generated, skip_special_tokens=True).strip().upper()

            pred = "REAL" if "REAL" in response else "FAKE" if "FAKE" in response else "UNKNOWN"
            results[sample["path"]] = pred

        except Exception as e:
            print(f"[ERROR] {sample['path']}: {e}")
            results[sample["path"]] = "ERROR"

        if (i + 1) % 200 == 0:
            elapsed = time.time() - start
            eta     = (len(samples) - i - 1) / ((i + 1) / elapsed)
            print(f"  [{i+1}/{len(samples)}] ETA: {eta/60:.1f}min")

    return results


def main():
    args = parse_args()
    cfg = Config(args.config)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["CUDA_VISIBLE_DEVICES"]    = args.gpu

    device  = "cuda:0"
    out_dir = cfg.output_dir("pipeline")

    # Classifier results (list of test images)
    with open(out_dir / DETECTOR_FILE) as f:
        detector_results = json.load(f)
    print(f"[INFO] Images to process: {len(detector_results)}")

    model, processor = load_model(cfg.path_of("base_models.qwen"),
                                  cfg.path_of("checkpoints.expert_original"), device)

    print("\n[INFO] Qwen original inference...")
    expert_results = run_inference(model, processor, detector_results, device)

    # Metrics per condition and overall
    records = [{"category": s["category_gt"], "label": s["label_gt"],
                "prediction": expert_results.get(s["path"], "UNKNOWN")}
               for s in detector_results]
    metrics = metrics_by_group(records, "category", CATEGORIES, "METRICS — Qwen original on TrueFake",
                               ignore_unknown=True)

    save_json(expert_results, out_dir / OUTPUT_FILE)
    save_json(metrics, out_dir / OUTPUT_FILE.replace(".json", "_metrics.json"))


if __name__ == "__main__":
    main()
