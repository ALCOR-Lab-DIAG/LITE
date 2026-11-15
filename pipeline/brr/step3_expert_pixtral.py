"""
Pipeline step 3 on B-RRDataset: Pixtral-12B fine-tuned on the transfer or redigital condition.
Reads detector_results.json and adds the answer of the expert for every image.

Usage:
    python pipeline/brr/step3_expert_pixtral.py --category transfer --gpu 0
    python pipeline/brr/step3_expert_pixtral.py --category redigital --gpu 0

Output:
    <output_dir>/pipeline/pixtral_transfer_results.json   (+ _metrics.json)
    <output_dir>/pipeline/pixtral_redigital_results.json  (+ _metrics.json)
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
from transformers import LlavaForConditionalGeneration, AutoProcessor
from peft import PeftModel

from utils import Config, add_config_arg, metrics_by_group, save_json


# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

DETECTOR_FILE  = "detector_results.json"
CATEGORIES     = ["original", "transfer", "redigital"]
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
    parser.add_argument("--category", type=str, required=True,
                        choices=["transfer", "redigital"])
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Maximum number of images to process (for testing)")
    parser.add_argument("--gpu", type=str, default="0")
    add_config_arg(parser)
    return parser.parse_args()


def load_model(model_path, adapter_path, device):
    print(f"[INFO] Loading Pixtral from: {model_path}")
    print(f"[INFO] Adapter: {adapter_path}")

    processor = AutoProcessor.from_pretrained(model_path)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    base_model = LlavaForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=device,
        attn_implementation="flash_attention_2",
    )

    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()
    model.generation_config.pad_token_id = processor.tokenizer.eos_token_id
    return model, processor


def run_inference(model, processor, samples, device, category):
    results = {}
    start   = time.time()

    for i, sample in enumerate(tqdm(samples, desc=f"Pixtral {category}", dynamic_ncols=True)):
        try:
            image = Image.open(sample["path"])
            if image.format == "JPEG":
                image.draft("RGB", (448, 448))
            image = image.convert("RGB")
            if max(image.size) > 448:
                image.thumbnail((448, 448), Image.LANCZOS)

            messages = [{"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": PROMPT},
            ]}]
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = processor(
                text=text, images=[image], return_tensors="pt"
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

    device      = "cuda:0"
    out_dir     = cfg.output_dir("pipeline")
    output_file = out_dir / f"pixtral_{args.category}_results.json"

    # Classifier results (list of test images)
    with open(out_dir / DETECTOR_FILE) as f:
        detector_results = json.load(f)
    print(f"[INFO] Condition: {args.category}")
    print(f"[INFO] Images to process: {len(detector_results)}")

    model, processor = load_model(cfg.path_of("base_models.pixtral"),
                                  cfg.path_of(f"checkpoints.expert_{args.category}"), device)

    if args.max_samples:
        detector_results = detector_results[:args.max_samples]
        print(f"[INFO] Test mode: using only {args.max_samples} images")
    print(f"\n[INFO] Pixtral {args.category} inference...")
    expert_results = run_inference(model, processor, detector_results, device, args.category)

    # Save the predictions BEFORE the metrics
    save_json(expert_results, output_file)

    records = [{"category": s["category_gt"], "label": s["label_gt"],
                "prediction": expert_results.get(s["path"], "UNKNOWN")}
               for s in detector_results]
    metrics = metrics_by_group(records, "category", CATEGORIES, f"METRICS — Pixtral {args.category}",
                               ignore_unknown=True)
    save_json(metrics, str(output_file).replace(".json", "_metrics.json"))


if __name__ == "__main__":
    main()
