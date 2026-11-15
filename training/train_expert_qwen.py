"""
LoRA fine-tuning of Qwen2.5-VL-7B for real/fake classification.
Condition: ORIGINAL (original, non-degraded images)

The training images are read from the list written by train_classifier.py
(training.train_images in configs/paths.yaml):
    .../original/real/...   → label "REAL"
    .../original/ai/...     → label "FAKE"

Usage:
    python training/train_expert_qwen.py \
        --real_per_class 3000 \
        --fake_per_class 3000 \
        --gpu 0

Output (training.expert_original_output in configs/paths.yaml):
    best/    → LoRA adapter with the best validation accuracy
    final/   → LoRA adapter after the last epoch
"""

import os
import sys
import json
import random
import argparse
import numpy as np
from pathlib import Path
from PIL import Image
Image.MAX_IMAGE_PIXELS = None

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, TaskType
from qwen_vl_utils import process_vision_info

from utils import Config, add_config_arg

# Liger Kernel — reduces memory use and speeds up training
try:
    from liger_kernel.transformers import apply_liger_kernel_to_qwen2_5_vl
    LIGER_AVAILABLE = True
except ImportError:
    LIGER_AVAILABLE = False
    print("[WARN] liger-kernel not available — training without Liger optimizations")


# ─────────────────────────────────────────────
# 1. CONFIGURATION
# ─────────────────────────────────────────────

CATEGORY       = "original"
EXTENSIONS     = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SEED           = 42

# Split
TRAIN_RATIO    = 0.75
# VAL_RATIO    = 0.25 → the rest

# LoRA hyperparameters
LORA_R         = 16
LORA_ALPHA     = 32
LORA_DROPOUT   = 0.05
LORA_TARGETS   = ["q_proj", "v_proj", "k_proj", "o_proj"]

# Training hyperparameters
BATCH_SIZE     = 2
GRAD_ACCUM     = 8      # effective batch = 16
NUM_EPOCHS     = 3
LR             = 2e-4
WARMUP_RATIO   = 0.1
MAX_NEW_TOKENS = 5

# Structured prompt — same as in the zero-shot experiments,
# without the final "Answer:" because the answer is in the assistant turn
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


# ─────────────────────────────────────────────
# 2. ARGUMENTS
# ─────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real_per_class", type=int, default=3000)
    parser.add_argument("--fake_per_class", type=int, default=3000)
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Default: training.expert_original_output in configs/paths.yaml")
    add_config_arg(parser)
    return parser.parse_args()


# ─────────────────────────────────────────────
# 3. DATASET
# ─────────────────────────────────────────────

def load_samples(excluded_file, category, real_per_class, fake_per_class, seed=SEED):
    random.seed(seed)

    with open(excluded_file) as f:
        all_paths = json.load(f)
    print(f"[INFO] Total paths in excluded_from_vlm_eval.json: {len(all_paths)}")

    real_samples = [(p, "REAL") for p in all_paths if f"/{category}/real/" in p]
    fake_samples = [(p, "FAKE") for p in all_paths if f"/{category}/ai/" in p]

    random.shuffle(real_samples)
    random.shuffle(fake_samples)

    if real_per_class and len(real_samples) < real_per_class:
        print(f"[WARN] real: requested {real_per_class} but only {len(real_samples)} available")
    if fake_per_class and len(fake_samples) < fake_per_class:
        print(f"[WARN] fake: requested {fake_per_class} but only {len(fake_samples)} available")

    real_samples = real_samples[:real_per_class]
    fake_samples = fake_samples[:fake_per_class]

    all_samples = real_samples + fake_samples
    random.shuffle(all_samples)

    n_train = int(len(all_samples) * TRAIN_RATIO)
    train   = all_samples[:n_train]
    val     = all_samples[n_train:]

    print(f"\n[{category}] real={len(real_samples)} | fake={len(fake_samples)}")
    print(f"  train={len(train)} | val={len(val)}")

    return train, val


class QwenFinetuneDataset(Dataset):
    def __init__(self, samples, processor):
        self.samples   = samples
        self.processor = processor

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path)
        if image.format == "JPEG":
            image.draft("RGB", (512, 512))
        image = image.convert("RGB")
        return {"path": path, "label": label, "image": image}


def collate_fn(batch, processor):
    """
    Builds input_ids, attention_mask and labels for training.
    The loss is computed ONLY on the answer tokens (REAL/FAKE).
    """
    messages_batch = []
    for item in batch:
        messages_batch.append([
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": item["image"]},
                    {"type": "text",  "text": PROMPT},
                ],
            },
            {
                "role": "assistant",
                "content": item["label"],  # "REAL" or "FAKE"
            },
        ])

    # Full text (prompt + answer)
    texts = [
        processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False,
        )
        for msgs in messages_batch
    ]

    image_inputs, video_inputs = process_vision_info(messages_batch)

    inputs = processor(
        text=texts,
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )

    # ── Build labels with the correct mask ──
    # Tokenize the prompt alone (without the answer) to find the exact boundary
    labels = inputs["input_ids"].clone()

    for i, msgs in enumerate(messages_batch):
        # Prompt without the assistant answer
        prompt_only = processor.apply_chat_template(
            msgs[:-1], tokenize=False, add_generation_prompt=True
        )
        prompt_tokens = processor.tokenizer(
            prompt_only, return_tensors="pt", add_special_tokens=False
        )
        prefix_len = prompt_tokens["input_ids"].shape[1]

        # Mask all prompt tokens → loss only on the answer
        labels[i, :prefix_len] = -100

        # Debug only for the first sample of the first batch
        if i == 0 and not hasattr(collate_fn, "_debug_done"):
            total      = labels[i].shape[0]
            non_masked = (labels[i] != -100).sum().item()
            print(f"  [DEBUG] Total tokens: {total} | "
                  f"With loss: {non_masked} | "
                  f"Masked: {total - non_masked} | "
                  f"Answer: '{msgs[-1]['content']}'")
            collate_fn._debug_done = True

    inputs["labels"] = labels
    return inputs


# ─────────────────────────────────────────────
# 4. MODEL + LoRA
# ─────────────────────────────────────────────

def load_model_and_processor(model_path):
    snapshots_dir = Path(model_path)
    if snapshots_dir.exists() and snapshots_dir.is_dir():
        snapshots = list(snapshots_dir.iterdir())
        if snapshots:
            model_path = str(snapshots[0])
    print(f"[INFO] Loading model from: {model_path}")

    processor = AutoProcessor.from_pretrained(
        model_path,
        trust_remote_code=True,
        min_pixels=256 * 28 * 28,
        max_pixels=512 * 28 * 28,
    )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="flash_attention_2",
        trust_remote_code=True,
    )

    # Apply Liger Kernel if available
    if LIGER_AVAILABLE:
        apply_liger_kernel_to_qwen2_5_vl(
            rope=True,
            fused_linear_cross_entropy=True,
            rms_norm=True,
            swiglu=True,
        )
        print("[INFO] Liger Kernel applied")

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGETS,
        bias="none",
    )

    model = get_peft_model(model, lora_config)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    return model, processor


# ─────────────────────────────────────────────
# 5. EVALUATION
# ─────────────────────────────────────────────

def evaluate(model, processor, val_samples, device):
    model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for path, label in val_samples:
            messages = [{"role": "user", "content": [
                {"type": "image", "image": path},
                {"type": "text",  "text": PROMPT},
            ]}]

            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info([messages])
            inputs = processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                return_tensors="pt",
            ).to(device)

            outputs = model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
            )
            generated = outputs[0][inputs["input_ids"].shape[1]:]
            response  = processor.decode(generated, skip_special_tokens=True).strip().upper()

            pred = "REAL" if "REAL" in response else "FAKE" if "FAKE" in response else "UNKNOWN"
            if pred == label:
                correct += 1
            total += 1

    accuracy = correct / total if total > 0 else 0
    print(f"  Val accuracy: {correct}/{total} = {accuracy:.4f}")
    model.train()
    return accuracy


# ─────────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────────

def main():
    args = parse_args()
    cfg = Config(args.config)
    args.output_dir = args.output_dir or str(cfg.path_of("training.expert_original_output"))
    excluded_file   = cfg.path_of("training.train_images")
    model_path      = str(cfg.path_of("base_models.qwen"))

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["CUDA_VISIBLE_DEVICES"]    = args.gpu

    torch.manual_seed(SEED)
    device = torch.device("cuda:0")
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Category:   {CATEGORY}")
    print(f"GPU:        {args.gpu}")
    print(f"Output:     {args.output_dir}\n")

    # --- Samples ---
    train_samples, val_samples = load_samples(
        excluded_file  = excluded_file,
        category       = CATEGORY,
        real_per_class = args.real_per_class,
        fake_per_class = args.fake_per_class,
    )

    # --- Model ---
    model, processor = load_model_and_processor(model_path)

    # --- Quick test ---
    print("Quick test...")
    model.eval()
    test_messages = [{"role": "user", "content": [
        {"type": "text", "text": "Reply with the single word: REAL"}
    ]}]
    test_text   = processor.apply_chat_template(
        test_messages, tokenize=False, add_generation_prompt=True
    )
    test_inputs = processor(text=[test_text], return_tensors="pt").to(device)
    with torch.no_grad():
        test_out = model.generate(**test_inputs, max_new_tokens=5, do_sample=False)
    test_response = processor.decode(
        test_out[0][test_inputs["input_ids"].shape[1]:], skip_special_tokens=True
    ).strip()
    print(f"Quick test response: '{test_response}'")
    if "REAL" not in test_response.upper():
        raise SystemExit(f"Quick test FAILED — answer: '{test_response}'")
    print("Quick test OK\n")

    model.train()

    # --- DataLoader ---
    train_dataset = QwenFinetuneDataset(train_samples, processor)
    print(f"Train: {len(train_samples)} | Val: {len(val_samples)}\n")
    train_loader  = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, processor),
        num_workers=4,
    )

    # --- Optimizer ---
    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=LR, weight_decay=0.01,
        )
        print("[INFO] Using 8-bit AdamW")
    except ImportError:
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=LR, weight_decay=0.01,
        )

    total_steps  = (len(train_loader) // GRAD_ACCUM) * NUM_EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler    = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    print(f"Total steps: {total_steps} | Warmup: {warmup_steps}")
    print(f"Effective batch size: {BATCH_SIZE * GRAD_ACCUM}\n")

    # --- Training loop ---
    best_accuracy = 0.0
    global_step   = 0

    for epoch in range(NUM_EPOCHS):
        print(f"\n{'='*50}")
        print(f"EPOCH {epoch+1}/{NUM_EPOCHS}")
        print(f"{'='*50}")

        optimizer.zero_grad()
        epoch_loss = 0.0

        for step, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}

            outputs = model(**batch)
            loss    = outputs.loss / GRAD_ACCUM
            loss.backward()

            epoch_loss += loss.item() * GRAD_ACCUM

            if (step + 1) % GRAD_ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                torch.cuda.empty_cache()
                global_step += 1

                if global_step % 10 == 0:
                    print(f"  step={global_step} | "
                          f"loss={epoch_loss/(step+1):.4f} | "
                          f"lr={scheduler.get_last_lr()[0]:.2e}")

        avg_loss = epoch_loss / len(train_loader)
        print(f"\nEpoch {epoch+1} avg loss: {avg_loss:.4f}")

        # Evaluation
        print("Evaluating on the validation set...")
        val_subset = random.sample(val_samples, min(200, len(val_samples)))
        accuracy   = evaluate(model, processor, val_subset, device)

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_path     = os.path.join(args.output_dir, "best")
            model.save_pretrained(best_path)
            processor.save_pretrained(best_path)
            print(f"  [BEST] Saved in: {best_path} (accuracy={accuracy:.4f})")

    # Save the final adapter
    final_path = os.path.join(args.output_dir, "final")
    model.save_pretrained(final_path)
    processor.save_pretrained(final_path)

    metrics = {
        "category":      CATEGORY,
        "best_accuracy": round(best_accuracy, 4),
        "lora_r":        LORA_R,
        "lora_alpha":    LORA_ALPHA,
        "epochs":        NUM_EPOCHS,
        "train_samples": len(train_samples),
        "val_samples":   len(val_samples),
        "prompt":        "structured",
    }
    with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n{'='*50}")
    print(f"TRAINING FINISHED")
    print(f"  Best val accuracy: {best_accuracy:.4f}")
    print(f"  Adapter: {args.output_dir}/best/")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()