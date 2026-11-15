"""
LoRA fine-tuning of Pixtral-12B for real/fake classification.
Condition: transfer or redigital (given as argument)

The training images are read from the list written by train_classifier.py
(training.train_images in configs/paths.yaml).

Usage:
    python training/train_expert_pixtral.py --category transfer --gpu 0
    python training/train_expert_pixtral.py --category redigital --gpu 1   # can run in parallel

Output (training.expert_<category>_output in configs/paths.yaml):
    best/   → LoRA adapter
"""

import os
import sys
import json
import time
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
    LlavaForConditionalGeneration,
    AutoProcessor,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model, TaskType
from sklearn.metrics import accuracy_score

from utils import Config, add_config_arg


# ─────────────────────────────────────────────
# 1. CONFIGURATION
# ─────────────────────────────────────────────

EXTENSIONS    = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SEED          = 42

TRAIN_RATIO   = 0.75
# VAL_RATIO   = 0.25 → the rest

# LoRA hyperparameters
LORA_R        = 16
LORA_ALPHA    = 32
LORA_DROPOUT  = 0.05
LORA_TARGETS  = ["q_proj", "v_proj", "k_proj", "o_proj"]

# Training hyperparameters
BATCH_SIZE     = 1      # Pixtral supports only batch size 1
GRAD_ACCUM     = 16     # effective batch = 16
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
    parser.add_argument(
        "--category", type=str, required=True,
        choices=["transfer", "redigital"],
        help="Condition: transfer or redigital"
    )
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Default: training.expert_<category>_output in configs/paths.yaml")
    add_config_arg(parser)
    return parser.parse_args()


# ─────────────────────────────────────────────
# 3. DATASET
# ─────────────────────────────────────────────

def load_samples(excluded_file, category, seed=SEED):
    random.seed(seed)

    with open(excluded_file) as f:
        all_paths = json.load(f)

    real_samples = [(p, "REAL") for p in all_paths if f"/{category}/real/" in p]
    fake_samples = [(p, "FAKE") for p in all_paths if f"/{category}/ai/" in p]

    random.shuffle(real_samples)
    random.shuffle(fake_samples)

    print(f"[{category}] real={len(real_samples)} | fake={len(fake_samples)}")

    all_samples = real_samples + fake_samples
    random.shuffle(all_samples)

    n_train = int(len(all_samples) * TRAIN_RATIO)
    train   = all_samples[:n_train]
    val     = all_samples[n_train:]

    print(f"  train={len(train)} | val={len(val)}")
    return train, val


class PixtralDataset(Dataset):
    def __init__(self, samples, processor):
        self.samples   = samples
        self.processor = processor
        self._debug_done = False

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]

        # Load the image with draft() for speed
        image = Image.open(path)
        if image.format == "JPEG":
            image.draft("RGB", (448, 448))
        image = image.convert("RGB")
        if max(image.size) > 448:
            image.thumbnail((448, 448), Image.LANCZOS)

        # Full conversation (prompt + answer)
        messages_full = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": PROMPT},
                ]
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": label}]
            }
        ]

        # Prompt only (to find where the loss starts)
        messages_prompt = messages_full[:-1]

        # Full text with the answer
        full_text = self.processor.apply_chat_template(
            messages_full, tokenize=False, add_generation_prompt=False
        )

        # Prompt-only text
        prompt_text = self.processor.apply_chat_template(
            messages_prompt, tokenize=False, add_generation_prompt=True
        )

        # Process the full text
        inputs = self.processor(
            text=full_text,
            images=[image],
            return_tensors="pt",
        )

        # Prompt length, to mask the loss
        prompt_inputs = self.processor(
            text=prompt_text,
            images=[image],
            return_tensors="pt",
        )
        prompt_len = prompt_inputs["input_ids"].shape[1]

        # Build labels — -100 everywhere except on the answer
        labels = inputs["input_ids"].clone()
        labels[0, :prompt_len] = -100

        # Debug only for the first sample
        if not self._debug_done:
            total      = labels.shape[1]
            non_masked = (labels[0] != -100).sum().item()
            print(f"  [DEBUG] Total tokens: {total} | "
                  f"With loss: {non_masked} | "
                  f"Masked: {total - non_masked} | "
                  f"Answer: '{label}'")
            self._debug_done = True

        return {
            "input_ids":      inputs["input_ids"].squeeze(0),
            "attention_mask": inputs["attention_mask"].squeeze(0),
            "pixel_values":   inputs["pixel_values"].squeeze(0),
            "labels":         labels.squeeze(0),
        }


def collate_fn(batch):
    """Pad the sequences of a batch to the same length."""
    max_len = max(item["input_ids"].shape[0] for item in batch)

    input_ids      = torch.zeros(len(batch), max_len, dtype=torch.long)
    attention_mask = torch.zeros(len(batch), max_len, dtype=torch.long)
    labels         = torch.full((len(batch), max_len), -100, dtype=torch.long)

    for i, item in enumerate(batch):
        seq_len = item["input_ids"].shape[0]
        input_ids[i, :seq_len]      = item["input_ids"]
        attention_mask[i, :seq_len] = item["attention_mask"]
        labels[i, :seq_len]         = item["labels"]

    pixel_values = torch.stack([item["pixel_values"] for item in batch])

    return {
        "input_ids":      input_ids,
        "attention_mask": attention_mask,
        "pixel_values":   pixel_values,
        "labels":         labels,
    }


# ─────────────────────────────────────────────
# 4. MODEL + LoRA
# ─────────────────────────────────────────────

def load_model_and_processor(model_path):
    print(f"[INFO] Loading model from: {model_path}")

    processor = AutoProcessor.from_pretrained(model_path)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    model = LlavaForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGETS,
        bias="none",
    )

    model = get_peft_model(model, lora_config)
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
            image = Image.open(path)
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

            outputs = model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False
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
    output_dir    = args.output_dir or str(cfg.path_of(f"training.expert_{args.category}_output"))
    excluded_file = cfg.path_of("training.train_images")
    model_path    = str(cfg.path_of("base_models.pixtral"))

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["CUDA_VISIBLE_DEVICES"]    = args.gpu

    torch.manual_seed(SEED)
    device = torch.device("cuda:0")
    os.makedirs(output_dir, exist_ok=True)

    print(f"Category:   {args.category}")
    print(f"GPU:        {args.gpu}")
    print(f"Output:     {output_dir}\n")

    # --- Load samples ---
    train_samples, val_samples = load_samples(excluded_file, args.category)

    # --- Model ---
    model, processor = load_model_and_processor(model_path)

    # --- Dataset ---
    train_dataset = PixtralDataset(train_samples, processor)
    val_dataset   = PixtralDataset(val_samples,   processor)

    print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)}\n")

    # --- HuggingFace Trainer ---
    training_args = TrainingArguments(
        output_dir                    = output_dir,
        num_train_epochs              = NUM_EPOCHS,
        per_device_train_batch_size   = BATCH_SIZE,
        per_device_eval_batch_size    = BATCH_SIZE,
        gradient_accumulation_steps   = GRAD_ACCUM,
        learning_rate                 = LR,
        warmup_ratio                  = WARMUP_RATIO,
        weight_decay                  = 0.01,
        bf16                          = True,
        eval_strategy                 = "epoch",
        save_strategy                 = "epoch",
        load_best_model_at_end        = True,
        metric_for_best_model         = "eval_loss",
        greater_is_better             = False,
        gradient_checkpointing        = True,
        gradient_checkpointing_kwargs = {"use_reentrant": False},
        dataloader_num_workers        = 2,
        logging_steps                 = 10,
        report_to                     = "none",
        seed                          = SEED,
        remove_unused_columns         = False,
    )

    trainer = Trainer(
        model         = model,
        args          = training_args,
        train_dataset = train_dataset,
        eval_dataset  = val_dataset,
        data_collator = collate_fn,
    )

    trainer.train()

    # --- Final evaluation ---
    print("\n--- Final evaluation on the validation set ---")
    val_subset = random.sample(val_samples, min(200, len(val_samples)))
    accuracy   = evaluate(model, processor, val_subset, device)

    # --- Save the adapter ---
    best_path = os.path.join(output_dir, "best")
    model.save_pretrained(best_path)
    processor.save_pretrained(best_path)

    metrics = {
        "category":    args.category,
        "accuracy":    round(accuracy, 4),
        "lora_r":      LORA_R,
        "lora_alpha":  LORA_ALPHA,
        "epochs":      NUM_EPOCHS,
        "prompt":      "structured",
    }
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n{'='*50}")
    print(f"TRAINING FINISHED — {args.category}")
    print(f"  Val accuracy: {accuracy:.4f}")
    print(f"  Adapter: {best_path}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()