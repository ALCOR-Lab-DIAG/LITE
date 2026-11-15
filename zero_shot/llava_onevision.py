"""
Zero-shot evaluation of LLaVA-OneVision-1.5-8B-Instruct.

Decoding is constrained to the first token of REAL / FAKE (in their common spellings),
and a single token is generated.

Usage:
    python zero_shot/llava_onevision.py --prompt structured
    python zero_shot/llava_onevision.py --prompt unstructured
"""

import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoModelForCausalLM, AutoProcessor

from common import BinaryLogitsProcessor, parse_args, run
from prompts import PROMPTS
from utils import Config

MODEL_ID = "lmms-lab/LLaVA-OneVision-1.5-8B-Instruct"

FAKE_VARIANTS = ["FAKE", "fake", "Fake", "FA", "F", " FAKE", " fake", " Fake"]
REAL_VARIANTS = ["REAL", "real", "Real", "RE", "REA", " REAL", " real", " Real"]


def first_token_ids(tokenizer, variants):
    ids = set()
    for v in variants:
        toks = tokenizer.encode(v, add_special_tokens=False)
        if toks:
            ids.add(toks[0])
    return ids


class LLaVAOneVision:
    def __init__(self, model_id, prompt, cache_dir=None):
        self.prompt = prompt
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16, device_map="cuda",
            trust_remote_code=True, cache_dir=cache_dir,
        ).eval()
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True, cache_dir=cache_dir)

        tok = self.processor.tokenizer
        fake_ids = first_token_ids(tok, FAKE_VARIANTS)
        real_ids = first_token_ids(tok, REAL_VARIANTS)
        overlap = fake_ids & real_ids          # ambiguous tokens are not allowed
        self.logits_processor = BinaryLogitsProcessor((fake_ids | real_ids) - overlap)

    @torch.no_grad()
    def predict(self, image_path):
        Image.open(image_path).convert("RGB")   # fail early on unreadable images
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image_path},
            {"type": "text", "text": self.prompt},
        ]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, _ = process_vision_info(messages)
        inputs = self.processor(text=[text], images=[image_inputs[0]], padding=True, return_tensors="pt")
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
        out = self.model.generate(
            **inputs, max_new_tokens=1, do_sample=False,
            logits_processor=[self.logits_processor],
            pad_token_id=self.processor.tokenizer.eos_token_id,
        )
        token = self.processor.tokenizer.decode([out[0, inputs["input_ids"].shape[1]].item()])
        t = token.strip().upper()
        return "FAKE" if t.startswith("F") else "REAL" if t.startswith("R") else "UNKNOWN"


if __name__ == "__main__":
    args = parse_args(MODEL_ID)
    cfg = Config(args.config)
    model = LLaVAOneVision(args.model, PROMPTS["llava_onevision"][args.prompt], cfg.get("cache_dir"))
    run("llava_onevision_8b", model, args)
