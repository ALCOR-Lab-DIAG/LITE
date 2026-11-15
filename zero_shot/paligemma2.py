"""
Zero-shot evaluation of PaliGemma2-10B (mix, 224px).

Decoding is constrained to the tokens REAL / FAKE (upper, lower and title case), and a
single token is generated. The model is gated on Hugging Face: accept its license and
log in with `huggingface-cli login` before running.

Usage:
    python zero_shot/paligemma2.py --prompt structured
    python zero_shot/paligemma2.py --prompt unstructured
"""

import torch
from PIL import Image
from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor

from common import BinaryLogitsProcessor, parse_args, run
from prompts import PROMPTS
from utils import Config

MODEL_ID = "google/paligemma2-10b-mix-224"

# Token ids in the PaliGemma 2 vocabulary
FAKE_TOKEN_IDS = [221941, 29565, 41181]   # FAKE, fake, Fake
REAL_TOKEN_IDS = [39991, 6501, 11050]     # REAL, real, Real


class PaliGemma2:
    def __init__(self, model_id, prompt, cache_dir=None):
        self.prompt = prompt
        self.model = PaliGemmaForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map={"": 0},
            low_cpu_mem_usage=True, cache_dir=cache_dir,
        ).eval()
        self.processor = PaliGemmaProcessor.from_pretrained(model_id, cache_dir=cache_dir)
        self.logits_processor = BinaryLogitsProcessor(FAKE_TOKEN_IDS + REAL_TOKEN_IDS)

    @torch.no_grad()
    def predict(self, image_path):
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(text=self.prompt, images=image, return_tensors="pt", padding="longest")
        inputs = {k: v.to(self.model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[-1]
        out = self.model.generate(**inputs, max_new_tokens=1, do_sample=False,
                                  logits_processor=[self.logits_processor])
        raw = self.processor.decode(out[0][input_len:], skip_special_tokens=True).strip().upper()
        if "FAKE" in raw or raw.startswith("F"):
            return "FAKE"
        if "REAL" in raw or raw.startswith("R"):
            return "REAL"
        return "UNKNOWN"


if __name__ == "__main__":
    args = parse_args(MODEL_ID)
    cfg = Config(args.config)
    model = PaliGemma2(args.model, PROMPTS["paligemma2"][args.prompt], cfg.get("cache_dir"))
    run("paligemma2_10b", model, args)
