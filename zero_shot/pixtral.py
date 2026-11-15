"""
Zero-shot evaluation of Pixtral-12B-2409 (served with vLLM).

Usage:
    python zero_shot/pixtral.py --prompt structured
    python zero_shot/pixtral.py --prompt unstructured
"""

import base64
import logging
import os
from pathlib import Path

os.environ.setdefault("VLLM_LOGGING_LEVEL", "ERROR")

from vllm import LLM
from vllm.sampling_params import SamplingParams

from common import parse_answer, parse_args, run
from prompts import PROMPTS
from utils import Config

logging.getLogger("vllm").setLevel(logging.ERROR)

MODEL_ID = "mistralai/Pixtral-12B-2409"


class Pixtral:
    def __init__(self, model_id, prompt, cache_dir=None):
        self.prompt = prompt
        self.llm = LLM(
            model=model_id, tokenizer_mode="mistral", max_model_len=23568,
            download_dir=cache_dir, gpu_memory_utilization=0.95, disable_log_stats=True,
        )
        self.sampling_params = SamplingParams(max_tokens=10, temperature=0.0)

    def predict(self, image_path):
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode("utf-8")
        ext = Path(image_path).suffix.lower().lstrip(".")
        mime = "image/jpeg" if ext in ("jpg", "jpeg") else "image/png"
        messages = [{"role": "user", "content": [
            {"type": "text", "text": self.prompt},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{img_b64}"}},
        ]}]
        output = self.llm.chat(messages, self.sampling_params)
        return parse_answer(output[0].outputs[0].text.strip(), first="FAKE")


if __name__ == "__main__":
    args = parse_args(MODEL_ID)
    cfg = Config(args.config)
    model = Pixtral(args.model, PROMPTS["pixtral"][args.prompt], cfg.get("cache_dir"))
    run("pixtral_12b", model, args)
