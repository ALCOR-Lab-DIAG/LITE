"""
Zero-shot evaluation of Qwen2.5-VL-7B-Instruct.

Usage:
    python zero_shot/qwen2_5_vl.py --prompt structured
    python zero_shot/qwen2_5_vl.py --prompt unstructured
"""

import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from common import parse_answer, parse_args, run
from prompts import PROMPTS
from utils import Config

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"


class Qwen25VL:
    def __init__(self, model_id, prompt, cache_dir=None):
        self.prompt = prompt
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="auto",
            trust_remote_code=True, cache_dir=cache_dir,
        ).eval()
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True, cache_dir=cache_dir)

    @torch.no_grad()
    def predict(self, image_path):
        image = Image.open(image_path).convert("RGB")
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": self.prompt},
        ]}]
        chat = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs = process_vision_info(messages)[0]
        inputs = self.processor(text=[chat], images=image_inputs, padding=True,
                                return_tensors="pt").to(self.model.device)
        out = self.model.generate(**inputs, max_new_tokens=5, do_sample=False)
        # Decode only the generated tokens (the prompt itself contains the words REAL and FAKE).
        generated = out[0][inputs["input_ids"].shape[1]:]
        return parse_answer(self.processor.decode(generated, skip_special_tokens=True), first="REAL")


if __name__ == "__main__":
    args = parse_args(MODEL_ID)
    cfg = Config(args.config)
    model = Qwen25VL(args.model, PROMPTS["qwen2_5_vl"][args.prompt], cfg.get("cache_dir"))
    run("qwen2_5_vl_7b", model, args)
