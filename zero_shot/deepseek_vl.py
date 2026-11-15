"""
Zero-shot evaluation of DeepSeek-VL-7B.

Requires the official package: pip install git+https://github.com/deepseek-ai/DeepSeek-VL

Usage:
    python zero_shot/deepseek_vl.py --prompt structured
    python zero_shot/deepseek_vl.py --prompt unstructured
"""

import torch
from PIL import Image
from deepseek_vl.models import MultiModalityCausalLM, VLChatProcessor
from transformers import AutoModelForCausalLM

from common import parse_answer, parse_args, run
from prompts import PROMPTS
from utils import Config

MODEL_ID = "deepseek-ai/deepseek-vl-7b-chat"


class DeepSeekVL:
    def __init__(self, model_id, prompt, cache_dir=None):
        self.prompt = prompt
        self.processor: VLChatProcessor = VLChatProcessor.from_pretrained(model_id, cache_dir=cache_dir)
        self.tokenizer = self.processor.tokenizer
        model: MultiModalityCausalLM = AutoModelForCausalLM.from_pretrained(
            model_id, trust_remote_code=True, cache_dir=cache_dir)
        self.model = model.to(torch.bfloat16).cuda().eval()

    @torch.no_grad()
    def predict(self, image_path):
        image = Image.open(image_path).convert("RGB")
        conversation = [
            {"role": "User", "content": f"<image_placeholder>{self.prompt}", "images": [image]},
            {"role": "Assistant", "content": ""},
        ]
        inputs = self.processor(conversations=conversation, images=[image],
                                force_batchify=True).to(self.model.device)
        inputs_embeds = self.model.prepare_inputs_embeds(**inputs)
        out = self.model.language_model.generate(
            inputs_embeds=inputs_embeds, attention_mask=inputs.attention_mask,
            pad_token_id=self.tokenizer.eos_token_id, bos_token_id=self.tokenizer.bos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            max_new_tokens=10, do_sample=False, use_cache=True,
        )
        # generate() with inputs_embeds returns only the generated tokens.
        answer = self.tokenizer.decode(out[0].cpu().tolist(), skip_special_tokens=True).strip()
        return parse_answer(answer, first="REAL")


if __name__ == "__main__":
    args = parse_args(MODEL_ID)
    cfg = Config(args.config)
    model = DeepSeekVL(args.model, PROMPTS["deepseek_vl"][args.prompt], cfg.get("cache_dir"))
    run("deepseek_vl_7b", model, args)
