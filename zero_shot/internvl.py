"""
Zero-shot evaluation of InternVL (8B).

Usage:
    python zero_shot/internvl.py --prompt structured
    python zero_shot/internvl.py --prompt unstructured
"""

import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer

from common import parse_answer, parse_args, run
from prompts import PROMPTS
from utils import Config

MODEL_ID = "OpenGVLab/InternVL3_5-8B-Instruct"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"
IMG_START_TOKEN = "<img>"
IMG_END_TOKEN = "</img>"


# ── Image tiling, from the official InternVL inference code ──────────────

def build_transform(input_size):
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height
    target_ratios = sorted(
        {(i, j) for n in range(min_num, max_num + 1)
         for i in range(1, n + 1) for j in range(1, n + 1)
         if min_num <= i * j <= max_num},
        key=lambda x: x[0] * x[1])
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size)
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]
    resized_img = image.resize((target_width, target_height))
    cols = target_width // image_size
    tiles = []
    for i in range(blocks):
        box = ((i % cols) * image_size, (i // cols) * image_size,
               ((i % cols) + 1) * image_size, ((i // cols) + 1) * image_size)
        tiles.append(resized_img.crop(box))
    if use_thumbnail and len(tiles) != 1:
        tiles.append(image.resize((image_size, image_size)))
    return tiles


def load_image(image_path, input_size=448, max_num=9):
    image = Image.open(image_path).convert("RGB")
    transform = build_transform(input_size)
    tiles = dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    return torch.stack([transform(t) for t in tiles])


class InternVL:
    def __init__(self, model_id, prompt, cache_dir=None):
        self.prompt = prompt
        self.model = AutoModel.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, use_flash_attn=False,
            trust_remote_code=True, device_map="cuda:0", cache_dir=cache_dir,
        ).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=True, use_fast=False, cache_dir=cache_dir)

    @torch.no_grad()
    def predict(self, image_path):
        pixel_values = load_image(image_path).to(torch.bfloat16).cuda()
        image_tokens = (IMG_START_TOKEN
                        + IMG_CONTEXT_TOKEN * self.model.num_image_token * pixel_values.shape[0]
                        + IMG_END_TOKEN)
        messages = [{"role": "user", "content": f"<image>\n{self.prompt}"}]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt = prompt.replace("<image>", image_tokens, 1)
        inputs = self.tokenizer(prompt, return_tensors="pt").to("cuda")
        out = self.model.generate(**inputs, pixel_values=pixel_values, max_new_tokens=5, do_sample=False)
        # InternVL's generate() returns only the generated tokens.
        answer = self.tokenizer.decode(out[0], skip_special_tokens=True)
        torch.cuda.empty_cache()
        return parse_answer(answer, first="REAL")


if __name__ == "__main__":
    args = parse_args(MODEL_ID)
    cfg = Config(args.config)
    model = InternVL(args.model, PROMPTS["internvl"][args.prompt], cfg.get("cache_dir"))
    run("internvl_8b", model, args)
