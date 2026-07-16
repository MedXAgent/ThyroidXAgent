from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision import transforms


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def build_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )


def load_runtime(
    *,
    kmve_code_root: Path,
    model_path: Path,
    technical_words: Path,
    annotation: Path,
    device: torch.device,
) -> tuple[Any, Any]:
    required = [
        (kmve_code_root, "KMVE code root"),
        (model_path, "KMVE checkpoint"),
        (technical_words, "technical-word dictionary"),
        (annotation, "KMVE annotation file"),
    ]
    for path, label in required:
        if not path.exists():
            raise FileNotFoundError(f"{label} does not exist: {path}")

    sys.path.insert(0, str(kmve_code_root.resolve()))
    try:
        from config import config as model_args
        from models.SGF_model import SGF
        from modules.tokenizers import Tokenizer
    except ImportError as exc:
        raise ImportError(
            f"Cannot import KMVE runtime from {kmve_code_root}; expected config.py, models/ and modules/."
        ) from exc

    model_args.jieba_dir = str(technical_words)
    model_args.technical_word = str(technical_words)
    model_args.ann_path = str(annotation)
    model_args.dict_pth = " "

    tokenizer = Tokenizer(model_args)
    model = SGF(model_args, tokenizer).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    try:
        model.load_state_dict(checkpoint.get("state_dict", checkpoint), strict=False)
    except RuntimeError as exc:
        message = str(exc)
        if "size mismatch" in message and ("tgt_embed" in message or "logit" in message):
            raise RuntimeError(
                "KMVE checkpoint/tokenizer vocabulary mismatch. Pass the checkpoint-matched "
                "new_thyroid_kmve.json to --annotation; the KMVE test-set new_Thyroid2.json "
                "is a different file and cannot initialize this checkpoint."
            ) from exc
        raise
    model.eval()
    return tokenizer, model


def select_and_preprocess_images(
    image_paths: list[Path],
    *,
    images_per_case: int,
    transform: transforms.Compose,
) -> tuple[torch.Tensor | None, list[str]]:
    existing = [path for path in image_paths if path.exists()]
    if not existing:
        return None, []
    if len(existing) < images_per_case:
        repeats = (images_per_case + len(existing) - 1) // len(existing)
        selected = (existing * repeats)[:images_per_case]
    else:
        selected = random.sample(existing, images_per_case)
    images = [transform(Image.open(path).convert("RGB")) for path in selected]
    return torch.stack(images, 0), [str(path) for path in selected]


def generate_report(*, model: Any, tokenizer: Any, images: torch.Tensor, device: torch.device) -> str:
    with torch.no_grad():
        output, _ = model(images.unsqueeze(0).to(device), mode="sample")
    return tokenizer.decode(output[0].detach().cpu().numpy())
