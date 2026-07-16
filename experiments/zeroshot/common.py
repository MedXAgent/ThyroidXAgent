"""Dataset and prompt helpers shared by zero-shot runners."""

from __future__ import annotations

import ast
import random
from pathlib import Path

from experiments.report_generation.datasets import (
    ExperimentCase,
    load_center353_cases,
    load_inhouse_cases,
    load_usdata_cases,
)


DEFAULT_PROMPT_SOURCE = Path(__file__).resolve().parent / "prompts" / "final_zh_prompt_source.py"
KMVE_PROMPT_SOURCE = Path(__file__).resolve().parent / "prompts" / "kmve_prompt_source.py"


def default_prompt_source(dataset: str) -> Path:
    return KMVE_PROMPT_SOURCE if dataset == "kmve" else DEFAULT_PROMPT_SOURCE


def extract_string_literal(path: Path, name: str) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(target, ast.Name) and target.id == name for target in targets):
                return str(ast.literal_eval(node.value))
    raise ValueError(f"cannot find string literal {name!r} in {path}")


def load_cases(args) -> list[ExperimentCase]:
    if args.dataset == "inhouse":
        if not args.test_set or not args.data_root:
            raise ValueError("inhouse requires --test-set and --data-root")
        cases = load_inhouse_cases(args.test_set.resolve(), args.data_root.resolve())
    elif args.dataset == "kmve":
        if not args.manifest or not args.data_root:
            raise ValueError("kmve requires --manifest and --data-root")
        cases = load_usdata_cases(
            args.manifest.resolve(),
            args.data_root.resolve(),
            split=args.split,
        )
    elif args.dataset == "center353":
        if not args.manifest:
            raise ValueError("center353 requires --manifest")
        cases = load_center353_cases(
            args.manifest.resolve(),
            local_raw_root=args.local_raw_root,
            server_raw_root=args.server_raw_root,
        )
    else:
        raise ValueError(f"unsupported zero-shot dataset: {args.dataset}")
    if args.max_cases is not None:
        cases = cases[: args.max_cases]
    return cases


def select_case_images(
    cases: list[ExperimentCase],
    *,
    dataset: str,
    num_images: int,
    seed: int,
) -> dict[str, tuple[str, ...]]:
    rng = random.Random(seed)
    selected: dict[str, tuple[str, ...]] = {}
    for case in cases:
        images = list(case.image_paths)
        if dataset == "kmve":
            images = images[:num_images] if num_images > 0 else images
        elif num_images > 0 and len(images) > num_images:
            images = rng.sample(images, num_images)
        selected[case.report_id] = tuple(images)
    return selected
