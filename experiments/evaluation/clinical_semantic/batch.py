"""Run a fresh LLM-assisted ThyClin evaluation for one generated-report file."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from experiments.common.io import (
    canonicalize_report_text,
    ground_truth_of,
    load_json_items,
    prediction_of,
    report_id_of,
    write_csv,
    write_json,
)
from experiments.evaluation.clinical_semantic.evaluator import ReportEvaluator
from experiments.evaluation.clinical_semantic.prompt import STRUCTURE_SYSTEM_PROMPT


def _text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()[:16]


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if "```" in cleaned:
        blocks = [block for block in cleaned.split("```") if "{" in block and "}" in block]
        if blocks:
            cleaned = blocks[-1].strip()
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:].strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start >= 0 and end > start:
        cleaned = cleaned[start : end + 1]
    payload = json.loads(cleaned)
    if not isinstance(payload, dict):
        raise ValueError("structured report response must be a JSON object")
    return payload


class RateLimiter:
    def __init__(self, requests_per_minute: int):
        self.rpm = requests_per_minute
        self.tokens = float(requests_per_minute)
        self.updated_at = time.monotonic()
        self.lock = asyncio.Lock()

    async def acquire(self) -> None:
        if self.rpm <= 0:
            return
        async with self.lock:
            now = time.monotonic()
            self.tokens = min(
                float(self.rpm),
                self.tokens + (now - self.updated_at) * (self.rpm / 60.0),
            )
            self.updated_at = now
            if self.tokens < 1:
                await asyncio.sleep((1 - self.tokens) / (self.rpm / 60.0))
                self.tokens = 0
            else:
                self.tokens -= 1


class PoeStructuredReportClient:
    def __init__(self, args: argparse.Namespace):
        from openai import AsyncOpenAI

        api_key = os.environ.get(args.api_key_env)
        if not api_key:
            raise RuntimeError(f"environment variable {args.api_key_env} is not set")
        self.client = AsyncOpenAI(api_key=api_key, base_url=args.base_url)
        self.model = args.model
        self.cache_path = args.cache_file.resolve()
        self.cache = self._load_cache()
        self.cache_lock = asyncio.Lock()
        self.semaphore = asyncio.Semaphore(args.max_concurrent)
        self.rate_limiter = RateLimiter(args.requests_per_minute)
        self.force_refresh = args.force_refresh
        self.cache_namespace = f"poe::{self.model}"

    def _load_cache(self) -> dict[str, Any]:
        if not self.cache_path.is_file():
            return {}
        payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
        return payload.get("entries", payload) if isinstance(payload, dict) else {}

    async def save(self) -> None:
        async with self.cache_lock:
            write_json(
                self.cache_path,
                {
                    "schema_version": 1,
                    "backend": "poe",
                    "model": self.model,
                    "entries": self.cache,
                },
            )

    async def extract(self, text: str, cache_key: str) -> dict[str, Any]:
        if not text:
            return {}
        async with self.cache_lock:
            if cache_key in self.cache and not self.force_refresh:
                return self.cache[cache_key]
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                await self.rate_limiter.acquire()
                async with self.semaphore:
                    response = await self.client.chat.completions.create(
                        model=self.model,
                        temperature=0,
                        messages=[
                            {"role": "system", "content": STRUCTURE_SYSTEM_PROMPT},
                            {"role": "user", "content": f"Structure this report as JSON:\n{text}"},
                        ],
                    )
                payload = _extract_json(response.choices[0].message.content or "")
                async with self.cache_lock:
                    self.cache[cache_key] = payload
                return payload
            except Exception as exc:
                last_error = exc
                await asyncio.sleep(2**attempt)
        raise RuntimeError(f"failed to structure report after three attempts: {last_error}")


class LocalTransformersStructuredReportClient:
    """Load one local instruction model and reuse it for the complete evaluation run."""

    def __init__(self, args: argparse.Namespace):
        model_path = str(args.local_model_path or "").strip()
        if not model_path:
            raise RuntimeError("--local-model-path is required for local_transformers structuring")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"[ThyClin] loading local structuring model: {model_path}", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype="auto",
            device_map=args.local_device_map,
        )
        self.model.eval()
        self.model_name = model_path
        self.max_new_tokens = args.local_max_new_tokens
        self.cache_namespace = f"local_transformers::{model_path}"
        self.cache_path = args.cache_file.resolve()
        self.cache = self._load_cache()
        self.cache_lock = asyncio.Lock()
        self.semaphore = asyncio.Semaphore(1)
        self.force_refresh = args.force_refresh
        print("[ThyClin] local structuring model loaded", flush=True)

    def _load_cache(self) -> dict[str, Any]:
        if not self.cache_path.is_file():
            return {}
        payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
        return payload.get("entries", payload) if isinstance(payload, dict) else {}

    async def save(self) -> None:
        async with self.cache_lock:
            write_json(
                self.cache_path,
                {
                    "schema_version": 1,
                    "backend": "local_transformers",
                    "model": self.model_name,
                    "entries": self.cache,
                },
            )

    def _generate(self, text: str) -> dict[str, Any]:
        import torch

        messages = [
            {"role": "system", "content": STRUCTURE_SYSTEM_PROMPT},
            {"role": "user", "content": f"Structure this report as JSON:\n{text}"},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        model_inputs = self.tokenizer([prompt], return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            generated = self.model.generate(
                **model_inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        generated = generated[:, model_inputs.input_ids.shape[1] :]
        response = self.tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
        return _extract_json(response)

    async def extract(self, text: str, cache_key: str) -> dict[str, Any]:
        if not text:
            return {}
        async with self.cache_lock:
            if cache_key in self.cache and not self.force_refresh:
                return self.cache[cache_key]
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                async with self.semaphore:
                    payload = await asyncio.to_thread(self._generate, text)
                async with self.cache_lock:
                    self.cache[cache_key] = payload
                return payload
            except Exception as exc:
                last_error = exc
                await asyncio.sleep(2**attempt)
        raise RuntimeError(f"local model failed to structure report after three attempts: {last_error}")


async def evaluate(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.structuring_backend == "local_transformers":
        client = LocalTransformersStructuredReportClient(args)
    else:
        client = PoeStructuredReportClient(args)
    evaluator = ReportEvaluator()
    items = load_json_items(args.input.resolve())
    if args.limit is not None:
        items = items[: args.limit]

    async def process(item: dict[str, Any]) -> dict[str, Any]:
        report_id = report_id_of(item)
        gt = canonicalize_report_text(ground_truth_of(item))
        prediction = canonicalize_report_text(prediction_of(item))
        if not report_id or not gt or not prediction:
            return {"report_id": report_id, "error": "missing report_id, ground truth, or prediction"}
        gt_key = f"{client.cache_namespace}::GT::{args.dataset}::{report_id}::{_text_hash(gt)}"
        pred_key = (
            f"{client.cache_namespace}::PRED::{args.dataset}::{args.output_model}::"
            f"{report_id}::{_text_hash(prediction)}"
        )
        gt_struct, pred_struct = await asyncio.gather(
            client.extract(gt, gt_key),
            client.extract(prediction, pred_key),
        )
        return {
            "dataset": args.dataset,
            "model": args.output_model,
            "report_id": report_id,
            "source_file": args.input.name,
            **asdict(evaluator.evaluate(gt_struct, pred_struct)),
        }

    tasks = [asyncio.create_task(process(item)) for item in items]
    results: list[dict[str, Any]] = []
    for index, task in enumerate(asyncio.as_completed(tasks), 1):
        try:
            results.append(await task)
        except Exception as exc:
            results.append({"report_id": "", "error": f"{type(exc).__name__}: {exc}"})
        if index % args.save_every == 0 or index == len(tasks):
            await client.save()
            print(f"[ThyClin] {index}/{len(tasks)}", flush=True)
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-model", required=True, help="Display name for the evaluated report generator")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-file", type=Path, required=True)
    parser.add_argument(
        "--structuring-backend",
        choices=["poe", "local_transformers"],
        default="poe",
        help="Use Poe GPT-4o-mini by default, or one process-local Transformers model.",
    )
    parser.add_argument("--api-key-env", default="POE_API_KEY")
    parser.add_argument("--base-url", default="https://api.poe.com/v1")
    parser.add_argument("--model", default="GPT-4o-mini", help="LLM used only for report structuring")
    parser.add_argument("--local-model-path", default=None)
    parser.add_argument("--local-max-new-tokens", type=int, default=2048)
    parser.add_argument("--local-device-map", default="auto")
    parser.add_argument("--max-concurrent", type=int, default=5)
    parser.add_argument("--requests-per-minute", type=int, default=30)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force-refresh", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows = asyncio.run(evaluate(args))
    fields = sorted({key for row in rows for key in row})
    write_csv(args.output.resolve(), rows, fields)
    print(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
