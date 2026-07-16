"""Portable Poe/OpenAI-compatible zero-shot multimodal report generation."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import mimetypes
import os
import time
from pathlib import Path
from typing import Any

from experiments.common.io import read_json, write_json
from experiments.zeroshot.common import (
    default_prompt_source,
    extract_string_literal,
    load_cases,
    select_case_images,
)


MODEL_REGISTRY = {
    "gpt-4o": "GPT-4o",
    "gpt-5": "gpt-5-chat",
    "gemini-2.5-pro": "Gemini-2.5-Pro",
    "qwen3.5-397b-a17b": "qwen3.5-397b-a17b",
    "claude-sonnet-4.6": "Claude-Sonnet-4.6",
}

MODEL_EXTRA_PARAMS: dict[str, dict[str, object]] = {
    "gemini-2.5-pro": {"thinking_budget": 0},
    "claude-sonnet-4.6": {"reasoning_effort": "none"},
}


def resolve_transport(model_key: str, requested: str) -> str:
    """Resolve the finalized provider transport for a model row."""
    if requested != "auto":
        return requested
    return "openai_compatible" if model_key == "claude-sonnet-4.6" else "poe_protocol"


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


def image_content(path: Path) -> dict[str, Any]:
    mime_type, _ = mimetypes.guess_type(str(path))
    if not mime_type or not mime_type.startswith("image/"):
        mime_type = "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{encoded}"}}


async def run(args: argparse.Namespace) -> list[dict[str, Any]]:
    from openai import AsyncOpenAI

    api_key = os.environ.get(args.api_key_env)
    if not api_key and not args.dry_run:
        raise RuntimeError(f"environment variable {args.api_key_env} is not set")
    cases = load_cases(args)
    selected_images = select_case_images(
        cases,
        dataset=args.dataset,
        num_images=args.num_images,
        seed=args.seed,
    )
    system_prompt = extract_string_literal(args.prompt_source.resolve(), "SYSTEM_PROMPT")
    model_key = args.model_key or args.model
    if not model_key:
        raise ValueError("set --model-key or --model")
    provider_model = args.model or MODEL_REGISTRY.get(model_key, model_key)
    extra_params = MODEL_EXTRA_PARAMS.get(model_key, {})
    transport = resolve_transport(model_key, args.transport)

    existing: list[dict[str, Any]] = []
    if args.output.is_file() and not args.force:
        payload = read_json(args.output)
        if isinstance(payload, list):
            existing = [item for item in payload if isinstance(item, dict)]
    processed = {str(item.get("report_id", "")) for item in existing}
    pending = [case for case in cases if case.report_id not in processed]

    print(
        f"dataset={args.dataset} cases={len(cases)} pending={len(pending)} "
        f"model={model_key}->{provider_model} transport={transport}"
    )
    if pending:
        first_images = selected_images[pending[0].report_id]
        print(f"first_case={pending[0].report_id} images={len(first_images)}")
    if args.dry_run:
        return existing

    client = AsyncOpenAI(api_key=api_key, base_url=args.base_url) if transport == "openai_compatible" else None
    limiter = RateLimiter(args.requests_per_minute)
    semaphore = asyncio.Semaphore(args.max_concurrent)
    results = list(existing)
    result_lock = asyncio.Lock()

    async def process(case) -> None:
        images = [Path(path) for path in selected_images[case.report_id] if Path(path).is_file()]
        if not images:
            print(f"[skip] {case.report_id}: no readable images")
            return
        last_error: Exception | None = None
        for attempt in range(args.retries):
            try:
                await limiter.acquire()
                async with semaphore:
                    if transport == "poe_protocol":
                        generated = await _call_poe_protocol(
                            api_key=api_key,
                            model=provider_model,
                            system_prompt=system_prompt,
                            user_prompt=args.user_prompt,
                            images=images,
                            extra_params=extra_params,
                        )
                    else:
                        generated = await _call_openai_compatible(
                            client=client,
                            model=provider_model,
                            system_prompt=system_prompt,
                            user_prompt=args.user_prompt,
                            images=images,
                            temperature=args.temperature,
                            extra_params=extra_params,
                        )
                row = {
                    "report_id": case.report_id,
                    "case_id": case.case_id,
                    "generated_report": generated,
                    "ground_truth": case.ground_truth,
                    "model": model_key,
                    "provider_model": provider_model,
                    "provider": transport,
                    "base_url": args.base_url,
                    "seed": args.seed,
                    "selected_images": [str(path) for path in images],
                }
                async with result_lock:
                    results.append(row)
                    processed.add(case.report_id)
                    if args.save_every and len(results) % args.save_every == 0:
                        write_json(args.output, results)
                print(f"[done] {case.report_id}", flush=True)
                return
            except Exception as exc:
                last_error = exc
                await asyncio.sleep(2**attempt)
        print(f"[error] {case.report_id}: {last_error}", flush=True)

    await asyncio.gather(*(process(case) for case in pending))
    results.sort(key=lambda item: str(item.get("report_id", "")))
    write_json(args.output, results)
    return results


async def _call_openai_compatible(
    *,
    client,
    model: str,
    system_prompt: str,
    user_prompt: str,
    images: list[Path],
    temperature: float,
    extra_params: dict[str, object],
) -> str:
    content: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
    content.extend(image_content(path) for path in images)
    kwargs: dict[str, Any] = {}
    if extra_params:
        kwargs["extra_body"] = extra_params
    response = await client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
        **kwargs,
    )
    return response.choices[0].message.content or ""


async def _call_poe_protocol(
    *,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    images: list[Path],
    extra_params: dict[str, object],
) -> str:
    import fastapi_poe as fp
    import fastapi_poe.client as poe_client

    attachments = []
    for image_path in images:
        with image_path.open("rb") as handle:
            attachments.append(await fp.upload_file(handle, api_key=api_key))
    request_kwargs: dict[str, Any] = {}
    if extra_params:
        request_kwargs["extra_params"] = extra_params
    request = fp.QueryRequest(
        query=[
            fp.ProtocolMessage(role="system", content=system_prompt),
            fp.ProtocolMessage(role="user", content=user_prompt, attachments=attachments),
        ],
        user_id="",
        conversation_id="",
        message_id="",
        version=poe_client.PROTOCOL_VERSION,
        type="query",
        **request_kwargs,
    )
    parts = []
    async for partial in fp.stream_request(request=request, bot_name=model, api_key=api_key):
        parts.append(partial.text)
    return "".join(parts)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["inhouse", "kmve", "center353"], required=True)
    parser.add_argument("--test-set", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--local-raw-root", default=None)
    parser.add_argument("--server-raw-root", default=None)
    parser.add_argument("--model", default=None, help="Optional provider bot-name override")
    parser.add_argument("--model-key", choices=sorted(MODEL_REGISTRY), default=None)
    parser.add_argument(
        "--transport",
        choices=["auto", "poe_protocol", "openai_compatible"],
        default="auto",
        help="Historical auto mode uses Poe protocol except for Claude's OpenAI-compatible endpoint.",
    )
    parser.add_argument("--base-url", default="https://api.poe.com/v1")
    parser.add_argument("--api-key-env", default="POE_API_KEY")
    parser.add_argument("--prompt-source", type=Path, default=None)
    parser.add_argument("--user-prompt", default="请分析图像并生成报告。")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--num-images",
        type=int,
        default=None,
        help="Defaults to random 5 for SMU-HMC/ZJH-TS and first 15 for KMVE.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--max-concurrent", type=int, default=20)
    parser.add_argument("--requests-per-minute", type=int, default=150)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.prompt_source = args.prompt_source or default_prompt_source(args.dataset)
    args.num_images = args.num_images if args.num_images is not None else (15 if args.dataset == "kmve" else 5)
    if not args.model and not args.model_key:
        raise SystemExit("set --model-key or --model")
    args.output = args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = asyncio.run(run(args))
    print(f"saved {len(rows)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
