"""FastAPI service exposing high-level ThyRG GPU tool runtime operations."""

from __future__ import annotations

import argparse
import asyncio
import json
import threading
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .config import Settings, load_settings
from .report_profiles import DEFAULT_REPORT_TEMPLATE_PROFILE, normalize_report_template_profile
from .state import new_state
from .tool_clients.base import ToolClient
from .tool_clients.local import LocalToolClient
from .tool_clients.mock import MockToolClient
from .tool_clients.replay import ReplayToolClient
from .tool_clients.tage_config import build_tage_tool_config
from .tool_clients.tage_runtime import _default_legacy_root


class PreprocessRequest(BaseModel):
    image_paths: list[str]


class VideoKeyframesRequest(BaseModel):
    videos: list[dict[str, Any]]
    output_dir: str
    sample_step: int = Field(default=30, ge=1)
    confidence_threshold: float = Field(default=0.6, ge=0, le=1)
    max_frames_per_group: int = Field(default=2, ge=1)


class NoduleAnalysisRequest(BaseModel):
    image_infos: dict[str, Any]
    image_ids: list[str] = Field(min_length=1)


class PlanRequest(BaseModel):
    image_infos: dict[str, Any] = Field(default_factory=dict)


class ExecutePlanRequest(BaseModel):
    diagnostic_plan: dict[str, Any] = Field(default_factory=dict)
    image_infos: dict[str, Any] = Field(default_factory=dict)


class GenerateReportRequest(BaseModel):
    tool_results: dict[str, Any] = Field(default_factory=dict)
    report_template_profile: str = DEFAULT_REPORT_TEMPLATE_PROFILE


class GpuServiceTimeoutError(Exception):
    """Raised when a GPU service operation exceeds the configured soft timeout."""


class WorkerResult:
    def __init__(self):
        self.done = threading.Event()
        self.result: Any = None
        self.exception: Exception | None = None


class GpuExecutionController:
    def __init__(self, max_concurrency: int = 1, request_timeout_seconds: float | None = None):
        self.max_concurrency = max(1, int(max_concurrency))
        self.request_timeout_seconds = request_timeout_seconds
        self._semaphore = asyncio.Semaphore(self.max_concurrency)
        self._background_tasks: set[asyncio.Task] = set()
        self.active = 0
        self.queued = 0
        self.total_started = 0
        self.total_completed = 0
        self.total_failed = 0
        self.total_timed_out = 0
        self.total_late_finished = 0

    def snapshot(self) -> dict[str, Any]:
        return {
            "max_concurrency": self.max_concurrency,
            "request_timeout_seconds": self.request_timeout_seconds,
            "active": self.active,
            "queued": self.queued,
            "total_started": self.total_started,
            "total_completed": self.total_completed,
            "total_failed": self.total_failed,
            "total_timed_out": self.total_timed_out,
            "total_late_finished": self.total_late_finished,
        }

    async def run(self, operation: str, func: Callable[[], Any]) -> Any:
        self.queued += 1
        await self._semaphore.acquire()
        self.queued -= 1
        self.active += 1
        self.total_started += 1

        worker = _run_in_worker_thread(func)
        release_now = True
        try:
            result = await _wait_for_worker(worker, timeout_seconds=self.request_timeout_seconds)
        except asyncio.TimeoutError:
            release_now = False
            self.total_timed_out += 1
            task = asyncio.create_task(self._finish_late_worker(worker))
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)
            timeout = self.request_timeout_seconds
            raise GpuServiceTimeoutError(f"{operation} timed out after {timeout} seconds")
        except Exception:
            self.total_failed += 1
            raise
        else:
            self.total_completed += 1
            return result
        finally:
            if release_now:
                self._release_slot()

    async def _finish_late_worker(self, worker: WorkerResult) -> None:
        try:
            await _wait_for_worker(worker, timeout_seconds=None)
        except Exception:
            pass
        self.total_late_finished += 1
        self._release_slot()

    def _release_slot(self) -> None:
        self.active = max(0, self.active - 1)
        self._semaphore.release()


def create_app(settings: Settings | None = None, tools: ToolClient | None = None) -> FastAPI:
    settings = settings or load_settings()
    tools = tools or _build_service_tool_client(settings)
    controller = GpuExecutionController(
        max_concurrency=settings.gpu_service_max_concurrency,
        request_timeout_seconds=settings.gpu_service_request_timeout_seconds,
    )
    app = FastAPI(title="ThyroidXAgent GPU Tool Service")

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid4().hex
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        return _error_response(
            request,
            status_code=422,
            code="validation_error",
            message="request validation failed",
            error_type=exc.__class__.__name__,
            details=exc.errors(),
        )

    @app.exception_handler(GpuServiceTimeoutError)
    async def timeout_exception_handler(request: Request, exc: GpuServiceTimeoutError):
        return _error_response(
            request,
            status_code=504,
            code="request_timeout",
            message=str(exc),
            error_type=exc.__class__.__name__,
        )

    @app.exception_handler(Exception)
    async def runtime_exception_handler(request: Request, exc: Exception):
        return _error_response(
            request,
            status_code=500,
            code="runtime_error",
            message=str(exc),
            error_type=exc.__class__.__name__,
        )

    @app.get("/runtime/health")
    async def health(request: Request):
        validation = _validate_config(settings)
        runtime_ready = bool(validation["ok"])
        return _success(
            request,
            {
                "status": "ok" if runtime_ready else "not_ready",
                "backend": settings.tool_backend,
                "server_alive": True,
                "runtime_ready": runtime_ready,
                "validation": validation,
                "execution": controller.snapshot(),
            },
        )

    @app.get("/runtime/config")
    async def config(request: Request):
        return _success(request, {
            "tool_backend": settings.tool_backend,
            "model_root": str(settings.model_root) if settings.model_root else None,
            "artifact_dir": str(settings.artifact_dir) if settings.artifact_dir else None,
            "device": settings.device,
            "tage_config_json": str(settings.tage_config_json) if settings.tage_config_json else None,
            "validation": _validate_config(settings),
            "execution": controller.snapshot(),
            "video_keyframes": {
                "supported": True,
                "sample_step": settings.video_sample_step,
                "confidence_threshold": settings.video_confidence_threshold,
                "max_frames_per_group": settings.video_max_frames_per_group,
            },
        })

    @app.post("/runtime/preprocess")
    async def preprocess(request: Request, payload: PreprocessRequest):
        state = new_state("gpu-service", "runtime-preprocess")
        state["input_images"] = list(payload.image_paths)
        image_infos = await controller.run("preprocess", lambda: tools.preprocess(state))
        return _success(request, {"image_infos": _json_safe(image_infos)})

    @app.post("/runtime/video-keyframes")
    async def video_keyframes(request: Request, payload: VideoKeyframesRequest):
        result = await controller.run(
            "video_keyframes",
            lambda: tools.extract_video_keyframes(
                videos=payload.videos,
                output_dir=payload.output_dir,
                sample_step=payload.sample_step,
                confidence_threshold=payload.confidence_threshold,
                max_frames_per_group=payload.max_frames_per_group,
            ),
        )
        return _success(request, {"result": _json_safe(result)})

    @app.post("/runtime/nodule-analysis")
    async def nodule_analysis(request: Request, payload: NoduleAnalysisRequest):
        result = await controller.run(
            "nodule_analysis",
            lambda: tools.analyze_nodules(
                image_infos=payload.image_infos,
                image_ids=payload.image_ids,
            ),
        )
        return _success(request, {"result": _json_safe(result)})

    @app.post("/runtime/plan")
    async def plan(request: Request, payload: PlanRequest):
        state = new_state("gpu-service", "runtime-plan")
        state["image_infos"] = payload.image_infos
        if hasattr(tools, "plan"):
            diagnostic_plan = await controller.run(
                "plan",
                lambda: tools.plan(state),  # type: ignore[attr-defined]
            )
        else:
            diagnostic_plan = _plan_fallback(payload.image_infos)
        return _success(request, {"diagnostic_plan": _json_safe(diagnostic_plan)})

    @app.post("/runtime/execute-plan")
    async def execute_plan(request: Request, payload: ExecutePlanRequest):
        state = new_state("gpu-service", "runtime-execute-plan")
        state["diagnostic_plan"] = payload.diagnostic_plan
        state["image_infos"] = payload.image_infos
        if hasattr(tools, "execute_plan"):
            tool_results = await controller.run(
                "execute_plan",
                lambda: tools.execute_plan(state),  # type: ignore[attr-defined]
            )
        else:
            tool_results = await controller.run(
                "execute_plan",
                lambda: _execute_individual_tools(tools, state),
            )
        return _success(request, {"tool_results": _json_safe(tool_results)})

    @app.post("/runtime/generate-report")
    async def generate_report(request: Request, payload: GenerateReportRequest):
        state = new_state("gpu-service", "runtime-generate-report")
        state["tool_results"] = payload.tool_results
        state["report_template_profile"] = normalize_report_template_profile(payload.report_template_profile)
        if hasattr(tools, "generate_report"):
            report = await controller.run(
                "generate_report",
                lambda: tools.generate_report(state),  # type: ignore[attr-defined]
            )
        else:
            report = await controller.run(
                "generate_report",
                lambda: _generate_fallback_report(payload.tool_results),
            )
        return _success(
            request,
            {
                "report": _json_safe(report),
                "report_generation_debug": _json_safe(
                    getattr(tools, "last_report_generation_debug", None) or {}
                ),
            },
        )

    return app


def _run_in_worker_thread(func: Callable[[], Any]) -> WorkerResult:
    worker = WorkerResult()

    def target() -> None:
        try:
            worker.result = func()
        except Exception as exc:
            worker.exception = exc
        finally:
            worker.done.set()

    threading.Thread(target=target, daemon=True).start()
    return worker


async def _wait_for_worker(worker: WorkerResult, timeout_seconds: float | None) -> Any:
    loop = asyncio.get_running_loop()
    deadline = None if timeout_seconds is None else loop.time() + timeout_seconds
    while not worker.done.is_set():
        if deadline is not None:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise asyncio.TimeoutError
            await asyncio.sleep(min(0.01, remaining))
        else:
            await asyncio.sleep(0.01)
    if worker.exception is not None:
        raise worker.exception
    return worker.result


def _build_service_tool_client(settings: Settings) -> ToolClient:
    if settings.tool_backend == "local":
        return LocalToolClient(build_tage_tool_config(settings))
    if settings.tool_backend == "replay":
        if not settings.replay_dir:
            raise ValueError("replay_dir is required for replay tool backend")
        return ReplayToolClient(settings.replay_dir)
    if settings.tool_backend == "http":
        raise ValueError("GPU tool service cannot use http tool backend")
    return MockToolClient()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ThyroidXAgent GPU Tool Service")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--check-config", action="store_true", help="validate runtime config and exit")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.check_config:
        validation = _validate_config(load_settings())
        print(json.dumps(validation, ensure_ascii=False, indent=2))
        return 0 if validation["ok"] else 1
    import uvicorn

    uvicorn.run(create_app(), host=args.host, port=args.port)
    return 0


def _execute_individual_tools(tools: ToolClient, state: dict[str, Any]) -> dict[str, Any]:
    image_infos = state.get("image_infos") or {}
    all_ids = list(image_infos.keys())
    nodule_ids = [image_id for image_id, info in image_infos.items() if info.get("has_nodule") is True]
    gland_ids = [image_id for image_id, info in image_infos.items() if info.get("region") in {"LL", "ML", "LR", "MR", "M"}]
    results: dict[str, Any] = {
        "gland_caption": tools.gland_caption(state, all_ids[:2]),
        "gland_measure": tools.gland_measure(state, gland_ids),
    }
    if nodule_ids:
        results["nodule_segment"] = tools.nodule_segment(state, nodule_ids)
        results["spacing_predict"] = tools.spacing_predict(state, nodule_ids)
        results["tirads_classifier"] = tools.tirads_classifier(state, nodule_ids)
        results["nodule_fusion"] = tools.nodule_fusion({**state, "tool_results": results})
    return results


def _plan_fallback(image_infos: dict[str, Any]) -> dict[str, Any]:
    nodule_images = [
        image_id for image_id, info in image_infos.items() if info.get("has_nodule") is True
    ]
    gland_images = [
        image_id for image_id, info in image_infos.items() if info.get("region") in {"LL", "ML", "LR", "MR", "M"}
    ]
    tasks: list[dict[str, Any]] = [
        {"tool": "gland_caption", "target": "auto_select", "description": "生成甲状腺腺体描述"},
        {"tool": "gland_measure", "target": gland_images, "description": "测量甲状腺腺体尺寸"},
    ]
    if nodule_images:
        tasks.extend(
            [
                {"tool": "nodule_segment", "target": nodule_images, "description": "结节分割"},
                {"tool": "spacing_predict", "target": nodule_images, "description": "像素间距预测"},
                {"tool": "tirads_classifier", "target": nodule_images, "description": "TIRADS 特征分类"},
                {"tool": "nodule_fusion", "target": "nodule_detected", "description": "结节融合"},
            ]
        )
    return {"stages": [{"stage_id": 1, "stage_name": "mock diagnostic plan", "tasks": tasks}]}


def _generate_fallback_report(tool_results: dict[str, Any]) -> str:
    caption = (tool_results.get("gland_caption") or {}).get("caption") or "甲状腺腺体描述缺失。"
    return f"超声所见：\n{caption}"


def _success(request: Request, payload: dict[str, Any]) -> dict[str, Any]:
    return {"request_id": _request_id(request), **payload}


def _error_response(
    request: Request,
    *,
    status_code: int,
    code: str,
    message: str,
    error_type: str,
    details: Any | None = None,
) -> JSONResponse:
    error: dict[str, Any] = {"code": code, "message": message, "type": error_type}
    if details is not None:
        error["details"] = _json_safe(details)
    request_id = _request_id(request)
    return JSONResponse(
        status_code=status_code,
        content={"request_id": request_id, "error": error},
        headers={"X-Request-ID": request_id},
    )


def _request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", None) or request.headers.get("X-Request-ID") or uuid4().hex)


def _validate_config(settings: Settings) -> dict[str, Any]:
    checks = []
    if settings.tool_backend == "local":
        checks.append(_path_check("model_root", settings.model_root, required=True))
        checks.append(_path_check("tage_config_json", settings.tage_config_json, required=True))
        checks.append(_path_check("tage_runtime_root", _default_legacy_root(), required=True))
        checks.append(_dinov3_check())
    elif settings.tool_backend == "replay":
        checks.append(_path_check("replay_dir", settings.replay_dir, required=True))
    ok = all(check["status"] == "exists" for check in checks if check["required"])
    return {"ok": ok, "checks": checks}


def _dinov3_check() -> dict[str, Any]:
    model_name = "vit_small_patch16_dinov3.lvd1689m"
    try:
        import timm

        available = bool(timm.is_model(model_name))
        version = str(getattr(timm, "__version__", "unknown"))
        error = None
    except Exception as exc:
        available = False
        version = None
        error = f"{type(exc).__name__}: {exc}"
    check = {
        "name": "dinov3_backbone",
        "required": True,
        "status": "exists" if available else "missing",
        "model": model_name,
        "timm_version": version,
    }
    if error:
        check["error"] = error
    return check


def _path_check(name: str, path: Path | None, *, required: bool) -> dict[str, Any]:
    if path is None:
        status = "not_configured"
    elif path.exists():
        status = "exists"
    else:
        status = "missing"
    return {
        "name": name,
        "required": required,
        "status": status,
        "path": str(path) if path else None,
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    if hasattr(value, "item"):
        return _json_safe(value.item())
    return value


if __name__ == "__main__":
    raise SystemExit(main())
