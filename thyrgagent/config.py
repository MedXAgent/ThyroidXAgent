"""Environment-driven configuration for the reconstructed ThyRGAgent."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Settings(BaseModel):
    """Runtime settings loaded from environment variables."""

    model_config = ConfigDict(frozen=True)

    llm_provider: str = "deepseek"
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-chat"
    llm_api_key: str | None = Field(default=None, repr=False)
    llm_request_timeout_seconds: float = 30.0
    data_dir: Path = Field(default_factory=lambda: Path.cwd() / ".thyrgagent")
    model_root: Path | None = None
    artifact_dir: Path | None = None
    log_dir: Path | None = None
    device: str = "cuda"
    tool_backend: str = "mock"
    replay_dir: Path | None = None
    tage_config_json: Path | None = None
    http_tool_base_url: str | None = None
    workflow_api_base_url: str | None = None
    gpu_service_max_concurrency: int = 1
    gpu_service_request_timeout_seconds: float | None = None
    video_sample_step: int = 30
    video_confidence_threshold: float = 0.6
    video_max_frames_per_group: int = 2

    @field_validator(
        "data_dir",
        "model_root",
        "artifact_dir",
        "log_dir",
        "replay_dir",
        "tage_config_json",
        mode="before",
    )
    @classmethod
    def _coerce_path(cls, value):
        if value is None or isinstance(value, Path):
            return value
        return Path(value)

    @field_validator("gpu_service_max_concurrency")
    @classmethod
    def _validate_positive_concurrency(cls, value):
        if value < 1:
            raise ValueError("gpu_service_max_concurrency must be >= 1")
        return value

    @field_validator("gpu_service_request_timeout_seconds")
    @classmethod
    def _validate_positive_timeout(cls, value):
        if value is not None and value <= 0:
            raise ValueError("gpu_service_request_timeout_seconds must be > 0")
        return value

    @field_validator("llm_request_timeout_seconds")
    @classmethod
    def _validate_positive_llm_timeout(cls, value):
        if value <= 0:
            raise ValueError("llm_request_timeout_seconds must be > 0")
        return value

    @field_validator("video_sample_step", "video_max_frames_per_group")
    @classmethod
    def _validate_positive_video_integer(cls, value):
        if value < 1:
            raise ValueError("video sampling values must be >= 1")
        return value

    @field_validator("video_confidence_threshold")
    @classmethod
    def _validate_video_confidence_threshold(cls, value):
        if not 0 <= value <= 1:
            raise ValueError("video_confidence_threshold must be between 0 and 1")
        return value

    @model_validator(mode="after")
    def _fill_derived_dirs(self):
        if self.artifact_dir is None:
            object.__setattr__(self, "artifact_dir", self.data_dir / "artifacts")
        if self.log_dir is None:
            object.__setattr__(self, "log_dir", self.data_dir / "logs")
        return self

    def __repr__(self) -> str:
        key = "****" if self.llm_api_key else None
        return (
            "Settings("
            f"llm_provider={self.llm_provider!r}, "
            f"llm_base_url={self.llm_base_url!r}, "
            f"llm_model={self.llm_model!r}, "
            f"llm_api_key={key!r}, "
            f"llm_request_timeout_seconds={self.llm_request_timeout_seconds!r}, "
            f"data_dir={str(self.data_dir)!r}, "
            f"model_root={str(self.model_root) if self.model_root else None!r}, "
            f"artifact_dir={str(self.artifact_dir)!r}, "
            f"log_dir={str(self.log_dir)!r}, "
            f"device={self.device!r}, "
            f"tool_backend={self.tool_backend!r}, "
            f"replay_dir={str(self.replay_dir) if self.replay_dir else None!r}, "
            f"tage_config_json={str(self.tage_config_json) if self.tage_config_json else None!r}, "
            f"http_tool_base_url={self.http_tool_base_url!r}, "
            f"workflow_api_base_url={self.workflow_api_base_url!r}, "
            f"gpu_service_max_concurrency={self.gpu_service_max_concurrency!r}, "
            f"gpu_service_request_timeout_seconds={self.gpu_service_request_timeout_seconds!r}, "
            f"video_sample_step={self.video_sample_step!r}, "
            f"video_confidence_threshold={self.video_confidence_threshold!r}, "
            f"video_max_frames_per_group={self.video_max_frames_per_group!r}"
            ")"
        )


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is None:
        return default
    value = value.strip()
    return value if value else default


def load_settings() -> Settings:
    """Load settings from environment variables without reading secrets from files."""

    return Settings(
        llm_provider=_env("THYRG_LLM_PROVIDER", "deepseek"),
        llm_base_url=_env("THYRG_LLM_BASE_URL", "https://api.deepseek.com"),
        llm_model=_env("THYRG_LLM_MODEL", "deepseek-chat"),
        llm_api_key=_env("THYRG_LLM_API_KEY"),
        llm_request_timeout_seconds=_env("THYRG_LLM_REQUEST_TIMEOUT_SECONDS", "30"),
        data_dir=_env("THYRG_DATA_DIR", str(Path.cwd() / ".thyrgagent")),
        model_root=_env("THYRG_MODEL_ROOT"),
        artifact_dir=_env("THYRG_ARTIFACT_DIR"),
        log_dir=_env("THYRG_LOG_DIR"),
        device=_env("THYRG_DEVICE", "cuda"),
        tool_backend=_env("THYRG_TOOL_BACKEND", "mock"),
        replay_dir=_env("THYRG_REPLAY_DIR"),
        tage_config_json=_env("THYRG_TAGE_CONFIG_JSON"),
        http_tool_base_url=_env("THYRG_HTTP_TOOL_BASE_URL"),
        workflow_api_base_url=_env("THYRG_WORKFLOW_API_BASE_URL", _env("THYRG_MCP_WORKFLOW_BASE_URL")),
        gpu_service_max_concurrency=_env("THYRG_GPU_SERVICE_MAX_CONCURRENCY", "1"),
        gpu_service_request_timeout_seconds=_env("THYRG_GPU_SERVICE_REQUEST_TIMEOUT_SECONDS"),
        video_sample_step=_env("THYRG_VIDEO_SAMPLE_STEP", "30"),
        video_confidence_threshold=_env("THYRG_VIDEO_CONFIDENCE_THRESHOLD", "0.6"),
        video_max_frames_per_group=_env("THYRG_VIDEO_MAX_FRAMES_PER_GROUP", "2"),
    )
