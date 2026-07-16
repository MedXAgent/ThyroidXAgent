"""HTTP client for the public ThyRG workflow API."""

from __future__ import annotations

from typing import Any

import httpx

from .workflow_service import WorkflowError
from .report_profiles import DEFAULT_REPORT_TEMPLATE_PROFILE


class WorkflowApiClient:
    """Synchronous wrapper around the high-level workflow API contract."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float | None = None,
        http_client: httpx.Client | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(base_url=self.base_url, timeout=timeout)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def prepare_case_inputs(
        self,
        *,
        session_id: str = "api-session",
        case_id: str | None = None,
        files: list[tuple[str, bytes]],
        note: str = "",
        overwrite: bool = False,
    ) -> dict[str, Any]:
        multipart_files = [
            ("files", (filename, content, _content_type(filename)))
            for filename, content in files
        ]
        response = self._client.post(
            self._url("/case-inputs"),
            data={
                "session_id": session_id,
                "case_id": case_id or "",
                "note": note,
                "overwrite": str(overwrite).lower(),
            },
            files=multipart_files,
        )
        return self._json_or_error(response)

    def start_case(
        self,
        session_id: str = "workflow-session",
        case_id: str | None = None,
        image_dir: str | None = None,
        image_paths: list[str] | None = None,
        overwrite: bool = False,
        report_template_profile: str = DEFAULT_REPORT_TEMPLATE_PROFILE,
    ) -> dict[str, Any]:
        payload = {
            "session_id": session_id,
            "case_id": case_id,
            "image_dir": image_dir,
            "image_paths": image_paths or [],
            "overwrite": overwrite,
        }
        if report_template_profile != DEFAULT_REPORT_TEMPLATE_PROFILE:
            payload["report_template_profile"] = report_template_profile
        response = self._client.post(
            self._url("/cases"),
            json=payload,
        )
        return self._json_or_error(response)

    def get_case(self, case_id: str) -> dict[str, Any]:
        return self._get(f"/cases/{case_id}")

    def get_status(self, case_id: str) -> dict[str, Any]:
        return self._get(f"/cases/{case_id}/status")

    def get_plan(self, case_id: str) -> dict[str, Any]:
        return self._get(f"/cases/{case_id}/plan")

    def approve_plan(self, case_id: str, reason: str = "") -> dict[str, Any]:
        response = self._client.post(
            self._url(f"/cases/{case_id}/resume"),
            json={"action": "approve", "node": "confirm_plan", "reason": reason, "metadata": {}},
        )
        return self._json_or_error(response)

    def get_report(self, case_id: str) -> dict[str, Any]:
        return self._get(f"/cases/{case_id}/report")

    def get_evidence(self, case_id: str) -> dict[str, Any]:
        return self._get(f"/cases/{case_id}/evidence")

    def _get(self, path: str) -> dict[str, Any]:
        return self._json_or_error(self._client.get(self._url(path)))

    def _url(self, path: str) -> str:
        if self._client.base_url == httpx.URL(""):
            return f"{self.base_url}{path}"
        return path

    @staticmethod
    def _json_or_error(response: httpx.Response) -> dict[str, Any]:
        try:
            payload = response.json()
        except ValueError as exc:
            if response.is_success:
                raise WorkflowError(
                    502,
                    "invalid_workflow_api_response",
                    "workflow API returned non-JSON response",
                ) from exc
            raise WorkflowError(
                response.status_code,
                "workflow_api_error",
                f"workflow API request failed with status {response.status_code}",
            ) from exc

        if response.is_success:
            if not isinstance(payload, dict):
                raise WorkflowError(502, "invalid_workflow_api_response", "workflow API returned non-object JSON")
            return payload

        error = payload.get("detail", {}).get("error", {}) if isinstance(payload, dict) else {}
        code = error.get("code") or "workflow_api_error"
        message = error.get("message") or f"workflow API request failed with status {response.status_code}"
        case_id = error.get("case_id")
        raise WorkflowError(response.status_code, code, message, case_id=case_id)


def _content_type(filename: str) -> str:
    suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if suffix in {"jpg", "jpeg"}:
        return "image/jpeg"
    if suffix == "png":
        return "image/png"
    if suffix == "bmp":
        return "image/bmp"
    if suffix in {"tif", "tiff"}:
        return "image/tiff"
    return "application/octet-stream"
