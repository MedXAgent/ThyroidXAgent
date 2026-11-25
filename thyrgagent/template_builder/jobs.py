"""Background build jobs for the web import ("Import report corpus").

Each job saves the uploaded corpus in its own directory, runs ``python -m thyrgagent.template_builder build`` in a
subprocess (status.json is written by the build), and deletes the uploaded corpus when the build ends.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

from .pipeline import NAME_RE, RESERVED

REPO_ROOT = Path(__file__).resolve().parents[2]
JOB_ID_RE = re.compile(r"^[0-9a-f]{12}$")
SUFFIXES = (".jsonl", ".json", ".csv")
MAX_BYTES = 100 * 1024 * 1024


class TemplateBuildError(ValueError):
    pass


def builder_settings() -> dict[str, Any]:
    """What a web build will use for the completeness score (read-only; the API key itself is never returned)."""
    from urllib.parse import urlparse

    from .config import load_config

    llm = load_config()["completeness"]["llm"]
    key_env = str(llm.get("api_key_env") or "POE_API_KEY")
    base_url = str(llm.get("base_url") or "")
    return {
        "completeness_model": llm.get("model"),
        "endpoint": urlparse(base_url).netloc or base_url,
        "api_key_env": key_env,
        "api_key_configured": bool(os.environ.get(key_env, "").strip()),
        "max_upload_mb": MAX_BYTES // (1024 * 1024),
    }


class TemplateBuildJobs:
    def __init__(self, root: Path, profile_root: Path):
        self.root = Path(root)
        self.profile_root = Path(profile_root)
        self._procs: dict[str, subprocess.Popen] = {}
        self._lock = threading.Lock()

    def start(self, filename: str, payload: bytes, name: str, label: str = "", center_scope: str = "") -> dict[str, Any]:
        name = (name or "").strip()
        suffix = Path(filename or "").suffix.lower()
        if not NAME_RE.match(name) or name in RESERVED:
            raise TemplateBuildError("profile name must be 2-40 letters, digits, '-' or '_' and not default or KMVE")
        if suffix not in SUFFIXES:
            raise TemplateBuildError("upload a .jsonl, .json or .csv file")
        if not payload:
            raise TemplateBuildError("the uploaded file is empty")
        if len(payload) > MAX_BYTES:
            raise TemplateBuildError("the uploaded file is larger than 100 MB")
        if (self.profile_root / name).exists():
            raise TemplateBuildError(f"a profile named {name} already exists")
        settings = builder_settings()
        if not settings["api_key_configured"]:
            raise TemplateBuildError(f"no API key for the completeness model: set {settings['api_key_env']} on the server")
        with self._lock:
            if any(p.poll() is None and getattr(p, "profile_name", None) == name for p in self._procs.values()):
                raise TemplateBuildError(f"a build for {name} is already running")
            job_id = uuid.uuid4().hex[:12]
            job_dir = self.root / job_id
            job_dir.mkdir(parents=True)
            corpus = job_dir / f"corpus{suffix}"
            corpus.write_bytes(payload)
            meta = {"job_id": job_id, "name": name, "label": label or name, "filename": Path(filename).name}
            (job_dir / "job.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            (job_dir / "status.json").write_text(json.dumps({"state": "queued", "stage": "queued", "progress": 0.0,
                                                             "message": "queued"}), encoding="utf-8")
            cmd = [sys.executable, "-m", "thyrgagent.template_builder", "build", "--corpus", str(corpus), "--name", name,
                   "--label", label or name, "--out-root", str(self.profile_root), "--job-dir", str(job_dir), "--remove-corpus"]
            if center_scope:
                cmd += ["--center-scope", center_scope]
            env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(REPO_ROOT), os.environ.get("PYTHONPATH", "")]))}
            log = open(job_dir / "log.txt", "w", encoding="utf-8")
            proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)
            proc.profile_name = name  # type: ignore[attr-defined]
            self._procs[job_id] = proc
        return self.status(job_id)

    def status(self, job_id: str) -> dict[str, Any]:
        if not JOB_ID_RE.match(job_id or ""):
            raise TemplateBuildError("unknown job")
        job_dir = self.root / job_id
        if not job_dir.is_dir():
            raise TemplateBuildError("unknown job")
        meta = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
        try:
            status = json.loads((job_dir / "status.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            status = {"state": "running"}
        proc = self._procs.get(job_id)
        if proc is not None and proc.poll() is not None and status.get("state") in ("queued", "running"):
            status = {**status, "state": "failed" if proc.returncode else "succeeded"}
        if status.get("state") == "failed":
            log = (job_dir / "log.txt").read_text(encoding="utf-8", errors="replace") if (job_dir / "log.txt").is_file() else ""
            errors = [line for line in log.splitlines() if line.startswith("error:")]
            status.setdefault("message", errors[-1] if errors else "build failed")
        return {**meta, **status}
