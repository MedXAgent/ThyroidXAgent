"""Report completeness for corpus selection: the report-completeness component of ThyClinScore.

``method="thyclinscore"`` structures each report with the ThyClinScore structuring prompt (LLM, temperature 0,
cached) and scores it with ``ReportEvaluator.evaluate_completeness`` from ``experiments/evaluation/clinical_semantic``
(both used unchanged). Sections that the corpus does not contain (for example findings-only corpora without thyroid
measurements or an impression) get weight 0, so the score is normalised over the sections the corpus can contain;
when all sections are present the score equals the original formula.

``method="precomputed"`` reads scores from a file (CSV with report_id,score or the SMU-HMC
report_completeness_summary.csv columns Batch,CaseID,CompletenessScore; or JSON {report_id: score}).
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[2]


def precomputed_scores(path: str | Path) -> dict[str, float]:
    p = Path(path)
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8-sig"))
        return {str(k): float(v) for k, v in data.items() if v is not None}
    scores = {}
    with p.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("Batch") and row.get("CaseID"):
                rid, value = f"{row['Batch'].strip()}_{row['CaseID'].strip()}", row.get("CompletenessScore")
            else:
                rid, value = (row.get("report_id") or "").strip(), row.get("score")
            try:
                scores[rid] = float(value)
            except (TypeError, ValueError):
                continue
    return scores


def _evaluator(sections: dict[str, bool]):
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from experiments.evaluation.clinical_semantic.evaluator import ReportEvaluator

    evaluator = ReportEvaluator()
    if not sections.get("thyroid_size", True):
        evaluator.completeness_weights["thyroid_size"] = 0.0
    if not sections.get("impression", True):
        evaluator.completeness_weights["impression"] = 0.0
    return evaluator


def thyclinscore_scores(
    texts: dict[str, str],
    sections: dict[str, bool],
    cache_file: Path,
    llm: dict[str, Any],
    progress: Callable[[str, int, int], None] | None = None,
) -> tuple[dict[str, float | None], dict[str, Any]]:
    """Structure every text with the ThyClinScore prompt and return (scores, stats).

    progress(phase, done, total) is called with phase "structuring" (LLM calls) and then "scoring"."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from experiments.common.io import canonicalize_report_text
    from experiments.evaluation.clinical_semantic.batch import PoeStructuredReportClient

    args = argparse.Namespace(
        api_key_env=llm.get("api_key_env", "POE_API_KEY"), base_url=llm.get("base_url", "https://api.poe.com/v1"),
        model=llm.get("model", "GPT-4o-mini"), cache_file=Path(cache_file), max_concurrent=int(llm.get("max_concurrent", 5)),
        requests_per_minute=int(llm.get("requests_per_minute", 60)), force_refresh=False,
    )
    client = PoeStructuredReportClient(args)
    evaluator = _evaluator(sections)
    items = [(rid, canonicalize_report_text(text)) for rid, text in texts.items()]
    done, failed = 0, []
    structured: dict[str, dict[str, Any]] = {}

    async def one(rid: str, text: str) -> None:
        nonlocal done
        key = hashlib.sha1(text.encode("utf-8")).hexdigest()
        try:
            structured[rid] = await client.extract(text, key)
        except Exception as exc:  # recorded and treated as not selected
            failed.append({"report_id": rid, "error": f"{type(exc).__name__}: {exc}"[:300]})
        done += 1
        if progress and (done % 25 == 0 or done == len(items)):
            progress("structuring", done, len(items))
        if done % 100 == 0:
            await client.save()

    async def run() -> None:
        await asyncio.gather(*(one(rid, text) for rid, text in items))
        await client.save()

    asyncio.run(run())
    if progress:
        progress("scoring", 0, len(items))
    scores = {}
    for rid, _ in items:
        payload = structured.get(rid)
        try:
            scores[rid] = evaluator.evaluate_completeness(payload) if payload else None
        except Exception:
            scores[rid] = None
    stats = {"structured": len(structured), "failed": len(failed), "failures": failed[:20],
             "model": args.model, "weights": dict(evaluator.completeness_weights)}
    return scores, stats
