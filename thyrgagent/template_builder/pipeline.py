"""Build a report-template profile from a corpus (see the package docstring).

The build follows the procedure that produced the SMU-HMC library: tokenise -> select reports by
completeness -> split sections and sentences -> replace sizes and TI-RADS categories by slots ->
classify sentences -> keep frequent templates of each type (measurement, gland, nodule, lymph node,
impression) -> build the BM25 retrieval indexes. Steps after report selection run the original
scripts in ``legacy/``. Run it in its own process: the original tokenisation uses jieba's global tokenizer.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import importlib
import io
import json
import math
import os
import re
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from . import BUILDER_VERSION, quality, vocab
from .config import userdict_path
from .corpus import compose_text, load_corpus, near_duplicates, normalise_headings, normalise_text
from .selection import for_several

BANK_FILES = ("template_bank_v5.json", "nodule_template_bank_v6.json", "impression_template_bank.json", "impression_clause_bank.json")
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,39}$")
RESERVED = {"default", "KMVE"}
# Cues for templates a reviewer should look at (manual curation in the SMU-HMC build removed postoperative,
# emergency/bedside and incomplete gland or measurement templates).
REVIEW_CUES = ("术后", "切除", "残余", "残留", "急诊", "床旁", "未显示", "显示不清", "配合", "建议", "复查")


class BuildError(RuntimeError):
    pass


class Status:
    """status.json for the web import (state, stage, message, progress)."""

    def __init__(self, job_dir: Path | None):
        self.path = Path(job_dir) / "status.json" if job_dir else None
        self.data: dict[str, Any] = {"state": "running", "stage": "start", "message": "", "progress": 0.0,
                                     "started_at": _now()}

    def update(self, **kwargs: Any) -> None:
        self.data.update(kwargs, updated_at=_now())
        if self.path:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, self.path)


def _now() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


def _legacy(name: str):
    module = importlib.import_module(f"thyrgagent.template_builder.legacy.{name}")
    return importlib.reload(module)  # fresh module state for every build


def _run_main(module, argv: list[Any], log: list[str]) -> None:
    buffer = io.StringIO()
    saved = sys.argv
    sys.argv = [module.__name__] + [str(a) for a in argv]
    try:
        with contextlib.redirect_stdout(buffer):
            module.main()
    finally:
        sys.argv = saved
    log.append(f"## {module.__name__}\n{buffer.getvalue().strip()}")


def _has_impression(text: str) -> bool:
    m = re.search(r"超声\s*提示\s*[:：]?(.*)$", text or "", re.S)
    return bool(m and m.group(1).strip())


def _unfillable_impression(sentence: str) -> bool:
    """Impression sentence with a slot other than the TI-RADS category, or with a number left."""
    if re.search(r"<(?!T>)[A-Z_0-9]+>", sentence):
        return True
    return bool(re.search(r"\d", re.sub(r"<[A-Z_0-9]+>|TI-RADS", "", sentence)))


_MASK = re.compile(r"_[A-Za-z0-9]+_")
_NODULE_ECHO = re.compile(r"结节|低回声|无回声|等回声|高回声|混合回声|混合性回声")
_GLAND_CUES = re.compile(r"回声|血流|CDFI|占位|包膜|实质")
_UNFILLABLE = re.compile(r"<LOC2>|<CAPSULE>|<NUM>|<SIZE3>")
# a gland sentence that states whether there is a lesion: the generator picks it from the gland description alone, so
# 未见明确占位性病变 would also be written next to the nodule sentences of a case with nodules
_LESION_IN_GLAND = re.compile(r"光团|占位|结节|局灶性?病变|异常回声|液性暗区")
# lymph-node sentences that state no abnormal node (未见 / 未探及 ...) and do not report one (可见 / 探及 without 未)
_NEGATIVE_LN = re.compile(r"未见|未探及|未显示|无明显|无异常")
_POSITIVE_LN = re.compile(r"(?<!未)(?:可见|探及|见)")
# 可见一低回声结节: the original rule makes <ECHO> only directly after the verb (见低回声), so the echo is kept as text
_ECHO_AFTER_QUANTITY = (r"((?:可探及|探及|可见|另见|内见|见)(?:一个|一枚|一|单发|多发|多个|数个|多枚|数枚|两个|两枚|几个|若干|散在))"
                        r"({echo})(?=结节|光团|团块|肿块)")


def _auto_curation(v4_path: Path, cfg: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Measurement, gland and lymph-node templates to exclude when there is no manual review."""
    if not cfg.get("enabled"):
        return {}
    min_count = int(cfg.get("min_count", 2))
    types = json.loads(Path(v4_path).read_text(encoding="utf-8")).get("types", {})
    out: dict[str, list[dict[str, Any]]] = {}
    for t in ("seen_gland", "seen_measure", "seen_ln"):
        for e in (types.get(t) or {}).get("entries", []):
            text, reasons = e.get("template_text", ""), []
            if _MASK.search(text):
                reasons.append("mask token left")
            if re.search(r"\d", re.sub(r"<[A-Z_0-9]+>", "", text)):
                reasons.append("number left")
            reasons += [f"review cue {c}" for c in REVIEW_CUES if c in text]
            if t != "seen_ln" and int(e.get("count", 0)) < min_count:
                reasons.append(f"count < {min_count}")
            if t == "seen_measure" and ("<SIZE3>" not in text and "<NUM>" not in text):
                reasons.append("no measurement slot")
            if t == "seen_measure" and ("<SIZE2>" in text or _NODULE_ECHO.search(text)):
                reasons.append("nodule description in measurement sentence")
            if t == "seen_measure" and _GLAND_CUES.search(text):
                reasons.append("gland description in measurement sentence")
            if t == "seen_gland" and re.search(r"<SIZE2>|<SIZE3>|<NUM>", text):
                reasons.append("size slot in gland sentence")
            if t == "seen_gland" and _LESION_IN_GLAND.search(text):
                reasons.append("lesion statement in gland sentence")
            if reasons:
                out.setdefault(t, []).append({"template_text": text, "count": e.get("count"), "reasons": reasons})
    # The generator takes a lymph-node sentence from the bank only when no abnormal node is found (it writes a fixed
    # sentence otherwise) and picks the one closest to its own wording (双侧颈动脉周围未见异常肿大淋巴结), not the corpus'
    # usual one. Keep the corpus' most frequent negative sentence only, so that this one is written.
    if cfg.get("typical_lymph_node", True):
        excluded = {x["template_text"] for x in out.get("seen_ln", [])}
        entries = [e for e in (types.get("seen_ln") or {}).get("entries", []) if e.get("template_text") not in excluded]
        negative = [e for e in entries if _NEGATIVE_LN.search(e["template_text"]) and not _POSITIVE_LN.search(e["template_text"])]
        if negative:
            keep = max(negative, key=lambda e: int(e.get("count") or 0))["template_text"]
            out.setdefault("seen_ln", []).extend(
                {"template_text": e["template_text"], "count": e.get("count"),
                 "reasons": ["not the corpus' most frequent negative lymph-node sentence"]}
                for e in entries if e["template_text"] != keep)
    return out


def build(
    corpus_path: str | Path,
    name: str,
    out_root: str | Path,
    config: dict[str, Any],
    work_dir: str | Path,
    label: str | None = None,
    description: str | None = None,
    center_scope: str | None = None,
    job_dir: str | Path | None = None,
    overwrite: bool = False,
    log_fn: Callable[[str], None] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Build and install a profile. With ``dry_run`` the build runs without the LLM completeness step (every report
    counts as complete), records the checks instead of stopping at them, and installs nothing."""
    status = Status(Path(job_dir) if job_dir else None)
    say = log_fn or (lambda msg: None)
    try:
        result = _build(corpus_path, name, Path(out_root), config, Path(work_dir), label, description, center_scope,
                        overwrite, status, say, dry_run)
        done = "dry run finished" if dry_run else f"profile {name} installed"
        status.update(state="succeeded", stage="done", progress=1.0, message=done, result=result)
        return result
    except Exception as exc:
        shutil.rmtree(Path(out_root) / f".staging-{name}-{os.getpid()}", ignore_errors=True)
        status.update(state="failed", message=f"{type(exc).__name__}: {exc}")
        raise


def _build(corpus_path, name, out_root, config, work, label, description, center_scope, overwrite, status, say, dry_run=False):
    if not NAME_RE.match(name or "") or name in RESERVED:
        raise BuildError("profile name must be 2-40 letters, digits, '-' or '_' and not a built-in profile name")
    target = out_root / name
    if target.exists() and not overwrite and not dry_run:
        raise BuildError(f"profile {name} already exists")
    work.mkdir(parents=True, exist_ok=True)
    stats: dict[str, Any] = {"builder_version": BUILDER_VERSION, "started_at": _now()}
    checks = config.get("checks") or {}

    def gate(message: str) -> None:
        """A check that rejects the corpus: stop the build, or record it in a dry run."""
        if dry_run:
            stats.setdefault("gate_failures", []).append(message)
        else:
            raise BuildError(message)
    log: list[str] = []

    # 1. corpus
    status.update(stage="corpus", message="reading corpus", progress=0.02)
    records = load_corpus(corpus_path)
    splits = set(config.get("use_splits") or ["train"])
    used = [r for r in records if r["split"] in splits]
    test = [r for r in records if r["split"] == "test"]
    stats["corpus"] = {"reports": len(records), "used_splits": sorted(splits), "used": len(used), "test": len(test)}
    if not used:
        raise BuildError("no reports in the splits used for building")
    norm = dict(config.get("normalization") or {})
    if norm.get("headings"):
        aliases = norm.get("heading_aliases")
        compose = lambda r: normalise_headings(compose_text(r), aliases)  # noqa: E731
    else:
        compose = compose_text
    raw = {r["report_id"]: compose(r) for r in used}
    stats["script"] = quality.script_profile(raw.values())
    if checks.get("language"):
        problem = quality.language_error(stats["script"])
        if problem:
            raise BuildError(problem)
    cdfi_colon = sum(t.count("CDFI：") + t.count("CDFI:") for t in raw.values())
    cdfi_shi = sum(t.count("CDFI示") for t in raw.values())
    render_replacements: list[list[str]] = []
    if norm.get("size_aliases") == "auto":
        from .corpus import auto_mask_aliases

        norm["size_aliases"], stats["mask_tokens"] = auto_mask_aliases(raw.values())
    if norm.get("sizes") and cdfi_shi > cdfi_colon:  # the original delexicalisation recognises "CDFI：" clauses
        norm["text_replacements"] = list(norm.get("text_replacements") or []) + [["CDFI示", "CDFI："]]
        render_replacements.append(["CDFI：", "CDFI示"])
    texts = {rid: normalise_text(t, norm) for rid, t in raw.items()}
    stats["normalization"] = {**norm, "cdfi_colon": cdfi_colon, "cdfi_shi": cdfi_shi}

    # 2. near-duplicates of test reports
    nd_cfg = config.get("near_duplicates") or {}
    dups: dict[str, Any] = {}
    if nd_cfg.get("exclude") and test:
        status.update(stage="near_duplicates", message="checking near-duplicates of test reports", progress=0.05)
        # compare the raw texts (before normalisation)
        dups = near_duplicates(raw, {r["report_id"]: compose(r) for r in test}, float(nd_cfg.get("threshold", 0.9)))
    stats["near_duplicates_excluded"] = len(dups)
    candidates = [r for r in used if r["report_id"] not in dups]

    # sections present in the corpus
    frac_imp = sum(_has_impression(raw[r["report_id"]]) for r in candidates) / len(candidates)
    frac_size3 = sum(bool(re.search(r"\d×\d+(\.\d+)?×\d", texts[r["report_id"]])) for r in candidates) / len(candidates)
    sec_cfg = config.get("sections")
    sections = {"impression": frac_imp >= 0.5} if sec_cfg in (None, "auto") else dict(sec_cfg)
    comp_cfg = config.get("completeness") or {}
    comp_sections = comp_cfg.get("sections")
    if comp_sections in (None, "auto"):
        comp_sections = {"impression": frac_imp >= 0.5, "thyroid_size": frac_size3 >= 0.5}
    stats["sections"] = {"impression_fraction": round(frac_imp, 4), "thyroid_measurement_fraction": round(frac_size3, 4),
                         "profile_sections": sections, "completeness_sections": comp_sections}

    # 3. tokenisation (original: jieba.lcut with the technical-word dictionary)
    status.update(stage="tokenize", message="tokenising", progress=0.08)
    import jieba

    jieba.dt.tmp_dir = str(work)
    udict = userdict_path(config)
    jieba.load_userdict(str(udict))
    tok = _legacy("tokenize_reports")
    tokenized = {r["report_id"]: tok.tokenize_report(texts[r["report_id"]], jieba.lcut) for r in candidates}

    # 4. completeness selection
    method = "none" if dry_run else comp_cfg.get("method", "thyclinscore")
    threshold = float(comp_cfg.get("threshold", 0.9))
    status.update(stage="completeness", message=f"Computing report completeness ({method})", progress=0.1)
    comp_stats: dict[str, Any] = {"method": method, "threshold": threshold}
    if method == "none":
        scores = {r["report_id"]: 1.0 for r in candidates}
    elif method == "precomputed":
        from .completeness import precomputed_scores

        scores = precomputed_scores(comp_cfg["precomputed_path"])
    elif method == "thyclinscore":
        from .completeness import thyclinscore_scores

        def progress(phase: str, done: int, total: int) -> None:
            if phase == "structuring":
                status.update(stage="structuring", message=f"Structuring reports with the LLM (ThyClinScore) {done}/{total}",
                              progress=0.1 + 0.6 * done / max(total, 1))
            else:
                status.update(stage="completeness", message=f"Computing report completeness for {total} reports", progress=0.7)

        scores, extra = thyclinscore_scores({r["report_id"]: texts[r["report_id"]] for r in candidates}, comp_sections,
                                            work / "thyclinscore_cache.json", comp_cfg.get("llm") or {}, progress)
        comp_stats.update(extra)
        (work / "completeness_scores.json").write_text(json.dumps(scores, ensure_ascii=False), encoding="utf-8")
    else:
        raise BuildError(f"unknown completeness method: {method}")
    selected = [r for r in candidates if (scores.get(r["report_id"]) is not None and scores[r["report_id"]] >= threshold)]
    comp_stats.update(candidates=len(candidates), selected=len(selected),
                      scored=sum(scores.get(r["report_id"]) is not None for r in candidates))
    stats["completeness"] = comp_stats
    if len(selected) < 20:
        raise BuildError(f"only {len(selected)} reports passed the completeness threshold {threshold}; at least 20 are needed")

    # 5. original steps
    status.update(stage="templates", message="building templates", progress=0.75)
    flt = _legacy("step1_filter")
    step1 = work / "step1_tokens_filtered.jsonl"
    with step1.open("w", encoding="utf-8") as handle:
        for r in selected:
            tokens = flt.normalize_tokenized_report(tokenized[r["report_id"]])
            if tokens:
                handle.write(json.dumps({"case_id": r["report_id"], "tokens": tokens}, ensure_ascii=False) + "\n")
    _run_main(_legacy("step2_sections"), ["--inp", step1, "--out", work / "step2_sections.jsonl"], log)
    _run_main(_legacy("step3_sentences"), ["--inp", work / "step2_sections.jsonl", "--out", work / "step3_sentences.jsonl"], log)
    delex = work / "step4_delex_v2.jsonl"
    _run_main(_legacy("step4_delex"), ["--inp", work / "step3_sentences.jsonl", "--out", delex], log)

    # how much of this corpus the original rules recognise (recorded always; checked when checks.gates is on)
    stats["coverage"] = quality.coverage(delex, _legacy("step5_stats").classify_seen)
    stats["heading_candidates"] = quality.heading_candidates({r["report_id"]: raw[r["report_id"]] for r in selected})
    if checks.get("gates"):
        cov = stats["coverage"]
        if cov["findings_report_share"] < float(checks.get("min_findings_share", 0.8)):
            gate(f"findings sentences were found in only {cov['findings_report_share']:.0%} of the selected reports; "
                 "check the section headings and the findings field (see `inspect --dry-run`)")
        if cov["unrecognised_share"] > float(checks.get("max_unrecognised_share", 0.5)):
            gate(f"{cov['unrecognised_share']:.0%} of the findings sentences are not recognised as measurement, gland, "
                 f"nodule or lymph-node sentences (e.g. {'; '.join(cov['unrecognised_examples'][:2])}); the builder "
                 "expects Simplified Chinese thyroid ultrasound reports")
        unmatched = [h for h in stats["heading_candidates"]
                     if re.search(r"(提示|诊断|结论|意见|印象)$", h["heading"]) and h["share"] >= 0.2]
        if unmatched and not sections.get("impression"):
            gate("impression heading not recognised: " + ", ".join(f"{h['heading']} ({h['share']:.0%} of reports)"
                                                                  for h in unmatched[:3])
                 + "; add it to normalization.heading_aliases.impression")
    s5 = config.get("step5") or {}
    _run_main(_legacy("step5_stats"), ["--inp", delex, "--out_templates", work / "templates_v4_all.json",
                                       "--out_meta", work / "meta_v4.json", "--topn", s5.get("topn", 10**9)], log)
    s7cfg = config.get("step7") or {}
    s7 = _legacy("step7_bank_v4")
    s7.NODULE_BAD_CUES = list(s7.NODULE_BAD_CUES) + list(s7cfg.get("extra_nodule_bad_cues") or [])
    s7.GLAND_NODULE_ECHO_CUES = list(s7.GLAND_NODULE_ECHO_CUES) + list(s7cfg.get("extra_gland_nodule_echo_cues") or [])
    argv = ["--templates_json", work / "templates_v4_all.json", "--out_bank", work / "template_bank_v4.json"]
    argv += ["--filter_nodule"] if s7cfg.get("filter_nodule", True) else []
    argv += ["--filter_gland"] if s7cfg.get("filter_gland", True) else []
    _run_main(s7, argv, log)

    staging = out_root / f".staging-{name}-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    (staging / "banks").mkdir(parents=True)
    (staging / "assets").mkdir()
    (staging / "build").mkdir()
    v5cfg = config.get("bank_v5") or {}
    v5 = _legacy("bank_v5")
    ln_min = v5cfg.get("ln_min_count", "auto")
    if ln_min == "auto":
        ln_min = 20 if len(selected) >= 5000 else max(2, math.ceil(20 * len(selected) / 7147))
    v5.SEEN_GLAND_BLACKLIST = set(v5cfg.get("gland_blacklist") or [])
    v5.SEEN_MEASURE_BLACKLIST = set(v5cfg.get("measure_blacklist") or [])
    v5.SEEN_GLAND_MAX_INDEX = int(v5cfg.get("gland_max_index", 400))
    v5.SEEN_MEASURE_MAX_INDEX = int(v5cfg.get("measure_max_index", 40))
    v5.SEEN_LN_MIN_COUNT = int(ln_min)
    v5.EXCLUDE_TEXTS = {k: set(v or []) for k, v in (v5cfg.get("exclude_texts") or {}).items()}
    auto_excluded = _auto_curation(work / "template_bank_v4.json", config.get("auto_curation") or {})
    for t, items in auto_excluded.items():
        v5.EXCLUDE_TEXTS.setdefault(t, set()).update(x["template_text"] for x in items)
    stats["auto_curation"] = {t: len(v) for t, v in auto_excluded.items()}
    (staging / "build/auto_excluded_templates.json").write_text(json.dumps(auto_excluded, ensure_ascii=False, indent=1), encoding="utf-8")
    _run_main(v5, ["--input", work / "template_bank_v4.json", "--output", staging / "banks/template_bank_v5.json"], log)
    nb = config.get("nodule_bank") or {}
    nmod = _legacy("nodule_bank_v6")
    for const, extra in (nb.get("extra_phrases") or {}).items():
        setattr(nmod, const, list(getattr(nmod, const)) + [p for p in extra if p not in getattr(nmod, const)])
    if nb.get("echo_after_quantity"):
        echo_after = re.compile(_ECHO_AFTER_QUANTITY.format(
            echo="|".join(map(re.escape, sorted(nmod.ECHO_PHRASES, key=len, reverse=True)))))

        def parametrize_sentence(raw: str, _original=nmod.parametrize_sentence) -> str:
            return echo_after.sub(r"\1<ECHO>", _original(raw))

        nmod.parametrize_sentence = parametrize_sentence

    # corpus vocabulary: phrases next to 边界 / 形态 that the slot lists do not contain, assigned to slot values
    # ("auto": proposed by the LLM; "given": a reviewed patch, e.g. from `suggest`; "none": off, as for SMU-HMC)
    vcfg = config.get("vocabulary") or {}
    mode = vcfg.get("mode", "none") if isinstance(vcfg, dict) else str(vcfg)
    unknown_before = quality.unknown_wording(delex, nmod.MARGIN_PHRASES, nmod.FORM_PHRASES)
    vocabulary: dict[str, dict[str, str]] = {}
    vinfo: dict[str, Any] = {"mode": mode}
    if mode == "given":
        vocabulary, vinfo["rejected"] = vocab.validate(vcfg.get("patch") or {})
    elif mode == "auto" and dry_run:
        vinfo["note"] = "dry run: no LLM call (run `suggest` to propose a vocabulary)"
    elif mode == "auto" and any(unknown_before.get(c) for c in vocab.CATEGORIES):
        status.update(stage="vocabulary", message="Assigning this corpus' wording to slots (LLM)", progress=0.8)
        try:
            result = vocab.suggest(unknown_before, comp_cfg.get("llm") or {}, int(vcfg.get("min_count", 2)))
            vocabulary = result["vocabulary"]
            vinfo.update({k: result.get(k) for k in ("candidates", "rejected", "model", "endpoint", "note") if k in result})
        except Exception as exc:  # continue without it; templates that keep such wording are dropped as unslotted facts
            vinfo["error"] = f"{type(exc).__name__}: {exc}"[:300]
    if vocabulary:
        vocab.apply_to_slot_lists(nmod, vocabulary)
    vinfo["vocabulary"] = vocabulary
    stats["vocabulary"] = vinfo
    stats["unknown_wording_before_vocabulary"] = unknown_before
    nodule_excluded: dict[str, list[str]] = {}
    user_excluded = set(nb.get("exclude_texts") or [])  # nodule templates the user excluded after review (validate)
    if nb.get("exclude_unfillable") or nb.get("exclude_unslotted_facts") or user_excluded:
        original_blacklist = nmod.is_template_blacklisted

        def is_template_blacklisted(tpl: str, _original=original_blacklist) -> bool:
            if _original(tpl):
                return True
            reasons = ["excluded by the user"] if tpl in user_excluded else []
            if nb.get("exclude_unfillable"):
                rest = re.sub(r"<[A-Z_0-9]+>", "", tpl)
                if _UNFILLABLE.search(tpl) or re.search(r"\d", rest) or _MASK.search(tpl):
                    reasons.append("slot or number the generator cannot fill")
            if nb.get("exclude_unslotted_facts"):
                reasons += quality.nodule_template_problems(tpl)
            if reasons:
                nodule_excluded.setdefault(tpl, reasons)
            return bool(reasons)

        nmod.is_template_blacklisted = is_template_blacklisted
    nodule_min = nb.get("min_count", 3)
    if nodule_min == "auto":
        nodule_min = 3 if len(selected) >= 2000 else 2
    stats["nodule_min_count"] = nodule_min
    _run_main(nmod, ["--inp", delex, "--out_bank", staging / "banks/nodule_template_bank_v6.json", "--out_meta",
                     work / "meta_v6.json", "--min_count", nodule_min, "--topn", nb.get("topn", 8000),
                     "--max_docs_per_template", nb.get("max_docs_per_template", 50)], log)
    stats["nodule_excluded"] = dict(Counter(r for rs in nodule_excluded.values() for r in rs).most_common())
    stats["unknown_wording"] = quality.unknown_wording(delex, nmod.MARGIN_PHRASES, nmod.FORM_PHRASES)
    if nodule_excluded:
        auto_excluded["seen_nodule"] = [{"template_text": t, "reasons": rs} for t, rs in nodule_excluded.items()]
        (staging / "build/auto_excluded_templates.json").write_text(json.dumps(auto_excluded, ensure_ascii=False, indent=1),
                                                                    encoding="utf-8")
    ib = config.get("impression_bank") or {}
    imp_input = delex
    if ib.get("exclude_unfillable"):
        imp_input, dropped = work / "step4_delex_impression_filtered.jsonl", 0
        with open(delex, encoding="utf-8") as src, open(imp_input, "w", encoding="utf-8") as dst:
            for line in src:
                obj = json.loads(line)
                kept = [s for s in obj.get("imp_delex", []) if not _unfillable_impression("".join(s))]
                dropped += len(obj.get("imp_delex", [])) - len(kept)
                dst.write(json.dumps({**obj, "imp_delex": kept}, ensure_ascii=False) + "\n")
        stats["impression_sentences_excluded"] = dropped
    _run_main(_legacy("impression_bank"), ["--input", imp_input, "--output", staging / "banks/impression_template_bank.json",
                                           "--min_count", ib.get("min_count", 1)], log)
    cb = config.get("impression_clause_bank") or {}
    cmod = _legacy("impression_clause_bank")
    cmod.USERDICT_PATH = str(udict)
    _run_main(cmod, ["--inp", imp_input, "--out_bank", staging / "banks/impression_clause_bank.json", "--min_count",
                     cb.get("min_count", 2), "--topn", cb.get("topn", 5000), "--max_docs_per_clause", cb.get("max_docs_per_clause", 30)], log)
    shutil.copyfile(udict, staging / "assets/key_technical_words.txt")

    # 6. lexicon, review list, checks
    status.update(stage="lexicon", message="slot wording", progress=0.9)
    from .lexicon import derive_lexicon, nodule_sentences

    lex_cfg = config.get("lexicon") or {"mode": "auto"}
    if isinstance(lex_cfg, dict) and lex_cfg.get("mode") == "auto":
        lexicon = derive_lexicon(nodule_sentences(delex, lex_cfg.get("sentences", "nodule_bank")), render_replacements, vocabulary)
    elif isinstance(lex_cfg, dict) and lex_cfg.get("mode") == "none":
        lexicon = {"slot_values": {}, "render_replacements": render_replacements}
    else:
        lexicon = {"slot_values": lex_cfg.get("slot_values") or {}, "render_replacements": lex_cfg.get("render_replacements") or []}
    (staging / "lexicon.json").write_text(json.dumps(lexicon, ensure_ascii=False, indent=1), encoding="utf-8")
    if vocabulary:  # reusable with `build --vocabulary`
        (staging / "build/vocabulary.json").write_text(json.dumps({"vocabulary": vocabulary}, ensure_ascii=False, indent=1),
                                                       encoding="utf-8")

    banks = {f: json.loads((staging / "banks" / f).read_text(encoding="utf-8")) for f in BANK_FILES}
    counts = {t: len(v.get("entries", [])) for t, v in banks["template_bank_v5.json"].get("types", {}).items()}
    counts["seen_nodule"] = len(banks["nodule_template_bank_v6.json"]["types"]["seen_nodule"]["entries"])
    counts["impression_templates"] = len(banks["impression_template_bank.json"].get("entries", []))
    counts["impression_clauses"] = len(banks["impression_clause_bank.json"].get("entries", []))
    stats["templates"] = counts
    review = []
    for t in ("seen_gland", "seen_measure", "seen_ln"):
        for i, e in enumerate(banks["template_bank_v5.json"]["types"].get(t, {}).get("entries", [])):
            text = e.get("template_text", "")
            reasons = [c for c in REVIEW_CUES if c in text]
            if re.search(r"\d", re.sub(r"<[A-Z_0-9]+>|TI-RADS|CDFI|\d+mm", "", text)):
                reasons.append("number left in template")
            if reasons:
                review.append({"type": t, "rank": i + 1, "count": e.get("count"), "template_text": text, "reasons": reasons})
    (staging / "build/review_candidates.json").write_text(json.dumps(review, ensure_ascii=False, indent=1), encoding="utf-8")
    stats["review_candidates"] = len(review)
    missing = [t for t in ("seen_gland", "seen_nodule") if not counts.get(t)]
    if missing:
        reasons = []
        if len(selected) < 300:
            reasons.append(f"only {len(selected)} reports were selected (several hundred complete training reports are needed)")
        if "seen_nodule" in missing and stats.get("nodule_excluded"):
            reasons.append("nodule templates were excluded: "
                           + ", ".join(f"{k} ({v})" for k, v in stats["nodule_excluded"].items()))
        unknown = quality.describe_unknown(stats.get("unknown_wording") or {})
        if unknown:
            reasons.append(f"wording the builder does not recognise: {unknown}")
        gate(f"no {' or '.join(missing)} templates from {len(selected)} selected reports: "
             + ("; ".join(reasons) or "the corpus is too small (several hundred complete training reports are needed)"))
    warnings = [f"no {t} templates" for t in ("seen_gland", "seen_ln", "seen_nodule") if not counts.get(t)]
    if sections.get("impression") and not counts.get("impression_clauses"):
        warnings.append("no impression clauses although the corpus has impressions")
    nodule_texts = [e.get("template_text", "") for e in banks["nodule_template_bank_v6.json"]["types"]["seen_nodule"]["entries"]]
    if nodule_texts and not any(for_several(t) for t in nodule_texts):
        warnings.append("no nodule template for several nodules in one lobe: such a lobe is written with a single-nodule "
                        "template (the largest nodule only)")
    stats["warnings"] = warnings

    if dry_run:
        examples: dict[str, list[str]] = {}
        for tpl, rs in nodule_excluded.items():
            for r in rs:
                if len(examples.setdefault(r, [])) < 3:
                    examples[r].append(tpl)
        shutil.rmtree(staging, ignore_errors=True)
        return {"dry_run": True, "would_install": not stats.get("gate_failures"), "gate_failures": stats.get("gate_failures", []),
                "templates": counts, "selected": len(selected), "warnings": warnings, "script": stats["script"],
                "coverage": stats["coverage"], "heading_candidates": stats["heading_candidates"],
                "unknown_wording": stats["unknown_wording"], "vocabulary": stats["vocabulary"],
                "nodule_excluded": stats["nodule_excluded"],
                "nodule_excluded_examples": examples, "normalization": stats.get("normalization")}

    profile = {
        "name": name, "label": label or name, "engine": "default", "experimental": True,
        "description": description or f"Built from an imported report corpus ({len(selected)} reports) with an SMU-HMC-like procedure.",
        "center_scope": center_scope or "Imported corpus", "output_style": "Findings plus impression" if sections.get("impression") else "Findings only",
        "sections": sections, "format": {"headings": bool(sections.get("impression"))},
        # count-aware choice of nodule templates (selection.py); read by the corpus-profile adapter
        "selection": {"count_aware": bool((config.get("selection") or {}).get("count_aware"))},
        "builder_version": BUILDER_VERSION, "created_at": _now(),
        "corpus": {"reports": len(records), "used": len(used), "near_duplicates_excluded": len(dups), "selected": len(selected)},
    }
    (staging / "profile.json").write_text(json.dumps(profile, ensure_ascii=False, indent=1), encoding="utf-8")
    safe_config = json.loads(json.dumps(config, default=str))
    (staging / "build/config.json").write_text(json.dumps(safe_config, ensure_ascii=False, indent=1), encoding="utf-8")
    stats["finished_at"] = _now()
    (staging / "build/build_report.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    (work / "build_log.txt").write_text("\n\n".join(log) + "\n", encoding="utf-8")

    # 7. smoke test: the profile loads and generates through the corpus-profile adapter
    status.update(stage="validate", message="loading the profile", progress=0.95)
    from thyrgagent.report_profiles import load_corpus_profile_adapter

    adapter = load_corpus_profile_adapter(staging)
    text, _ = adapter.generate({})
    if not text.strip() or re.search(r"<[A-Z_0-9]+>", text):
        raise BuildError("smoke generation failed (empty text or unfilled placeholders)")
    # reports for synthetic tool results, checked for slots left, wording that differs from the tool result etc.
    status.update(stage="validate", message="checking generated reports", progress=0.97)
    try:
        from .validate import run as validate_run

        validation = validate_run(adapter, staging)
    except Exception as exc:  # the check is a review aid; a failure is recorded, the profile is still installed
        validation = {"verdict": "error", "error": f"{type(exc).__name__}: {exc}"[:300]}
    (staging / "build/validation.json").write_text(json.dumps(validation, ensure_ascii=False, indent=1), encoding="utf-8")
    summary = {k: validation.get(k) for k in ("verdict", "problems", "error") if k in validation}
    summary["checks"] = {k: v["count"] for k, v in (validation.get("checks") or {}).items()}

    if target.exists():
        shutil.rmtree(target)
    os.replace(staging, target)
    say(f"installed {target}")
    return {"profile": name, "path": str(target), "templates": counts, "selected": len(selected), "warnings": warnings,
            "validation": summary}
