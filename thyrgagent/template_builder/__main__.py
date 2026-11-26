"""Command line: python -m thyrgagent.template_builder {inspect,suggest,build,validate,selftest} ...

inspect  summary of a corpus (splits, sections, size/TI-RADS/CDFI forms, frequent sentence openings) for drafting a config;
         with --dry-run also runs the build without the LLM completeness step and installs nothing, and reports how much
         of the corpus the rules recognise, the templates that would be built or excluded, and unrecognised wording
suggest  propose a corpus vocabulary: the LLM assigns wording next to 边界 / 形态 that the slot lists do not contain to
         the values the generator writes (closed set); review the JSON and pass it to build --vocabulary
build    build and install a profile into the user profile directory (THYRG_USER_REPORT_PROFILE_DIR or
         <THYRG_DATA_DIR>/report_profiles); intermediate files with report text are deleted unless --keep-work
validate generate reports for synthetic tool results with a built profile and list problems (slots left, wording that
         differs from the tool result ...) with the template of each; every build also saves this as build/validation.json
selftest robustness suite: build synthetic corpora written in different styles (no LLM call) and check the results
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path


def _inspect(args: argparse.Namespace) -> None:
    from .corpus import compose_text, load_corpus

    records = load_corpus(args.corpus)
    texts = [compose_text(r) for r in records]
    sentences = Counter()
    for r in records:
        for sent in re.split(r"[。；]", r.get("findings") or r.get("report") or ""):
            sent = sent.strip()
            if sent:
                sentences[re.sub(r"\d+(\.\d+)?", "N", sent)[:12]] += 1
    out = {
        "reports": len(records),
        "splits": dict(Counter(r["split"] for r in records)),
        "with_impression": sum(bool(r.get("impression")) or "超声提示" in (r.get("report") or "") for r in records),
        "size_forms": dict(Counter(re.sub(r"\d+(\.\d+)?", "N", m.group(0))
                                   for t in texts for m in re.finditer(r"\d+(\.\d+)?\s*(mm|cm)?\s*[×xX\*＊]\s*\d+(\.\d+)?\s*(mm|cm)?", t)).most_common(8)),
        "tirads_forms": dict(Counter(re.sub(r"\d", "N", m.group(0)) for t in texts for m in re.finditer(r"TI.{0,3}RADS.{0,5}", t)).most_common(8)),
        "mask_tokens": dict(Counter(m.group(0) for t in texts for m in re.finditer(r"_[A-Za-z0-9]+_", t)).most_common(12)),
        "cdfi_markers": {"CDFI：": sum(t.count("CDFI：") + t.count("CDFI:") for t in texts), "CDFI示": sum(t.count("CDFI示") for t in texts)},
        "frequent_sentence_openings": dict(sentences.most_common(25)),
    }
    if args.dry_run:
        out["dry_run"] = _dry_run(args, records)
    print(json.dumps(out, ensure_ascii=False, indent=1))


def _dry_run(args: argparse.Namespace, records: list[dict], extra: dict | None = None) -> dict:
    """Run the build on (a sample of) the corpus without the LLM completeness step; nothing is installed."""
    from .config import deep_merge, load_config
    from .pipeline import BuildError, build

    overrides = json.loads(args.overrides) if args.overrides else None
    config = load_config(args.config, overrides)
    if getattr(args, "vocabulary", None):
        config["vocabulary"] = {"mode": "given", "patch": _vocabulary_file(args.vocabulary)}
    if extra:
        config = deep_merge(config, extra)
    tmp = Path(tempfile.mkdtemp(prefix=".dry-run-"))
    try:
        corpus = Path(args.corpus)
        if args.sample:
            train = [r for r in records if r["split"] in set(config.get("use_splits") or ["train"])][: args.sample]
            rest = [r for r in records if r["split"] == "test"]
            corpus = tmp / "sample.jsonl"
            with corpus.open("w", encoding="utf-8") as handle:
                for r in train + rest:
                    handle.write(json.dumps(r, ensure_ascii=False) + "\n")
        return build(corpus, "dry-run", tmp / "profiles", config, tmp / "work", dry_run=True)
    except BuildError as exc:
        return {"dry_run": True, "would_install": False, "error": str(exc)}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _build(args: argparse.Namespace) -> None:
    from thyrgagent.report_profiles import user_report_profile_root

    from .config import load_config
    from .pipeline import build

    overrides = json.loads(args.overrides) if args.overrides else None
    config = load_config(args.config, overrides)
    if args.vocabulary:
        config["vocabulary"] = {"mode": "given", "patch": _vocabulary_file(args.vocabulary)}
    out_root = Path(args.out_root) if args.out_root else user_report_profile_root()
    out_root.mkdir(parents=True, exist_ok=True)
    work = Path(args.work_dir) if args.work_dir else Path(tempfile.mkdtemp(prefix=f".work-{args.name}-", dir=out_root))
    try:
        result = build(args.corpus, args.name, out_root, config, work, label=args.label, description=args.description,
                       center_scope=args.center_scope, job_dir=args.job_dir, overwrite=args.overwrite, log_fn=print)
        print(json.dumps(result, ensure_ascii=False, indent=1))
    finally:
        if not args.keep_work and not args.work_dir:
            shutil.rmtree(work, ignore_errors=True)
        if args.remove_corpus:  # web import: the uploaded corpus contains report text
            Path(args.corpus).unlink(missing_ok=True)


def _vocabulary_file(path: str) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data.get("vocabulary", data) if isinstance(data, dict) else {}


def _suggest(args: argparse.Namespace) -> None:
    from .config import load_config
    from .corpus import load_corpus
    from .vocab import suggest

    records = load_corpus(args.corpus)
    dry = _dry_run(args, records, extra={"vocabulary": {"mode": "none"}})
    if dry.get("error"):
        raise SystemExit(f"error: {dry['error']}")
    config = load_config(args.config, json.loads(args.overrides) if args.overrides else None)
    vcfg = config.get("vocabulary") if isinstance(config.get("vocabulary"), dict) else {}
    result = suggest(dry["unknown_wording"], config["completeness"]["llm"], int((vcfg or {}).get("min_count", 2)))
    result["unknown_wording"] = {k: dry["unknown_wording"].get(k) for k in ("margin", "shape", "examples")}
    text = json.dumps(result, ensure_ascii=False, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)


def _validate(args: argparse.Namespace) -> None:
    from thyrgagent.report_profiles import user_report_profile_root

    from .validate import validate_profile

    path = Path(args.profile)
    if not path.is_dir():
        path = user_report_profile_root() / args.profile
    if not (path / "profile.json").is_file():
        raise SystemExit(f"error: no built profile at {path}")
    result = validate_profile(path)
    text = json.dumps(result, ensure_ascii=False, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)


def _selftest(args: argparse.Namespace) -> None:
    from .selftest import run

    result = run(args.only, args.keep)
    print(json.dumps(result, ensure_ascii=False, indent=1))
    if not result["passed"]:
        raise SystemExit(1)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m thyrgagent.template_builder", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("inspect", help="summarise a corpus (with --dry-run: also check how the build would go)")
    p.add_argument("--corpus", required=True)
    p.add_argument("--dry-run", action="store_true", help="run the build without the LLM step and install nothing")
    p.add_argument("--sample", type=int, help="dry run on the first N training reports only")
    p.add_argument("--config", help="JSON config file, or the name of a file in thyrgagent/template_builder/configs/")
    p.add_argument("--overrides", help="JSON object merged into the config")
    p.add_argument("--vocabulary", help="apply a vocabulary JSON (from suggest) in the dry run")
    p.set_defaults(func=_inspect)
    s = sub.add_parser("suggest", help="propose a corpus vocabulary with the LLM (closed set of values)")
    s.add_argument("--corpus", required=True)
    s.add_argument("--sample", type=int, help="use the first N training reports only")
    s.add_argument("--config")
    s.add_argument("--overrides")
    s.add_argument("--out", help="write the proposal (JSON) here")
    s.set_defaults(func=_suggest)
    b = sub.add_parser("build", help="build and install a profile")
    b.add_argument("--corpus", required=True, help=".jsonl, .json or .csv (report_id, findings, impression[, patient_id, split])")
    b.add_argument("--name", required=True)
    b.add_argument("--label")
    b.add_argument("--description")
    b.add_argument("--center-scope")
    b.add_argument("--config", help="JSON config file, or the name of a file in thyrgagent/template_builder/configs/")
    b.add_argument("--overrides", help="JSON object merged into the config")
    b.add_argument("--vocabulary", help="corpus vocabulary JSON (from suggest, reviewed)")
    b.add_argument("--out-root", help="profile directory (default: user profile directory)")
    b.add_argument("--work-dir", help="keep intermediate files here (contains report text)")
    b.add_argument("--keep-work", action="store_true")
    b.add_argument("--job-dir", help="write status.json here (web import)")
    b.add_argument("--overwrite", action="store_true")
    b.add_argument("--remove-corpus", action="store_true", help="delete the corpus file when the build ends")
    b.set_defaults(func=_build)
    v = sub.add_parser("validate", help="check the reports a built profile generates for synthetic tool results")
    v.add_argument("--profile", required=True, help="profile directory, or the name of a profile in the user profile directory")
    v.add_argument("--out", help="write the result (JSON) here")
    v.set_defaults(func=_validate)
    t = sub.add_parser("selftest", help="robustness suite on synthetic corpora (no LLM call)")
    t.add_argument("--only", action="append", help="run only this case (repeatable)")
    t.add_argument("--keep", help="keep the synthetic corpora and profiles in this new directory")
    t.set_defaults(func=_selftest)
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except Exception as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
