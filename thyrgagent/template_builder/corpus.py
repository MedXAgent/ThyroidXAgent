"""Corpus input: load, validate, compose report text, normalise surface forms, find near-duplicates."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from .legacy.tokenize_reports import compose_report

ID_FIELDS = ("report_id", "id", "case_id")
FINDINGS_FIELDS = ("findings", "超声所见", "超声发现")
IMPRESSION_FIELDS = ("impression", "超声提示")
REPORT_FIELDS = ("report",)


class CorpusError(ValueError):
    pass


def _first(row: dict[str, Any], names: Iterable[str]) -> str:
    for name in names:
        value = row.get(name)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def load_corpus(path: str | Path) -> list[dict[str, str]]:
    """Read a JSONL, JSON (list) or CSV corpus.

    Each record needs a report id and either ``findings`` (with optional ``impression``) or ``report`` (full
    text with the headings 超声发现/超声所见 and 超声提示). Optional: ``patient_id``, ``split`` (train/val/test).
    """
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".jsonl":
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    elif suffix == ".json":
        rows = json.loads(p.read_text(encoding="utf-8-sig"))
        if isinstance(rows, dict):
            rows = rows.get("reports") or rows.get("items") or []
    elif suffix == ".csv":
        with p.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    else:
        raise CorpusError(f"unsupported corpus file type: {suffix} (use .jsonl, .json or .csv)")
    records, seen, problems = [], set(), []
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            problems.append(f"row {i}: not an object")
            continue
        rid = _first(row, ID_FIELDS)
        findings, impression, report = _first(row, FINDINGS_FIELDS), _first(row, IMPRESSION_FIELDS), _first(row, REPORT_FIELDS)
        if not rid:
            problems.append(f"row {i}: missing report_id")
            continue
        if rid in seen:
            problems.append(f"row {i}: duplicate report_id {rid}")
            continue
        if not (findings or report):
            problems.append(f"row {i}: missing findings/report text")
            continue
        seen.add(rid)
        split = (_first(row, ("split",)) or "train").lower()
        split = {"training": "train", "validation": "val", "valid": "val", "testing": "test"}.get(split, split)
        records.append({"report_id": rid, "patient_id": _first(row, ("patient_id",)), "split": split,
                        "findings": findings, "impression": impression, "report": report})
    if problems:
        raise CorpusError(f"{len(problems)} invalid rows, e.g. " + "; ".join(problems[:5]))
    if not records:
        raise CorpusError("the corpus has no usable reports")
    return records


def compose_text(record: dict[str, str]) -> str:
    """Full report text in the SMU-HMC form 超声发现：…超声提示：… (as tokenize_train_reports.compose_report)."""
    if record.get("report"):
        return record["report"]
    return compose_report(record.get("findings", ""), record.get("impression", ""))


FINDINGS_HEADING_WORDS = ["超声检查所见", "超声检查描述", "超声所见", "超声描述", "超声表现", "检查所见", "检查描述",
                          "影像所见", "影像表现", "彩超所见", "彩超描述", "声像图所见", "声像图表现"]
IMPRESSION_HEADING_WORDS = ["诊断意见", "超声诊断", "超声意见", "超声结论", "超声印象", "检查结论", "检查提示", "诊断结论",
                            "影像诊断", "影像印象", "彩超提示", "彩超诊断"]
# one-word headings, recognised only at the start of the text or of a line/sentence
FINDINGS_HEADING_SHORT = ["所见", "描述"]
IMPRESSION_HEADING_SHORT = ["印象", "结论", "诊断", "意见", "提示"]


def _heading_re(words, short=()):
    longest_first = "|".join(re.escape(w) for w in sorted(set(words), key=len, reverse=True))
    out = [re.compile(rf"({longest_first})\s*[:：]")]
    if short:
        out.append(re.compile(rf"(^|[\s。；;])(?:{'|'.join(re.escape(w) for w in short)})\s*[:：]"))
    return out


FINDINGS_HEADINGS = _heading_re(FINDINGS_HEADING_WORDS)[0]
IMPRESSION_HEADINGS = _heading_re(IMPRESSION_HEADING_WORDS)[0]


def normalise_headings(text: str, aliases: dict[str, list[str]] | None = None) -> str:
    """Map section headings to the SMU-HMC headings 超声发现 / 超声提示 that the original section splitter recognises
    (built-in variants plus ``aliases`` = {"findings": [...], "impression": [...]} from the corpus config)."""
    aliases = aliases or {}
    text = text or ""
    for kind, words, short, canonical in (("findings", FINDINGS_HEADING_WORDS, FINDINGS_HEADING_SHORT, "超声发现："),
                                          ("impression", IMPRESSION_HEADING_WORDS, IMPRESSION_HEADING_SHORT, "超声提示：")):
        long_re, short_re = _heading_re(list(words) + list(aliases.get(kind) or []), short)
        text = long_re.sub(canonical, text)
        text = short_re.sub(lambda m: m.group(1) + canonical, text)
    return text


_UNIT = r"(?:mm|cm|㎜|㎝|毫米|厘米)"
_X = r"\s*[×xX\*＊]\s*"
_NUM = r"(\d+(?:\.\d+)?)"
SIZE3_ANY = re.compile(_NUM + r"\s*" + _UNIT + r"?" + _X + _NUM + r"\s*" + _UNIT + r"?" + _X + _NUM + r"\s*" + _UNIT)
SIZE2_ANY = re.compile(_NUM + r"\s*" + _UNIT + r"?" + _X + _NUM + r"\s*" + _UNIT)
TIRADS_ANY = re.compile(r"TI\s*[-－–—]?\s*RADS\s*[:：]?\s*(\d)\s*(?:[-－–—]\s*\d)?\s*[a-cA-C]?\s*(?:级|类)")


def normalise_text(text: str, normalization: dict[str, Any]) -> str:
    """Rewrite sizes and TI-RADS categories to the SMU-HMC surface forms so that the original delexicalisation
    recognises them. Values are kept; only the form changes (sizes are replaced by slots anyway)."""
    for old, new in normalization.get("text_replacements") or []:
        text = text.replace(old, new)
    for alias in normalization.get("size_aliases") or []:
        old, new = (alias, "1.0×1.0mm") if isinstance(alias, str) else (alias[0], alias[1])
        text = text.replace(old, new)
    if normalization.get("sizes"):
        text = SIZE3_ANY.sub(lambda m: f"{m.group(1)}×{m.group(2)}×{m.group(3)}mm", text)
        text = SIZE2_ANY.sub(lambda m: f"{m.group(1)}×{m.group(2)}mm", text)
        text = TIRADS_ANY.sub(lambda m: f"TI-RADS {m.group(1)}级", text)
    return text


_MASK_TOKEN = re.compile(r"_[A-Za-z0-9]+_")


def auto_mask_aliases(texts: Iterable[str], min_count: int = 5) -> tuple[list[list[str]], dict[str, Any]]:
    """Guess what each masking token (e.g. _2DS_) stands for from the words before it, so that masked values are
    delexicalised like real values. Aspect ratio after 纵横比; a single measurement after 厚/厚约; otherwise a size
    after 大小/约/范围/大者/较大 (3-D when the token name contains 3D). Tokens without such context are left as they are
    (templates that keep them are excluded later)."""
    contexts: dict[str, Counter] = {}
    for text in texts:
        for m in _MASK_TOKEN.finditer(text or ""):
            before = text[max(0, m.start() - 6):m.start()]
            kind = ("ratio" if "纵横比" in before else "single" if re.search(r"厚约?$|厚度约?$|峡部$", before)
                    else "size" if re.search(r"大小|约|范围|大者|较大|为$", before) else "other")
            contexts.setdefault(m.group(0), Counter())[kind] += 1
    aliases, report = [], {}
    for token, c in sorted(contexts.items(), key=lambda kv: -sum(kv[1].values())):
        total = sum(c.values())
        kind, n = c.most_common(1)[0]
        report[token] = {"count": total, "contexts": dict(c)}
        if total < min_count or kind == "other":
            continue
        if kind == "ratio":
            value = "＜1"
        elif kind == "single":
            value = "3.0mm"
        else:
            value = "1.0×1.0×1.0mm" if "3D" in token.upper() else "1.0×1.0mm"
        aliases.append([token, value])
        report[token]["alias"] = value
    return aliases, report


# Near-duplicates: Jaccard similarity of character 3-grams, ignoring headings, punctuation and spaces.
_HEADINGS = re.compile(r"超声\s*(所见|发现|提示)\s*[:：]?")
_STRIP = re.compile(r"[\s，。；：、,.;:（）()！？!?“”\"'【】\[\]-]")


def _grams(text: str) -> set[str]:
    s = _STRIP.sub("", _HEADINGS.sub("", text or ""))
    return {s[i:i + 3] for i in range(max(len(s) - 2, 0))}


def near_duplicates(train: dict[str, str], test: dict[str, str], threshold: float = 0.9) -> dict[str, dict[str, Any]]:
    """Training report id -> {"test_id", "jaccard"} for training reports with a near-duplicate test report."""
    test_grams = [(tid, _grams(t)) for tid, t in test.items()]
    test_grams = [(tid, g) for tid, g in test_grams if g]
    out = {}
    for rid, text in train.items():
        g = _grams(text)
        if not g:
            continue
        best = (None, 0.0)
        for tid, tg in test_grams:
            inter = len(g & tg)
            if not inter:
                continue
            j = inter / len(g | tg)
            if j > best[1]:
                best = (tid, j)
        if best[0] is not None and best[1] >= threshold:
            out[rid] = {"test_id": best[0], "jaccard": round(best[1], 4)}
    return out
