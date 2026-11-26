"""Corpus vocabulary for slot wording.

The original rules turn the wording after 边界 / 形态 into the slots <MARGIN> / <FORM> only for the phrases in their
lists, so a corpus that writes other phrases (边界光整, 形态呈椭圆形) keeps them as text. The vocabulary assigns each such
phrase found in the corpus to one of the values the generator writes from tool outputs (边界 清 / 欠清, 形态 规则 / 欠规则).
The build adds the assigned phrases to the slot lists, and the lexicon then writes the corpus' own phrase for each value.

An LLM proposes the assignment (``suggest``). It only labels phrases that occur in the corpus, with a closed set of values,
so it cannot add wording or meanings; the result is a small JSON patch that is saved with the profile and can be reviewed,
edited and reused (``build --vocabulary``).
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Callable
from urllib.parse import urlparse

NONE = "none"
CATEGORIES: dict[str, dict[str, Any]] = {
    "margin": {"anchor": "边界", "slot": "<MARGIN>", "slot_list": "MARGIN_PHRASES",
               "values": {"清": "边界清楚、光滑（well-defined, smooth）",
                          "欠清": "边界不清楚、模糊、不规则或毛糙（ill-defined, irregular）"}},
    "shape": {"anchor": "形态", "slot": "<FORM>", "slot_list": "FORM_PHRASES",
              "values": {"规则": "形态规则（如椭圆形、圆形）", "欠规则": "形态不规则（如分叶状、不规则形）"}},
}


def candidates_of(unknown: dict[str, Any], min_count: int = 2, top: int = 30) -> dict[str, dict[str, int]]:
    """Phrases to label: those seen at least ``min_count`` times next to 边界 / 形态 in nodule descriptions."""
    out = {}
    for cat in CATEGORIES:
        items = [(p, n) for p, n in (unknown.get(cat) or {}).items() if n >= min_count]
        out[cat] = dict(sorted(items, key=lambda x: -x[1])[:top])
    return out


def validate(patch: Any, candidates: dict[str, dict[str, int]] | None = None) -> tuple[dict[str, dict[str, str]], list[dict[str, Any]]]:
    """Keep assignments whose value is in the closed set (and, when ``candidates`` is given, whose phrase is one of them).
    "none" assignments are dropped; everything else that is dropped is listed with the reason."""
    vocabulary: dict[str, dict[str, str]] = {}
    rejected: list[dict[str, Any]] = []
    if not isinstance(patch, dict):
        return {}, [{"reason": "not a JSON object"}]
    for cat, mapping in patch.items():
        if cat not in CATEGORIES:
            rejected.append({"category": cat, "reason": "unknown category"})
            continue
        if mapping in (None, "", [], {}):  # nothing to assign in this category
            continue
        if candidates is not None and not candidates.get(cat):  # no candidate phrases in this category
            continue
        if not isinstance(mapping, dict):
            rejected.append({"category": cat, "reason": "not an object"})
            continue
        allowed = set(CATEGORIES[cat]["values"])
        for phrase, value in mapping.items():
            if not isinstance(phrase, str) or not phrase.strip() or re.search(r"[<>\d]", phrase):
                rejected.append({"category": cat, "phrase": phrase, "reason": "not a phrase"})
            elif candidates is not None and phrase not in (candidates.get(cat) or {}):
                rejected.append({"category": cat, "phrase": phrase, "value": value, "reason": "not a candidate from this corpus"})
            elif value == NONE:
                continue
            elif value not in allowed:
                rejected.append({"category": cat, "phrase": phrase, "value": value, "reason": "value not in the closed set"})
            else:
                vocabulary.setdefault(cat, {})[phrase] = value
    return vocabulary, rejected


def prompt(candidates: dict[str, dict[str, int]], examples: dict[str, dict[str, list[str]]]) -> str:
    lines = ["下面是某医院简体中文甲状腺超声报告里，结节描述中「边界」或「形态」后面出现、而现有词表没有的说法，"
             "括号内是出现次数，并附例句（<SIZE2> 等是已替换掉的尺寸）。请判断每个说法表达的是哪一个值。", ""]
    for cat, spec in CATEGORIES.items():
        if not candidates.get(cat):
            continue
        lines.append(f"{spec['anchor']}的值：")
        lines += [f'- "{v}"：{d}' for v, d in spec["values"].items()]
    lines += ["", '某个说法如果不是在描述结节的边界（或形态），或不能归入上面的值，填 "none"。', ""]
    for cat, spec in CATEGORIES.items():
        if not candidates.get(cat):
            continue
        lines.append(f"「{spec['anchor']}」后面的说法：")
        for phrase, n in candidates[cat].items():
            ex = "；".join((examples.get(cat) or {}).get(phrase, [])[:2])
            lines.append(f"- {phrase}（{n} 次）" + (f"  例句：{ex}" if ex else ""))
        lines.append("")
    skeleton = {cat: {phrase: "?" for phrase in candidates[cat]} for cat in CATEGORIES if candidates.get(cat)}
    allowed = "；".join(f"{cat} 只能填 " + " / ".join(f'"{v}"' for v in list(spec["values"]) + [NONE])
                       for cat, spec in CATEGORIES.items() if candidates.get(cat))
    lines += ["只输出下面这个 JSON，把每个 \"?\" 换成取值，键保持原样，不要增加、删除或改写键：",
              json.dumps(skeleton, ensure_ascii=False), f"（{allowed}）"]
    return "\n".join(lines)


def _complete_openai(text: str, llm: dict[str, Any]) -> str:
    from openai import OpenAI

    key_env = str(llm.get("api_key_env") or "POE_API_KEY")
    key = os.environ.get(key_env, "").strip()
    if not key:
        raise RuntimeError(f"environment variable {key_env} is not set")
    client = OpenAI(api_key=key, base_url=llm.get("base_url") or "https://api.poe.com/v1", timeout=120)
    r = client.chat.completions.create(
        model=llm.get("model") or "GPT-4o-mini", temperature=0,
        messages=[{"role": "system", "content": "你是甲状腺超声报告的术语助手，只按要求输出 JSON，不要解释。"},
                  {"role": "user", "content": text}])
    return r.choices[0].message.content or ""


def _parse_json(text: str) -> Any:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip())
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0) if m else text)


def suggest(unknown: dict[str, Any], llm: dict[str, Any], min_count: int = 2,
            complete: Callable[[str, dict[str, Any]], str] | None = None) -> dict[str, Any]:
    """Ask the LLM to label the candidate phrases; return {"vocabulary", "rejected", "candidates", ...}."""
    cands = candidates_of(unknown, min_count)
    info: dict[str, Any] = {"candidates": cands, "model": llm.get("model"),
                            "endpoint": urlparse(str(llm.get("base_url") or "")).netloc}
    if not any(cands.values()):
        return {**info, "vocabulary": {}, "rejected": [], "note": "no candidate phrases"}
    text = prompt(cands, unknown.get("examples") or {})
    raw = (complete or _complete_openai)(text, llm)
    try:
        patch = _parse_json(raw)
    except ValueError:
        return {**info, "vocabulary": {}, "rejected": [{"reason": "the answer is not JSON"}], "raw_answer": raw[:2000]}
    vocabulary, rejected = validate(patch, cands)
    return {**info, "vocabulary": vocabulary, "rejected": rejected, "raw_answer": raw[:2000]}


def apply_to_slot_lists(module: Any, vocabulary: dict[str, dict[str, str]]) -> None:
    """Add the assigned phrases to the slot lists of a freshly loaded nodule_bank_v6 module."""
    for cat, mapping in (vocabulary or {}).items():
        name = CATEGORIES[cat]["slot_list"]
        current = list(getattr(module, name))
        setattr(module, name, current + [p for p in mapping if p not in current])
