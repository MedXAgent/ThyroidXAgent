"""Robustness suite of the template builder.

Synthetic Simplified Chinese corpora written in different styles are built into profiles and the profiles are checked
with ``validate``; corpora that the builder cannot use must stop with the expected reason, and the config change that
the skill prescribes for them must make them build. No LLM is called (completeness "none"; vocabularies are given)
and everything is written to a temporary directory.

python -m thyrgagent.template_builder selftest [--only NAME ...] [--keep DIR]
"""

from __future__ import annotations

import json
import random
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

N_REPORTS = 60
NO_LLM = {"completeness": {"method": "none"}, "vocabulary": {"mode": "none"}}
S2T = str.maketrans({"状": "狀", "叶": "葉", "约": "約", "峡": "峽", "实": "實", "质": "質", "声": "聲", "匀": "勻", "体": "體",
                     "内": "內", "见": "見", "显": "顯", "异": "異", "号": "號", "结": "結", "节": "節", "边": "邊", "规": "規",
                     "则": "則", "双": "雙", "侧": "側", "颈": "頸", "肿": "腫", "类": "類", "两": "兩", "个": "個"})

# Corpus styles: the wording of the facts the generator fills from tool outputs, sizes, headings and sentence forms
BASE = {"margin": ("清", "欠清"), "shape": ("规则", "欠规则"), "flow": ("其内可见血流信号", "其内未见血流信号"),
        "cdfi": "CDFI：", "lead": "甲状腺", "lobes": ("左叶", "右叶"), "verb": "见一", "multi": "见两个", "mixed": False,
        "ln": ("双侧颈部未见明显异常肿大淋巴结。",),
        "size": "{w}×{h}mm", "size3": "{a}×{b}×{c}mm",
        "tirads": "TI-RADS {n}类", "gland_normal": None, "headings": None, "impression": True,
        "gland": ("甲状腺实质回声均匀，CDFI：腺体内未见明显异常血流信号。", "甲状腺实质回声增粗，分布不均匀，CDFI：腺体内血流信号未见明显增多。")}
STYLES = {
    "baseline": {},
    "headings_cm_sizes": {"margin": ("清晰", "欠清晰"), "shape": ("规则", "不规则"), "verb": "可见",
                          "flow": ("其内可见点状血流信号", "其内未见明显血流信号"), "size": "{wc}cm×{hc}cm",
                          "size3": "{ac}cm×{bc}cm×{cc}cm", "tirads": "TI-RADS：{n}a类", "headings": ("检查所见：", "诊断意见：")},
    "new_wording": {"margin": ("光整", "毛糙"), "shape": ("呈椭圆形", "不规则")},
    "cdfi_shi": {"cdfi": "CDFI示："},
    "findings_only": {"impression": False},
    "masked_sizes": {"size": "_2DS_"},
    "lobe_first": {"lead": ""},
    "lesion_in_gland": {"gland": ("甲状腺大小形态如常，腺体回声均匀。", "甲状腺大小形态如常，腺体回声增粗，欠均匀。"),
                        "gland_normal": "甲状腺大小形态如常，腺体回声均匀，未见明确占位性病变。"},
    "lobe_variants": {"lead": "", "lobes": ("左侧甲状腺", "右侧甲状腺")},
    "count_variants": {"multi": "可见多枚"},
    "mixed_composition": {"mixed": True},
    # the corpus usually writes 未见明显肿大; 未见异常肿大 is rarer but closer to the generator's own wording
    "lymph_node_variants": {"ln": ("双侧颈部未见明显肿大淋巴结。",) * 4 + ("双侧颈部未见异常肿大淋巴结。",)},
}


def report(rng: random.Random, i: int, style: dict[str, Any]) -> dict[str, str]:
    s = {**BASE, **style}
    a, b, c = rng.randint(38, 52), rng.randint(12, 19), rng.randint(11, 18)
    lobe, clear, flow, echo = s["lobes"][i % 2], i % 3 != 0, i % 4 in (1, 2), ("低回声", "无回声", "等回声")[i % 3]

    def size(w: int, h: int) -> str:
        return s["size"].format(w=w, h=h, wc=w / 10, hc=h / 10)

    findings = (f"甲状腺左叶大小约{s['size3'].format(a=a, b=b, c=c, ac=a / 10, bc=b / 10, cc=c / 10)}，"
                f"右叶大小约{s['size3'].format(a=b + 30, b=c, c=b, ac=(b + 30) / 10, bc=c / 10, cc=b / 10)}，峡部厚约{rng.randint(2, 5)}mm。")
    if i % 6 == 5:  # no nodule
        findings += (s["gland_normal"] or s["gland"][i % 2]) + s["ln"][i % len(s["ln"])]
        impression = "甲状腺未见明显异常。"
    else:
        tail = (f"边界{s['margin'][0 if clear else 1]}，形态{s['shape'][0 if clear else 1]}，"
                f"{s['cdfi']}{s['flow'][0 if flow else 1]}。")
        w, h = rng.randint(5, 25), rng.randint(4, 15)
        if i % 5 == 4:
            nodule = f"{s['lead']}{lobe}{s['multi']}{echo}结节，大小约{size(w, h)}、{size(rng.randint(3, 4), rng.randint(2, 3))}，{tail}"
        elif s["mixed"] and i % 3 == 0:
            nodule = f"{s['lead']}{lobe}见一结节，呈囊实混合回声，大小约{size(w, h)}，{tail}"
        else:
            nodule = f"{s['lead']}{lobe}{s['verb']}{echo}结节，大小约{size(w, h)}，{tail}"
        findings += s["gland"][i % 2] + nodule + s["ln"][i % len(s["ln"])]
        impression = f"甲状腺{('左叶', '右叶')[i % 2]}结节，{s['tirads'].format(n=3 + i % 2)}。"
    record = {"report_id": f"r{i:03d}", "split": "train"}
    if s["headings"]:
        record["report"] = s["headings"][0] + findings + (s["headings"][1] + impression if s["impression"] else "")
    else:
        record["findings"] = findings
        if s["impression"]:
            record["impression"] = impression
    return record


def english(rng: random.Random, i: int) -> dict[str, str]:
    side = ("left", "right")[i % 2]
    return {"report_id": f"r{i:03d}", "split": "train",
            "findings": (f"The left lobe measures {rng.randint(38, 52)} x 15 x 14 mm and the right lobe 46 x 16 x 15 mm. "
                         f"A hypoechoic nodule of {rng.randint(5, 25)} x 8 mm is seen in the {side} lobe, with a clear margin; "
                         "CDFI shows no internal flow. No enlarged lymph nodes are seen."),
            "impression": f"{side.capitalize()} thyroid nodule, TI-RADS {3 + i % 2}."}


def corpus(style: str | None, n: int = N_REPORTS) -> list[dict[str, str]]:
    rng = random.Random(42)
    if style == "english":
        return [english(rng, i) for i in range(n)]
    if style == "traditional":
        return [{k: v.translate(S2T) for k, v in report(rng, i, {}).items()} for i in range(n)]
    return [report(rng, i, STYLES[style or "baseline"]) for i in range(n)]


NEW_WORDING_VOCABULARY = {"margin": {"光整": "清", "毛糙": "欠清"}, "shape": {"呈椭圆形": "规则"}}
LOBE_PREFIX = {"normalization": {"text_replacements": [["。左叶", "。甲状腺左叶"], ["。右叶", "。甲状腺右叶"]]}}
LOBE_VARIANTS = {"normalization": {"text_replacements": [["。左侧甲状腺", "。甲状腺左叶"], ["。右侧甲状腺", "。甲状腺右叶"]]}}

# name -> corpus style, config overrides, expected outcome. "reason": part of the error when the build must stop;
# "contains" / "lacks": wording expected in / absent from the reports generated by validate.
CASES: dict[str, dict[str, Any]] = {
    "baseline": {"style": "baseline", "expect": {"install": True, "contains": ["边界清，", "边界欠清，", "见两个"]}},
    "headings_cm_sizes": {"style": "headings_cm_sizes",
                          "expect": {"install": True, "contains": ["边界清晰", "边界欠清晰", "其内可见点状血流信号"]}},
    "new_wording_without_vocabulary": {"style": "new_wording", "expect": {"install": False, "reason": "边界光整"}},
    "new_wording_with_vocabulary": {"style": "new_wording",
                                    "overrides": {"vocabulary": {"mode": "given", "patch": NEW_WORDING_VOCABULARY}},
                                    "expect": {"install": True, "contains": ["边界光整", "边界毛糙", "形态呈椭圆形"]}},
    "cdfi_shi_without_replacement": {"style": "cdfi_shi",
                                     "expect": {"install": False, "reason": "vascularity written instead of a slot"}},
    "cdfi_shi_with_replacement": {"style": "cdfi_shi",
                                  "overrides": {"normalization": {"text_replacements": [["CDFI示：", "CDFI："]]}},
                                  "expect": {"install": True, "contains": ["其内可见血流信号"]}},
    "findings_only": {"style": "findings_only", "expect": {"install": True, "lacks": ["超声提示"]}},
    "masked_sizes": {"style": "masked_sizes", "expect": {"install": True}},
    "lobe_first_without_replacement": {"style": "lobe_first", "expect": {"install": False, "reason": "start with the lobe"}},
    "lobe_first_with_replacement": {"style": "lobe_first", "overrides": LOBE_PREFIX, "expect": {"install": True}},
    "lesion_statement_in_gland": {"style": "lesion_in_gland", "expect": {"install": True, "lacks": ["占位"]}},
    "lobe_variants_without_replacement": {"style": "lobe_variants",
                                          "expect": {"install": False, "reason": "lobe written without a location slot"}},
    "lobe_variants_with_replacement": {"style": "lobe_variants", "overrides": LOBE_VARIANTS, "expect": {"install": True}},
    "count_variants": {"style": "count_variants", "expect": {"install": True, "contains": ["可见多枚"]}},
    "mixed_composition": {"style": "mixed_composition", "expect": {"install": True, "lacks": ["囊实"]}},
    "lymph_node_variants": {"style": "lymph_node_variants",
                            "expect": {"install": True, "contains": ["双侧颈部未见明显肿大淋巴结"], "lacks": ["未见异常肿大"]}},
    "traditional": {"style": "traditional", "expect": {"install": False, "reason": "Traditional Chinese"}},
    "english": {"style": "english", "expect": {"install": False, "reason": "not in Chinese"}},
    "too_few_reports": {"style": "baseline", "n": 10, "expect": {"install": False, "reason": "at least 20 are needed"}},
}


def run_case(name: str, case: dict[str, Any], tmp: Path) -> dict[str, Any]:
    from .config import deep_merge, load_config
    from .pipeline import BuildError, build

    path = tmp / f"{name}.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for record in corpus(case["style"], case.get("n", N_REPORTS)):
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    config = load_config(None, deep_merge(NO_LLM, case.get("overrides") or {}))
    profile = "st-" + name.replace("_", "-")[:37]
    out: dict[str, Any] = {"case": name, "style": case["style"]}
    started = time.time()
    try:
        result = build(path, profile, tmp / "profiles", config, tmp / f"work-{profile}")
        out.update(installed=True, templates=result.get("templates"), validation=result.get("validation"))
    except BuildError as exc:
        out.update(installed=False, error=str(exc))
    except Exception as exc:  # not a clean rejection: reported as a failure below
        out.update(installed=False, error=f"{type(exc).__name__}: {exc}", crashed=True)
    out["seconds"] = round(time.time() - started, 1)

    expect, failures = case["expect"], []
    if out.get("crashed"):
        failures.append(f"the build crashed instead of stopping with a reason: {out['error'][:200]}")
    elif out["installed"] != expect["install"]:
        failures.append(f"expected install={expect['install']}, got {out['installed']} ({out.get('error', '')[:200]})")
    elif not out["installed"] and expect.get("reason") and expect["reason"] not in out.get("error", ""):
        failures.append(f"the error does not mention {expect['reason']!r}")
    if out["installed"]:
        validation = json.loads((tmp / "profiles" / profile / "build/validation.json").read_text(encoding="utf-8"))
        if validation.get("verdict") != "pass":
            failures.append(f"validate: {validation.get('verdict')} "
                            + json.dumps({k: v.get('examples', [])[:1] for k, v in (validation.get('checks') or {}).items()},
                                         ensure_ascii=False)[:600])
        text = "\n".join(r["report"] for r in validation.get("reports") or [])
        failures += [f"no report contains {w!r}" for w in expect.get("contains", []) if w not in text]
        failures += [f"a report contains {w!r}" for w in expect.get("lacks", []) if w in text]
        out["sample_report"] = next((r["report"] for r in validation.get("reports") or [] if "lobe" in r["case"]), "")
    out["passed"] = not failures
    if failures:
        out["failures"] = failures
    return out


def unit_checks() -> dict[str, dict[str, Any]]:
    from . import quality, vocab
    from .corpus import normalise_headings, normalise_text
    from .legacy import nodule_bank_v6 as nmod

    results: dict[str, dict[str, Any]] = {}

    def check(name: str, ok: bool, detail: Any = None) -> None:
        results[name] = {"ok": bool(ok)} if ok else {"ok": False, "detail": detail}

    for text, verdict in (("甲状腺右叶见一低回声结节，边界清，形态规则。", "simplified"),
                          ("甲狀腺右葉見一低回聲結節，邊界清，形態規則。", "traditional"),
                          ("A hypoechoic nodule is seen in the right lobe with a clear margin.", "not_chinese")):
        got = quality.script_profile([text])["verdict"]
        check(f"language: {verdict}", got == verdict, got)
    got = normalise_headings("检查所见：甲状腺左叶见结节。诊断意见：甲状腺左叶结节。")
    check("headings", got == "超声发现：甲状腺左叶见结节。超声提示：甲状腺左叶结节。", got)
    got = normalise_text("大小约1.2cm×0.8cm，TI-RADS：4a类", {"sizes": True})
    check("sizes and TI-RADS forms", got == "大小约1.2×0.8mm，TI-RADS 4级", got)

    tpl_ok = "甲状腺<LOC>见一<ECHO>结节，大小约<SIZE2>，边界<MARGIN>，形态<FORM>，CDFI：<CDFI>。"
    check("unslotted facts: none", quality.nodule_template_problems(tpl_ok) == [], quality.nodule_template_problems(tpl_ok))
    got = quality.nodule_template_problems(tpl_ok.replace("<ECHO>", "低回声").replace("<FORM>", "规则"))
    check("unslotted facts: echogenicity and shape", got == ["shape written instead of a slot", "echogenicity written instead of a slot"], got)
    got = quality.nodule_template_problems("甲状腺<LOC>可见多个<ECHO>结节，左叶大者位于中部，呈囊实混合回声，大小约<SIZE2>，边界<MARGIN>，CDFI：<CDFI>。")
    check("unslotted facts: lobe besides the location slot, mixed composition",
          got == ["lobe named besides the location slot", "mixed composition written instead of a slot"], got)
    got = quality.nodule_template_problems("甲状腺<LOC>见多个<ECHO>结节，左叶大者约<SIZES_L>，右叶大者约<SIZES_R>，边界<MARGIN>，CDFI：<CDFI>。")
    check("unslotted facts: two-lobe template kept", got == [], got)
    got = quality.nodule_template_problems("左侧甲状腺见一<ECHO>结节，大小约<SIZE2>，边界<MARGIN>，CDFI：<CDFI>。")
    check("unslotted facts: lobe written as 左侧甲状腺", got == ["lobe written without a location slot"], got)

    from .selection import count_score, stated_count

    got = [stated_count(x) for x in ("甲状腺左叶可见一低回声结节", "甲状腺左叶可见多枚结节", "甲状腺左叶见两个结节", "边界清",
                                     "甲状腺左叶见低回声结节，内见一点状强回声", "甲状腺左叶见一结节，内见多个点状强回声")]
    check("count read from wording (foci counts ignored)", got == [1, "several", 2, None, None, 1], got)
    got = [count_score("可见一<ECHO>结节", 2), count_score("可见多个<ECHO>结节", 2), count_score("见两个<ECHO>结节", 3),
           count_score("可见多个<ECHO>结节", 1), count_score("可见一<ECHO>结节", 1), count_score("见<ECHO>，大小约<SIZES>", 2),
           count_score("见<ECHO>，大小约<SIZE2>", 2)]
    check("count-aware template scores", got == [-5.0, 1.0, -5.0, -5.0, 0.0, 1.0, 0.0], got)

    with tempfile.TemporaryDirectory() as d:
        delex = Path(d) / "delex.jsonl"
        sentences = ["甲状腺右叶见一低回声结节，大小约<SIZE2>，边界光整，形态呈椭圆形，CDFI：其内未见血流信号。",
                     "左侧颈部见低回声结节，大小约<SIZE2>，边界清晰，形态饱满，淋巴门结构消失。",
                     "结节术后：甲状腺大小形态如常，右叶见一低回声结节，大小约<SIZE2>，边界清，形态规则。"]
        delex.write_text(json.dumps({"case_id": "x", "seen_delex": [[s] for s in sentences]}, ensure_ascii=False) + "\n",
                         encoding="utf-8")
        got = quality.unknown_wording(delex, nmod.MARGIN_PHRASES, nmod.FORM_PHRASES)
        check("vocabulary candidates skip lymph-node and gland clauses",
              got["margin"] == {"光整": 1} and got["shape"] == {"呈椭圆形": 1}, {k: got[k] for k in ("margin", "shape")})

    cands = {"margin": {"光整": 26, "毛糙": 14}, "shape": {}}
    kept, rejected = vocab.validate({"margin": {"光整": "清", "毛糙": "很清", "锐利": "清"}, "shape": "规则", "echo": {"低": "x"}}, cands)
    check("vocabulary: closed set and corpus phrases only",
          kept == {"margin": {"光整": "清"}} and sorted(r["reason"] for r in rejected)
          == ["not a candidate from this corpus", "unknown category", "value not in the closed set"], [kept, rejected])
    prompt = vocab.prompt(cands, {})
    check("vocabulary prompt: only categories with candidates", '"shape"' not in prompt and '"光整": "?"' in prompt, prompt[-300:])
    got = vocab.suggest({"margin": {"光整": 26, "毛糙": 3}, "shape": {}}, {},
                        complete=lambda t, l: '```json\n{"margin": {"光整": "清", "毛糙": "none"}}\n```')
    check("vocabulary: answer in a code fence", got["vocabulary"] == {"margin": {"光整": "清"}}, got)
    got = vocab.suggest({"margin": {"光整": 26}, "shape": {}}, {}, complete=lambda t, l: "这不是 JSON")
    check("vocabulary: answer that is not JSON", got["vocabulary"] == {} and got["rejected"], got)
    return results


def run(only: list[str] | None = None, keep: str | Path | None = None) -> dict[str, Any]:
    names = [n for n in CASES if not only or n in only]
    unknown = sorted(set(only or []) - set(CASES))
    if unknown:
        raise ValueError(f"unknown case(s): {', '.join(unknown)}; cases: {', '.join(CASES)}")
    tmp = Path(keep) if keep else Path(tempfile.mkdtemp(prefix=".template-builder-selftest-"))
    if keep:
        tmp.mkdir(parents=True, exist_ok=False)
    try:
        units = unit_checks()
        cases = [run_case(n, CASES[n], tmp) for n in names]
    finally:
        if not keep:
            shutil.rmtree(tmp, ignore_errors=True)
    return {"passed": all(u["ok"] for u in units.values()) and all(c["passed"] for c in cases),
            "units": units, "cases": cases}
