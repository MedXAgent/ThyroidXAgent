#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
StepB v6: Build "in-place minimally modified" nodule template bank from step4_delex_v2.jsonl.

Input:
  step4_delex_v2.jsonl lines like:
    {"case_id": "...", "seen_delex": [[tok...], ...], "imp_delex": [[...], ...]}

Output:
  - nodule_template_bank_v6.json
  - meta_v6.json

Key idea:
  - ONLY extract seen sentences that likely describe nodules (heuristic: contains "<SIZE2>")
  - Build PARAMETERIZED templates by doing "minimal substitution":
      * Keep original descriptive modifiers as-is
      * Replace only variable parts to placeholders:
        "甲状腺<LOC>..." (NOTE: <LOC> excludes "甲状腺")
        <COMPOSITION><ECHO>, <ECHO>, <SIZES>/<SIZES_L>/<SIZES_R>, <MARGIN>, <FORM>, <INTERNAL>, <SHAPE>, <FOCI>, <CDFI>, <LOC2>, <CAPSULE>
  - Build BM25 index:
      entries + index_docs + docs_counts + idf + doc2template (+ optional doc_styles)

Usage:
  python stepB_build_nodule_template_bank_v6.py \
    --inp step4_delex_v2.jsonl \
    --out_bank nodule_template_bank_v6.json \
    --out_meta meta_v6.json \
    --min_count 3 \
    --topn 8000 \
    --max_docs_per_template 50
"""

import argparse
import json
import math
import os
import re
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Any

PUNCS = set(list("，。；：、（）()"))
SENT_END = "。"

# ----------------------------
# Basic utilities
# ----------------------------

def read_jsonl(path: str) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows

def detok_tokens(tokens: List[str]) -> str:
    return "".join(tokens)

def simple_query_tokens(s: str) -> List[str]:
    # same style as your step8 bm25_pick tokenizer
    for p in "，。；：、（）()":
        s = s.replace(p, f" {p} ")
    return [x for x in s.strip().split() if x and (x not in PUNCS)]

def ensure_sentence_end(s: str) -> str:
    s = s.strip()
    if not s:
        return s
    if s[-1] not in "。；":
        s += "。"
    if s.endswith("；"):
        s = s[:-1] + "。"
    return s

def normalize_punc(s: str) -> str:
    # minimal normalization: unify colon and brackets variants
    s = s.replace(":", "：")
    s = s.replace("（", "（").replace("）", "）")
    # compact duplicated punctuation
    s = re.sub(r"[，]{2,}", "，", s)
    s = re.sub(r"[。]{2,}", "。", s)
    return s

# ----------------------------
# Parameterization rules (minimal substitution)
# ----------------------------

# Echo/composition candidates (order matters: longer first for safe replacement)
ECHO_PHRASES = [
    "混合性回声",
    "混合回声",
    "略低回声",
    "中低回声",
    "中等回声",
    "中高回声",
    "无回声",
    "低回声",
    "等回声",
    "高回声",
]
# composition words that can prefix echo
COMPOSITION_WORDS = [
    "囊实性",
    "液实性",
    "囊性",
    "液性",
    "实性",
]
# foci-like phrases (longer first)
FOCI_PHRASES = [
    "点状强回声后伴彗尾",
    "点状强回声伴彗尾",
    "点状强回声后伴彗尾征",
    "点状强回声",
    "彗尾征",
    "彗尾",
    "粗大钙化",
    "钙化",
    "强回声光点",
    "强回声",
    "光点",
    "光斑",
]

# Margin phrases after "边界"
MARGIN_PHRASES = [
    "清晰",
    "尚清",
    "清",
    "欠清",
    "不清",
    "可见",
    "模糊",
]

FORM_PHRASES = [
    "尚规则",
    "欠规则",
    "不规则",
    "规则",
    "欠规整",
    "规整",
    "尚规整",
]

INTERNAL_PHRASES = [
    "稍欠均匀",
    "欠均匀",
    "稍不均匀",
    "不均匀",
    "尚均匀",
    "均匀",
]

CAPSULE_PHRASES = [
    "尚完整",
    "不完整",
    "完整",
    "欠完整",
    "欠清",
    "不清",
    "清",
]

# size list like <SIZE2>、<SIZE2>、...
MULTI_SIZE_RE = re.compile(r"(<SIZE2>(?:、<SIZE2>){1,15})")

# left/right size blocks inside one sentence
LEFT_SIZE_BLOCK_RE = re.compile(r"((?:左侧|左叶|左侧叶|左叶者|位于左叶者)[^，。]*?大小约)(<SIZE2>(?:、<SIZE2>){0,15})")
RIGHT_SIZE_BLOCK_RE = re.compile(r"((?:右侧|右叶|右侧叶|右叶者|位于右叶者)[^，。]*?大小约)(<SIZE2>(?:、<SIZE2>){0,15})")

# start LOC after "甲状腺"
VERB_MARKERS = ["另见", "可探及", "探及", "可见", "内见", "见"]

# loc2 marker
LOC2_RE = re.compile(r"(最大者位于|较大者位于|最大位于|较大位于|最大者在|较大者在)([^，。；：]+)")
LOC2_GENERIC_RE = re.compile(r"(位于)([^，。；：]+)")

# shape patterns
SHAPE_RE = re.compile(r"(纵横比)(＜|＞|<|>|\=|等于|大于|小于)?\s*\d+(\.\d+)?")

# cdfi patterns (colon or "于")
CDFI_COLON_RE = re.compile(r"CDFI[：:]\s*([^。]*)")
CDFI_YU_RE = re.compile(r"CDFI于([^。]*)")

def _replace_start_loc(s: str) -> str:
    """
    If sentence starts with '甲状腺XXXX(见/探及/可见/内见/另见...)',
    replace XXXX with '<LOC>' but keep leading '甲状腺'.
    IMPORTANT: <LOC> must NOT include '甲状腺'.
    """
    if not s.startswith("甲状腺"):
        return s
    rest = s[len("甲状腺"):]
    # find earliest verb marker in rest
    best = None
    best_idx = None
    for m in VERB_MARKERS:
        idx = rest.find(m)
        if idx == -1:
            continue
        # skip if it is actually "未见" right after thyroid (rare with <SIZE2>, but be safe)
        if idx >= 1 and rest[idx-1] == "未" and m == "见":
            continue
        if best_idx is None or idx < best_idx:
            best_idx = idx
            best = m
    if best_idx is None or best_idx == 0:
        return s
    loc = rest[:best_idx]
    tail = rest[best_idx:]
    # avoid absurdly long loc capture
    if len(loc) > 12:
        return s
    return "甲状腺<LOC>" + tail

def _replace_loc2(s: str) -> str:
    # strong patterns first
    s = LOC2_RE.sub(lambda m: f"{m.group(1)}<LOC2>", s)
    # generic "位于..."
    # Only replace if the following chunk looks like a thyroid sub-location (contains 叶/峡/极/侧)
    def _sub_generic(m):
        chunk = m.group(2)
        if any(x in chunk for x in ["叶", "峡", "极", "侧"]):
            return f"{m.group(1)}<LOC2>"
        return m.group(0)
    s = LOC2_GENERIC_RE.sub(_sub_generic, s)
    return s

def _replace_lr_size_blocks(s: str) -> str:
    # replace left size block sizes to <SIZES_L> (keep original prefix text)
    def _sub_left(m):
        prefix = m.group(1)
        sizes = m.group(2)
        if "、" in sizes:
            return prefix + "<SIZES_L>"
        return prefix + "<SIZE2>"  # single stays as <SIZE2>
    def _sub_right(m):
        prefix = m.group(1)
        sizes = m.group(2)
        if "、" in sizes:
            return prefix + "<SIZES_R>"
        return prefix + "<SIZE2>"
    s = LEFT_SIZE_BLOCK_RE.sub(_sub_left, s)
    s = RIGHT_SIZE_BLOCK_RE.sub(_sub_right, s)
    return s

def _replace_multi_sizes(s: str) -> str:
    # replace remaining multi-size lists anywhere with <SIZES>
    # (keep single <SIZE2> untouched)
    return MULTI_SIZE_RE.sub("<SIZES>", s)

def _replace_margin(s: str) -> str:
    # 边界清/欠清/可见/清晰...
    for ph in sorted(MARGIN_PHRASES, key=len, reverse=True):
        s = re.sub(rf"(边界){re.escape(ph)}", r"\1<MARGIN>", s)
        # common variant: "边界尚清晰" (two words)
        s = re.sub(r"(边界)(尚)?清晰", r"\1<MARGIN>", s)
    # "上述回声边界清晰" etc will be covered
    # also allow "不清晰" after boundary
    s = re.sub(r"(边界)(不清晰)", r"\1<MARGIN>", s)
    return s

def _replace_form_internal_capsule(s: str) -> str:
    # 形态规则/欠规则...
    for ph in sorted(FORM_PHRASES, key=len, reverse=True):
        s = re.sub(rf"(形态){re.escape(ph)}", r"\1<FORM>", s)

    # 内部回声欠均匀/不均匀...
    for ph in sorted(INTERNAL_PHRASES, key=len, reverse=True):
        s = re.sub(rf"(内部回声){re.escape(ph)}", r"\1<INTERNAL>", s)

    # 包膜完整/不完整...
    for ph in sorted(CAPSULE_PHRASES, key=len, reverse=True):
        s = re.sub(rf"(包膜){re.escape(ph)}", r"\1<CAPSULE>", s)
    return s

def _replace_shape(s: str) -> str:
    # "纵横比＜1" / "纵横比等于1"
    def _sub(m):
        return f"{m.group(1)}<SHAPE>"
    return SHAPE_RE.sub(_sub, s)

def _replace_foci(s: str) -> str:
    # Replace foci phrases only; keep surrounding negations/verbs ("未见/可见/内见")
    for ph in sorted(FOCI_PHRASES, key=len, reverse=True):
        s = s.replace(ph, "<FOCI>")
    return s

def _replace_cdfi(s: str) -> str:
    """
    Replace the CDFI clause to a placeholder but KEEP "CDFI" token and standardize to "CDFI：".
    We replace from 'CDFI：' to sentence end (excluding '。') to avoid losing commas inside the clause.
    """
    if "CDFI" not in s:
        return s

    # handle "CDFI于..."
    s = CDFI_YU_RE.sub("CDFI：<CDFI>", s)

    # handle "CDFI：..." (up to end-of-sentence)
    # if already has "CDFI：" then replace its content to end-of-sentence (before final 。)
    if "CDFI：" in s:
        # replace last occurrence conservatively
        idx = s.rfind("CDFI：")
        if idx != -1:
            head = s[:idx]
            tail = s[idx:]
            # cut until end punctuation
            if tail.endswith("。"):
                tail = "CDFI：<CDFI>。"
            else:
                # if no ending, keep as clause
                tail = "CDFI：<CDFI>"
            s = head + tail
        return s

    # "CDFI:" variant
    if "CDFI:" in s:
        s = s.confirm  # unreachable; kept for clarity
    s = s.replace("CDFI:", "CDFI：")
    if "CDFI：" in s:
        idx = s.rfind("CDFI：")
        head = s[:idx]
        tail = s[idx:]
        if tail.endswith("。"):
            tail = "CDFI：<CDFI>。"
        else:
            tail = "CDFI：<CDFI>"
        s = head + tail
    return s

def _replace_composition_echo(s: str) -> str:
    """
    Minimal replacement:
      - Replace explicit "实性低回声" etc => "<COMPOSITION><ECHO>"
      - Replace echo phrase after common cue words ("见/探及/可见/内见/另见/呈/的") => "<ECHO>"
    Keep modifiers like "不规则分布、大小不等的" intact.
    """
    # composition+echo first
    for comp in sorted(COMPOSITION_WORDS, key=len, reverse=True):
        for echo in ECHO_PHRASES:
            s = s.replace(comp + echo, "<COMPOSITION><ECHO>")

    # echo-only, with cues to avoid replacing "内部回声欠均匀" etc
    echo_alt = "|".join(map(re.escape, sorted(ECHO_PHRASES, key=len, reverse=True)))
    cue_alt = "(见|探及|可见|内见|可探及|另见|探到|呈|为|的)"
    pat = re.compile(rf"{cue_alt}({echo_alt})")
    s = pat.sub(r"\1<ECHO>", s)

    # some variants like "呈混合性较低回声" (rare) – keep; no extra replacement
    return s

def parametrize_sentence(raw: str) -> str:
    """
    Convert raw delexed sentence to a parameterized template by minimal substitution.
    """
    s = normalize_punc(ensure_sentence_end(raw))

    # IMPORTANT: keep long descriptive parts. Only replace slots.
    s = _replace_start_loc(s)     # 甲状腺<LOC>...
    s = _replace_loc2(s)          # ...位于<LOC2>...
    s = _replace_lr_size_blocks(s)  # 左/右 size blocks -> <SIZES_L>/<SIZES_R>
    s = _replace_multi_sizes(s)     # size list -> <SIZES>
    s = _replace_composition_echo(s)
    s = _replace_margin(s)
    s = _replace_form_internal_capsule(s)
    s = _replace_shape(s)
    s = _replace_foci(s)
    s = _replace_cdfi(s)

    # clean punctuation artifacts
    s = s.replace("，，", "，").replace("。。", "。")
    s = s.replace("，。", "。").replace("。：", "：")
    return s

# ----------------------------
# Nodule sentence filter (heuristic)
# ----------------------------

def is_nodule_sentence(tokens: List[str]) -> bool:
    """
    Heuristic: nodule sentence usually contains <SIZE2>.
    Exclude lymph nodes.
    """
    if "<SIZE2>" not in tokens:
        return False
    if any(t in ("淋巴结",) for t in tokens):
        return False
    return True


# ----------------------------
# Template blacklist filter
# ----------------------------

# 固定回声描述黑名单：这些描述与占位符 <ECHO> 冲突
# 当模板包含这些固定文本时，无法用 <ECHO> 正确填充
FIXED_ECHO_BLACKLIST = [
    "实质性光团",      # 固定描述，与囊性无回声冲突
    "实质性团块",
    "实质性暗区",
    "囊实性光团",      # 固定描述
    "液性暗区",
]

def is_template_blacklisted(tpl: str) -> bool:
    """
    检查模板是否在黑名单中
    
    Returns:
        True if template should be excluded
    """
    for phrase in FIXED_ECHO_BLACKLIST:
        if phrase in tpl:
            return True
    return False


# ----------------------------
# BM25 index building
# ----------------------------

def build_idf(docs_tokens: List[List[str]]) -> Dict[str, float]:
    """
    Compute BM25-style IDF:
      idf = ln(1 + (N - df + 0.5)/(df + 0.5))
    """
    N = len(docs_tokens)
    df = Counter()
    for toks in docs_tokens:
        for w in set(toks):
            df[w] += 1
    idf = {}
    for w, d in df.items():
        idf[w] = math.log(1.0 + (N - d + 0.5) / (d + 0.5))
    return idf

def keep_skeleton_token(t: str) -> bool:
    if not t or t in PUNCS:
        return False
    if t.startswith("<") and t.endswith(">"):
        return True
    # core medical cue words
    if any(x in t for x in [
        "甲状腺", "双侧", "两侧", "左", "右", "峡", "叶", "极",
        "结节", "回声", "暗区", "光团", "大小", "最大", "较大", "位于",
        "边界", "包膜", "形态", "纵横比", "内部", "CDFI", "血流", "钙化", "彗尾", "强回声",
        "<SIZE2>", "<SIZES>", "<SIZES_L>", "<SIZES_R>"
    ]):
        return True
    # verbs
    if t in ("见", "探及", "可见", "内见", "另见", "可探及"):
        return True
    return False

# ----------------------------
# Main
# ----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True, help="step4_delex_v2.jsonl")
    ap.add_argument("--out_bank", required=True, help="nodule_template_bank_v6.json")
    ap.add_argument("--out_meta", required=True, help="meta_v6.json")
    ap.add_argument("--min_count", type=int, default=3)
    ap.add_argument("--topn", type=int, default=8000)
    ap.add_argument("--max_docs_per_template", type=int, default=50)
    args = ap.parse_args()

    rows = read_jsonl(args.inp)
    cases = len(rows)

    total_seen_sentences = 0
    raw_nodule_sentences = []  # list of raw sentence strings
    total_nodule_sentences = 0

    # collect nodule sentences
    for r in rows:
        seen = r.get("seen_delex", []) or []
        for toks in seen:
            total_seen_sentences += 1
            if not toks:
                continue
            if is_nodule_sentence(toks):
                total_nodule_sentences += 1
                raw_nodule_sentences.append(detok_tokens(toks))

    # build parameterized templates
    tpl_counter = Counter()
    tpl_examples = {}
    tpl_raw_examples = {}
    tpl_to_raw_sentences = defaultdict(list)

    for raw in raw_nodule_sentences:
        raw_norm = normalize_punc(ensure_sentence_end(raw))
        tpl = parametrize_sentence(raw_norm)
        tpl_counter[tpl] += 1
        if tpl not in tpl_examples:
            tpl_examples[tpl] = raw_norm
        tpl_to_raw_sentences[tpl].append(raw_norm)

    unique_param_templates_before = len(tpl_counter)

    # filter by min_count and topn
    kept = [(tpl, cnt) for tpl, cnt in tpl_counter.items() if cnt >= args.min_count]
    
    # 新增：过滤黑名单模板（包含固定回声描述的模板）
    before_blacklist = len(kept)
    kept = [(tpl, cnt) for tpl, cnt in kept if not is_template_blacklisted(tpl)]
    after_blacklist = len(kept)
    blacklisted_count = before_blacklist - after_blacklist
    
    kept.sort(key=lambda x: (-x[1], x[0]))
    if args.topn and len(kept) > args.topn:
        kept = kept[:args.topn]

    kept_total_sentences = sum(cnt for _, cnt in kept)
    kept_unique_templates = len(kept)
    coverage = (kept_total_sentences / total_nodule_sentences) if total_nodule_sentences > 0 else 0.0

    # compute k90
    k90 = 0
    cum = 0
    for i, (_, cnt) in enumerate(kept, 1):
        cum += cnt
        if kept_total_sentences > 0 and (cum / kept_total_sentences) >= 0.9:
            k90 = i
            break
    if kept_total_sentences > 0 and k90 == 0:
        k90 = kept_unique_templates

    # assign template_id in rank order
    tpl2id = {}
    entries = []
    cum_ratio = 0.0
    for rank, (tpl, cnt) in enumerate(kept, 1):
        template_id = f"T{rank:06d}"
        tpl2id[tpl] = template_id
        ratio = (cnt / kept_total_sentences) if kept_total_sentences > 0 else 0.0
        cum_ratio += ratio
        entries.append({
            "rank": rank,
            "template_id": template_id,
            "count": cnt,
            "ratio": ratio,
            "cum_ratio": cum_ratio,
            "template_text": tpl,
            "example": tpl_examples.get(tpl, "")
        })

    # build BM25 index docs
    index_docs: List[str] = []
    docs_counts: List[List[str]] = []
    doc2template: List[str] = []
    doc_styles: List[str] = []

    # per template doc cap
    per_tpl_docs = defaultdict(int)

    for tpl, _cnt in kept:
        tid = tpl2id[tpl]
        # choose up to max docs per template
        raw_sents = tpl_to_raw_sentences.get(tpl, [])
        # stable order (avoid randomness)
        raw_sents = raw_sents[: max(1, args.max_docs_per_template)]
        for raw_norm in raw_sents:
            if per_tpl_docs[tid] >= args.max_docs_per_template:
                break

            # rich doc: raw sentence tokens (keeps modifiers)
            toks_rich = simple_query_tokens(raw_norm)
            if toks_rich:
                doc_rich = " ".join(toks_rich)
                index_docs.append(doc_rich)
                docs_counts.append(toks_rich)
                doc2template.append(tid)
                doc_styles.append("rich")
                per_tpl_docs[tid] += 1
                if per_tpl_docs[tid] >= args.max_docs_per_template:
                    break

        # add a skeleton doc for this template (helps recall)
        # (only if still has room)
        if per_tpl_docs[tid] < args.max_docs_per_template:
            toks_tpl = simple_query_tokens(tpl)
            toks_skel = [t for t in toks_tpl if keep_skeleton_token(t)]
            if toks_skel:
                doc_skel = " ".join(toks_skel)
                index_docs.append(doc_skel)
                docs_counts.append(toks_skel)
                doc2template.append(tid)
                doc_styles.append("skeleton")
                per_tpl_docs[tid] += 1

    idf = build_idf(docs_counts)

    bank = {
        "version": "nodule_template_bank_v6",
        "types": {
            "seen_nodule": {
                "entries": entries,
                "index_docs": index_docs,
                "docs_counts": docs_counts,
                "doc2template": doc2template,
                "doc_styles": doc_styles,
                "idf": idf,
            }
        }
    }

    meta = {
        "version": "meta_v6",
        "cases": cases,
        "total_seen_sentences": total_seen_sentences,
        "total_nodule_sentences_before_min_count": total_nodule_sentences,
        "unique_param_templates_before_min_count": unique_param_templates_before,
        "min_count": args.min_count,
        "topn": args.topn,
        "max_docs_per_template": args.max_docs_per_template,
        "kept_total_sentences": kept_total_sentences,
        "kept_unique_templates": kept_unique_templates,
        "k90": k90,
        "coverage_kept_over_all_nodule": coverage,
        "index_docs_total": len(index_docs),
    }

    with open(args.out_bank, "w", encoding="utf-8") as f:
        json.dump(bank, f, ensure_ascii=False, indent=2)

    with open(args.out_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[StepB v6] cases={cases}")
    print(f"[StepB v6] total_seen_sentences={total_seen_sentences}")
    print(f"[StepB v6] total_nodule_sentences_before_min_count={total_nodule_sentences}")
    print(f"[StepB v6] unique_param_templates_before_min_count={unique_param_templates_before}")
    print(f"[StepB v6] blacklisted_templates={blacklisted_count}")
    print(f"[StepB v6] kept_unique_templates={kept_unique_templates} | kept_total_sentences={kept_total_sentences}")
    print(f"[StepB v6] coverage_kept_over_all_nodule={coverage:.4f} | k90={k90}")
    print(f"[StepB v6] index_docs_total={len(index_docs)}")
    print(f"[StepB v6] wrote bank: {args.out_bank}")
    print(f"[StepB v6] wrote meta: {args.out_meta}")

if __name__ == "__main__":
    main()
