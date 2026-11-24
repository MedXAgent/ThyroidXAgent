#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 KMVE 训练集构建报告模板库（修订版）。

做法与 SMU-HMC 模板库相同：
1. 加载 new_Thyroid2.json 的 train split，剔除与 KMVE 测试报告近重复的训练报告
   （整份报告字符 3-gram Jaccard ≥ 0.90；名单见 ../banks/excluded_training_uids.json，共 406 份）；
2. 将每条 finding 按句子拆分（按 。；），分类为 gland / nodule / ln / measure / surgery / other；
3. 结节句去词汇化为槽位模板（位置、个数、回声、边界、形态、钙化、血流），统计各模板的出现次数；
   叶内位置等工具不提供的子句不进模板，尺寸保持 KMVE 的遮蔽写法 _2DS_；
4. 腺体句按（样式、大小、实质回声、实质血流）分组计数；淋巴结句单独计数；
5. 输出 KMVE 模板库 JSON（generate_report.py 读取）。

使用方法：
python build_template_bank.py \
    --input /path/to/KMVE/new_Thyroid2.json \
    --exclude ../banks/excluded_training_uids.json \
    --output ../banks/template_bank.json \
    --split train
"""

import argparse
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from typing import List

# ============================================================
# 句子拆分
# ============================================================
SENT_END_RE = re.compile(r'[。；]')

def split_sentences(finding: str) -> List[str]:
    """按 。 和 ；ン拆分 finding 为句子列表"""
    parts = SENT_END_RE.split(finding)
    sents = []
    for p in parts:
        p = p.strip()
        if p:
            sents.append(p)
    return sents


# ============================================================
# 句子分类
# ============================================================
# KMVE 报告占位符
PLACEHOLDER_2DS = "_2DS_"
PLACEHOLDER_3DS = "_3DS_"
PLACEHOLDER_SCM = "_SCM_"
PLACEHOLDER_SMM = "_SMM_"
PLACEHOLDER_R   = "_r_"
PLACEHOLDER_LOC = "_Loc_"

SIZE_PLACEHOLDERS = {PLACEHOLDER_2DS, PLACEHOLDER_3DS, PLACEHOLDER_SMM}
MEASURE_PLACEHOLDER = PLACEHOLDER_SCM

# KMVE 占位符正则（用于 tokenizer 保持占位符完整）
USDATA_PLACEHOLDER_RE = re.compile(r'(_(?:2DS|3DS|SCM|SMM|r|Loc|LocR)_)')

# 线索词
NODULE_CUES = {"结节", "低回声", "高回声", "无回声", "等回声", "混合回声",
               "囊实混合", "囊性", "实性", "光团", "强回声"}
NODULE_ACTION_CUES = {"见", "探及", "可见", "发现"}
GLAND_CUES = {"甲状腺", "腺体", "腺实质", "形态", "回声", "CDFI", "包膜", "实质"}
LN_CUES = {"淋巴结", "颈部"}
SURGERY_CUES = {"切除术后", "术后", "全切", "部分切除"}

# 否定词
NEG_TOKENS = {"未见", "未探及", "未发现", "未见明确"}


def classify_sentence(sent: str) -> str:
    """
    将 KMVE 报告句子分类为：
      - measure: 含腺叶厚径/大小+ _SCM_ 占位符
      - surgery: 术后描述
      - nodule: 含结节描述 + 尺寸占位符
      - ln: 含淋巴结描述
      - gland: 甲状腺腺体描述（无结节/无淋巴结线索）
      - other: 其他
    """
    # 1) measure: 含 _SCM_ 且有厚径/大小
    if MEASURE_PLACEHOLDER in sent:
        if any(kw in sent for kw in ("厚径", "厚约", "大小约", "大小")):
            return "measure"

    # 2) surgery: 术后相关
    if any(kw in sent for kw in SURGERY_CUES):
        return "surgery"

    # 3) nodule: 含尺寸占位符 + 结节线索, 或有明确的可见+回声描述
    has_size_ph = any(ph in sent for ph in SIZE_PLACEHOLDERS)

    if has_size_ph:
        # 有尺寸占位符 → 基本都是结节/病变描述
        return "nodule"

    # 无尺寸占位符但有明确结节描述
    if "结节" in sent:
        # 排除否定短语 "未见...结节"
        has_neg = any(neg in sent for neg in NEG_TOKENS)
        if not has_neg:
            return "nodule"

    # 有回声描述+可见动词 → 也属于结节相关
    has_echo = any(cue in sent for cue in ("低回声", "高回声", "无回声", "等回声", "混合回声", "囊实混合", "强回声"))
    has_see = any(cue in sent for cue in ("可见", "见", "探及"))
    if has_echo and has_see:
        has_neg = any(neg in sent for neg in NEG_TOKENS)
        if not has_neg:
            return "nodule"

    # 4) ln: 淋巴结描述
    if any(cue in sent for cue in LN_CUES):
        if "淋巴结" in sent:
            return "ln"

    # 5) gland: 甲状腺/腺体描述
    if any(cue in sent for cue in GLAND_CUES):
        return "gland"

    # 6) other
    return "other"



# ============================================================
# 结节句去词汇化
# ============================================================
SENT_SPLIT = SENT_END_RE
CLAUSE_SPLIT = re.compile(r"[，,]")

POS = r"(?:上极|中部|下极|中下部|中上部|上部|下部|中段|上段|下段|中上极|中下极|背侧|腹侧|近峡部|峡部旁|内侧|外侧|中央|前缘|后缘|上中部|中下段|中上段|上极及中部|中部及下极|上极及下极)"
ECHO = r"(?:极低回声|低回声|等回声|高回声|中高回声|偏强回声|强回声|无回声|囊实混合回声|混合回声|囊实混合|囊实性|囊性|实性|不均质回声)"
ECHO_MOD = r"(?:以(?:囊性|实性)为主的)?(?:不均质)?(?:偏)?"          # 回声的修饰语，工具不提供，填槽时不写
LOC = r"(?:左叶|右叶|峡部|双叶|双侧叶|左、右叶|左右叶|两叶|双侧甲状腺|甲状腺左叶|甲状腺右叶|甲状腺峡部|腺体)"
LAYER = r"(?:深层|浅层|中层|背侧|腹侧|被膜下|近被膜处)?"

MAIN_RE = re.compile(rf"^(?:于|余)?(?:甲状腺)?(?P<loc>{LOC})?(?:均)?(?:腺体)?(?:内)?(?P<pos>{POS})?{LAYER}(?:均)?(?:可见|可探及|见|探及)(?P<cnt>一个|一|多个|多发|两个|数个|2个|3个)?(?:个)?{ECHO_MOD}(?P<echo>{ECHO})?结节$")
CONT_RE = re.compile(rf"^(?:左叶|右叶|左侧|右侧)(?:大者|较大者)")      # 多结节描述被“；”隔开后的续句
SIZE_RE = re.compile(r"^大小(?:约|为|分别约|分别为)?_[23]DS_(?:、_[23]DS_)*$")
POS_RE = re.compile(rf"^(?:(?:左叶|右叶)?(?:大者|较大者)?(?:均)?位于{POS}{LAYER})$")
SIDE_SIZE_RE = re.compile(rf"^(?P<side>左叶|右叶|左侧|右侧)(?:大者|较大者)(?:位于{POS})?(?:，)?(?:大小)?约_2DS_$")
MARGIN_RE = re.compile(r"^(?P<pre>上述结节)?(?:均)?边界(?P<m>清晰|尚清晰|欠清晰|清楚|尚清|不清|不清晰|欠清)$")
FORM_RE = re.compile(r"^(?:均)?形态(?P<f>规整|尚规整|欠规整|不规整|规则|尚规则|欠规则|不规则)$")
FOCI_RE = re.compile(r"^(?:内|其内|囊壁|壁上|部分结节内|囊性部分)?(?:可)?见.{0,6}强回声.{0,4}$")
FLOW_RE = re.compile(r"^CDFI示.*血流信号.*$")
ECHO_CL_RE = re.compile(rf"^呈(?P<echo>{ECHO})$")

OPENER_RE = re.compile(r"^甲状腺(?::|：)?(大小形态如常|大小形态尚可|大小形态正常|形态饱满|体积正常|体积增大|体积稍增大|体积缩小|体积稍小|体积稍大)$")
PRE_GLAND_RE = re.compile(r"^(?:甲状腺)?(?:左叶|右叶)?(?:大小形态如常|大小形态正常|形态饱满|体积增大|体积正常)$|^(?:余)?腺体(?:内)?回声")   # 主句前的腺体描述，不进结节模板


def size_class(text):
    """腺体大小：enlarged / full / small / normal。"""
    if re.search(r"增大|稍大", text):
        return "enlarged"
    if re.search(r"饱满", text):
        return "full"
    if re.search(r"缩小|稍小|偏小", text):
        return "small"
    return "normal"


def gland_echo_class(text):
    """实质回声：均匀 / 欠均匀 / 不均匀（含增粗、减低、网格样）；未提及返回None。"""
    t = re.sub(r"血流信号[^，。]*分布不均匀", "", text)
    if re.search(r"不均匀|增粗|减低|粗糙|网格|欠均质", t):
        return "heterogeneous"
    if re.search(r"欠均匀|尚均匀", t):
        return "slightly_heterogeneous" if "欠均匀" in t else "homogeneous"
    if "均匀" in t:
        return "homogeneous"
    return None


def gland_flow_class(text):
    """实质血流：increased / decreased / normal。"""
    if re.search(r"稍增多|增多|较丰富|丰富|火海", text):
        return "increased"
    if re.search(r"减少|稀少", text):
        return "decreased"
    return "normal"


def delex_nodule_sentence(sent):
    """KMVE结节句 → (槽位模板, 事实, 被删去的子句)。无法识别主句时返回(None, None, [])。
    句首的腺体大小子句（“甲状腺大小形态如常”）不进结节模板，作为opener单独返回在事实中。"""
    clauses = [c.strip() for c in CLAUSE_SPLIT.split(sent) if c.strip()]
    facts = {"opener": None, "loc": None, "count": None, "echo": None, "margin": None, "form": None, "foci": False, "flow": None, "sides": []}
    out, dropped = [], []
    main_seen = False
    if clauses and CONT_RE.match(clauses[0]):
        return None, None, []
    for c in clauses:
        m = OPENER_RE.match(c)
        if m and not main_seen:
            facts["opener"] = c; continue
        if not main_seen and PRE_GLAND_RE.match(c):
            dropped.append(c); continue
        m = MAIN_RE.match(c)
        if m and not main_seen:
            main_seen = True
            facts["loc"] = (m.group("loc") or "").replace("甲状腺", "").replace("腺体", "") or None
            cnt = m.group("cnt") or "一"
            facts["count"] = "single" if cnt in ("一", "一个") else "multi"
            if m.group("echo"):
                facts["echo"] = m.group("echo")
            out.append("<LOC>可见<COUNT><ECHO>结节" if m.group("echo") else "<LOC>可见<COUNT>结节")
            continue
        if not main_seen:
            return None, None, []
        if SIZE_RE.match(c):
            out.append("大小约_2DS_"); continue
        m = SIDE_SIZE_RE.match(c)
        if m:
            side = "左叶" if m.group("side").startswith("左") else "右叶"
            facts["sides"].append(side); out.append(f"{side}大者约_2DS_"); continue
        if POS_RE.match(c):
            dropped.append(c); continue
        m = MARGIN_RE.match(c)
        if m:
            facts["margin"] = m.group("m"); out.append(("上述结节" if m.group("pre") else "") + "边界<MARGIN>"); continue
        m = FORM_RE.match(c)
        if m:
            facts["form"] = m.group("f"); out.append("形态<FORM>"); continue
        m = ECHO_CL_RE.match(c)
        if m:
            facts["echo"] = m.group("echo"); out.append("呈<ECHO>"); continue
        if FOCI_RE.match(c):
            facts["foci"] = True; out.append("<FOCI>"); continue
        if FLOW_RE.match(c):
            facts["flow"] = c; out.append("<FLOW>"); continue
        dropped.append(c)
    return "，".join(out), facts, dropped


def gland_signature(sent):
    """KMVE腺体句 → (样式, (大小, 回声, 血流))。样式：rest（有结节时的“余腺体……”）或 full（无结节时的完整描述）。"""
    style = "rest" if sent.startswith("余") else "full"
    size = None if style == "rest" else size_class(sent.split("，")[0])
    return style, (size, gland_echo_class(sent) or "homogeneous", gland_flow_class(sent))


def classify(sent):
    """句子分类（classify_sentence），另把颈部淋巴结的“结节”描述归为ln。"""
    c = classify_sentence(sent)
    if c == "nodule" and ("颈部" in sent or "淋巴门" in sent):
        return "ln"
    return c


# ============================================================
# 模板库构建
# ============================================================
def build_bank(findings):
    """只用训练集报告。返回各类模板及其在训练集中的出现次数。"""
    nod, opener, gland, ln = Counter(), defaultdict(Counter), defaultdict(Counter), Counter()
    stats = Counter()
    dropped = Counter()
    for f in findings:
        for s in (x.strip() for x in SENT_SPLIT.split(f) if x.strip()):
            c = classify(s)
            stats[c] += 1
            if c == "nodule":
                tpl, facts, dr = delex_nodule_sentence(s)
                if tpl is None:
                    stats["nodule_unparsed"] += 1; continue
                nod[tpl] += 1
                dropped.update(dr)
                if facts["opener"]:
                    opener[size_class(facts["opener"])][facts["opener"]] += 1
            elif c == "gland" and not re.search(r"残余|切除|术后", s):
                style, sig = gland_signature(s)
                gland[(style,) + sig][s] += 1
            elif c == "ln":
                ln[s] += 1
    return {"nodule_templates": dict(nod.most_common()),
            "openers": {k: dict(v.most_common()) for k, v in opener.items()},
            "gland": {"|".join(map(str, k)): dict(v.most_common()) for k, v in gland.items()},
            "ln": dict(ln.most_common()),
            "stats": dict(stats), "dropped_clauses_top": dict(dropped.most_common(40))}


# ============================================================
# 主流程
# ============================================================
def main():
    ap = argparse.ArgumentParser(description="KMVE 报告模板库构建（修订版）")
    ap.add_argument("--input", required=True, help="new_Thyroid2.json 路径")
    ap.add_argument("--exclude", default="", help="剔除的训练报告 UID 列表（JSON），默认不剔除")
    ap.add_argument("--output", default="template_bank.json", help="输出的模板库 JSON")
    ap.add_argument("--split", default="train", help="使用哪个数据集划分 (默认: train)")
    args = ap.parse_args()

    print(f"加载数据: {args.input}")
    with open(args.input, "r", encoding="utf-8-sig") as f:
        all_data = json.load(f)
    if isinstance(all_data, dict) and args.split in all_data:
        data_list = all_data[args.split]
    elif isinstance(all_data, list):
        data_list = [item for item in all_data if item.get("split") == args.split]
    else:
        raise SystemExit(f"错误: 无法找到 split='{args.split}'")

    excluded = set()
    if args.exclude:
        with open(args.exclude, "r", encoding="utf-8") as f:
            excluded = {str(x) for x in json.load(f)}
    unknown = excluded - {str(item["uid"]) for item in data_list}
    if unknown:
        raise SystemExit(f"错误: 剔除名单中有 {len(unknown)} 个 UID 不在 split='{args.split}' 中")
    findings = [item["finding"] for item in data_list if str(item["uid"]) not in excluded]
    print(f"Split='{args.split}': {len(data_list)} 条记录，剔除 {len(excluded)} 条，用 {len(findings)} 条建库")

    bank = build_bank(findings)
    with open(args.input, "rb") as f:
        source_sha = hashlib.sha256(f.read()).hexdigest()
    bank["source"] = {"file": os.path.basename(args.input), "sha256": source_sha, "split": args.split,
                      "training_reports": len(data_list), "excluded_near_duplicate_reports": len(excluded),
                      "reports": len(findings)}

    print(f"结节模板 {len(bank['nodule_templates'])} 个，腺体句分组 {len(bank['gland'])} 个，淋巴结句 {len(bank['ln'])} 个")
    print(f"保存模板库: {args.output}")
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(json.dumps(bank, ensure_ascii=False, indent=1))
    print("完成!")


if __name__ == "__main__":
    main()
