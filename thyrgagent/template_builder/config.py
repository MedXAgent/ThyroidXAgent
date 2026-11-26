"""Build configuration: defaults for new corpora plus a loader for JSON config files."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
DEFAULT_USERDICT = Path(__file__).resolve().parents[2] / "report_profiles" / "default" / "assets" / "key_technical_words.txt"

# Defaults for a new corpus. The SMU-HMC reference configuration (configs/smu_hmc.json) overrides the
# options that were specific to that build (precomputed completeness, manual curation by template text).
DEFAULT_CONFIG: dict[str, Any] = {
    "use_splits": ["train"],               # rows without "split" count as train
    "tokenizer": {"userdict": "default"},  # "default" = report_profiles/default/assets/key_technical_words.txt
    "normalization": {
        "sizes": True,                     # rewrite sizes such as "1.2cm×0.8cm" or "12x8mm" to the SMU-HMC form "12×8mm"
        "size_aliases": "auto",            # "auto" (guess from context, see corpus.auto_mask_aliases) or a list:
                                           # "_2DS_" (written as a 2-D size) or ["_3DS_", "1.0×1.0×1.0mm"]
        "text_replacements": [],           # [[old, new], ...] applied before tokenisation, e.g. [["CDFI示", "CDFI："]]
        "headings": True,                  # map 超声所见/检查所见/诊断意见 ... to the SMU-HMC headings 超声发现/超声提示
        "heading_aliases": {"findings": [], "impression": []},  # further headings of this corpus (added to the built-in list)
    },
    # Checks for new corpora (all off in configs/smu_hmc.json): Simplified Chinese only; stop when the original rules
    # recognise too little of the corpus (findings found, sentence types) or an impression heading is not recognised.
    "checks": {"language": True, "gates": True, "min_findings_share": 0.8, "max_unrecognised_share": 0.5},
    "near_duplicates": {"exclude": True, "threshold": 0.9},  # training reports near-duplicate to a test report
    "completeness": {
        "method": "thyclinscore",          # "thyclinscore" (LLM structuring), "precomputed" or "none"
        "threshold": 0.9,
        "sections": "auto",                # "auto" or {"thyroid_size": bool, "impression": bool}
        "precomputed_path": None,
        "llm": {"api_key_env": "POE_API_KEY", "base_url": "https://api.poe.com/v1", "model": "GPT-4o-mini",
                "max_concurrent": 10, "requests_per_minute": 120},
    },
    "step5": {"topn": 1_000_000_000},
    "step7": {"filter_nodule": True, "filter_gland": True, "extra_nodule_bad_cues": [], "extra_gland_nodule_echo_cues": []},
    "bank_v5": {
        "gland_max_index": 400, "measure_max_index": 40, "ln_min_count": "auto",
        "gland_blacklist": [], "measure_blacklist": [],
        "exclude_texts": {"seen_gland": [], "seen_measure": [], "seen_ln": []},
    },
    # Automatic stand-in for the manual curation of the SMU-HMC build (no manual review in the web import):
    # gland/measurement/lymph-node templates are excluded when they keep masks or numbers, contain review cues
    # (postoperative, bedside ...), mix nodule descriptions into measurement or gland sentences, state in a gland
    # sentence whether there is a lesion (未见明确占位性病变; the gland sentence is chosen without the nodules), or occur once.
    # typical_lymph_node: keep only the corpus' most frequent negative lymph-node sentence (the generator takes one only
    # when no abnormal node is found, and would otherwise pick the variant closest to its own wording)
    "auto_curation": {"enabled": True, "min_count": 2, "typical_lymph_node": True},
    "nodule_bank": {"min_count": "auto", "topn": 8000, "max_docs_per_template": 50,  # auto: 3 (SMU-HMC) from 2,000 selected reports, else 2
                    # also make <ECHO> after a quantity word (可见一低回声结节); the original rule only makes it directly
                    # after the verb (见低回声结节), so otherwise every nodule is written as 低回声
                    "echo_after_quantity": True,
                    # drop templates with slots the generator cannot fill from tool outputs (<LOC2>, <CAPSULE>, <NUM>,
                    # <SIZE3>) or with numbers/masks left; otherwise e.g. "大者位于<LOC2>" is written as "大者位于"
                    "exclude_unfillable": True,
                    # drop templates that write a fact the generator fills from tool outputs as text instead of a slot
                    # (a lobe without <LOC>, margin, shape, vascularity or echogenicity wording, a neck/lymph-node
                    # description, a slot that splits a word); otherwise the same fact is written for every case
                    # (quality.nodule_template_problems)
                    "exclude_unslotted_facts": True,
                    # template texts the user excluded after reviewing the generated reports (`validate` lists the
                    # template of each problem), e.g. ["甲状腺<LOC>见一<ECHO>结节，内见无回声区，..."]
                    "exclude_texts": [],
                    # wordings the original slot lists split wrongly (e.g. 边界欠清晰 -> 边界<MARGIN>晰, 边界清楚 -> 边界<MARGIN>楚)
                    "extra_phrases": {"MARGIN_PHRASES": ["欠清晰", "不清晰", "尚清晰", "清楚", "欠清楚", "不清楚", "尚清楚"],
                                      "FORM_PHRASES": ["不规整"]}},
    # drop impression sentences with slots other than the TI-RADS category or with numbers left (the generator only
    # fills the TI-RADS category in impressions)
    "impression_bank": {"min_count": 1, "exclude_unfillable": True},
    "impression_clause_bank": {"min_count": 2, "topn": 5000, "max_docs_per_clause": 30},
    "lexicon": {"mode": "auto",            # "auto" (from the corpus), "none" (SMU-HMC wording) or {"slot_values": ..., "render_replacements": ...}
                "sentences": "nodule_bank"},  # wording counted on the sentences the nodule templates come from ("step5": builder 0.1)
    # Corpus vocabulary (vocab.py): phrases next to 边界 / 形态 in nodule descriptions that the slot lists do not contain
    # are assigned to slot values. "auto": proposed by the completeness LLM during the build (phrases seen >= min_count
    # times); "given": a reviewed patch in "patch" ({"margin": {"光整": "清"}, "shape": {...}}, e.g. from `suggest`);
    # "none": off.
    "vocabulary": {"mode": "auto", "min_count": 2},
    # count-aware choice of nodule templates at generation (selection.py): a lobe with several nodules gets a template
    # that states several nodules when the bank has one (written to profile.json; off in configs/smu_hmc.json)
    "selection": {"count_aware": True},
    "sections": "auto",                    # or {"impression": bool}
}


def deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in (update or {}).items():
        if isinstance(value, dict) and value and isinstance(out.get(key), dict):  # an empty dict replaces
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


# Environment variables for the LLM that structures reports for the completeness score (also used by the web import)
LLM_ENV = {"model": "THYRG_TEMPLATE_BUILDER_LLM_MODEL", "base_url": "THYRG_TEMPLATE_BUILDER_LLM_BASE_URL",
           "api_key_env": "THYRG_TEMPLATE_BUILDER_LLM_API_KEY_ENV"}


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """DEFAULT_CONFIG, then the LLM environment variables, then a JSON file (a path or the name of a file in configs/),
    then overrides."""
    config = copy.deepcopy(DEFAULT_CONFIG)
    llm = config["completeness"]["llm"]
    for key, env in LLM_ENV.items():
        if os.environ.get(env, "").strip():
            llm[key] = os.environ[env].strip()
    if path:
        p = Path(path)
        if not p.is_file() and (CONFIG_DIR / f"{path}.json").is_file():
            p = CONFIG_DIR / f"{path}.json"
        with p.open("r", encoding="utf-8") as handle:
            config = deep_merge(config, json.load(handle))
    if overrides:
        config = deep_merge(config, overrides)
    return config


def userdict_path(config: dict[str, Any]) -> Path:
    value = (config.get("tokenizer") or {}).get("userdict") or "default"
    return DEFAULT_USERDICT if value == "default" else Path(value)
