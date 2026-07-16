"""Canonical thyroid-ultrasound region ontology used across agent responses."""

from __future__ import annotations

from typing import Iterable


REGION_DEFINITIONS: dict[str, dict[str, str]] = {
    "LL": {
        "label_en": "Lateral-section left lobe",
        "label_zh": "侧切左叶",
        "description_en": "inferior/lateral view of the left thyroid lobe",
        "description_zh": "甲状腺左叶的侧切下视角",
    },
    "LR": {
        "label_en": "Lateral-section right lobe",
        "label_zh": "侧切右叶",
        "description_en": "inferior/lateral view of the right thyroid lobe",
        "description_zh": "甲状腺右叶的侧切下视角",
    },
    "M": {
        "label_en": "Bilateral glands or isthmus",
        "label_zh": "双侧腺体同框或峡部",
        "description_en": "transverse view showing both thyroid lobes in one frame or the isthmus",
        "description_zh": "正切视角下双侧甲状腺腺体同框或峡部可见",
    },
    "ML": {
        "label_en": "Transverse left lobe",
        "label_zh": "正切左叶",
        "description_en": "transverse view of the left thyroid lobe",
        "description_zh": "甲状腺左叶正切视角",
    },
    "MR": {
        "label_en": "Transverse right lobe",
        "label_zh": "正切右叶",
        "description_en": "transverse view of the right thyroid lobe",
        "description_zh": "甲状腺右叶正切视角",
    },
    "NK": {
        "label_en": "Cervical region",
        "label_zh": "颈部区域",
        "description_en": "neck soft-tissue and lymph-node survey view",
        "description_zh": "颈部软组织及淋巴结扫查区域",
    },
}


def region_prompt_guide() -> str:
    """Return the fixed region-code semantics for LLM prompts."""

    return "; ".join(
        f"{code} = {item['label_en']} ({item['description_en']})"
        for code, item in REGION_DEFINITIONS.items()
    )


def region_definitions_for(codes: Iterable[object]) -> dict[str, dict[str, str]]:
    """Return serializable definitions for the requested known codes."""

    normalized = {str(code) for code in codes}
    return {
        code: dict(REGION_DEFINITIONS[code])
        for code in REGION_DEFINITIONS
        if code in normalized
    }


def format_region_codes(codes: Iterable[object], *, language: str = "zh") -> str:
    """Format region codes with human-readable labels."""

    parts: list[str] = []
    for value in codes:
        code = str(value)
        definition = REGION_DEFINITIONS.get(code)
        if not definition:
            parts.append(code)
            continue
        label = definition["label_zh" if language == "zh" else "label_en"]
        parts.append(f"{code}（{label}）" if language == "zh" else f"{code} ({label})")
    return "、".join(parts) if language == "zh" else ", ".join(parts)
