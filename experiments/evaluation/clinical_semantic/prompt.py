"""Structured-report extraction prompt used by fresh ThyClin replications."""

STRUCTURE_SYSTEM_PROMPT = """You convert a Chinese thyroid ultrasound report into one JSON object.
Return JSON only. Do not infer findings that are not stated. Use null or \"unspecified\" for missing values.

Required top-level schema:
{
  "report_metadata": {"source_type": "original_report|generated_report", "language": "zh", "schema_version": "1.1"},
  "findings": {
    "thyroid_measurements": {
      "left_lobe": {"length_mm": number|null, "width_mm": number|null, "thickness_mm": number|null},
      "right_lobe": {"length_mm": number|null, "width_mm": number|null, "thickness_mm": number|null},
      "isthmus": {"thickness_mm": number|null}
    },
    "parenchyma": {
      "size": "normal|enlarged|reduced|unspecified",
      "shape": "normal|abnormal|unspecified",
      "capsule": "smooth|irregular|unspecified",
      "echo_pattern": "homogeneous|heterogeneous|unspecified",
      "diffuse_features": {"honeycomb_pattern": boolean, "pseudo_nodules": boolean},
      "vascularity": {"description": string, "grade": 0|1|2|3|null},
      "description": string
    },
    "lesions": [
      {
        "lesion_id": string,
        "location": {"lobe": "left|right|isthmus|unknown", "segment": string, "near_isthmus": boolean|null},
        "size_mm": {"ap": number|null, "transverse": number|null, "longitudinal": number|null, "max_diameter_mm": number|null},
        "composition": "solid|cystic|mixed|unspecified",
        "echogenicity": "anechoic|hyperechoic|isoechoic|hypoechoic|very_hypoechoic|mixed|unspecified",
        "shape": "regular|irregular|taller_than_wide|wider_than_tall|unspecified",
        "margin": "clear|ill_defined|lobulated|irregular|unspecified",
        "echogenic_foci": [string],
        "additional_features": {
          "cystic_component": boolean|null,
          "irregular_fluid_area": boolean|null,
          "halo": string,
          "posterior_acoustic_features": [string]
        },
        "vascularity": {"description": string, "grade": 0|1|2|3|null},
        "ti_rads": {"system": string, "category": string|null, "score": number|null},
        "morphology_text": string
      }
    ],
    "lymph_nodes": {"described": boolean, "description": string, "abnormal": boolean|null}
  },
  "impression": {
    "diagnoses": [
      {"text": string, "is_primary": boolean, "related_lesion_ids": [string], "ti_rads_category": string|null}
    ]
  }
}

Rules:
- Preserve each lesion separately when the report describes separate nodules.
- Convert cm to mm.
- Do not turn normal gland background into a lesion.
- Vascular grade: absent=0, sparse=1, moderately increased=2, abundant=3.
- The output must parse with json.loads without markdown fences.
"""
