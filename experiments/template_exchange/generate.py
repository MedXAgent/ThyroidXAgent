"""Generate the template-exchange reports from structured diagnostic evidence.

    python -m experiments.cli template-exchange-generate --dataset smu_hmc kmve zjh_ts --output-root OUT \\
        [--evidence-root DIR]   # DIR/<dataset key>/*.json; default: the structured evidence of the configuration

The composition of the reports is described in ``experiments/template_exchange/__init__.py``.
"""

from __future__ import annotations

import argparse
import copy
import re
from pathlib import Path
from typing import Any

from experiments.common.config import ReproductionConfig, load_reproduction_config
from experiments.common.io import ground_truth_of, read_json, report_id_of, write_json
from thyrgagent.report_profiles import ReportProfileRegistry

# a nodule size such as "12×8mm"
SIZE2 = re.compile(r"\d+(?:\.\d+)?\s*[×xX*]\s*\d+(?:\.\d+)?\s*(?:mm|cm)")
# the measurement sentence starts with "甲状腺左（右）叶大小" or gives the isthmus thickness ("叶……大小" alone is not enough:
# a gland description may read "形态大小正常")
MEASURE_LINE = re.compile(r"^(甲状腺)?(左|右)(侧)?叶大小|峡部厚约?\s*\d")


def split_smu_report(report: str) -> tuple[list[str], str]:
    """Findings sentences (one per line in the SMU-HMC format) and the impression."""
    text = report.replace("\r", "")
    findings, _, impression = text.partition("超声提示：")
    lines = [line.strip() for line in findings.replace("超声所见：", "").split("\n") if line.strip()]
    return lines, impression.strip()


def kmve_with_smu_templates(smu_report: str) -> str:
    """KMVE format from a report of the SMU-HMC library: no measurement sentence, no impression, sizes masked."""
    lines, _ = split_smu_report(smu_report)
    if lines and MEASURE_LINE.search(lines[0]):
        lines = lines[1:]
    body = []
    for line in lines:
        line = SIZE2.sub("_2DS_", line)
        body.append(line if line.endswith(("。", "；")) else line + "。")
    return "".join(body)


def with_kmve_templates(original_report: str, kmve_report: str) -> str:
    """SMU-HMC format with the gland and nodule sentences of a KMVE-library report (sizes filled): the measurement
    sentence, the lymph-node sentence and the impression of the original report are kept."""
    lines, impression = split_smu_report(original_report)
    measure = lines[0] if lines and MEASURE_LINE.search(lines[0]) else ""
    lymph_node = lines[-1] if lines and "淋巴结" in lines[-1] else ""
    sentences = [s for s in kmve_report.split("。") if s.strip()][:-1]  # drop the KMVE lymph-node sentence
    kmve_part = "。".join(sentences) + "。"
    findings = "\n".join(x for x in (measure, kmve_part, lymph_node) if x)
    return "超声所见：\n" + findings + "\n\n超声提示：\n" + impression


class ExchangeGenerator:
    def __init__(self) -> None:
        self.registry = ReportProfileRegistry()

    def smu_hmc_report(self, context: dict[str, Any]) -> str:
        return self.registry.generate(copy.deepcopy(context), "default")[0]

    def kmve_report_with_sizes(self, context: dict[str, Any]) -> str:
        # The registry always masks the sizes as in KMVE reports; the KMVE generator fills them with sizes=True.
        _, debug = self.registry.generate(copy.deepcopy(context), "KMVE")
        adapter = self.registry._adapters["KMVE"]
        return adapter.module.generate(copy.deepcopy(debug["facts"]), adapter.template_bank, sizes=True)[0]

    def exchanged(self, context: dict[str, Any], dataset_key: str) -> str:
        if dataset_key == "kmve":
            return kmve_with_smu_templates(self.smu_hmc_report(context))
        return with_kmve_templates(self.smu_hmc_report(context), self.kmve_report_with_sizes(context))


def generate(config: ReproductionConfig, datasets: list[str], output_root: Path, *,
             evidence_root: Path | None = None) -> list[dict[str, Any]]:
    generator = ExchangeGenerator()
    summary = []
    for name in datasets:
        spec = config.dataset(name)
        directory = (evidence_root / spec.key) if evidence_root else config.structured_evidence_dir(spec.key)
        paths = sorted(directory.glob("*.json"), key=lambda path: path.stem)
        if not paths:
            raise FileNotFoundError(f"no structured diagnostic evidence in {directory}")
        rows = []
        for path in paths:
            context = read_json(path)
            report_id = report_id_of(context, path.stem)
            rows.append({"dataset": spec.label, "dataset_key": spec.key, "case_id": report_id, "report_id": report_id,
                         "ground_truth": ground_truth_of(context), "generated_report": generator.exchanged(context, spec.key),
                         "success": True})
        target = output_root / spec.key / f"generated_reports_template_exchange_{spec.key}.json"
        write_json(target, rows)
        summary.append({"dataset": spec.label, "reports": len(rows), "path": str(target)})
        print(f"[{spec.label}] {len(rows)} reports -> {target}", flush=True)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--dataset", nargs="+", default=["smu_hmc", "kmve", "zjh_ts"])
    parser.add_argument("--evidence-root", type=Path, default=None,
                        help="directory with <dataset key>/*.json structured diagnostic evidence")
    parser.add_argument("--output-root", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    generate(load_reproduction_config(args.config), args.dataset, args.output_root.resolve(),
             evidence_root=args.evidence_root.resolve() if args.evidence_root else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
