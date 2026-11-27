"""Unified command line for the ThyroidXAgent experiment release."""

from __future__ import annotations

import sys
from collections.abc import Callable


def _commands() -> dict[str, tuple[str, Callable[[list[str] | None], int]]]:
    from experiments.ablation.evaluate import main as ablation_evaluate
    from experiments.ablation.generate import main as ablation_generate
    from experiments.clinician_validation.analyze import main as clinician_validation
    from experiments.evaluation.clinical_semantic.batch import main as clinical_evaluate
    from experiments.evaluation.clinical_semantic.bootstrap import main as clinical_bootstrap
    from experiments.evaluation.clinical_semantic.paper_tables import main as clinical_paper_tables
    from experiments.evaluation.nlg.bootstrap import main as nlg_bootstrap
    from experiments.evaluation.nlg.evaluator import main as nlg_evaluate
    from experiments.evaluation.nlg.paper_tables import main as nlg_paper_tables
    from experiments.report_generation.from_structured_evidence import main as reports_from_evidence
    from experiments.report_generation.cli import main_static as static_controller
    from experiments.template_exchange.generate import main as template_exchange_generate
    from experiments.template_exchange.paper_table import main as template_exchange_table
    from experiments.verify import main as verify
    from experiments.zeroshot.poe import main as zeroshot_poe

    return {
        "verify": ("verify public release assets", verify),
        "generate-reports": (
            "generate final reports from structured diagnostic evidence",
            reports_from_evidence,
        ),
        "static-controller": ("run the static rule-controller baseline", static_controller),
        "zeroshot-poe": ("run Poe/OpenAI-compatible zero-shot baselines", zeroshot_poe),
        "evaluate-nlg": ("compute BLEU/METEOR/ROUGE-L and bootstrap CI", nlg_evaluate),
        "bootstrap-nlg": ("bootstrap the mean of existing per-case NLG scores (not the corpus method of the paper)", nlg_bootstrap),
        "paper-nlg-tables": ("reproduce the lexical metrics of Supplementary Tables S14, S16 and S17", nlg_paper_tables),
        "evaluate-clinical": ("run fresh LLM-assisted ThyClin extraction and scoring", clinical_evaluate),
        "bootstrap-clinical": ("bootstrap existing or newly generated ThyClin rows", clinical_bootstrap),
        "paper-clinical-tables": ("reproduce the clinical semantic metrics of Supplementary Tables S15 and S16", clinical_paper_tables),
        "ablation-generate": ("generate cumulative tool-ablation reports", ablation_generate),
        "ablation-evaluate": ("evaluate cumulative tool-ablation reports", ablation_evaluate),
        "template-exchange-generate": ("generate reports after exchanging the SMU-HMC and KMVE templates", template_exchange_generate),
        "paper-template-exchange": ("reproduce the template-exchange results of Supplementary Table S19", template_exchange_table),
        "paper-clinician-validation": ("reproduce the validation of ThyClinScore against clinician ratings (Supplementary Table S18)", clinician_validation),
    }


def _print_help() -> None:
    print("Usage: python -m experiments.cli <command> [options]\n")
    print("Commands:")
    for name, (description, _) in _commands().items():
        print(f"  {name:<20} {description}")
    print("\nDataset-specific report-generation entrypoints are under experiments.report_generation.*")


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments[0] in {"-h", "--help", "help"}:
        _print_help()
        return 0
    command = arguments.pop(0)
    commands = _commands()
    if command not in commands:
        print(f"unknown command: {command}\n")
        _print_help()
        return 2
    return commands[command][1](arguments)


if __name__ == "__main__":
    raise SystemExit(main())
