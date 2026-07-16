"""Shared dataset binding for the historical zero-shot entry names."""

from __future__ import annotations

import sys

from experiments.zeroshot.poe_runner import main as portable_main


def run_for_dataset(dataset: str, argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if "--dataset" not in arguments:
        arguments[:0] = ["--dataset", dataset]
    return portable_main(arguments)
