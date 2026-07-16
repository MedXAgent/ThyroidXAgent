"""Run the finalized Poe model matrix on ZJH-TS/Center353."""

from experiments.zeroshot.poe._wrapper import run_for_dataset


def main(argv: list[str] | None = None) -> int:
    return run_for_dataset("center353", argv)


if __name__ == "__main__":
    raise SystemExit(main())
