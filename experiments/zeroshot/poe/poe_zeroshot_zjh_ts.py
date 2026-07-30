"""Run the finalized Poe model matrix on ZJH-TS."""

from experiments.zeroshot.poe._wrapper import run_for_dataset


def main(argv: list[str] | None = None) -> int:
    return run_for_dataset("zjh_ts", argv)


if __name__ == "__main__":
    raise SystemExit(main())
