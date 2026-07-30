"""Run the finalized Poe model matrix on SMU-HMC."""

from experiments.zeroshot.poe._wrapper import run_for_dataset


def main(argv: list[str] | None = None) -> int:
    return run_for_dataset("smu_hmc", argv)


if __name__ == "__main__":
    raise SystemExit(main())
