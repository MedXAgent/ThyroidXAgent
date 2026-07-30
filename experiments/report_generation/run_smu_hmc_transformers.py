"""Run SMU-HMC with process-local Transformers GPT-OSS loading."""

from .cli import main_for_transformers_dataset


if __name__ == "__main__":
    raise SystemExit(main_for_transformers_dataset("smu_hmc"))
