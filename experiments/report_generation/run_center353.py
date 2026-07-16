"""Center353 batch entrypoint replacing historical run_batch_center353.py."""

from .cli import main_for_dataset


if __name__ == "__main__":
    raise SystemExit(main_for_dataset("center353"))
