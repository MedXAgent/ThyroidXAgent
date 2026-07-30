"""Run report generation on ZJH-TS."""

from .cli import main_for_dataset


if __name__ == "__main__":
    raise SystemExit(main_for_dataset("zjh_ts"))
