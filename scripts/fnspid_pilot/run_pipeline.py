import argparse
import subprocess
import sys
from pathlib import Path

import config
from utils import ensure_dirs


SCRIPT_DIR = Path(__file__).resolve().parent


def run_step(script: str, args: list[str]) -> None:
    cmd = [sys.executable, str(SCRIPT_DIR / script), *args]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full FNSPID pilot data pipeline.")
    parser.add_argument("--skip-download", action="store_true", help="Assume raw files already exist.")
    parser.add_argument("--skip-baseline", action="store_true", help="Build data but do not run baselines.")
    parser.add_argument("--news-max-rows", type=int, default=None, help="Debug limit for process_news.py.")
    args = parser.parse_args()

    ensure_dirs(config.RAW_DIR, config.INTERIM_DIR, config.PROCESSED_DIR, config.OUTPUT_DIR)
    if not args.skip_download:
        run_step("download_data.py", [])
    run_step("process_prices.py", [])
    news_args = []
    if args.news_max_rows:
        news_args.extend(["--max-rows", str(args.news_max_rows)])
    run_step("process_news.py", news_args)
    run_step("build_dataset.py", [])
    if not args.skip_baseline:
        run_step("run_baselines.py", [])


if __name__ == "__main__":
    main()

