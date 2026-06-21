from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PRICE_FEATURES = (
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "return_1d",
    "volatility_5d",
    "volume_zscore_20d",
)


def parse_args():
    parser = argparse.ArgumentParser(description="Plot one FNSPID time-series input window.")
    parser.add_argument(
        "--input",
        default="experiments/time_series_multimodal_tta/data/fnspid/fnspid_strict_v3_raw.jsonl",
        help="FNSPID JSONL file.",
    )
    parser.add_argument("--sample_id", default=None, help="Sample id such as AAPL_2020-03-25.")
    parser.add_argument("--ticker", default=None, help="Ticker filter used when sample_id is omitted.")
    parser.add_argument("--prediction_date", default=None, help="Prediction date filter used when sample_id is omitted.")
    parser.add_argument("--index", type=int, default=0, help="Fallback row index after filters.")
    parser.add_argument(
        "--output",
        default=None,
        help="Output PNG path. Defaults to artifacts/fnspid_input_plots/<sample_id>.png.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def select_record(rows: list[dict], args) -> dict:
    matches = rows
    if args.sample_id:
        matches = [row for row in matches if row.get("sample_id") == args.sample_id]
    if args.ticker:
        matches = [row for row in matches if row.get("ticker") == args.ticker]
    if args.prediction_date:
        matches = [row for row in matches if row.get("prediction_date") == args.prediction_date]
    if not matches:
        raise SystemExit("No matching sample found.")
    if args.index < 0 or args.index >= len(matches):
        raise SystemExit(f"Index {args.index} is outside {len(matches)} matching samples.")
    return matches[args.index]


def record_matrix(record: dict) -> tuple[list[str], np.ndarray]:
    dates = [row["date"] for row in record["x_price"]]
    matrix = np.asarray(
        [[float(row.get(feature, 0.0) or 0.0) for feature in PRICE_FEATURES] for row in record["x_price"]],
        dtype=np.float64,
    )
    return dates, matrix


def zscore_by_feature(matrix: np.ndarray) -> np.ndarray:
    mean = np.nanmean(matrix, axis=0, keepdims=True)
    std = np.nanstd(matrix, axis=0, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return (matrix - mean) / std


def output_path_for(record: dict, output: str | None) -> Path:
    if output:
        return Path(output)
    sample_id = record.get("sample_id") or f"{record.get('ticker', 'sample')}_{record.get('prediction_date', 'unknown')}"
    return Path("experiments/time_series_multimodal_tta/artifacts/fnspid_input_plots") / f"{sample_id}.png"


def plot_record(record: dict, out_path: Path) -> None:
    dates, matrix = record_matrix(record)
    values = {feature: matrix[:, idx] for idx, feature in enumerate(PRICE_FEATURES)}
    x = np.arange(len(dates))

    fig = plt.figure(figsize=(15, 10), constrained_layout=True)
    grid = fig.add_gridspec(3, 2, height_ratios=[1.0, 0.9, 1.35])

    title = (
        f"{record.get('sample_id')} | ticker={record.get('ticker')} | "
        f"window={record.get('history_window_start')}..{record.get('history_window_end')} | "
        f"label={record.get('label_text', record.get('label'))}"
    )
    fig.suptitle(title, fontsize=14)

    ax_price = fig.add_subplot(grid[0, 0])
    ax_price.plot(x, values["open"], label="open", linewidth=1.5)
    ax_price.plot(x, values["high"], label="high", linewidth=1.2, alpha=0.8)
    ax_price.plot(x, values["low"], label="low", linewidth=1.2, alpha=0.8)
    ax_price.plot(x, values["close"], label="close", linewidth=1.8)
    ax_price.plot(x, values["adj_close"], label="adj_close", linewidth=1.8, linestyle="--")
    ax_price.set_title("Price features")
    ax_price.set_ylabel("price")
    ax_price.grid(alpha=0.25)
    ax_price.legend(ncol=3, fontsize=8)

    ax_volume = fig.add_subplot(grid[0, 1])
    ax_volume.bar(x, values["volume"] / 1e6, color="#4c78a8", alpha=0.85)
    ax_volume.set_title("Volume")
    ax_volume.set_ylabel("shares, millions")
    ax_volume.grid(axis="y", alpha=0.25)

    ax_return = fig.add_subplot(grid[1, 0])
    ax_return.axhline(0.0, color="black", linewidth=0.8, alpha=0.4)
    ax_return.plot(x, values["return_1d"], label="return_1d", color="#f58518", linewidth=1.8)
    ax_return.plot(x, values["volatility_5d"], label="volatility_5d", color="#54a24b", linewidth=1.8)
    ax_return.set_title("Return and volatility")
    ax_return.set_ylabel("ratio")
    ax_return.grid(alpha=0.25)
    ax_return.legend(fontsize=8)

    ax_zvol = fig.add_subplot(grid[1, 1])
    ax_zvol.axhline(0.0, color="black", linewidth=0.8, alpha=0.4)
    ax_zvol.plot(x, values["volume_zscore_20d"], color="#b279a2", linewidth=1.8)
    ax_zvol.set_title("Volume z-score")
    ax_zvol.set_ylabel("z-score")
    ax_zvol.grid(alpha=0.25)

    ax_heat = fig.add_subplot(grid[2, :])
    z_matrix = zscore_by_feature(matrix).T
    im = ax_heat.imshow(z_matrix, aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5)
    ax_heat.set_title("Model input tensor view: x-axis=time, y-axis=numeric feature, color=window z-score")
    ax_heat.set_yticks(np.arange(len(PRICE_FEATURES)))
    ax_heat.set_yticklabels(PRICE_FEATURES)
    ax_heat.set_xticks(x)
    ax_heat.set_xticklabels(dates, rotation=45, ha="right", fontsize=8)
    ax_heat.set_xlabel("market day")
    fig.colorbar(im, ax=ax_heat, label="standardized value")

    for ax in (ax_price, ax_volume, ax_return, ax_zvol):
        ax.set_xticks(x)
        ax.set_xticklabels(dates, rotation=45, ha="right", fontsize=8)
        ax.set_xlabel("market day")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    rows = read_jsonl(Path(args.input))
    record = select_record(rows, args)
    out_path = output_path_for(record, args.output)
    plot_record(record, out_path)
    dates, matrix = record_matrix(record)
    print(
        json.dumps(
            {
                "saved": str(out_path),
                "sample_id": record.get("sample_id"),
                "ticker": record.get("ticker"),
                "prediction_date": record.get("prediction_date"),
                "shape": list(matrix.shape),
                "features": list(PRICE_FEATURES),
                "first_date": dates[0],
                "last_date": dates[-1],
            },
            ensure_ascii=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
