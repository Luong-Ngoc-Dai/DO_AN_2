import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import tensorflow as tf

from scipy.io import loadmat

from src.golden_model_e import GoldenModelE
from src.metrics import image_metrics


FORMATS = [
    "q8_8",
    "q4_12",
    "q2_14",
]


def read_mat(path, key):

    try:
        data = loadmat(path)[key]

    except NotImplementedError:
        import h5py

        with h5py.File(path, "r") as f:
            data = np.asarray(f[key]).transpose()

    if data.shape != (40, 32, 256, 256, 3):
        raise ValueError(
            f"Unexpected SIDD shape: {data.shape}"
        )

    return data.reshape(-1, 256, 256, 3)


def normalize(image):

    if image.dtype == np.uint8:
        return image.astype(np.float32) / 255.0

    image = image.astype(np.float32)

    if not np.all(np.isfinite(image)):
        raise ValueError("Invalid image values")

    if image.min() < 0 or image.max() > 1:
        raise ValueError(
            "Unexpected image range"
        )

    return image


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True
    )

    parser.add_argument(
        "--fixed",
        default="exports/model_e_fixed"
    )

    parser.add_argument(
        "--data",
        required=True
    )

    parser.add_argument(
        "--output",
        default="exports/quantization_evaluation"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0
    )

    args = parser.parse_args()

    if args.limit < 0:
        raise ValueError("Limit must be >= 0")

    data_dir = Path(args.data)
    output_dir = Path(args.output)

    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    print("Loading SIDD Validation...")

    noisy = read_mat(
        data_dir / "ValidationNoisyBlocksSrgb.mat",
        "ValidationNoisyBlocksSrgb"
    )

    gt = read_mat(
        data_dir / "ValidationGtBlocksSrgb.mat",
        "ValidationGtBlocksSrgb"
    )

    count = len(noisy)

    if args.limit > 0:
        count = min(count, args.limit)

    print("Total blocks:", count)

    print("Loading FP32 checkpoint...")

    fp32 = tf.keras.models.load_model(
        args.model,
        compile=False
    )

    if fp32.count_params() != 40195:
        raise ValueError(
            "Unexpected Model E parameter count"
        )

    models = {
        name: GoldenModelE(
            Path(args.fixed) / name
        )
        for name in FORMATS
    }

    results = {
        "noisy": [],
        "fp32": [],
        "q8_8": [],
        "q4_12": [],
        "q2_14": [],
    }

    times = {
        name: 0.0
        for name in results
    }

    csv_path = output_dir / "metrics_per_block.csv"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "block",
                "model",
                "PSNR",
                "SSIM",
                "UQI"
            ]
        )

        writer.writeheader()

        for i in range(count):

            x = normalize(noisy[i])
            y = normalize(gt[i])

            predictions = {"noisy": x}

            start = perf_counter()

            pred = fp32(
                x[None, ...],
                training=False
            ).numpy()[0]

            predictions["fp32"] = np.clip(
                pred, 0.0, 1.0
            )

            times["fp32"] += perf_counter() - start

            for name, model in models.items():

                start = perf_counter()

                predictions[name] = model.predict(x)

                times[name] += (
                    perf_counter() - start
                )

            message = []

            for name, prediction in predictions.items():

                metrics = image_metrics(
                    y, prediction
                )

                results[name].append(metrics)

                writer.writerow({
                    "block": i + 1,
                    "model": name,
                    **metrics
                })

                message.append(
                    f"{name}={metrics['PSNR']:.3f}"
                )

            file.flush()

            print(
                f"[{i + 1}/{count}] "
                + " | ".join(message),
                flush=True
            )

    summary = {}

    for name, rows in results.items():

        summary[name] = {
            key: float(np.mean([
                row[key] for row in rows
            ]))
            for key in ("PSNR", "SSIM", "UQI")
        }

        summary[name]["blocks"] = count
        summary[name]["inference_seconds"] = times[name]

        summary[name]["PSNR_drop"] = (
            float(np.mean([
                row["PSNR"]
                for row in results["fp32"]
            ]))
            - summary[name]["PSNR"]
        )

        if name in models:

            report = models[name].clipping_report()

            clipped = sum(
                x["clipped"]
                for x in report.values()
            )

            total = sum(
                x["total"]
                for x in report.values()
            )

            summary[name]["activation_clipped"] = clipped

            summary[name]["activation_clipping_percent"] = (
                100.0 * clipped / total
                if total else 0.0
            )

            summary[name]["clipping_per_layer"] = report

    print("\n========== FINAL RESULTS ==========")

    print(
        f"{'MODEL':<10}"
        f"{'PSNR':>12}"
        f"{'SSIM':>12}"
        f"{'UQI':>12}"
        f"{'DROP':>12}"
    )

    for name, row in summary.items():

        print(
            f"{name:<10}"
            f"{row['PSNR']:>12.4f}"
            f"{row['SSIM']:>12.6f}"
            f"{row['UQI']:>12.6f}"
            f"{row['PSNR_drop']:>12.4f}"
        )

    print("\n========== CLIPPING ==========")

    for name in FORMATS:

        row = summary[name]

        print(
            f"{name}: "
            f"clipped={row['activation_clipped']}, "
            f"percent="
            f"{row['activation_clipping_percent']:.8f}%"
        )

    summary_path = output_dir / "summary.json"

    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\nSaved results:", output_dir)


if __name__ == "__main__":
    main()