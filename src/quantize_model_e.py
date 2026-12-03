import argparse
import json
from pathlib import Path

import numpy as np


FORMATS = {
    "q8_8": 8,
    "q4_12": 12,
    "q2_14": 14,
}


def quantize(array, frac_bits, bits):
    array = array.astype(np.float64)

    if not np.all(np.isfinite(array)):
        raise ValueError("NaN or Inf detected")

    scale = 2 ** frac_bits

    # Round to nearest, ties away from zero
    scaled = array * scale
    rounded = np.sign(scaled) * np.floor(
        np.abs(scaled) + 0.5
    )

    qmin = -(2 ** (bits - 1))
    qmax = 2 ** (bits - 1) - 1

    clipped_count = int(
        np.count_nonzero(
            (rounded < qmin) | (rounded > qmax)
        )
    )

    quantized = np.clip(
        rounded, qmin, qmax
    ).astype(np.int64)

    restored = quantized / scale
    error = array - restored

    stats = {
        "shape": list(array.shape),
        "bits": bits,
        "fractional_bits": frac_bits,
        "scale": scale,
        "min": float(array.min()),
        "max": float(array.max()),
        "mean": float(array.mean()),
        "std": float(array.std()),
        "clipped_count": clipped_count,
        "mae": float(np.mean(np.abs(error))),
        "max_abs_error": float(np.max(np.abs(error))),
        "mse": float(np.mean(error ** 2)),
    }

    return quantized, stats


def write_mem(path, array, bits):
    mask = (1 << bits) - 1
    digits = (bits + 3) // 4

    with path.open("w", encoding="utf-8") as file:
        for value in array.flatten(order="C"):
            hex_value = int(value) & mask
            file.write(f"{hex_value:0{digits}X}\n")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="exports/model_e_fp32"
    )

    parser.add_argument(
        "--output",
        default="exports/model_e_fixed"
    )

    args = parser.parse_args()

    source = Path(args.input)
    destination = Path(args.output)

    if not source.exists():
        raise FileNotFoundError(
            f"FP32 export directory not found: {source}"
        )

    if destination.exists():
        raise FileExistsError(
            f"Output directory already exists: {destination}"
        )

    source_manifest = json.loads(
        (source / "manifest.json").read_text(
            encoding="utf-8"
        )
    )

    for name, frac_bits in FORMATS.items():
        output = destination / name
        output.mkdir(parents=True, exist_ok=False)

        manifest = {
            "format": name,
            "checkpoint_sha256": source_manifest.get(
                "checkpoint_sha256"
            ),
            "weight_bits": 16,
            "activation_bits_assumed": 16,
            "weight_fractional_bits": frac_bits,
            "activation_fractional_bits_assumed": frac_bits,
            "bias_bits": 32,
            "bias_fractional_bits": 2 * frac_bits,
            "rounding": "nearest_ties_away_from_zero",
            "saturation": True,
            "kernel_layout": "HWIO",
            "flatten_order": "C",
            "layers": [],
        }

        print(f"\n===== {name.upper()} =====")

        for i in range(1, 8):
            prefix = f"conv_{i:02d}"

            weights = np.load(
                source / f"{prefix}_kernel.npy",
                allow_pickle=False
            )

            bias = np.load(
                source / f"{prefix}_bias.npy",
                allow_pickle=False
            )

            wq, w_stats = quantize(
                weights, frac_bits, 16
            )

            bq, b_stats = quantize(
                bias, 2 * frac_bits, 32
            )

            np.save(
                output / f"{prefix}_weights_int.npy",
                wq.astype(np.int16)
            )

            np.save(
                output / f"{prefix}_bias_int.npy",
                bq.astype(np.int32)
            )

            write_mem(
                output / f"{prefix}_weights.mem",
                wq,
                16
            )

            write_mem(
                output / f"{prefix}_bias.mem",
                bq,
                32
            )

            manifest["layers"].append({
                "layer": prefix,
                "weights_file": f"{prefix}_weights.mem",
                "bias_file": f"{prefix}_bias.mem",
                "weights": w_stats,
                "bias": b_stats,
            })

            print(
                f"{prefix}: "
                f"W MAE={w_stats['mae']:.8f}, "
                f"W clipped={w_stats['clipped_count']}, "
                f"B clipped={b_stats['clipped_count']}"
            )

        (output / "manifest.json").write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8"
        )

    print("\nExport completed:", destination)


if __name__ == "__main__":
    main()