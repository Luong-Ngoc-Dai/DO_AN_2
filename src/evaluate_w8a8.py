import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import tensorflow as tf

from src.evaluate_quantized_model_e import (
    read_mat,
    normalize,
    rgb8_metric_pixels,
)

from src.common import save_json
from src.metrics import image_metrics
from src.model_d import FILTERS

CONV_NAMES = tuple(f"e_conv_{i}" for i in range(1, 8))
CONV_INPUTS = (
    "input", "e_conv_1", "e_conv_2", "e_conv_3",
    "e_skip_half", "e_conv_5", "e_skip_full",
)
ACTIVATION_NAMES = {"input", "e_skip_half", "e_skip_full", *CONV_NAMES}
INT32_MAX = np.iinfo(np.int32).max


def quantization_plan(metadata):
    """Read and cross-check the scale and shift contract of a W8A8 export."""
    for name, bits in (("weight", 8), ("activation", 8), ("bias", 32), ("accumulator", 32)):
        if metadata[f"{name}_bits"] != bits:
            raise ValueError(f"Unexpected W8A8 {name} bit width")

    fracs = metadata["activation_fractional_bits"]
    if fracs.keys() != ACTIVATION_NAMES or any(
        type(frac) is not int or not -8 <= frac <= 20 for frac in fracs.values()
    ):
        raise ValueError("Invalid activation fractional bits")

    rows = metadata["layers"]
    if len(rows) != len(CONV_NAMES):
        raise ValueError("Expected seven convolution scale records")

    weight_fracs = []
    for i, (row, cin, cout) in enumerate(zip(rows, (3, *FILTERS[:-1]), FILTERS)):
        wf = row["weight_frac"]
        af = fracs[CONV_INPUTS[i]]
        of = fracs[CONV_NAMES[i]]
        if (row["layer"] != i + 1 or row["weight_shape"] != [3, 3, cin, cout]
                or len(wf) != cout or any(type(f) is not int or not -8 <= f <= 20 for f in wf)
                or row["input_frac"] != af or row["output_frac"] != of
                or row["bias_frac"] != [f + af for f in wf]
                or row["shift"] != [f + af - of for f in wf]):
            raise ValueError(f"Invalid scale or shape metadata in {CONV_NAMES[i]}")
        # The integer requantizer also supports left shifts. Limit their size
        # so they fit even for the full INT32 accumulator domain.
        if any(not -31 <= shift <= 62 for shift in row["shift"]):
            raise ValueError(f"Unsupported requantization shift in {CONV_NAMES[i]}")
        weight_fracs.append(np.asarray(wf, dtype=np.int32))
    return dict(fracs), weight_fracs


def accumulator_bound(weights, bias):
    return 255 * np.abs(weights.astype(np.int64)).sum(axis=(0, 1, 2)) + np.abs(
        bias.astype(np.int64)
    )


def read_mem(path, bits, count):
    """Read a packed two's-complement export with exactly count words."""
    with path.open(encoding="utf-8") as stream:
        values = [int(line, 16) for line in stream]
    if len(values) != count or any(not 0 <= value < (1 << bits) for value in values):
        raise ValueError(f"Invalid {bits}-bit payload: {path}")
    words = np.asarray(values, dtype=f"uint{bits}")
    return words.view(f"int{bits}")


def round_nearest(x):
    return np.sign(x) * np.floor(
        np.abs(x) + 0.5
    )


def choose_frac(max_value, qmax):
    if max_value <= 0:
        return 7

    frac = int(
        np.floor(np.log2(qmax / max_value))
    )

    return max(-8, min(20, frac))


def shift_round(x, shift):
    x = np.asarray(x, dtype=np.int64)

    shift = int(shift)

    if shift == 0:
        return x

    if shift < 0:
        return x << (-shift)

    half = 1 << (shift - 1)

    return np.sign(x) * (
        (np.abs(x) + half) >> shift
    )


def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def write_mem(path, values, bits):
    mask = (1 << bits) - 1
    digits = bits // 4

    with open(path, "w", encoding="utf-8") as f:
        for value in values:
            f.write(
                f"{int(value) & mask:0{digits}X}\n"
            )


class W8A8ModelE:

    def __init__(self, model_path, fp32_dir):
        self.model_path = Path(model_path)
        self.fp32_dir = Path(fp32_dir)

        self.model = tf.keras.models.load_model(
            model_path,
            compile=False
        )

        if self.model.count_params() != 40195:
            raise ValueError(
                "Unexpected Model E parameter count"
            )

        source_manifest = json.loads(
            (self.fp32_dir / "manifest.json")
            .read_text(encoding="utf-8")
        )

        self.checkpoint_hash = sha256_file(
            self.model_path
        )

        if (
            source_manifest["checkpoint_sha256"]
            != self.checkpoint_hash
        ):
            raise ValueError(
                "FP32 export and checkpoint mismatch"
            )

        self.names = [
            "e_conv_1",
            "e_conv_2",
            "e_conv_3",
            "e_conv_4",
            "e_skip_half",
            "e_conv_5",
            "e_conv_6",
            "e_skip_full",
            "e_conv_7",
        ]

        self.probe = tf.keras.Model(
            self.model.inputs,
            [
                self.model.get_layer(name).output
                for name in self.names
            ]
        )

        self.fracs = {"input": 7}
        self.layers = []
        self.stats = {}
        self.calibration_max = {}

    @classmethod
    def from_export(cls, output_dir):
        """Run the exported integer tensors directly, without Keras or calibration."""
        path = Path(output_dir)
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        fracs, weight_fracs = quantization_plan(manifest)
        if (manifest["kernel_layout"], manifest["flatten_order"], manifest["offset_unit"],
                manifest["rounding"]) != ("HWIO", "C", "words", "nearest_ties_away_from_zero"):
            raise ValueError("Unsupported integer export layout or rounding")

        rows = manifest["layers"]
        weights = read_mem(path / "weights.mem", 8, sum(np.prod(row["weight_shape"]) for row in rows))
        biases = read_mem(path / "bias.mem", 32, sum(FILTERS))
        engine = cls.__new__(cls)
        engine.fracs = fracs
        engine.stats = {}
        engine.calibration_max = manifest.get("calibration_max", {})
        engine.checkpoint_hash = manifest["checkpoint_sha256"]
        engine.source_checkpoint_hash = manifest.get("source_checkpoint_sha256", engine.checkpoint_hash)
        engine.layers = []
        w_offset = b_offset = 0
        for row, wf, cout in zip(rows, weight_fracs, FILTERS):
            if row["weight_offset"] != w_offset or row["bias_offset"] != b_offset:
                raise ValueError("Unexpected packed tensor offset")
            next_w = w_offset + int(np.prod(row["weight_shape"]))
            next_b = b_offset + cout
            w = weights[w_offset:next_w].reshape(row["weight_shape"])
            b = biases[b_offset:next_b]
            bound = int(accumulator_bound(w, b).max())
            if bound > INT32_MAX:
                raise OverflowError("INT32 accumulator unsafe in integer export")
            engine.layers.append({
                **row, "weights": w, "bias": b, "weight_frac": wf,
                "bias_frac": np.asarray(row["bias_frac"]),
                "shift": np.asarray(row["shift"]), "accumulator_bound": bound,
            })
            w_offset, b_offset = next_w, next_b
        return engine

    @classmethod
    def from_qat_checkpoint(cls, model, checkpoint_hash, metadata):
        engine = cls.__new__(cls)
        engine.fracs, weight_fracs = quantization_plan(metadata)
        engine.stats = {}
        engine.calibration_max = {}
        engine.checkpoint_hash = checkpoint_hash
        engine.quantize_weights(model=model, weight_fracs=weight_fracs)
        return engine

    def calibrate(self, train_dir, count=64):
        train_dir = Path(train_dir)

        files = sorted(
            p for p in train_dir.rglob("*")
            if p.is_file()
            and "NOISY" in p.name.upper()
            and p.suffix.lower() == ".png"
        )

        if len(files) < count:
            raise ValueError(
                f"Only {len(files)} noisy training images found"
            )

        rng = np.random.default_rng(42)

        selected = rng.choice(
            len(files),
            size=count,
            replace=False
        )

        maxima = {
            name: 0.0
            for name in self.names
        }

        print(
            f"Calibration: {count} training patches"
        )

        for step, index in enumerate(selected, 1):
            image = tf.io.decode_png(
                tf.io.read_file(
                    str(files[int(index)])
                ),
                channels=3
            ).numpy()

            h, w, _ = image.shape

            if h < 128 or w < 128:
                raise ValueError(
                    "Calibration image smaller than 128"
                )

            y = int(rng.integers(0, h - 127))
            x = int(rng.integers(0, w - 127))

            patch = image[
                y:y + 128,
                x:x + 128
            ].astype(np.float32) / 255.0

            outputs = self.probe(
                patch[None, ...],
                training=False
            )

            for name, value in zip(
                self.names, outputs
            ):
                value = value.numpy()

                if not np.all(np.isfinite(value)):
                    raise ValueError(
                        f"Invalid activation: {name}"
                    )

                maxima[name] = max(
                    maxima[name],
                    float(np.max(np.abs(value)))
                )

            print(
                f"Calibration [{step}/{count}]",
                flush=True
            )

        self.calibration_max = maxima

        print("\n===== ACTIVATION SCALE =====")

        for name in self.names:
            signed = name == "e_conv_7"

            qmax = 127 if signed else 255

            # Add 5% calibration headroom.
            frac = choose_frac(
                maxima[name] * 1.05,
                qmax
            )

            self.fracs[name] = frac

            print(
                f"{name}: "
                f"max={maxima[name]:.6f}, "
                f"frac={frac}, "
                f"scale={2.0 ** (-frac):.8f}"
            )

    def quantize_weights(self, *, model=None, weight_fracs=None):
        self.layers = []

        print("\n===== WEIGHT QUANTIZATION =====")

        for i, name in enumerate(CONV_NAMES):
            prefix = f"conv_{i + 1:02d}"
            if model is None:
                tensors = [
                    np.load(self.fp32_dir / f"{prefix}_{kind}.npy", allow_pickle=False)
                    for kind in ("kernel", "bias")
                ]
            else:
                tensors = model.get_layer(name).get_weights()
            w, b = (tensor.astype(np.float64) for tensor in tensors)

            if not (
                np.all(np.isfinite(w))
                and np.all(np.isfinite(b))
            ):
                raise ValueError(
                    f"Invalid parameters: {prefix}"
                )

            cout = w.shape[-1]

            wf = weight_fracs[i] if weight_fracs is not None else np.array([
                choose_frac(
                    float(
                        np.max(np.abs(w[..., c]))
                    ),
                    127
                )
                for c in range(cout)
            ], dtype=np.int32)

            wscale = np.exp2(
                wf.astype(np.float64)
            )

            wraw = round_nearest(
                w * wscale
            )

            wq = np.clip(
                wraw, -127, 127
            ).astype(np.int8)

            af = self.fracs[CONV_INPUTS[i]]

            bf = wf + af

            braw = round_nearest(
                b * np.exp2(
                    bf.astype(np.float64)
                )
            )

            if np.any(
                (braw < -2147483648)
                | (braw > 2147483647)
            ):
                raise OverflowError(
                    f"Bias overflow: {prefix}"
                )

            bq = braw.astype(np.int32)

            bound = accumulator_bound(wq, bq)
            if np.any(bound > INT32_MAX):
                raise OverflowError(
                    f"INT32 accumulator unsafe: {prefix}"
                )

            of = self.fracs[f"e_conv_{i + 1}"]

            w_restored = (
                wq.astype(np.float64)
                / wscale
            )

            mae = float(
                np.mean(np.abs(w - w_restored))
            )

            clipped = int(np.count_nonzero(
                (wraw < -127)
                | (wraw > 127)
            ))

            self.layers.append({
                "weights": wq,
                "bias": bq,
                "weight_frac": wf,
                "bias_frac": bf,
                "input_frac": af,
                "output_frac": of,
                "shift": bf - of,
                "weight_mae": mae,
                "weight_clipped": clipped,
                "accumulator_bound": int(
                    np.max(bound)
                ),
            })

            print(
                f"{prefix}: "
                f"W MAE={mae:.8f}, "
                f"clipped={clipped}, "
                f"W frac={wf.min()}..{wf.max()}, "
                f"A frac={af}->{of}"
            )

    def saturate(self, x, name, signed=False):
        qmin = -128 if signed else 0
        qmax = 127 if signed else 255

        clipped = int(np.count_nonzero(
            (x < qmin) | (x > qmax)
        ))

        if name not in self.stats:
            self.stats[name] = {
                "clipped": 0,
                "total": 0
            }

        self.stats[name]["clipped"] += clipped
        self.stats[name]["total"] += int(x.size)

        return np.clip(
            x, qmin, qmax
        ).astype(np.int32)

    def conv(self, x, index, stride=1):
        layer = self.layers[index]

        w = layer["weights"].astype(np.int32)
        b = layer["bias"]

        h, width, cin = x.shape
        kh, kw, wcin, cout = w.shape

        if cin != wcin:
            raise ValueError("Channel mismatch")

        oh = (h + stride - 1) // stride
        ow = (width + stride - 1) // stride

        ph = max(
            (oh - 1) * stride + kh - h, 0
        )

        pw = max(
            (ow - 1) * stride + kw - width, 0
        )

        padded = np.pad(
            x.astype(np.int32),
            (
                (ph // 2, ph - ph // 2),
                (pw // 2, pw - pw // 2),
                (0, 0)
            )
        )

        acc = np.zeros(
            (oh, ow, cout),
            dtype=np.int32
        )

        for ky in range(kh):
            for kx in range(kw):
                patch = padded[
                    ky:ky + oh * stride:stride,
                    kx:kx + ow * stride:stride,
                    :
                ]

                acc += patch @ w[ky, kx]

        acc += b

        output = np.empty(
            acc.shape,
            dtype=np.int64
        )

        for c in range(cout):
            output[..., c] = shift_round(
                acc[..., c],
                layer["shift"][c]
            )

        signed = index == 6

        if not signed:
            output = np.maximum(output, 0)

        return self.saturate(
            output,
            f"e_conv_{index + 1}",
            signed=signed
        )

    def upsample(self, x):
        return np.repeat(
            np.repeat(x, 2, axis=0),
            2,
            axis=1
        )

    def add_aligned(self, a, aname, b, bname):
        fa = self.fracs[aname]
        fb = self.fracs[bname]

        common = max(fa, fb)

        a = a.astype(np.int64) << (common - fa)
        b = b.astype(np.int64) << (common - fb)

        return a + b, common

    def skip_add(
        self, a, aname, b, bname, outname
    ):
        if a.shape != b.shape:
            raise ValueError("Skip shape mismatch")

        total, common = self.add_aligned(
            a, aname, b, bname
        )

        result = shift_round(
            total,
            common - self.fracs[outname]
        )

        return self.saturate(
            result, outname
        )

    def predict(self, image):
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError("Expected RGB image")

        if image.shape[0] % 4 or image.shape[1] % 4:
            raise ValueError("Invalid image dimensions")

        scale = 2 ** self.fracs["input"]

        x = self.saturate(
            round_nearest(image * scale),
            "input"
        )

        c1 = self.conv(x, 0)
        c2 = self.conv(c1, 1, stride=2)
        c3 = self.conv(c2, 2, stride=2)

        u1 = self.upsample(c3)

        c4 = self.conv(u1, 3)

        s1 = self.skip_add(
            c4, "e_conv_4",
            c2, "e_conv_2",
            "e_skip_half"
        )

        c5 = self.conv(s1, 4)

        u2 = self.upsample(c5)

        c6 = self.conv(u2, 5)

        s2 = self.skip_add(
            c6, "e_conv_6",
            c1, "e_conv_1",
            "e_skip_full"
        )

        c7 = self.conv(s2, 6)

        # Global residual with aligned scales.
        output, frac = self.add_aligned(
            x, "input",
            c7, "e_conv_7"
        )

        output = shift_round(
            output * 255,
            frac
        )

        # Final RGB output: unsigned 8-bit.
        output = np.clip(
            output, 0, 255
        ).astype(np.uint8)

        return output.astype(np.float64) / 255.0

    def metadata(self):
        return {
            "checkpoint_sha256": self.checkpoint_hash,
            "weight_bits": 8,
            "activation_bits": 8,
            "bias_bits": 32,
            "accumulator_bits": 32,
            "activation_fractional_bits": self.fracs,
            "calibration_max": self.calibration_max,
            "layers": [
                {
                    "layer": i + 1,
                    "weight_shape": list(
                        layer["weights"].shape
                    ),
                    "weight_frac": (
                        layer["weight_frac"].tolist()
                    ),
                    "bias_frac": (
                        layer["bias_frac"].tolist()
                    ),
                    "input_frac": layer["input_frac"],
                    "output_frac": layer["output_frac"],
                    "shift": layer["shift"].tolist(),
                    "weight_mae": layer["weight_mae"],
                    "weight_clipped": (
                        layer["weight_clipped"]
                    ),
                    "accumulator_bound": (
                        layer["accumulator_bound"]
                    ),
                }
                for i, layer in enumerate(self.layers)
            ]
        }

    def clipping_report(self):
        return {
            name: {**row, "percentage": 100 * row["clipped"] / row["total"] if row["total"] else 0.0}
            for name, row in self.stats.items()
        }

    def export_mem(self, output_dir, *, source_checkpoint_hash=None):
        output_dir = Path(output_dir)

        weights = []
        biases = []

        manifest = self.metadata()
        if source_checkpoint_hash is not None:
            manifest["source_checkpoint_sha256"] = source_checkpoint_hash

        for i, layer in enumerate(self.layers):
            w = layer["weights"].flatten(order="C")
            b = layer["bias"].flatten(order="C")

            manifest["layers"][i][
                "weight_offset"
            ] = len(weights)

            manifest["layers"][i][
                "bias_offset"
            ] = len(biases)

            weights.extend(w.tolist())
            biases.extend(b.tolist())

        write_mem(
            output_dir / "weights.mem",
            weights,
            8
        )

        write_mem(
            output_dir / "bias.mem",
            biases,
            32
        )

        manifest["kernel_layout"] = "HWIO"
        manifest["flatten_order"] = "C"
        manifest["offset_unit"] = "words"

        manifest["rounding"] = (
            "nearest_ties_away_from_zero"
        )

        (output_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8"
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model")
    parser.add_argument("--train-data")
    parser.add_argument("--integer-export", help="Evaluate a packed W8A8 export without calibration")
    parser.add_argument("--data", required=True)

    parser.add_argument(
        "--fp32",
        default="exports/model_e_fp32"
    )

    parser.add_argument(
        "--output",
        default="exports/model_e_w8a8"
    )

    parser.add_argument(
        "--calibration-patches",
        type=int,
        default=64
    )

    parser.add_argument(
        "--export-mem",
        action="store_true"
    )

    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        parser.error("Output directory already exists; choose a new directory")

    if args.integer_export:
        if args.model or args.train_data or args.export_mem:
            parser.error("--integer-export already contains weights and scales")
        engine = W8A8ModelE.from_export(args.integer_export)
    else:
        if not args.model or not args.train_data or args.calibration_patches <= 0:
            parser.error("PTQ requires --model, --train-data and a positive calibration count")
        engine = W8A8ModelE(args.model, args.fp32)
        engine.calibrate(args.train_data, args.calibration_patches)
        engine.quantize_weights()

    print("\nLoading SIDD Validation...")

    data = Path(args.data)

    noisy = read_mat(
        data / "ValidationNoisyBlocksSrgb.mat",
        "ValidationNoisyBlocksSrgb"
    )

    gt = read_mat(
        data / "ValidationGtBlocksSrgb.mat",
        "ValidationGtBlocksSrgb"
    )

    if len(noisy) != 1280 or len(gt) != 1280:
        raise ValueError(
            "Expected exactly 1280 SIDD blocks"
        )

    results = []
    start = perf_counter()

    for i in range(1280):
        x = normalize(noisy[i])
        y = rgb8_metric_pixels(normalize(gt[i]))

        prediction = engine.predict(x)

        metrics = image_metrics(
            y, prediction
        )

        results.append(metrics)

        print(
            f"[{i + 1}/1280] "
            f"PSNR={metrics['PSNR']:.4f} | "
            f"SSIM={metrics['SSIM']:.6f} | "
            f"UQI={metrics['UQI']:.6f}",
            flush=True
        )

    summary = {
        key: float(np.mean([
            row[key] for row in results
        ]))
        for key in ("PSNR", "SSIM", "UQI")
    }

    summary["blocks"] = 1280
    summary["output_domain"] = "rgb8_nearest_ties_away_from_zero"
    summary["elapsed_seconds"] = (
        perf_counter() - start
    )

    clipped = sum(
        v["clipped"]
        for v in engine.stats.values()
    )

    total = sum(
        v["total"]
        for v in engine.stats.values()
    )

    summary["activation_clipped"] = clipped

    summary["activation_clipping_percent"] = (
        100.0 * clipped / total
        if total else 0.0
    )

    summary["clipping_per_layer"] = engine.clipping_report()

    summary["quantization"] = engine.metadata()

    print("\n===== W8A8 FINAL RESULTS =====")

    print(f"PSNR: {summary['PSNR']:.4f} dB")
    print(f"SSIM: {summary['SSIM']:.6f}")
    print(f"UQI : {summary['UQI']:.6f}")

    print(
        "Activation clipping: "
        f"{summary['activation_clipping_percent']:.8f}%"
    )

    output.mkdir(parents=True, exist_ok=False)

    save_json(output / "summary.json", summary)

    if args.export_mem:
        engine.export_mem(output)

    print("\nSaved results:", output)


if __name__ == "__main__":
    main()