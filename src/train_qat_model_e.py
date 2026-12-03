"""Fine-tune Model E with the frozen W8A8 scales from a training-calibrated PTQ report."""
import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tensorflow as tf

from .common import load_config, run_cli, save_json, setup_runtime
from .dataset import discover_pairs, make_dataset, pair_size, read_crop
from .evaluate_w8a8 import CONV_NAMES, W8A8ModelE, quantization_plan, sha256_file
from .export_model_e import load_model_e


@tf.custom_gradient
def round_ste(x):
    magnitude = tf.abs(x)
    whole = tf.floor(magnitude)
    rounded = tf.sign(x) * (whole + tf.cast(magnitude - whole >= 0.5, x.dtype))
    return rounded, lambda dy: dy


def fake_quant(x, frac, low, high):
    scale = tf.constant(np.exp2(np.asarray(frac, dtype=np.float64)), dtype=x.dtype)
    codes = tf.clip_by_value(round_ste(x * scale), low, high)
    return codes / scale


@tf.custom_gradient
def rgb8_ste(x):
    # The deployment pixel conversion is in the forward pass. Backpropagate
    # the MSE through the residual even when the final pixel is saturated.
    pixels = round_ste(tf.clip_by_value(x, 0.0, 1.0) * 255.0) / 255.0
    return pixels, lambda dy: dy


class QuantizedInput(tf.keras.layers.Layer):
    def __init__(self, frac, **kwargs):
        super().__init__(**kwargs)
        self.frac = frac

    def call(self, x):
        spatial = tf.shape(x)[1:3]
        tf.debugging.assert_positive(spatial, message="Empty Model E input")
        tf.debugging.assert_equal(spatial % 4, 0, message="Model E H/W must be divisible by 4")
        return fake_quant(x, self.frac, 0, 255)


class QuantizedAdd(tf.keras.layers.Layer):
    def __init__(self, frac=None, **kwargs):
        super().__init__(**kwargs)
        self.frac = frac

    def call(self, inputs):
        # Both operands are already exact dyadic values. Adding in float64 is
        # equivalent to left-aligning integer codes at max(fa, fb), even for
        # very different scales. Round once, after the sum.
        a, b = inputs
        tf.debugging.assert_equal(tf.shape(a), tf.shape(b), message="Model E add shape mismatch")
        total = tf.cast(a, tf.float64) + tf.cast(b, tf.float64)
        if self.frac is None:
            result = rgb8_ste(total)
        else:
            result = fake_quant(total, self.frac, 0, 255)
        return tf.cast(result, tf.float32)


class QuantizedConv(tf.keras.layers.Conv2D):
    def __init__(self, *, scale_record, **kwargs):
        super().__init__(**kwargs)
        self.weight_frac = scale_record["weight_frac"]
        self.bias_frac = scale_record["bias_frac"]
        self.output_frac = scale_record["output_frac"]
        self.relu = self.activation == tf.keras.activations.relu

    def call(self, x):
        # All products use one power-of-two unit per output channel. Keep
        # sums within FP32's exact integer range for the fake accumulator.
        # This also guarantees the deployment INT32 accumulator cannot wrap.
        bias_scale = tf.constant(np.exp2(self.bias_frac), dtype=tf.float32)
        worst_products = 255 * 127 * math.prod(self.kernel.shape[:3])
        b_codes = round_ste(tf.cast(self.bias, tf.float32) * bias_scale)
        tf.debugging.assert_less_equal(
            tf.abs(b_codes), float(2**24 - worst_products),
            message=f"{self.name}: bias exceeds exact fake accumulator range",
        )
        w = fake_quant(tf.cast(self.kernel, tf.float32), self.weight_frac, -127, 127)
        acc = self.convolution_op(x, w)
        acc = tf.nn.bias_add(acc, b_codes / bias_scale)
        if self.relu:
            acc = tf.nn.relu(acc)
        return fake_quant(acc, self.output_frac, 0 if self.relu else -128,
                          255 if self.relu else 127)


def build_qat_model(source, metadata):
    fracs, _ = quantization_plan(metadata)
    # TensorFloat-32 would round off low bits of the fake accumulator on GPUs.
    tf.config.experimental.enable_tensor_float_32_execution(False)

    input_quantizer = QuantizedInput(fracs["input"], name="qat_input")

    def clone_layer(layer):
        if layer.name in CONV_NAMES:
            row = metadata["layers"][CONV_NAMES.index(layer.name)]
            return QuantizedConv(scale_record=row, **layer.get_config())
        if layer.name in ("e_skip_half", "e_skip_full", "e_residual_add"):
            return QuantizedAdd(fracs.get(layer.name), name=layer.name)
        return layer.__class__.from_config(layer.get_config())

    def call_layer(layer, inputs):
        if layer.name == CONV_NAMES[0]:
            inputs = input_quantizer(inputs)
        elif layer.name == "e_residual_add":
            inputs = [input_quantizer(inputs[0]), inputs[1]]
        return layer(inputs)

    qat = tf.keras.models.clone_model(source, clone_function=clone_layer, call_function=call_layer)
    for name in CONV_NAMES:
        qat.get_layer(name).set_weights(source.get_layer(name).get_weights())
    return qat


def check_integer_parity(qat, engine, image):
    expected = engine.predict(image).astype(np.float32)
    actual = qat(image[None], training=False).numpy()[0]
    np.testing.assert_array_equal(actual, expected)


def train(args):
    cfg = load_config(args.config)
    data = cfg["data"]
    batch_size = cfg["training"]["batch_size"]
    if (cfg["model"]["architecture"] != "two_skip_cae" or data.get("split")
            or data["expected_pairs"] != 320 or data["patch_size"] != 128):
        raise ValueError("QAT requires the Model E config for 320 training pairs and 128×128 patches")
    if args.epochs < 1 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("Epochs and learning rate must be positive")

    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Run directory already exists: {output}")
    metadata = json.loads(Path(args.ptq_summary).read_text(encoding="utf-8"))["quantization"]
    source_hash = sha256_file(args.model)
    if metadata["checkpoint_sha256"] != source_hash:
        raise ValueError("PTQ scales were calibrated for a different FP32 checkpoint")
    source = load_model_e(args.model)
    runtime = setup_runtime(cfg["seed"])
    qat = build_qat_model(source, metadata)

    pairs = discover_pairs(args.data, data["expected_pairs"])
    dataset = make_dataset(
        args.data, pairs, data["patch_size"], batch_size,
        training=True, seed=cfg["seed"], patches_per_image=data["patches_per_image"],
        memory_budget_mb=data["memory_budget_mb"],
    )
    patch_size = data["patch_size"]
    width, height = pair_size(args.data, pairs[0])
    left, top = (width - patch_size) // 2, (height - patch_size) // 2
    check_image, _ = read_crop(
        args.data, pairs[0], (left, top, left + patch_size, top + patch_size),
        data["memory_budget_mb"],
    )
    initial_engine = W8A8ModelE.from_qat_checkpoint(source, source_hash, metadata)
    check_integer_parity(qat, initial_engine, check_image)

    qat.compile(optimizer=tf.keras.optimizers.Adam(args.learning_rate), loss="mse", jit_compile=False)
    history = qat.fit(dataset, epochs=args.epochs, verbose=2, shuffle=False)
    if len(history.history["loss"]) != args.epochs or not np.isfinite(history.history["loss"]).all():
        raise ValueError("QAT did not complete all requested epochs with finite loss")

    # Save latent FP32 kernels in the original, portable Model E graph. The
    # companion quantization plan is required to reproduce the trained forward.
    for name in CONV_NAMES:
        source.get_layer(name).set_weights(qat.get_layer(name).get_weights())

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".qat-run-", dir=output.parent) as tmp:
        staging = Path(tmp) / "run"
        staging.mkdir()
        checkpoint = staging / "final.keras"
        source.save(checkpoint)
        engine = W8A8ModelE.from_qat_checkpoint(source, sha256_file(checkpoint), metadata)
        check_integer_parity(qat, engine, check_image)
        save_json(staging / "summary.json", {
            "source_checkpoint_sha256": source_hash,
            "scale_source_sha256": sha256_file(args.ptq_summary),
            "checkpoint": checkpoint.name,
            "checkpoint_selection": "last epoch",
            "training_pairs": len(pairs),
            "patch_size": data["patch_size"],
            "patches_per_image": data["patches_per_image"],
            "batch_size": batch_size,
            "seed": cfg["seed"],
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "optimizer": "Adam",
            "loss": "mse",
            "final_training_loss": history.history["loss"][-1],
            "runtime": runtime,
            "integer_parity_training_crops": 1,
            "integer_parity_checks": ["before_training", "after_training"],
            "quantization": engine.metadata(),
        })
        staging.rename(output)
    return output


def export_integer(model_path, summary_path, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Export directory already exists: {output}")
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    metadata = summary["quantization"]
    digest = sha256_file(model_path)
    if digest != metadata["checkpoint_sha256"]:
        raise ValueError("QAT checkpoint and quantization metadata mismatch")
    source = load_model_e(model_path)
    engine = W8A8ModelE.from_qat_checkpoint(source, digest, metadata)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".qat-export-", dir=output.parent) as tmp:
        staging = Path(tmp) / "export"
        staging.mkdir()
        engine.export_mem(staging, source_checkpoint_hash=summary.get("source_checkpoint_sha256", digest))
        loaded = W8A8ModelE.from_export(staging)
        image = np.random.default_rng(42).integers(0, 256, (8, 12, 3)).astype(np.float32) / 255
        check_integer_parity(build_qat_model(source, metadata), loaded, image)
        staging.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train", help="Fine-tune from the original FP32 checkpoint")
    fit.add_argument("--model", required=True, help="FP32 final.keras used for PTQ")
    fit.add_argument("--data", required=True, help="Extracted SIDD Medium sRGB training Data folder")
    fit.add_argument("--config", default="configs/model_e_320pairs.yaml")
    fit.add_argument("--ptq-summary", default="exports/model_e_w8a8/summary.json")
    fit.add_argument("--output", required=True)
    fit.add_argument("--epochs", type=int, default=20)
    fit.add_argument("--learning-rate", type=float, default=1e-5)

    export = commands.add_parser("export", help="Pack a checkpoint with its recorded W8A8 scales")
    export.add_argument("--model", required=True, help="QAT final.keras or original FP32 checkpoint for PTQ")
    export.add_argument("--summary", required=True, help="Matching QAT or PTQ summary.json")
    export.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "train":
        print("Saved QAT run:", train(args))
    else:
        print("Saved integer export:", export_integer(args.model, args.summary, args.output))


if __name__ == "__main__":
    run_cli(main)
