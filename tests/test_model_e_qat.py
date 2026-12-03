"""Synthetic checks for Model E QAT and deployment. No SIDD data is required."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import tensorflow as tf

from src import evaluate_quantized_model_e, quantize_model_e
from src.evaluate_quantized_model_e import rgb8_metric_pixels
from src.evaluate_w8a8 import W8A8ModelE, quantization_plan, sha256_file, shift_round
from src.export_model_e import export_model_e
from src.model_e import build_two_skip_cae
from src import train_qat_model_e as qat


PTQ_SUMMARY = Path("exports/model_e_w8a8/summary.json")


@pytest.fixture
def source_and_plan():
    tf.keras.utils.set_random_seed(41)
    model = build_two_skip_cae()
    metadata = json.loads(PTQ_SUMMARY.read_text(encoding="utf-8"))["quantization"]
    return model, metadata


def test_rounding_clipping_and_ste():
    x = tf.Variable([-3.0, -1.25, -0.25, 0.25, 1.25, 3.0])
    with tf.GradientTape() as tape:
        y = qat.fake_quant(x, 1, -3, 3)
    np.testing.assert_array_equal(y.numpy(), [-1.5, -1.5, -0.5, 0.5, 1.5, 1.5])
    np.testing.assert_array_equal(tape.gradient(y, x), [0, 1, 1, 1, 1, 0])
    np.testing.assert_array_equal(shift_round([-5, -1, 1, 5], 1), [-3, -1, 1, 3])
    np.testing.assert_array_equal(shift_round([-5, 3], -1), [-10, 6])
    np.testing.assert_array_equal(rgb8_metric_pixels([-1, 0.5, 1.2]), [0, 128 / 255, 1])
    np.testing.assert_array_equal(rgb8_metric_pixels(np.arange(256) / 255), np.arange(256) / 255)
    # 0.5 is an exact RGB8 tie for the final residual sum.
    np.testing.assert_array_equal(qat.rgb8_ste(tf.constant([0.5], tf.float64)), [128 / 255])


def test_integer_parity_and_gradients(source_and_plan):
    source, metadata = source_and_plan
    model = qat.build_qat_model(source, metadata)
    engine = W8A8ModelE.from_qat_checkpoint(source, "synthetic", metadata)
    x = np.random.default_rng(42).integers(0, 256, (12, 20, 3)).astype(np.float32) / 255
    qat.check_integer_parity(model, engine, x)

    # Compare intermediate skip and strided convolution codes as well as RGB8
    # output. This catches padding/alignment errors masked by the final clip.
    fracs, _ = quantization_plan(metadata)
    nodes = ["e_conv_1", "e_conv_2", "e_conv_3", "e_conv_4", "e_skip_half",
             "e_conv_5", "e_conv_6", "e_skip_full", "e_conv_7"]
    probe = tf.keras.Model(model.inputs, [model.get_layer(name).output for name in nodes])
    integer_input = np.floor(x * 128 + 0.5).astype(np.int32)
    c1 = engine.conv(integer_input, 0)
    c2 = engine.conv(c1, 1, 2)
    c3 = engine.conv(c2, 2, 2)
    c4 = engine.conv(engine.upsample(c3), 3)
    s1 = engine.skip_add(c4, "e_conv_4", c2, "e_conv_2", "e_skip_half")
    c5 = engine.conv(s1, 4)
    c6 = engine.conv(engine.upsample(c5), 5)
    s2 = engine.skip_add(c6, "e_conv_6", c1, "e_conv_1", "e_skip_full")
    c7 = engine.conv(s2, 6)
    for name, actual, expected in zip(nodes, probe([x[None]]), [c1, c2, c3, c4, s1, c5, c6, s2, c7]):
        np.testing.assert_array_equal(actual.numpy()[0] * 2**fracs[name], expected)

    with tf.GradientTape() as tape:
        loss = tf.reduce_mean(tf.square(model(x[None]) - 0.25))
    gradients = tape.gradient(loss, model.trainable_weights)
    assert len(gradients) == 14
    assert all(g is not None and np.isfinite(g).all() and np.any(g != 0) for g in gradients)
    with pytest.raises(tf.errors.InvalidArgumentError, match="divisible by 4"):
        model(tf.zeros((1, 9, 12, 3)))


def test_alignment_signed_saturation_and_overflow(source_and_plan):
    source, metadata = source_and_plan
    engine = W8A8ModelE.from_qat_checkpoint(source, "synthetic", metadata)
    high = np.full((1, 1, 1), 255, dtype=np.int32)
    assert engine.skip_add(high, "e_conv_6", high, "e_conv_1", "e_skip_full").item() == 255
    assert engine.stats["e_skip_full"]["clipped"] == 1
    skip = qat.QuantizedAdd(frac=7)
    assert skip([high[None] / 128, high[None] / 256]).numpy().item() == 255 / 128

    conv7 = source.get_layer("e_conv_7")
    w, b = conv7.get_weights()
    conv7.set_weights([np.zeros_like(w), np.array([-2.0, 2.0, 0.0], dtype=b.dtype)])
    engine = W8A8ModelE.from_qat_checkpoint(source, "synthetic", metadata)
    np.testing.assert_array_equal(engine.conv(np.zeros((1, 1, 16), dtype=np.int32), 6),
                                  [[[-128, 127, 0]]])
    qat.check_integer_parity(qat.build_qat_model(source, metadata), engine,
                             np.full((8, 12, 3), 0.5, dtype=np.float32))
    conv7.set_weights([w, np.full_like(b, 65535)])
    with pytest.raises(OverflowError, match="accumulator unsafe"):
        W8A8ModelE.from_qat_checkpoint(source, "synthetic", metadata)
    conv7.set_weights([w, np.full_like(b, 100000)])
    with pytest.raises(OverflowError, match="Bias overflow"):
        W8A8ModelE.from_qat_checkpoint(source, "synthetic", metadata)
    with pytest.raises(tf.errors.InvalidArgumentError, match="fake accumulator"):
        qat.build_qat_model(source, metadata)(tf.zeros((1, 8, 12, 3)))
    metadata["layers"][0]["shift"][0] += 1
    with pytest.raises(ValueError, match="Invalid scale"):
        quantization_plan(metadata)


def test_train_and_export_synthetic(source_and_plan, tmp_path, monkeypatch):
    source, metadata = source_and_plan
    checkpoint = tmp_path / "fp32.keras"
    source.save(checkpoint)
    source_hash = sha256_file(checkpoint)
    metadata["checkpoint_sha256"] = source_hash
    ptq = tmp_path / "ptq.json"
    ptq.write_text(json.dumps({"quantization": metadata}), encoding="utf-8")

    data = tmp_path / "data"
    scene = data / "scene"
    scene.mkdir(parents=True)
    rng = np.random.default_rng(42)
    for kind in ("NOISY", "GT"):
        Image.fromarray(rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)).save(
            scene / f"{kind}_SRGB_010.PNG"
        )
    discover = qat.discover_pairs
    monkeypatch.setattr(qat, "discover_pairs", lambda root, count: discover(root, 1))

    run = tmp_path / "run"
    args = SimpleNamespace(config="configs/model_e_320pairs.yaml", output=run,
                           ptq_summary=ptq, model=checkpoint, data=data,
                           epochs=1, learning_rate=1e-5)
    qat.train(args)
    assert {p.name for p in run.iterdir()} == {"final.keras", "summary.json"}
    assert sha256_file(checkpoint) == source_hash
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert summary["integer_parity_training_crops"] == 1
    tuned = qat.load_model_e(run / "final.keras")
    assert any(not np.array_equal(a, b) for a, b in zip(source.get_weights(), tuned.get_weights()))
    assert summary["quantization"]["layers"][0]["weight_frac"] == metadata["layers"][0]["weight_frac"]

    export = tmp_path / "integer"
    qat.export_integer(run / "final.keras", run / "summary.json", export)
    assert {p.name for p in export.iterdir()} == {"weights.mem", "bias.mem", "manifest.json"}
    engine = W8A8ModelE.from_export(export)
    assert engine.source_checkpoint_hash == source_hash
    for row in engine.layers:
        assert row["weights"].dtype == np.int8 and row["bias"].dtype == np.int32
    with pytest.raises(FileExistsError):
        qat.export_integer(run / "final.keras", run / "summary.json", export)
    with pytest.raises(ValueError, match="metadata mismatch"):
        qat.export_integer(checkpoint, run / "summary.json", tmp_path / "bad_export")

    # Exercise the comparison CLI with one synthetic block. Use actual W16
    # and W8 integer export loaders and a common pixel conversion.
    fp32_export = tmp_path / "fp32"
    fixed = tmp_path / "fixed"
    ptq_export = tmp_path / "ptq"
    report = tmp_path / "report"
    export_model_e(checkpoint, fp32_export)
    monkeypatch.setattr(sys, "argv", ["quantize_model_e", "--input", str(fp32_export),
                                      "--output", str(fixed)])
    quantize_model_e.main()
    qat.export_integer(checkpoint, ptq, ptq_export)
    block = rng.integers(0, 256, (1, 16, 20, 3), dtype=np.uint8)
    target = rng.integers(0, 256, block.shape, dtype=np.uint8)
    monkeypatch.setattr(evaluate_quantized_model_e, "read_mat",
                        lambda path, key: block if "Noisy" in key else target)
    monkeypatch.setattr(sys, "argv", [
        "evaluate_quantized_model_e", "--model", str(checkpoint), "--fixed", str(fixed),
        "--data", str(data), "--w8a8-ptq", str(ptq_export), "--w8a8-qat", str(export),
        "--rgb8", "--summary-only", "--output", str(report),
    ])
    evaluate_quantized_model_e.main()
    assert {p.name for p in report.iterdir()} == {"summary.json"}
    scored = json.loads((report / "summary.json").read_text(encoding="utf-8"))
    assert set(scored) == {"noisy", "fp32", "q8_8", "q4_12", "q2_14", "w8a8_ptq", "w8a8_qat"}
    assert all(row["blocks"] == 1 and row["output_domain"] == "rgb8_nearest_ties_away_from_zero"
               for row in scored.values())
    assert all(np.isfinite(row[key]) for row in scored.values() for key in ("PSNR", "SSIM", "UQI"))
    assert scored["w8a8_qat"]["PSNR_drop"] == scored["fp32"]["PSNR"] - scored["w8a8_qat"]["PSNR"]
