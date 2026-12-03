import json
from pathlib import Path

import numpy as np


class GoldenModelE:

    def __init__(self, model_dir):
        self.model_dir = Path(model_dir)

        self.manifest = json.loads(
            (self.model_dir / "manifest.json").read_text(
                encoding="utf-8"
            )
        )

        self.frac = self.manifest["weight_fractional_bits"]
        self.scale = 1 << self.frac

        self.qmin = -32768
        self.qmax = 32767

        self.weights = []
        self.biases = []

        self.stats = {}

        for i in range(1, 8):
            prefix = f"conv_{i:02d}"

            w = np.load(
                self.model_dir / f"{prefix}_weights_int.npy"
            ).astype(np.int64)

            b = np.load(
                self.model_dir / f"{prefix}_bias_int.npy"
            ).astype(np.int64)

            self.weights.append(w)
            self.biases.append(b)

    def saturate(self, x, name):
        clipped = int(np.count_nonzero(
            (x < self.qmin) | (x > self.qmax)
        ))

        if name not in self.stats:
            self.stats[name] = {
                "clipped": 0,
                "total": 0
            }

        self.stats[name]["clipped"] += clipped
        self.stats[name]["total"] += int(x.size)

        return np.clip(
            x, self.qmin, self.qmax
        ).astype(np.int64)

    def quantize_input(self, x):
        scaled = x.astype(np.float64) * self.scale

        q = np.sign(scaled) * np.floor(
            np.abs(scaled) + 0.5
        )

        return self.saturate(q, "input")

    def requantize(self, x):
        half = 1 << (self.frac - 1)

        return np.sign(x) * (
            (np.abs(x) + half) >> self.frac
        )

    def conv(self, x, index, stride=1, relu=True):
        w = self.weights[index]
        b = self.biases[index]

        h, width, cin = x.shape
        kh, kw, wcin, cout = w.shape

        if cin != wcin:
            raise ValueError("Channel mismatch")

        oh = (h + stride - 1) // stride
        ow = (width + stride - 1) // stride

        pad_h = max(
            (oh - 1) * stride + kh - h, 0
        )

        pad_w = max(
            (ow - 1) * stride + kw - width, 0
        )

        top = pad_h // 2
        bottom = pad_h - top

        left = pad_w // 2
        right = pad_w - left

        padded = np.pad(
            x,
            (
                (top, bottom),
                (left, right),
                (0, 0)
            ),
            mode="constant"
        )

        acc = np.zeros(
            (oh, ow, cout),
            dtype=np.int64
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

        q = self.requantize(acc)

        if relu:
            q = np.maximum(q, 0)

        return self.saturate(
            q, f"conv_{index + 1}"
        )

    def upsample(self, x):
        return np.repeat(
            np.repeat(x, 2, axis=0),
            2,
            axis=1
        )

    def skip_add(self, a, b, name):
        if a.shape != b.shape:
            raise ValueError(
                f"Skip shape mismatch: {name}"
            )

        return self.saturate(a + b, name)

    def predict(self, image):

        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError("Expected HWC RGB image")

        if image.shape[0] % 4 or image.shape[1] % 4:
            raise ValueError(
                "Height and width must be divisible by 4"
            )

        if not np.all(np.isfinite(image)):
            raise ValueError("Invalid input pixels")

        if image.min() < 0 or image.max() > 1:
            raise ValueError("Input must be in [0, 1]")

        noisy = self.quantize_input(image)

        # Encoder
        c1 = self.conv(noisy, 0, stride=1)
        c2 = self.conv(c1, 1, stride=2)
        c3 = self.conv(c2, 2, stride=2)

        # Decoder: half-resolution skip
        u1 = self.upsample(c3)

        c4 = self.conv(u1, 3)

        s1 = self.skip_add(
            c4, c2, "skip_half"
        )

        c5 = self.conv(s1, 4)

        # Decoder: full-resolution skip
        u2 = self.upsample(c5)

        c6 = self.conv(u2, 5)

        s2 = self.skip_add(
            c6, c1, "skip_full"
        )

        # Linear output convolution
        c7 = self.conv(
            s2, 6, relu=False
        )

        # Global residual + output clamp
        output = noisy + c7

        output = np.clip(
            output, 0, self.scale
        )

        return output.astype(np.float64) / self.scale

    def clipping_report(self):
        result = {}

        for name, data in self.stats.items():
            total = data["total"]
            clipped = data["clipped"]

            result[name] = {
                "clipped": clipped,
                "total": total,
                "percentage": (
                    100.0 * clipped / total
                    if total else 0.0
                )
            }

        return result