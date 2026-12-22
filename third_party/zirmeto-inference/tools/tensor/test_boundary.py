"""Check the masked boundary graph against an unpadded NumPy implementation."""

import math
import sys

import gguf
import numpy as np

from boundary import boundary
from test_masks import run


def reference(w, enc, mel):
    def linear(x, key):
        return x @ w[key + ".weight"].T + w[key + ".bias"]

    def conv(x, key, dilation):
        taps = w[key + ".weight"]
        padded = np.pad(x, ((2 * dilation, 2 * dilation), (0, 0)))
        result = w[key + ".bias"]
        for i in range(5):
            start = i * dilation
            result = result + padded[start:start + len(x)] @ taps[:, :, i].T
        return result

    x = linear(enc, "enc_proj")[:, None, :] + w["subframe_emb"]
    x = x.reshape(-1, 256)[:len(mel)] + conv(mel, "mel_proj", 1)
    for i, dilation in enumerate((1, 2, 4, 8)):
        p = f"blocks.{i}."
        n = (x - x.mean()) / np.sqrt(x.var() + 1e-5)
        n = n * w[p + "norm.weight"] + w[p + "norm.bias"]
        y = conv(n, p + "conv", dilation)
        y = 0.5 * y * (1 + np.vectorize(math.erf)(y / math.sqrt(2)))
        x = x + linear(y, p + "pw")
    return linear(x, "classifier")


if __name__ == "__main__":
    w = {t.name.removeprefix("ts.boundary."): t.data
         for t in gguf.GGUFReader(sys.argv[1]).tensors if t.name.startswith("ts.boundary.")}
    rng = np.random.default_rng(42)
    for length in (7, 249, 511, 3000):
        window = 384 if length > 511 else 64
        model = boundary(w, window)
        enc = rng.standard_normal((window, 768), dtype=np.float32)
        mel = rng.standard_normal((8 * window, 128), dtype=np.float32)
        mel[length:] = 0
        mask = (np.arange(8 * window)[:, None] < length).astype(np.float32)
        expected = reference(w, enc, mel[:length])
        actual = run(model, enc, mel, mask)
        np.testing.assert_allclose(actual[:length], expected, atol=1e-4, rtol=1e-4)
