"""Compare padded LiteRT stages against compact graphs with the same weights."""

import sys

import gguf
import numpy as np
from ai_edge_litert.interpreter import Interpreter

from encoder import stage


def run(model, *inputs):
    interpreter = Interpreter(model_content=model)
    interpreter.allocate_tensors()
    for spec, data in zip(interpreter.get_input_details(), inputs, strict=True):
        interpreter.set_tensor(spec["index"], data)
    interpreter.invoke()
    return interpreter.get_tensor(interpreter.get_output_details()[0]["index"])


def check(weights, name, valid, window=64):
    rng = np.random.default_rng(42)
    pre = name == "pre"
    n = 8 * valid if pre else valid
    x = rng.standard_normal((8 * window, 128) if pre else (window, 768), dtype=np.float32)
    if pre:
        x[n - 1:] = 0
    # Leave unrelated noise in the padded block inputs to test attention and GLU.
    mask = np.concatenate([
        np.arange(window * scale) < valid * scale for scale in ([4, 2, 1] if pre else [1])
    ]).astype(np.float32)
    actual = run(stage(weights, name, window, masked=True), x, mask)
    expected = run(stage(weights, name, valid), x[:n])
    if name == "23" and window == 384:
        expected = run(stage(weights, "final", valid), expected)
    np.testing.assert_allclose(actual[:valid], expected, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    weights = {t.name: t for t in gguf.GGUFReader(sys.argv[1]).tensors}
    for block in ("pre", "0", "18", "23"):
        for length in (1, 31, 63, 64):
            check(weights, block, length)
        check(weights, block, 375, window=384)
