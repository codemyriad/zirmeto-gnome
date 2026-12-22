"""Export the pinned Nano word boundary head for a masked window."""

import argparse
import hashlib
from pathlib import Path

import gguf
import numpy as np
from ai_edge_litert import schema_py_generated as s
from ai_edge_litert.interpreter import Interpreter

from encoder import Graph, SHA


def boundary(weights, frames=64):
    steps = frames * 8
    g = Graph(weights, [frames, 768])
    mel = g.tensor([steps, 128])
    mask = g.tensor([steps, 1])
    g.g.inputs.extend([mel, mask])

    # Keep intermediate reshapes under the G5 compiler's size limit.
    # Split only the boundary head. GroupNorm still sees the entire window
    # and the convolution inputs overlap by their exact receptive radii.
    parts = 2 if frames == 384 else 1
    width = steps // parts

    def crop(x, first, count):
        rows, channels = g.shape(x)
        if rows == count and first == 0:
            return x
        size = [count, channels]
        return g.op("SLICE", [x, g.const([first, 0], np.int32),
                              g.const(size, np.int32)], size, "Slice")

    def join(xs):
        if len(xs) == 1:
            return xs[0]
        shape = [sum(g.shape(x)[0] for x in xs), g.shape(xs[0])[1]]
        return g.op("CONCATENATION", xs, shape, "Concatenation", axis=0)

    def split(x):
        length = g.shape(x)[0] // parts
        return [crop(x, i * length, length) for i in range(parts)]

    def conv(xs, name, dilation):
        w = weights[name + ".weight"].transpose(0, 2, 1)[:, :, None, :]
        kernel, bias = g.const(w), g.const(weights[name + ".bias"])
        result = []
        radius = 2 * dilation
        for i, x in enumerate(xs):
            left = [crop(xs[i-1], width - radius, radius)] if i else []
            right = [crop(xs[i+1], 0, radius)] if i + 1 < parts else []
            padded = join(left + [x] + right)
            n = g.shape(padded)[0]
            y = g.op("CONV_2D", [g.reshape(padded, [1, n, 1, w.shape[-1]]), kernel, bias],
                     [1, n, 1, 256], "Conv2D", padding=s.Padding.SAME,
                     strideH=1, strideW=1, dilationHFactor=dilation, dilationWFactor=1)
            result.append(crop(g.reshape(y, [n, 256]), radius if left else 0, width))
        return result

    def mean(xs):
        means = []
        for x in xs:
            if g.shape(x)[1] > 1:
                x = g.op("MEAN", [x, g.const([1], np.int32)], [width, 1],
                         "Reducer", keepDims=True)
            means.append(g.op("MEAN", [x, g.const([0], np.int32)], [1, 1],
                              "Reducer", keepDims=True))
        if parts == 1:
            return means[0]
        return g.mul(g.add(*means), g.const(0.5))

    enc = split(g.fc(0, "enc_proj"))
    xs = []
    for e, m in zip(enc, conv(split(mel), "mel_proj", 1), strict=True):
        up = g.op("ADD", [g.reshape(e, [width // 8, 1, 256]), g.const(weights["subframe_emb"])],
                  [width // 8, 8, 256], "Add")
        xs.append(g.add(g.reshape(up, [width, 256]), m))
    masks = split(mask)
    fraction = mean(masks)

    def masked_mean(values):
        total = mean([g.mul(v, m) for v, m in zip(values, masks, strict=True)])
        return g.op("DIV", [total, fraction], options="Div")

    for i, dilation in enumerate((1, 2, 4, 8)):
        prefix = f"blocks.{i}."
        # Scale before squaring to limit half-precision overflow.
        scaled = [g.mul(x, g.const(0.125)) for x in xs]
        avg = masked_mean(scaled)
        dx = [g.op("SUB", [x, avg], options="Sub") for x in scaled]
        var = masked_mean([g.mul(d, d) for d in dx])
        inv = g.op("RSQRT", [g.add(var, g.const(1e-5 / 64))])
        norm = []
        for d, m in zip(dx, masks, strict=True):
            n = g.mul(g.mul(d, inv), g.const(weights[prefix + "norm.weight"]))
            norm.append(g.mul(g.add(n, g.const(weights[prefix + "norm.bias"])), m))
        ys = conv(norm, prefix + "conv", dilation)
        xs = [g.add(x, g.fc(g.op("GELU", [y], options="Gelu"), prefix + "pw"))
              for x, y in zip(xs, ys, strict=True)]
    return g.finish(join([g.fc(x, "classifier") for x in xs]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--frames", type=int, default=64, choices=[64, 384])
    args = parser.parse_args()
    path = args.model
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Wrong GGUF")
    weights = {t.name.removeprefix("ts.boundary."): t.data
               for t in gguf.GGUFReader(str(path)).tensors if t.name.startswith("ts.boundary.")}
    data = boundary(weights, args.frames)
    Interpreter(model_content=data).allocate_tensors()
    args.out.write_bytes(data)
