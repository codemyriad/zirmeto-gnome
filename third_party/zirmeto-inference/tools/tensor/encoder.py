"""Static LiteRT encoder for the pinned Nano GGUF, one graph per stage."""

import argparse
import hashlib
from pathlib import Path

import flatbuffers
import gguf
import numpy as np
from ai_edge_litert import schema_py_generated as s
from ai_edge_litert.interpreter import Interpreter

SHA = "96685bb54510d43e6cd7c729d02931a232466721cc4de3cec5d5d4f3438bcf81"


class Graph:
    def __init__(self, weights, shape):
        self.mask = None
        self.w = weights
        self.model = s.ModelT()
        self.g = s.SubGraphT()
        self.model.version = 3
        self.model.subgraphs = [self.g]
        self.model.buffers = [s.BufferT()]
        self.model.operatorCodes = []
        self.g.name = "encoder"
        self.g.tensors, self.g.operators = [], []
        self.g.inputs = [self.tensor(shape)]
        self.g.tensors[0].name = "frames"

    def tensor(self, shape, data=None):
        t = s.TensorT()
        n = len(self.g.tensors)
        t.name, t.shape = f"t{n}", list(shape)
        t.type = s.TensorType.FLOAT32
        if data is not None:
            b = s.BufferT()
            if data.dtype == np.int32:
                t.type = s.TensorType.INT32
            else:
                data = data.astype("<f4", copy=False)
            b.data = np.frombuffer(data.tobytes(), np.uint8)
            t.buffer = len(self.model.buffers)
            self.model.buffers.append(b)
        self.g.tensors.append(t)
        return n

    def const(self, data, dtype=np.float32):
        a = np.asarray(data, dtype=dtype)
        return self.tensor(a.shape, a)

    def shape(self, x):
        return self.g.tensors[x].shape

    def op(self, kind, inputs, shape=None, options=None, **attrs):
        code = s.OperatorCodeT()
        code.builtinCode = getattr(s.BuiltinOperator, kind)
        code.deprecatedBuiltinCode = min(code.builtinCode, 127)
        o = s.OperatorT()
        o.opcodeIndex = len(self.model.operatorCodes)
        self.model.operatorCodes.append(code)
        o.inputs = inputs
        o.outputs = [self.tensor(shape or self.shape(inputs[0]))]
        if options:
            o.builtinOptionsType = getattr(s.BuiltinOptions, options + "Options")
            opts = getattr(s, options + "OptionsT")()
            for key, value in attrs.items():
                if not hasattr(opts, key):
                    raise AttributeError(key)
                setattr(opts, key, value)
            o.builtinOptions = opts
        self.g.operators.append(o)
        return o.outputs[0]

    def finish(self, x):
        self.g.outputs = [x]
        self.g.tensors[x].name = "result"
        builder = flatbuffers.Builder(1024)
        builder.Finish(self.model.Pack(builder), b"TFL3")
        return bytes(builder.Output())

    def mul(self, x, y):
        return self.op("MUL", [x, y], options="Mul")

    def add(self, x, y):
        return self.op("ADD", [x, y], options="Add")

    def silu(self, x):
        return self.mul(x, self.op("LOGISTIC", [x]))

    def reshape(self, x, shape):
        return self.op("RESHAPE", [x, self.const(shape, np.int32)], shape, "Reshape")

    def permute(self, x, order):
        return self.op(
            "TRANSPOSE",
            [x, self.const(order, np.int32)],
            [self.shape(x)[i] for i in order],
            "Transpose",
        )

    def fc(self, x, key, part=None):
        w = self.w[key + ".weight"]
        b = self.w.get(key + ".bias")
        if part is not None:
            w, b = np.split(w, 2)[part], np.split(b, 2)[part]
        return self.op(
            "FULLY_CONNECTED",
            [x, self.const(w), self.const(b) if b is not None else -1],
            [self.shape(x)[0], len(w)],
            "FullyConnected",
        )

    def rms(self, x, name):
        # Keep squares representable in half precision in the late residual stream.
        scale_in = 64 if self.shape(x)[-1] == 96 else (1 / 32 if self.late else 1)
        if scale_in != 1:
            x = self.mul(x, self.const(scale_in))
        mean = self.op(
            "MEAN",
            [self.mul(x, x), self.const([-1], np.int32)],
            self.shape(x)[:-1] + [1],
            "Reducer",
            keepDims=True,
        )
        scale = self.op(
            "RSQRT", [self.add(mean, self.const(2.44140625e-10 * scale_in**2))]
        )
        return self.mul(self.mul(x, scale), self.const(self.w[name + ".weight"]))

    def ffn(self, x, name):
        h = self.rms(x, "norm_" + name)
        z = self.mul(
            self.silu(self.fc(h, name + ".gate_proj")), self.fc(h, name + ".up_proj")
        )
        return self.add(x, self.mul(self.fc(z, name + ".down_proj"), self.const(0.5)))

    def attention(self, x):
        t = self.shape(x)[0]
        h = self.rms(x, "norm_attn")
        phase = np.arange(t)[:, None, None] * 10000.0 ** (-np.arange(48) / 48)
        cos = self.const(np.tile(np.cos(phase), 2))
        sin = self.const(np.concatenate([-np.sin(phase), np.sin(phase)], axis=-1))

        def heads(key):
            a = self.reshape(self.fc(h, "attn.linear_" + key), [t, 8, 96])
            if key != "v":
                a = self.rms(a, "attn." + key + "_norm")
                pairs = self.reshape(a, [t, 8, 2, 48])
                swap = self.op(
                    "REVERSE_V2",
                    [pairs, self.const([2], np.int32)],
                    options="ReverseV2",
                )
                a = self.add(
                    self.mul(a, cos), self.mul(self.reshape(swap, [t, 8, 96]), sin)
                )
            return self.permute(a, [1, 0, 2])

        q, k, v = map(heads, "qkv")
        scores = self.op("BATCH_MATMUL", [q, k], [8, t, t], "BatchMatMul", adjY=True)
        scores = self.mul(scores, self.const(96**-0.5))
        if self.mask is not None:
            # Exclude padded keys before softmax, including the final partial window.
            pad = self.add(self.mask, self.const(-1.0))
            scores = self.add(scores, self.mul(pad, self.const(10000.0)))
        probs = self.op("SOFTMAX", [scores], options="Softmax", beta=1.0)
        value = self.op("BATCH_MATMUL", [probs, v], [8, t, 96], "BatchMatMul")
        out = self.reshape(self.permute(value, [1, 0, 2]), [t, 768])
        return self.add(x, self.fc(out, "attn.linear_out"))

    def conv(self, x):
        t = self.shape(x)[0]
        h = self.rms(x, "norm_conv")
        a, b = [self.fc(h, "conv.pointwise1", i) for i in range(2)]
        h = self.reshape(self.mul(a, self.op("LOGISTIC", [b])), [1, 1, t, 768])
        if self.mask is not None:
            # The pointwise projection has a bias. Mask after the GLU, before
            # depthwise convolution so padding cannot leak into valid frames.
            h = self.mul(h, self.reshape(self.mask, [1, 1, t, 1]))
        # Fold evaluation-mode BatchNorm into the depthwise filter and bias.
        w = self.w
        scale = w["conv.bn.weight"] / np.sqrt(w["conv.bn.running_var"] + 1e-5)
        kernel = w["conv.depthwise.weight"].reshape(768, 9).T * scale
        bias = (w["conv.depthwise.bias"] - w["conv.bn.running_mean"]) * scale + w[
            "conv.bn.bias"
        ]
        y = self.op(
            "DEPTHWISE_CONV_2D",
            [h, self.const(kernel[None, None]), self.const(bias)],
            options="DepthwiseConv2D",
            padding=s.Padding.SAME,
            strideW=1,
            strideH=1,
            depthMultiplier=1,
        )
        return self.add(
            x, self.fc(self.silu(self.reshape(y, [t, 768])), "conv.pointwise2")
        )

    def subsample(self):
        t, f = self.shape(0)
        x = self.reshape(0, [1, t, f, 1])
        for i in [0, 2, 3, 5, 6]:
            key = f"conv.{i}"
            dw = i in (2, 5)
            stride = 1 if i in (3, 6) else 2
            if stride == 2:
                # PyTorch symmetric pad=1 differs from SAME on even input sizes.
                pads = self.const([[0, 0], [1, 1], [1, 1], [0, 0]], np.int32)
                x = self.op(
                    "PAD", [x, pads], [1, t + 2, f + 2, self.shape(x)[-1]], "Pad"
                )
                t, f = (t + 1) // 2, (f + 1) // 2
            w = self.w[key + ".weight"].transpose((1, 2, 3, 0) if dw else (0, 2, 3, 1))
            x = self.op(
                "DEPTHWISE_CONV_2D" if dw else "CONV_2D",
                [x, self.const(w), self.const(self.w[key + ".bias"])],
                [1, t, f, 256],
                "DepthwiseConv2D" if dw else "Conv2D",
                strideH=stride,
                strideW=stride,
                padding=s.Padding.VALID,
                **({"depthMultiplier": 1} if dw else {}),
            )
            if self.mask is not None:
                # The three stride levels have distinct valid lengths. Mask
                # after each convolution, including biased pointwise layers.
                if stride == 2:
                    start = 2 * (self.shape(0)[0] // 2 - t)
                    keep = self.op(
                        "SLICE", [self.mask, self.const([start], np.int32),
                                  self.const([t], np.int32)], [t], "Slice"
                    )
                    keep = self.reshape(keep, [1, t, 1, 1])
                x = self.mul(x, keep)
            if not dw:
                x = self.silu(x)
        return self.fc(self.reshape(self.permute(x, [0, 1, 3, 2]), [t, 256 * f]), "out")


def stage(weights, name, frames, masked=False):
    prefix = {"pre": "enc.pre_encode.", "final": "enc"}.get(name, f"enc.blocks.{name}.")
    w = {
        k[len(prefix) :]: gguf.dequantize(t.data, t.tensor_type)
        for k, t in weights.items()
        if k.startswith(prefix)
        and (name != "final" or k in ("enc.final_norm.weight", "enc_dec_proj.weight"))
    }
    g = Graph(w, [frames * 8, 128] if name == "pre" else [frames, 768])
    g.late = name == "final" or (name.isdigit() and int(name) >= 18)
    if masked and name != "final":
        g.mask = g.tensor([frames * 7 if name == "pre" else frames])
        g.g.tensors[g.mask].name = "valid"
        g.g.inputs.append(g.mask)
    if name == "pre":
        y = g.subsample()
    elif name == "final":
        y = g.fc(g.rms(0, ".final_norm"), "_dec_proj")
    else:
        y = g.ffn(g.conv(g.attention(g.ffn(0, "ff1"))), "ff2")
    if frames == 384 and name == "23":
        # Keep the last residual stream inside the graph and project directly.
        g.w = {k.removeprefix("enc"): gguf.dequantize(t.data, t.tensor_type)
               for k, t in weights.items() if k in ("enc.final_norm.weight", "enc_dec_proj.weight")}
        y = g.fc(g.rms(y, ".final_norm"), "_dec_proj")
    return g.finish(y)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--masked", action="store_true", help="Add valid-frame inputs to encoder blocks")
    p.add_argument("--frames", type=int, default=64, choices=[32, 64, 384])
    p.add_argument(
        "--stages", nargs="+", default=["pre", *map(str, range(24)), "final"]
    )
    args = p.parse_args()
    with args.model.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != SHA:
            raise ValueError("Wrong GGUF")
    weights = {t.name: t for t in gguf.GGUFReader(str(args.model)).tensors}
    args.out.mkdir(exist_ok=True, parents=True)
    for name in args.stages:
        data = stage(weights, name, args.frames, masked=args.masked)
        Interpreter(model_content=data).allocate_tensors()
        (args.out / (name + ".tflite")).write_bytes(data)
        print(name, len(data), flush=True)
