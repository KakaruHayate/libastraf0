"""Export AstraF0 to a self-contained ONNX graph for Netron and libastraf0."""
import argparse
from pathlib import Path
import zlib

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnxsim import simplify
import torch


def export(checkpoint: Path, destination: Path, q8: bool) -> None:
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    nodes, tensors = [], []

    def op(kind, name, *inputs, **attrs):
        nodes.append(helper.make_node(kind, inputs, [name], name=name, **attrs))
        return name

    def const(name, value, dtype=np.int64):
        return op("Constant", name, value=numpy_helper.from_array(np.asarray(value, dtype)))

    def take(key, *shape):
        tensor = state.pop(key)
        if tuple(tensor.shape) != shape or not tensor.is_floating_point():
            raise ValueError(f"{key}: expected {shape}, got {tensor.shape} ({tensor.dtype})")
        x = tensor.detach().float().numpy()
        if not np.isfinite(x).all():
            raise ValueError(f"{key}: non-finite weights")
        return x

    def put(name, x):
        tensors.append(numpy_helper.from_array(x, name))
        return name

    def param(key, *shape):
        return put(key, take(key, *shape))

    def norm(key, x):
        return op("LayerNormalization", key, x, param(key + ".weight", 160),
                  param(key + ".bias", 160), epsilon=1e-5)

    def dense(key, x, outputs, *, stem=False, quantize=False, name=None):
        if stem:
            w = take(key + ".weight", outputs, 512, 1)[:, :, 0]
        else:
            w = take(key + ".weight", outputs, 160)
        if quantize:
            scale = np.abs(w).max(axis=1) / 127
            scale[scale == 0] = 1
            q = np.rint(w / scale[:, None]).clip(-127, 127).astype("i1")
            weight = op("DequantizeLinear", key + ".weight", put(key + ".int8", q),
                        put(key + ".scale", scale), axis=0)
        else:
            weight = put(key + ".weight", w)
        return op("Gemm", name or key, x, weight, param(key + ".bias", outputs), transB=1)

    def silu(key, x):
        return op("Mul", key, x, op("Sigmoid", key + ".sigmoid", x))

    # All linear layers use [time, channels]. Convolutions use [1, channels, time].
    def channels_first(key, x):
        y = op("Transpose", key + ".transpose", x, perm=[1, 0])
        return op("Unsqueeze", key, y, batch_axis)

    def time_first(key, x):
        y = op("Squeeze", key + ".squeeze", x, batch_axis)
        return op("Transpose", key, y, perm=[1, 0])

    def block(key, x):
        sq = op("Mul", key + ".square", x, x)
        mean = op("ReduceMean", key + ".mean", sq, axes=[1], keepdims=1)
        rms = op("Sqrt", key + ".rms", op("Add", key + ".eps", mean, epsilon))
        h = op("Div", key + ".unit", x, rms)
        h = op("Mul", key + ".norm", h, param(key + ".norm.weight", 160))
        conv = key + ".depthwise_conv"
        h = op("Conv", conv, channels_first(key + ".input", h),
               param(conv + ".weight", 160, 1, 31), param(conv + ".bias", 160),
               group=160, pads=[15, 15])
        h = time_first(key + ".features", h)
        for i in (0, 2):
            h = dense(f"{key}.ffn.{i}", h, 320, quantize=q8)
            act = f"{key}.ffn.{i + 1}"
            value, gate = act + ".value", act + ".gate"
            nodes.append(helper.make_node("Split", [h], [value, gate], axis=1, name=act + ".split"))
            h = op("Mul", act, value, silu(act + ".silu", gate))
        return op("Add", key, x, dense(key + ".ffn.4", h, 160, quantize=q8))

    batch_axis = const("batch_axis", [0])
    epsilon = const("rms_epsilon", np.finfo(np.float32).eps, np.float32)
    frames = op("Shape", "frames", "mel", start=0, end=1)
    x = op("Transpose", "stem.transpose", "mel", perm=[1, 0])
    x = op("Unsqueeze", "stem.input", x, const("stem.axes", [0, 1]))
    x = op("Conv", "stem.conv", x, param("stem.conv.weight", 8, 1, 5, 3),
           param("stem.conv.bias", 8), pads=[2, 1, 2, 1], strides=[2, 1])
    x = op("Reshape", "stem.flatten", silu("stem.silu", x), const("stem.shape", [512, -1]))
    x = op("Transpose", "stem.features", x, perm=[1, 0])
    x = norm("stem.norm", dense("stem.proj", x, 160, stem=True))

    # Floor pooling drops unused padding. Three repeated frames suffice for all T % 4.
    low = op("Pad", "pool.pad", channels_first("pool.input", x),
             const("pool.pads", [0, 0, 0, 0, 0, 3]), mode="edge")
    low = op("AveragePool", "pool", low, kernel_shape=[4], strides=[4])
    low = time_first("pool.features", low)
    for i in range(4):
        low = block(f"encoder.{i}", low)
    up = op("ConvTranspose", "up", channels_first("up.input", low),
            param("up.weight", 160, 1, 4), param("up.bias", 160), group=160, strides=[4])
    up = op("Slice", "up.crop", time_first("up.features", up), const("up.start", [0]), frames)
    x = op("Add", "skip", x, up)
    for i in range(3):
        x = block(f"full.{i}", x)
    dense("output", norm("full.3", x), 360, name="logits")
    if state:
        raise ValueError(f"Unexpected state keys: {list(state)}")

    graph = helper.make_graph(nodes, "AstraF0 Q8" if q8 else "AstraF0 FP32",
                              [helper.make_tensor_value_info("mel", TensorProto.FLOAT, ["T", 128])],
                              [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["T", 360])],
                              initializer=tensors)
    model = helper.make_model(graph, producer_name="libastraf0", model_version=1,
                              ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    model, ok = simplify(model)
    if not ok or list(model.graph.initializer[:len(tensors)]) != tensors:
        raise ValueError("Simplification changed the native weight layout")
    if sum(n.op_type == "DequantizeLinear" for n in model.graph.node) != (21 if q8 else 0):
        raise ValueError("Unexpected quantization after simplification")
    print(f"onnxsim: {len(nodes)} -> {len(model.graph.node)} nodes")
    # The native loader checks the serialized model before the checksum property.
    crc = zlib.crc32(model.SerializeToString(deterministic=True))
    helper.set_model_props(model, {"libastraf0.crc32": f"{crc:08x}"})
    onnx.checker.check_model(model, full_check=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    data = model.SerializeToString(deterministic=True)
    destination.write_bytes(data)
    print(f"{destination}: {len(data):,} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--q8", action="store_true", help="quantize LynxNet2 FFN weights")
    args = parser.parse_args()
    export(args.checkpoint, args.destination, args.q8)
