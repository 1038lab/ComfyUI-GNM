from __future__ import annotations

from collections.abc import Mapping
import dataclasses
from pathlib import Path
import threading
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ai_edge_litert.tools import flatbuffer_utils as _fu

_SCHEMA = _fu.schema_fb
_OP_NAMES: dict[int, str] = {
    v: k for k, v in vars(_SCHEMA.BuiltinOperator).items() if isinstance(v, int)
}

_TFLITE_TO_NP: dict[int, np.dtype] = {
    _SCHEMA.TensorType.FLOAT32: np.dtype(np.float32),
    _SCHEMA.TensorType.FLOAT16: np.dtype(np.float16),
    _SCHEMA.TensorType.INT32: np.dtype(np.int32),
    _SCHEMA.TensorType.UINT8: np.dtype(np.uint8),
    _SCHEMA.TensorType.INT64: np.dtype(np.int64),
    _SCHEMA.TensorType.BOOL: np.dtype(np.bool_),
    _SCHEMA.TensorType.INT16: np.dtype(np.int16),
    _SCHEMA.TensorType.INT8: np.dtype(np.int8),
    _SCHEMA.TensorType.FLOAT64: np.dtype(np.float64),
}

_NP_TO_TORCH: dict[np.dtype, torch.dtype] = {
    np.dtype(np.float32): torch.float32,
    np.dtype(np.float16): torch.float16,
    np.dtype(np.int32): torch.int32,
    np.dtype(np.uint8): torch.uint8,
    np.dtype(np.int64): torch.int64,
    np.dtype(np.bool_): torch.bool,
    np.dtype(np.int16): torch.int16,
    np.dtype(np.int8): torch.int8,
    np.dtype(np.float64): torch.float64,
}


def _apply_activation(x: torch.Tensor, act: int) -> torch.Tensor:
    if act == _SCHEMA.ActivationFunctionType.NONE:
        return x
    if act == _SCHEMA.ActivationFunctionType.RELU:
        return F.relu(x)
    if act == _SCHEMA.ActivationFunctionType.RELU6:
        return F.relu6(x)
    if act == _SCHEMA.ActivationFunctionType.RELU_N1_TO_1:
        return x.clamp(-1.0, 1.0)
    if act == _SCHEMA.ActivationFunctionType.TANH:
        return torch.tanh(x)
    raise NotImplementedError(f"Unsupported fused activation: {act}")


def _same_padding_2d(
    ih: int, iw: int, kh: int, kw: int, sh: int, sw: int, dh: int, dw: int
) -> tuple[int, int, int, int]:
    oh = (ih + sh - 1) // sh
    ow = (iw + sw - 1) // sw
    ekh = (kh - 1) * dh + 1
    ekw = (kw - 1) * dw + 1
    ph = max(0, (oh - 1) * sh + ekh - ih)
    pw = max(0, (ow - 1) * sw + ekw - iw)
    pt = ph // 2
    pl = pw // 2
    return (pl, pw - pl, pt, ph - pt)


@dataclasses.dataclass(frozen=True)
class _OpNode:
    name: str
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    attrs: dict[str, Any]


@dataclasses.dataclass
class _SubgraphPlan:
    input_map: dict[str, int]
    output_map: dict[str, int]
    tensor_dtypes: dict[int, torch.dtype]
    ops: list[_OpNode]
    last_use: dict[int, int]
    const_indices: set[int]


def _decode_str(raw: bytes | str | None) -> str:
    if raw is None:
        return ""
    return raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)


def _tensor_shape_signature(tensor: Any) -> tuple[int | None, ...]:
    if tensor.ShapeSignatureLength() > 0:
        dims = [tensor.ShapeSignature(i) for i in range(tensor.ShapeSignatureLength())]
    else:
        dims = [tensor.Shape(i) for i in range(tensor.ShapeLength())]
    return tuple(None if int(d) == -1 else int(d) for d in dims)


def _init_opt(cls: Any, raw_opt: Any) -> Any:
    o = cls()
    o.Init(raw_opt.Bytes, raw_opt.Pos)
    return o


_ACT_ONLY_OPTS: dict[int, Any] = {
    _SCHEMA.BuiltinOptions.AddOptions: _SCHEMA.AddOptions,
    _SCHEMA.BuiltinOptions.SubOptions: _SCHEMA.SubOptions,
    _SCHEMA.BuiltinOptions.MulOptions: _SCHEMA.MulOptions,
    _SCHEMA.BuiltinOptions.DivOptions: _SCHEMA.DivOptions,
}


def _parse_op_attrs(op: Any) -> dict[str, Any]:
    ot = op.BuiltinOptionsType()
    raw_opt = op.BuiltinOptions()
    if raw_opt is None or ot == _SCHEMA.BuiltinOptions.NONE:
        return {}
    act_cls = _ACT_ONLY_OPTS.get(ot)
    if act_cls is not None:
        return {"act": int(_init_opt(act_cls, raw_opt).FusedActivationFunction())}
    if ot == _SCHEMA.BuiltinOptions.Conv2DOptions:
        o = _init_opt(_SCHEMA.Conv2DOptions, raw_opt)
        return {
            "padding": int(o.Padding()),
            "stride_h": int(o.StrideH()),
            "stride_w": int(o.StrideW()),
            "dilation_h": int(o.DilationHFactor()),
            "dilation_w": int(o.DilationWFactor()),
            "act": int(o.FusedActivationFunction()),
        }
    if ot == _SCHEMA.BuiltinOptions.DepthwiseConv2DOptions:
        o = _init_opt(_SCHEMA.DepthwiseConv2DOptions, raw_opt)
        return {
            "padding": int(o.Padding()),
            "stride_h": int(o.StrideH()),
            "stride_w": int(o.StrideW()),
            "dilation_h": int(o.DilationHFactor()),
            "dilation_w": int(o.DilationWFactor()),
            "depth_multiplier": int(o.DepthMultiplier()),
            "act": int(o.FusedActivationFunction()),
        }
    if ot == _SCHEMA.BuiltinOptions.FullyConnectedOptions:
        o = _init_opt(_SCHEMA.FullyConnectedOptions, raw_opt)
        return {
            "act": int(o.FusedActivationFunction()),
            "keep_num_dims": bool(o.KeepNumDims()),
        }
    if ot == _SCHEMA.BuiltinOptions.BatchMatMulOptions:
        o = _init_opt(_SCHEMA.BatchMatMulOptions, raw_opt)
        return {"adj_x": bool(o.AdjX()), "adj_y": bool(o.AdjY())}
    if ot == _SCHEMA.BuiltinOptions.GeluOptions:
        return {"approximate": bool(_init_opt(_SCHEMA.GeluOptions, raw_opt).Approximate())}
    if ot == _SCHEMA.BuiltinOptions.SoftmaxOptions:
        return {"beta": float(_init_opt(_SCHEMA.SoftmaxOptions, raw_opt).Beta())}
    if ot == _SCHEMA.BuiltinOptions.ReducerOptions:
        return {"keep_dims": bool(_init_opt(_SCHEMA.ReducerOptions, raw_opt).KeepDims())}
    if ot == _SCHEMA.BuiltinOptions.ConcatenationOptions:
        o = _init_opt(_SCHEMA.ConcatenationOptions, raw_opt)
        return {"axis": int(o.Axis()), "act": int(o.FusedActivationFunction())}
    if ot == _SCHEMA.BuiltinOptions.PackOptions:
        return {"axis": int(_init_opt(_SCHEMA.PackOptions, raw_opt).Axis())}
    if ot == _SCHEMA.BuiltinOptions.SplitOptions:
        return {"num_splits": int(_init_opt(_SCHEMA.SplitOptions, raw_opt).NumSplits())}
    return {}


def _promote_tensors(xs: list[torch.Tensor]) -> list[torch.Tensor]:
    dt = xs[0].dtype
    for t in xs[1:]:
        dt = torch.promote_types(dt, t.dtype)
    return [t.to(dt) if t.dtype != dt else t for t in xs]


class TorchTFLiteRunner:
    def __init__(
        self,
        model_path: str | Path,
        device: torch.device,
        *,
        signatures: tuple[str, ...] | None = None,
    ):
        self.device = torch.device(device)
        self._lock = threading.Lock()
        self._closed = False
        self.input_specs: dict[str, dict[str, tuple[tuple[int | None, ...], np.dtype]]] = {}
        self._plans: dict[str, _SubgraphPlan] = {}
        self._consts: dict[tuple[str, int], torch.Tensor] = {}
        self._cpu_consts: dict[tuple[str, int], np.ndarray] = {}

        path = Path(model_path)
        size = path.stat().st_size
        raw = bytearray(size)
        with path.open("rb") as f:
            n = f.readinto(raw)
        buf = memoryview(raw)[:n]
        try:
            self._load_flatbuffer(buf, signatures)
        finally:
            buf.release()
            del raw

    def _load_flatbuffer(self, buf: memoryview, allowed_sigs: tuple[str, ...] | None) -> None:
        model = _SCHEMA.Model.GetRootAs(buf, 0)
        opcodes: list[str] = []
        for i in range(model.OperatorCodesLength()):
            oc = model.OperatorCodes(i)
            bc = oc.BuiltinCode()
            if bc == 0:
                bc = oc.DeprecatedBuiltinCode()
            opcodes.append(_OP_NAMES.get(bc, f"UNKNOWN_{bc}"))

        for si in range(model.SignatureDefsLength()):
            sd = model.SignatureDefs(si)
            sig = _decode_str(sd.SignatureKey())
            if allowed_sigs is not None and sig not in allowed_sigs:
                continue
            sg = model.Subgraphs(sd.SubgraphIndex())
            in_map = {_decode_str(sd.Inputs(i).Name()): int(sd.Inputs(i).TensorIndex()) for i in range(sd.InputsLength())}
            out_map = {_decode_str(sd.Outputs(i).Name()): int(sd.Outputs(i).TensorIndex()) for i in range(sd.OutputsLength())}

            specs: dict[str, tuple[tuple[int | None, ...], np.dtype]] = {}
            for name, tidx in in_map.items():
                t = sg.Tensors(tidx)
                specs[name] = (_tensor_shape_signature(t), _TFLITE_TO_NP[int(t.Type())])
            self.input_specs[sig] = specs

            ops: list[_OpNode] = []
            conv_weight_ids: set[int] = set()
            dw_weight_ids: set[int] = set()
            cpu_meta_ids: set[int] = set()
            last_use: dict[int, int] = {}
            for oi in range(sg.OperatorsLength()):
                op = sg.Operators(oi)
                op_name = opcodes[op.OpcodeIndex()]
                ins = tuple(int(op.Inputs(k)) for k in range(op.InputsLength()))
                outs = tuple(int(op.Outputs(k)) for k in range(op.OutputsLength()))
                attrs = _parse_op_attrs(op)
                ops.append(_OpNode(op_name, ins, outs, attrs))
                for idx in ins:
                    if idx >= 0:
                        last_use[idx] = oi
                if op_name == "CONV_2D" and len(ins) >= 2:
                    conv_weight_ids.add(ins[1])
                elif op_name == "DEPTHWISE_CONV_2D" and len(ins) >= 2:
                    dw_weight_ids.add(ins[1])
                elif op_name in ("RESHAPE", "TRANSPOSE", "MEAN") and len(ins) >= 2:
                    cpu_meta_ids.add(ins[1])
                elif op_name == "SLICE" and len(ins) >= 3:
                    cpu_meta_ids.add(ins[1])
                    cpu_meta_ids.add(ins[2])
                elif op_name == "SPLIT" and len(ins) >= 1:
                    cpu_meta_ids.add(ins[0])

            for out_idx in out_map.values():
                last_use[out_idx] = len(ops)

            tensor_dtypes: dict[int, torch.dtype] = {}
            const_indices: set[int] = set()
            for ti in range(sg.TensorsLength()):
                t = sg.Tensors(ti)
                np_dt = _TFLITE_TO_NP[int(t.Type())]
                t_dt = _NP_TO_TORCH[np_dt]
                tensor_dtypes[ti] = t_dt
                bidx = int(t.Buffer())
                if bidx <= 0:
                    continue
                b = model.Buffers(bidx)
                shape = tuple(int(t.Shape(k)) for k in range(t.ShapeLength()))
                if b.DataLength() > 0:
                    arr = np.frombuffer(b.DataAsNumpy(), dtype=np_dt).reshape(shape)
                elif b.Size() > 0:
                    off = int(b.Offset())
                    sz = int(b.Size())
                    arr = np.frombuffer(buf, dtype=np_dt, count=sz // np_dt.itemsize, offset=off).reshape(shape)
                else:
                    continue
                const_indices.add(ti)
                if ti in cpu_meta_ids:
                    self._cpu_consts[(sig, ti)] = arr.copy()
                if ti in cpu_meta_ids and ti not in conv_weight_ids and ti not in dw_weight_ids and t_dt in (torch.int32, torch.int64):
                    continue
                if self.device.type != "cpu":
                    t_gpu = torch.from_numpy(arr).to(device=self.device, non_blocking=True)
                    if ti in conv_weight_ids:
                        t_gpu = t_gpu.permute(0, 3, 1, 2).contiguous()
                    elif ti in dw_weight_ids:
                        t_gpu = t_gpu.permute(3, 0, 1, 2).contiguous()
                    self._consts[(sig, ti)] = t_gpu
                else:
                    if ti in conv_weight_ids:
                        arr = np.ascontiguousarray(np.transpose(arr, (0, 3, 1, 2)))
                    elif ti in dw_weight_ids:
                        arr = np.ascontiguousarray(np.transpose(arr, (3, 0, 1, 2)))
                    else:
                        arr = arr.copy()
                    self._consts[(sig, ti)] = torch.from_numpy(arr)

            self._plans[sig] = _SubgraphPlan(
                input_map=in_map,
                output_map=out_map,
                tensor_dtypes=tensor_dtypes,
                ops=ops,
                last_use=last_use,
                const_indices=const_indices,
            )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._consts.clear()
            self._cpu_consts.clear()
            self._plans.clear()

    def _get_cpu_ints(self, sig: str, tidx: int, env: dict[int, torch.Tensor]) -> list[int]:
        arr = self._cpu_consts.get((sig, tidx))
        if arr is not None:
            return [int(v) for v in arr.reshape(-1)]
        return [int(v) for v in env[tidx].detach().cpu().reshape(-1).tolist()]

    def __call__(self, inputs: Mapping[str, np.ndarray], *, signature: str) -> dict[str, np.ndarray]:
        with self._lock:
            if self._closed:
                raise RuntimeError("TorchTFLiteRunner is closed.")
            plan = self._plans[signature]
            specs = self.input_specs[signature]
            prepped = {
                name: np.ascontiguousarray(inputs[name], dtype=specs[name][1])
                for name in plan.input_map
            }
            first_name = next(iter(plan.input_map))
            static_b = specs[first_name][0][0] if specs[first_name][0] else None
            actual_b = int(prepped[first_name].shape[0]) if prepped[first_name].ndim >= 1 else 1
            if static_b is not None and actual_b > static_b:
                chunks = [
                    self._run_single(signature, plan, {k: v[s : s + static_b] for k, v in prepped.items()})
                    for s in range(0, actual_b, static_b)
                ]
                return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0]}
            return self._run_single(signature, plan, prepped)

    def _run_single(self, signature: str, plan: _SubgraphPlan, prepped: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        env = {
            tidx: torch.from_numpy(prepped[name]).to(device=self.device)
            for name, tidx in plan.input_map.items()
        }
        with torch.inference_mode():
            self._execute(signature, plan, env)
            return {
                name: env[tidx].detach().float().cpu().numpy()
                for name, tidx in plan.output_map.items()
            }

    def _get(self, sig: str, tidx: int, env: dict[int, torch.Tensor]) -> torch.Tensor:
        t = env.get(tidx)
        if t is not None:
            return t
        return self._consts[(sig, tidx)]

    def _execute(self, sig: str, plan: _SubgraphPlan, env: dict[int, torch.Tensor]) -> None:
        consts = plan.const_indices
        last_use = plan.last_use
        for oi, op in enumerate(plan.ops):
            name = op.name
            ins = op.inputs
            outs = op.outputs
            attrs = op.attrs

            if name in ("CONV_2D", "DEPTHWISE_CONV_2D"):
                x = self._get(sig, ins[0], env).permute(0, 3, 1, 2)
                w = self._get(sig, ins[1], env)
                b = self._get(sig, ins[2], env) if len(ins) > 2 and ins[2] >= 0 else None
                sh, sw = attrs["stride_h"], attrs["stride_w"]
                dh, dw = attrs["dilation_h"], attrs["dilation_w"]
                if attrs["padding"] == _SCHEMA.Padding.SAME:
                    pad = _same_padding_2d(x.shape[2], x.shape[3], w.shape[2], w.shape[3], sh, sw, dh, dw)
                    if any(pad):
                        x = F.pad(x, pad)
                groups = x.shape[1] if name == "DEPTHWISE_CONV_2D" else 1
                y = F.conv2d(x, w, b, stride=(sh, sw), dilation=(dh, dw), groups=groups)
                env[outs[0]] = _apply_activation(y, attrs["act"]).permute(0, 2, 3, 1)
            elif name == "FULLY_CONNECTED":
                x = self._get(sig, ins[0], env)
                w = self._get(sig, ins[1], env)
                b = self._get(sig, ins[2], env) if len(ins) > 2 and ins[2] >= 0 else None
                if not attrs.get("keep_num_dims", False) and x.ndim > 2:
                    x = x.reshape(-1, w.shape[1])
                env[outs[0]] = _apply_activation(F.linear(x, w, b), attrs.get("act", 0))
            elif name == "BATCH_MATMUL":
                a = self._get(sig, ins[0], env)
                b = self._get(sig, ins[1], env)
                if attrs.get("adj_x", False):
                    a = a.transpose(-1, -2)
                if attrs.get("adj_y", False):
                    b = b.transpose(-1, -2)
                env[outs[0]] = torch.matmul(a, b)
            elif name == "GELU":
                x = self._get(sig, ins[0], env)
                approx = "tanh" if attrs.get("approximate", False) else "none"
                env[outs[0]] = F.gelu(x, approximate=approx)
            elif name == "RELU":
                env[outs[0]] = F.relu(self._get(sig, ins[0], env))
            elif name == "SOFTMAX":
                x = self._get(sig, ins[0], env)
                beta = attrs.get("beta", 1.0)
                env[outs[0]] = F.softmax(x * beta if beta != 1.0 else x, dim=-1)
            elif name == "ADD":
                env[outs[0]] = _apply_activation(self._get(sig, ins[0], env) + self._get(sig, ins[1], env), attrs.get("act", 0))
            elif name == "SUB":
                env[outs[0]] = _apply_activation(self._get(sig, ins[0], env) - self._get(sig, ins[1], env), attrs.get("act", 0))
            elif name == "MUL":
                env[outs[0]] = _apply_activation(self._get(sig, ins[0], env) * self._get(sig, ins[1], env), attrs.get("act", 0))
            elif name == "DIV":
                env[outs[0]] = _apply_activation(self._get(sig, ins[0], env) / self._get(sig, ins[1], env), attrs.get("act", 0))
            elif name == "RESHAPE":
                env[outs[0]] = self._get(sig, ins[0], env).reshape(self._get_cpu_ints(sig, ins[1], env))
            elif name == "TRANSPOSE":
                env[outs[0]] = self._get(sig, ins[0], env).permute(self._get_cpu_ints(sig, ins[1], env))
            elif name == "MEAN":
                axes = self._get_cpu_ints(sig, ins[1], env)
                env[outs[0]] = self._get(sig, ins[0], env).mean(dim=axes, keepdim=attrs.get("keep_dims", False))
            elif name == "RSQRT":
                env[outs[0]] = torch.rsqrt(self._get(sig, ins[0], env))
            elif name == "EXP":
                env[outs[0]] = torch.exp(self._get(sig, ins[0], env))
            elif name == "LOG":
                env[outs[0]] = torch.log(self._get(sig, ins[0], env))
            elif name == "SQUARE":
                x = self._get(sig, ins[0], env)
                env[outs[0]] = x * x
            elif name == "ABS":
                env[outs[0]] = torch.abs(self._get(sig, ins[0], env))
            elif name == "NEG":
                env[outs[0]] = -self._get(sig, ins[0], env)
            elif name == "SIGN":
                env[outs[0]] = torch.sign(self._get(sig, ins[0], env))
            elif name == "SIN":
                env[outs[0]] = torch.sin(self._get(sig, ins[0], env))
            elif name == "COS":
                env[outs[0]] = torch.cos(self._get(sig, ins[0], env))
            elif name == "MAXIMUM":
                env[outs[0]] = torch.maximum(self._get(sig, ins[0], env), self._get(sig, ins[1], env))
            elif name == "MINIMUM":
                env[outs[0]] = torch.minimum(self._get(sig, ins[0], env), self._get(sig, ins[1], env))
            elif name == "LESS":
                env[outs[0]] = self._get(sig, ins[0], env) < self._get(sig, ins[1], env)
            elif name == "LESS_EQUAL":
                env[outs[0]] = self._get(sig, ins[0], env) <= self._get(sig, ins[1], env)
            elif name == "GREATER_EQUAL":
                env[outs[0]] = self._get(sig, ins[0], env) >= self._get(sig, ins[1], env)
            elif name == "SELECT":
                cond = self._get(sig, ins[0], env).bool()
                t_val = self._get(sig, ins[1], env)
                f_val = self._get(sig, ins[2], env)
                if t_val.dtype != f_val.dtype:
                    dt = torch.promote_types(t_val.dtype, f_val.dtype)
                    t_val, f_val = t_val.to(dt), f_val.to(dt)
                env[outs[0]] = torch.where(cond, t_val, f_val)
            elif name == "CAST":
                env[outs[0]] = self._get(sig, ins[0], env).to(plan.tensor_dtypes[outs[0]])
            elif name == "CONCATENATION":
                xs = _promote_tensors([self._get(sig, i, env) for i in ins])
                env[outs[0]] = _apply_activation(torch.cat(xs, dim=attrs.get("axis", 0)), attrs.get("act", 0))
            elif name == "PACK":
                xs = _promote_tensors([self._get(sig, i, env) for i in ins])
                env[outs[0]] = torch.stack(xs, dim=attrs.get("axis", 0))
            elif name == "SLICE":
                x = self._get(sig, ins[0], env)
                begin = self._get_cpu_ints(sig, ins[1], env)
                size = self._get_cpu_ints(sig, ins[2], env)
                slices = tuple(slice(b0, None) if s0 < 0 else slice(b0, b0 + s0) for b0, s0 in zip(begin, size))
                env[outs[0]] = x[slices]
            elif name == "SPLIT":
                axis = self._get_cpu_ints(sig, ins[0], env)[0]
                x = self._get(sig, ins[1], env)
                for oidx, ch in zip(outs, torch.chunk(x, attrs["num_splits"], dim=axis)):
                    env[oidx] = ch
            else:
                raise NotImplementedError(f"Unsupported TFLite op: {name}")

            for idx in ins:
                if idx >= 0 and idx not in consts and last_use.get(idx, -1) <= oi:
                    env.pop(idx, None)
