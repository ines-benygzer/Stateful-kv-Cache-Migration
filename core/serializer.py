"""KV-Cache Serializer & Adaptive Quantizer.

Supports:
1. 'raw': Preserves cache tensors in their original floating-point dtype.
2. 'fp16': Serializes cache tensors in half-precision floating point.
3. 'int8': Per-tensor signed 8-bit affine quantization (baseline ablation).
4. 'int8_kivi': Asymmetric KIVI-style INT8 quantization:
   - Keys quantized per-channel (across sequence length, preserving channel outliers).
   - Values quantized per-token (across head dimension, preserving token outliers).
5. 'int4_group': Group-wise 4-bit unsigned affine quantization (group_size=32)
   with 2-nibbles-per-byte uint8 bit-packing (~4x smaller than FP16).

Optional `compress=True` applies zlib lossless framing on the serialized payload.
"""

from typing import Dict, Any, Optional, Tuple, List
import io
import time
import zlib
import torch

try:
    from transformers.cache_utils import DynamicCache
except ImportError:
    DynamicCache = None

SUPPORTED_MODES = ("raw", "fp16", "int8", "int8_kivi", "int4_group")
_ZLIB_MAGIC = b"CKVZ1"


def quantize_tensor_int8(tensor: torch.Tensor) -> Dict[str, Any]:
    """Per-tensor affine signed INT8 quantization with zero-inclusion and constant guard."""
    orig_dtype = tensor.dtype
    t_f = tensor.detach().to(torch.float32)

    t_min = t_f.min().item()
    t_max = t_f.max().item()

    if t_max - t_min < 1e-7:
        return {
            "quantized": torch.zeros(tensor.shape, dtype=torch.int8),
            "scale": 0.0,
            "zero_point": 0,
            "const_val": t_min,
            "orig_dtype": orig_dtype,
            "shape": tuple(tensor.shape),
        }

    q_min, q_max = -128, 127
    min_val = min(t_min, 0.0)
    max_val = max(t_max, 0.0)

    scale = (max_val - min_val) / (q_max - q_min)
    zero_point = round(q_min - min_val / scale)
    zero_point = max(q_min, min(q_max, zero_point))

    q = torch.clamp(
        torch.round(t_f / scale) + zero_point,
        q_min,
        q_max,
    ).to(torch.int8)

    return {
        "quantized": q,
        "scale": scale,
        "zero_point": zero_point,
        "const_val": 0.0,
        "orig_dtype": orig_dtype,
        "shape": tuple(tensor.shape),
    }


def dequantize_tensor_int8(meta: Dict[str, Any], target_device: Optional[str] = None) -> torch.Tensor:
    """Restores a per-tensor INT8 quantized tensor to its original dtype."""
    orig_dtype = meta["orig_dtype"]
    shape = meta["shape"]

    if meta["scale"] == 0.0:
        res = torch.full(shape, meta["const_val"], dtype=orig_dtype)
        return res.to(target_device) if target_device else res

    q = meta["quantized"].to(torch.float32)
    restored = (q - meta["zero_point"]) * meta["scale"]
    res = restored.to(orig_dtype)
    return res.to(target_device) if target_device else res


def quantize_tensor_int8_axis(tensor: torch.Tensor, axis: int) -> Dict[str, Any]:
    """Per-channel or per-token affine signed INT8 quantization along `axis`.

    For KV caches of shape [B, H, S, D]:
    - axis=-2 (reduce over sequence S) -> per-channel Key quantization.
    - axis=-1 (reduce over head_dim D) -> per-token Value quantization.
    """
    orig_dtype = tensor.dtype
    t_f = tensor.detach().to(torch.float32)

    t_min = t_f.amin(dim=axis, keepdim=True)
    t_max = t_f.amax(dim=axis, keepdim=True)
    const_mask = (t_max - t_min) < 1e-7

    min_val = torch.minimum(t_min, torch.zeros_like(t_min))
    max_val = torch.maximum(t_max, torch.zeros_like(t_max))
    span = max_val - min_val

    safe_scale = torch.where(const_mask | (span < 1e-7), torch.ones_like(span), span / 255.0)
    zero_point = torch.clamp(torch.round(-128.0 - min_val / safe_scale), -128.0, 127.0)
    zero_point = torch.where(const_mask, torch.zeros_like(zero_point), zero_point)

    q = torch.clamp(torch.round(t_f / safe_scale) + zero_point, -128.0, 127.0).to(torch.int8)
    q = torch.where(const_mask, torch.zeros_like(q), q)
    stored_scale = torch.where(const_mask | (span < 1e-7), torch.zeros_like(safe_scale), safe_scale).to(torch.float16)
    stored_zp = zero_point.to(torch.int8)
    has_const = bool(const_mask.any().item())
    const_vals = torch.where(const_mask, t_min, torch.zeros_like(t_min)).to(orig_dtype) if has_const else None

    return {
        "quantized": q,
        "scale": stored_scale,
        "zero_point": stored_zp,
        "const_vals": const_vals if has_const else None,
        "axis": axis,
        "orig_dtype": orig_dtype,
        "shape": tuple(tensor.shape),
    }


def dequantize_tensor_int8_axis(meta: Dict[str, Any], target_device: Optional[str] = None) -> torch.Tensor:
    """Restores an axis-quantized INT8 tensor directly onto `target_device`."""
    orig_dtype = meta["orig_dtype"]
    q = meta["quantized"].to(target_device) if target_device else meta["quantized"]
    scale = meta["scale"].to(device=q.device, dtype=torch.float32)
    zp = meta["zero_point"].to(device=q.device, dtype=torch.float32)

    restored = (q.to(torch.float32) - zp) * scale
    if meta.get("const_vals") is not None:
        const_vals = meta["const_vals"].to(device=q.device, dtype=torch.float32)
        restored = torch.where(scale == 0.0, const_vals, restored)

    return restored.to(orig_dtype)


def quantize_tensor_int4_group(tensor: torch.Tensor, group_size: int = 32, axis: int = -1) -> Dict[str, Any]:
    """Group-wise 4-bit unsigned affine quantization along `axis` with 2-nibbles-per-byte packing."""
    orig_dtype = tensor.dtype
    orig_shape = tuple(tensor.shape)

    t = tensor.detach().to(torch.float32)
    norm_axis = axis if axis >= 0 else t.ndim + axis
    transposed = norm_axis != (t.ndim - 1)
    if transposed:
        t = t.transpose(norm_axis, -1).contiguous()
    work_shape = tuple(t.shape)

    axis_len = work_shape[-1]
    rem = axis_len % group_size
    if rem != 0:
        pad_len = group_size - rem
        pad = torch.zeros(*work_shape[:-1], pad_len, dtype=torch.float32)
        t = torch.cat([t, pad], dim=-1)

    groups = t.reshape(-1, group_size)
    g_min = groups.amin(dim=1, keepdim=True)
    g_max = groups.amax(dim=1, keepdim=True)
    span = g_max - g_min

    scale = torch.where(span < 1e-7, torch.ones_like(span), span / 15.0)
    q = torch.clamp(torch.round((groups - g_min) / scale), 0.0, 15.0).to(torch.uint8)
    q = torch.where(span < 1e-7, torch.zeros_like(q), q)

    q_flat = q.reshape(-1)
    if q_flat.numel() % 2 != 0:
        q_flat = torch.cat([q_flat, torch.zeros(1, dtype=torch.uint8)])

    even = q_flat[0::2]
    odd = q_flat[1::2]
    packed = ((even & 0x0F) << 4) | (odd & 0x0F)

    stored_scale = torch.where(span < 1e-7, torch.zeros_like(span), scale).squeeze(1).to(torch.float16)
    stored_min = g_min.squeeze(1).to(torch.float16)

    return {
        "packed": packed,
        "scale": stored_scale,
        "min_val": stored_min,
        "group_size": group_size,
        "axis": norm_axis if transposed else -1,
        "work_shape": work_shape,
        "padded_last": t.shape[-1],
        "orig_dtype": orig_dtype,
        "shape": orig_shape,
    }


def dequantize_tensor_int4_group(meta: Dict[str, Any], target_device: Optional[str] = None) -> torch.Tensor:
    """Unpacks and dequantizes a 4-bit group-quantized tensor onto `target_device`."""
    packed = meta["packed"].to(target_device) if target_device else meta["packed"]
    scale = meta["scale"].to(device=packed.device, dtype=torch.float32).unsqueeze(1)
    min_val = meta["min_val"].to(device=packed.device, dtype=torch.float32).unsqueeze(1)
    group_size = meta["group_size"]

    even = ((packed >> 4) & 0x0F).to(torch.float32)
    odd = (packed & 0x0F).to(torch.float32)
    unpacked = torch.stack([even, odd], dim=-1).reshape(-1)

    num_groups = scale.shape[0]
    q_groups = unpacked[: num_groups * group_size].view(num_groups, group_size)
    restored_groups = q_groups * scale + min_val

    work_shape = meta["work_shape"]
    padded_last = meta["padded_last"]
    restored = restored_groups.reshape(*work_shape[:-1], padded_last)[..., : work_shape[-1]]
    if meta.get("axis", -1) != -1:
        restored = restored.transpose(meta["axis"], -1).contiguous()
    return restored.to(meta["orig_dtype"])


def extract_cpu_kv_layers(past_key_values: Any) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Normalizes heterogeneous cache structures into a list of CPU (key, value) pairs."""
    cpu_kv: List[Tuple[torch.Tensor, torch.Tensor]] = []
    if hasattr(past_key_values, "layers"):  # Transformers v5+ DynamicCache
        for layer in past_key_values.layers:
            cpu_kv.append((layer.keys.detach().to("cpu"), layer.values.detach().to("cpu")))
    elif hasattr(past_key_values, "key_cache"):  # Transformers v4 DynamicCache
        for k, v in zip(past_key_values.key_cache, past_key_values.value_cache):
            cpu_kv.append((k.detach().to("cpu"), v.detach().to("cpu")))
    elif isinstance(past_key_values, (tuple, list)):
        for layer_k, layer_v in past_key_values:
            cpu_kv.append((layer_k.detach().to("cpu"), layer_v.detach().to("cpu")))
    else:
        raise TypeError(f"Unsupported cache structure: {type(past_key_values)}")
    return cpu_kv


def build_kv_cache(device_kv: List[Tuple[torch.Tensor, torch.Tensor]]) -> Any:
    """Reconstructs a Transformers DynamicCache (or legacy tuple) from (key, value) pairs."""
    if DynamicCache is not None:
        restored_cache = DynamicCache()
        for i, (k, v) in enumerate(device_kv):
            restored_cache.update(k, v, i)
        return restored_cache
    return tuple(device_kv)


def _validate_mode(mode: str) -> None:
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"Invalid mode '{mode}'. Choose one of {SUPPORTED_MODES}.")


def _encode_bytes(payload: bytes, compress: bool) -> bytes:
    if not compress:
        return payload
    return _ZLIB_MAGIC + zlib.compress(payload, level=1)


def _decode_bytes(payload: bytes) -> Tuple[bytes, bool]:
    if payload.startswith(_ZLIB_MAGIC):
        return zlib.decompress(payload[len(_ZLIB_MAGIC):]), True
    return payload, False


def _accumulate_error(
    orig_k: torch.Tensor,
    recon_k: torch.Tensor,
    orig_v: torch.Tensor,
    recon_v: torch.Tensor,
    max_abs_error: float,
    total_abs_error_sum: float,
    total_elements: int,
) -> Tuple[float, float, int]:
    err_k = (recon_k.to(orig_k.dtype) - orig_k).abs()
    err_v = (recon_v.to(orig_v.dtype) - orig_v).abs()
    max_abs_error = max(max_abs_error, err_k.max().item(), err_v.max().item())
    total_abs_error_sum += err_k.sum().item() + err_v.sum().item()
    total_elements += err_k.numel() + err_v.numel()
    return max_abs_error, total_abs_error_sum, total_elements


def _pack_kv_layers(
    cpu_kv: List[Tuple[torch.Tensor, torch.Tensor]],
    mode: str,
    compute_error_metrics: bool,
) -> Tuple[List[Dict[str, Any]], int, float, float]:
    """Packs CPU (key, value) tensors for the requested precision mode."""
    raw_tensor_bytes = 0
    packed_layers: List[Dict[str, Any]] = []
    max_abs_error = 0.0
    total_abs_error_sum = 0.0
    total_elements = 0

    for layer_k, layer_v in cpu_kv:
        if mode == "raw":
            raw_tensor_bytes += (
                layer_k.numel() * layer_k.element_size()
                + layer_v.numel() * layer_v.element_size()
            )
            packed_layers.append({"k": layer_k, "v": layer_v})

        elif mode == "fp16":
            k_fp16 = layer_k.to(torch.float16)
            v_fp16 = layer_v.to(torch.float16)
            raw_tensor_bytes += (k_fp16.numel() + v_fp16.numel()) * 2
            packed_layers.append({
                "k": k_fp16,
                "v": v_fp16,
                "orig_k_dtype": layer_k.dtype,
                "orig_v_dtype": layer_v.dtype,
            })
            if compute_error_metrics:
                max_abs_error, total_abs_error_sum, total_elements = _accumulate_error(
                    layer_k, k_fp16, layer_v, v_fp16, max_abs_error, total_abs_error_sum, total_elements
                )

        elif mode == "int8":
            meta_k = quantize_tensor_int8(layer_k)
            meta_v = quantize_tensor_int8(layer_v)
            raw_tensor_bytes += meta_k["quantized"].numel() + meta_v["quantized"].numel()
            packed_layers.append({"k_meta": meta_k, "v_meta": meta_v})
            if compute_error_metrics:
                k_recon = dequantize_tensor_int8(meta_k)
                v_recon = dequantize_tensor_int8(meta_v)
                max_abs_error, total_abs_error_sum, total_elements = _accumulate_error(
                    layer_k, k_recon, layer_v, v_recon, max_abs_error, total_abs_error_sum, total_elements
                )

        elif mode == "int8_kivi":
            # Keys: per-channel along seq_len (-2); Values: per-token along head_dim (-1)
            k_axis = -2 if layer_k.ndim >= 2 else -1
            meta_k = quantize_tensor_int8_axis(layer_k, axis=k_axis)
            meta_v = quantize_tensor_int8_axis(layer_v, axis=-1)
            raw_tensor_bytes += meta_k["quantized"].numel() + meta_v["quantized"].numel()
            packed_layers.append({"k_meta": meta_k, "v_meta": meta_v})
            if compute_error_metrics:
                k_recon = dequantize_tensor_int8_axis(meta_k)
                v_recon = dequantize_tensor_int8_axis(meta_v)
                max_abs_error, total_abs_error_sum, total_elements = _accumulate_error(
                    layer_k, k_recon, layer_v, v_recon, max_abs_error, total_abs_error_sum, total_elements
                )

        elif mode == "int4_group":
            k_axis = -2 if layer_k.ndim >= 2 else -1
            meta_k = quantize_tensor_int4_group(layer_k, group_size=32, axis=k_axis)
            meta_v = quantize_tensor_int4_group(layer_v, group_size=32, axis=-1)
            raw_tensor_bytes += meta_k["packed"].numel() + meta_v["packed"].numel()
            packed_layers.append({"k_meta": meta_k, "v_meta": meta_v})
            if compute_error_metrics:
                k_recon = dequantize_tensor_int4_group(meta_k)
                v_recon = dequantize_tensor_int4_group(meta_v)
                max_abs_error, total_abs_error_sum, total_elements = _accumulate_error(
                    layer_k, k_recon, layer_v, v_recon, max_abs_error, total_abs_error_sum, total_elements
                )

    mean_abs_error = (total_abs_error_sum / total_elements) if total_elements > 0 else 0.0
    return packed_layers, raw_tensor_bytes, max_abs_error, mean_abs_error


def _unpack_kv_layers(
    layers: List[Dict[str, Any]],
    mode: str,
    target_device: Optional[str] = None,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Restores packed layers directly onto `target_device`."""
    device_kv: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for layer in layers:
        if mode == "raw":
            k, v = layer["k"], layer["v"]
            device_kv.append((
                k.to(target_device) if target_device else k,
                v.to(target_device) if target_device else v,
            ))
        elif mode == "fp16":
            k = layer["k"].to(layer.get("orig_k_dtype", torch.float32))
            v = layer["v"].to(layer.get("orig_v_dtype", torch.float32))
            device_kv.append((
                k.to(target_device) if target_device else k,
                v.to(target_device) if target_device else v,
            ))
        elif mode == "int8":
            k = dequantize_tensor_int8(layer["k_meta"], target_device=target_device)
            v = dequantize_tensor_int8(layer["v_meta"], target_device=target_device)
            device_kv.append((k, v))
        elif mode == "int8_kivi":
            k = dequantize_tensor_int8_axis(layer["k_meta"], target_device=target_device)
            v = dequantize_tensor_int8_axis(layer["v_meta"], target_device=target_device)
            device_kv.append((k, v))
        elif mode == "int4_group":
            k = dequantize_tensor_int4_group(layer["k_meta"], target_device=target_device)
            v = dequantize_tensor_int4_group(layer["v_meta"], target_device=target_device)
            device_kv.append((k, v))
        else:
            raise ValueError(f"Unsupported serialized mode: '{mode}'")
    return device_kv


class KVCacheSerializer:
    """Serializer and Quantizer for LLM Key-Value Caches and Handover States."""

    @staticmethod
    def serialize_cache(
        past_key_values: Any,
        mode: str = "fp16",
        compute_error_metrics: bool = False,
        compress: bool = False,
    ) -> Tuple[bytes, Dict[str, Any]]:
        """Serializes raw KV-cache tensors into bytes with timing and size metrics."""
        _validate_mode(mode)

        t0 = time.perf_counter()
        cpu_kv = extract_cpu_kv_layers(past_key_values)
        num_layers = len(cpu_kv)
        seq_len = cpu_kv[0][0].shape[-2] if num_layers > 0 else 0

        packed_layers, raw_tensor_bytes, max_abs_error, mean_abs_error = _pack_kv_layers(
            cpu_kv, mode=mode, compute_error_metrics=compute_error_metrics
        )

        payload_dict = {
            "mode": mode,
            "num_layers": num_layers,
            "seq_len": seq_len,
            "layers": packed_layers,
        }

        buffer = io.BytesIO()
        torch.save(payload_dict, buffer)
        payload = _encode_bytes(buffer.getvalue(), compress=compress)
        serialization_time_ms = (time.perf_counter() - t0) * 1000.0

        total_bytes = len(payload)
        metadata_overhead_bytes = max(0, total_bytes - raw_tensor_bytes)

        metrics = {
            "mode": mode,
            "compressed": compress,
            "num_layers": num_layers,
            "seq_len": seq_len,
            "payload_bytes": total_bytes,
            "payload_mb": total_bytes / 1_000_000.0,
            "raw_tensor_bytes": raw_tensor_bytes,
            "raw_tensor_mb": raw_tensor_bytes / 1_000_000.0,
            "metadata_overhead_bytes": metadata_overhead_bytes,
            "metadata_overhead_pct": (metadata_overhead_bytes / total_bytes * 100.0) if total_bytes > 0 else 0.0,
            "serialization_time_ms": serialization_time_ms,
            "max_abs_error": max_abs_error,
            "mean_abs_error": mean_abs_error,
        }

        return payload, metrics

    @staticmethod
    def deserialize_cache(
        payload: bytes,
        target_device: Optional[str] = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        """Deserializes bytes into a restored KV-cache structure."""
        t0 = time.perf_counter()
        raw_bytes, was_compressed = _decode_bytes(payload)
        payload_dict = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=True)

        mode = payload_dict["mode"]
        num_layers = payload_dict["num_layers"]
        seq_len = payload_dict["seq_len"]
        device_kv = _unpack_kv_layers(payload_dict["layers"], mode=mode, target_device=target_device)
        restored_cache = build_kv_cache(device_kv)

        deserialization_time_ms = (time.perf_counter() - t0) * 1000.0
        stats = {
            "mode": mode,
            "compressed": was_compressed,
            "num_layers": num_layers,
            "seq_len": seq_len,
            "deserialization_time_ms": deserialization_time_ms,
        }
        return restored_cache, stats

    @classmethod
    def serialize_handover_state(
        cls,
        state_dict: Dict[str, Any],
        mode: str = "fp16",
        compute_error_metrics: bool = False,
        compress: bool = False,
    ) -> Tuple[bytes, Dict[str, Any]]:
        """Serializes the complete handover state in a single pass."""
        _validate_mode(mode)

        t0 = time.perf_counter()
        cpu_kv = extract_cpu_kv_layers(state_dict["kv_cache"])
        num_layers = len(cpu_kv)
        seq_len = cpu_kv[0][0].shape[-2] if num_layers > 0 else 0

        packed_layers, raw_tensor_bytes, max_abs_error, mean_abs_error = _pack_kv_layers(
            cpu_kv, mode=mode, compute_error_metrics=compute_error_metrics
        )

        combined_dict = {
            "format_version": 2,
            "model_name": state_dict.get("model_name"),
            "cached_token_ids": state_dict["cached_token_ids"].detach().to("cpu"),
            "pending_token_id": state_dict["pending_token_id"].detach().to("cpu"),
            "generated_token_ids": state_dict.get("generated_token_ids", []),
            "mode": mode,
            "num_layers": state_dict.get("num_layers", num_layers),
            "kv_seq_len": state_dict.get("kv_seq_len", seq_len),
            "layers": packed_layers,
        }

        buffer = io.BytesIO()
        torch.save(combined_dict, buffer)
        total_payload = _encode_bytes(buffer.getvalue(), compress=compress)
        total_time_ms = (time.perf_counter() - t0) * 1000.0

        total_bytes = len(total_payload)
        metadata_overhead_bytes = max(0, total_bytes - raw_tensor_bytes)

        metrics = {
            "mode": mode,
            "compressed": compress,
            "num_layers": num_layers,
            "seq_len": seq_len,
            "payload_bytes": total_bytes,
            "payload_mb": total_bytes / 1_000_000.0,
            "raw_tensor_bytes": raw_tensor_bytes,
            "raw_tensor_mb": raw_tensor_bytes / 1_000_000.0,
            "metadata_overhead_bytes": metadata_overhead_bytes,
            "metadata_overhead_pct": (metadata_overhead_bytes / total_bytes * 100.0) if total_bytes > 0 else 0.0,
            "serialization_time_ms": total_time_ms,
            "max_abs_error": max_abs_error,
            "mean_abs_error": mean_abs_error,
            "total_state_bytes": total_bytes,
            "total_state_mb": total_bytes / 1_000_000.0,
            "total_serialization_time_ms": total_time_ms,
        }

        return total_payload, metrics

    @classmethod
    def deserialize_handover_state(
        cls,
        payload: bytes,
        target_device: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Deserializes a complete handover state payload directly onto `target_device`."""
        t0 = time.perf_counter()
        raw_bytes, was_compressed = _decode_bytes(payload)
        combined_dict = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=True)

        if "layers" in combined_dict:
            mode = combined_dict["mode"]
            device_kv = _unpack_kv_layers(combined_dict["layers"], mode=mode, target_device=target_device)
        elif "kv_payload" in combined_dict:
            mode = combined_dict["mode"]
            inner_bytes, _ = _decode_bytes(combined_dict["kv_payload"])
            inner = torch.load(io.BytesIO(inner_bytes), map_location="cpu", weights_only=True)
            device_kv = _unpack_kv_layers(inner["layers"], mode=mode, target_device=target_device)
        elif "kv_cache" in combined_dict:
            mode = "raw"
            device_kv = [
                (
                    k.to(target_device) if target_device else k,
                    v.to(target_device) if target_device else v,
                )
                for k, v in combined_dict["kv_cache"]
            ]
        else:
            raise ValueError("Unrecognized handover state payload format.")

        cached_tokens = combined_dict["cached_token_ids"]
        pending_token = combined_dict["pending_token_id"]
        if target_device:
            cached_tokens = cached_tokens.to(target_device)
            pending_token = pending_token.to(target_device)

        kv_seq_len = device_kv[0][0].shape[-2] if device_kv else 0
        state_dict = {
            "model_name": combined_dict.get("model_name"),
            "cached_token_ids": cached_tokens,
            "pending_token_id": pending_token,
            "generated_token_ids": combined_dict.get("generated_token_ids", []),
            "kv_cache": tuple(device_kv),
            "num_layers": len(device_kv),
            "kv_seq_len": combined_dict.get("kv_seq_len", kv_seq_len),
        }

        total_deserialization_time_ms = (time.perf_counter() - t0) * 1000.0
        stats = {
            "mode": mode,
            "compressed": was_compressed,
            "total_deserialization_time_ms": total_deserialization_time_ms,
            "kv_deserialization_time_ms": total_deserialization_time_ms,
        }

        return state_dict, stats
