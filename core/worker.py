"""Inference Worker Runtime with Exact Stateful KV-Cache Handover.

Explicit State Invariant:
-------------------------
Let S = [t_0, t_1, ..., t_{K-1}] be the sequence of tokens already processed by the model.
- `past_key_values` contains key-value states for exactly S[:K] (sequence length = K).
- `pending_token_id` is the token t_K chosen from logits at step K-1, ready to be processed.
  It is NOT YET present in `past_key_values`.
- On resumption, the destination worker feeds `pending_token_id` with `past_key_values`,
  ensuring no token is processed twice and no token is skipped.
"""

from typing import Dict, Any, Optional, List, Tuple
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer

from core.serializer import KVCacheSerializer, extract_cpu_kv_layers, build_kv_cache


def _sync_device(device: str) -> None:
    """Synchronizes async accelerator streams (CUDA/MPS) for accurate wall-clock timing."""
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device == "mps" and hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.synchronize()


class InferenceWorker:
    def __init__(
        self,
        worker_id: str,
        model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        device: Optional[str] = None,
        torch_dtype: torch.dtype = torch.float32,
    ):
        self.worker_id = worker_id
        self.model_name = model_name

        # Select device: CUDA if available, else Metal (mps), else CPU
        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device

        self.torch_dtype = torch_dtype
        self.model: Optional[PreTrainedModel] = None
        self.tokenizer: Optional[PreTrainedTokenizer] = None

    def load_model(self):
        """Loads model and tokenizer onto target device using local files first."""
        print(f"[{self.worker_id}] Loading {self.model_name} onto {self.device}...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                dtype=self.torch_dtype,
                local_files_only=True,
            ).to(self.device)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                dtype=self.torch_dtype,
            ).to(self.device)
        self.model.eval()
        print(f"[{self.worker_id}] Model loaded successfully.")

    def prefill_ids(self, prompt_token_ids: torch.Tensor) -> Tuple[torch.Tensor, Any, torch.Tensor, float]:
        """Runs initial prefill directly from token IDs (used for COLD_REPREFILL handover)."""
        if self.model is None or self.tokenizer is None:
            self.load_model()

        prompt_token_ids = prompt_token_ids.to(self.device)
        _sync_device(self.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = self.model(input_ids=prompt_token_ids, use_cache=True)
            next_token_logits = outputs.logits[:, -1, :]
            first_generated_token_id = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        _sync_device(self.device)
        prefill_time_ms = (time.perf_counter() - t0) * 1000.0
        return prompt_token_ids, outputs.past_key_values, first_generated_token_id, prefill_time_ms

    def prefill(self, prompt: str) -> Tuple[torch.Tensor, Any, torch.Tensor, float]:
        """Runs the initial prompt prefill pass.

        Returns:
            prompt_token_ids: 2D tensor of prompt tokens (shape [1, P]).
            past_key_values: KV-cache containing all P tokens.
            first_generated_token_id: Token selected from prompt's final logits (shape [1, 1]).
            prefill_time_ms: Measured prefill wall-clock time in milliseconds.
        """
        if self.model is None or self.tokenizer is None:
            self.load_model()

        inputs = self.tokenizer(prompt, return_tensors="pt")
        return self.prefill_ids(inputs["input_ids"])

    def generate(
        self,
        prompt: Optional[str] = None,
        prompt_token_ids: Optional[torch.Tensor] = None,
        cached_token_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[Any] = None,
        pending_token_id: Optional[torch.Tensor] = None,
        max_new_tokens: int = 20,
        stop_on_eos: bool = False,
    ) -> Dict[str, Any]:
        """Generates tokens using an explicit state invariant."""
        if self.model is None or self.tokenizer is None:
            self.load_model()

        step_latencies: List[float] = []
        newly_generated_ids: List[int] = []

        if past_key_values is None:
            if prompt_token_ids is not None:
                cached_token_ids, past_key_values, pending_token, prefill_time_ms = self.prefill_ids(prompt_token_ids)
            else:
                assert prompt is not None, "Prompt or prompt_token_ids required for cold generation"
                cached_token_ids, past_key_values, pending_token, prefill_time_ms = self.prefill(prompt)
            print(f"[{self.worker_id}] Prefill for {cached_token_ids.shape[1]} tokens in {prefill_time_ms:.2f} ms")
        else:
            assert cached_token_ids is not None and pending_token_id is not None
            prefill_time_ms = 0.0
            pending_token = pending_token_id.to(self.device)
            cached_token_ids = cached_token_ids.to(self.device)
            print(f"[{self.worker_id}] Resumed generation with {cached_token_ids.shape[1]} cached tokens.")

        eos_token_id = getattr(self.tokenizer, "eos_token_id", None)

        # Autoregressive decoding loop:
        # Each iteration processes `pending_token`, caches it, and samples the next `pending_token`.
        with torch.no_grad():
            for _ in range(max_new_tokens):
                _sync_device(self.device)
                t_step_start = time.perf_counter()

                current_token_val = pending_token.item()
                newly_generated_ids.append(current_token_val)
                cached_token_ids = torch.cat([cached_token_ids, pending_token], dim=-1)

                outputs = self.model(
                    input_ids=pending_token,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                _sync_device(self.device)
                step_latencies.append((time.perf_counter() - t_step_start) * 1000.0)

                past_key_values = outputs.past_key_values
                next_token_logits = outputs.logits[:, -1, :]
                pending_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

                if stop_on_eos and eos_token_id is not None and current_token_val == eos_token_id:
                    break

        generated_text = self.tokenizer.decode(newly_generated_ids, skip_special_tokens=True)
        full_text = self.tokenizer.decode(cached_token_ids[0], skip_special_tokens=True)

        return {
            "cached_token_ids": cached_token_ids,
            "past_key_values": past_key_values,
            "pending_token_id": pending_token,
            "generated_token_ids": newly_generated_ids,
            "generated_text": generated_text,
            "full_text": full_text,
            "prefill_time_ms": prefill_time_ms,
            "step_latencies_ms": step_latencies,
            "mean_step_latency_ms": sum(step_latencies) / len(step_latencies) if step_latencies else 0.0,
        }

    def export_state(
        self,
        cached_token_ids: torch.Tensor,
        past_key_values: Any,
        pending_token_id: torch.Tensor,
        generated_token_ids: Optional[List[int]] = None,
        mode: str = "raw",
        compute_error_metrics: bool = False,
        compress: bool = False,
        return_metrics: bool = False,
    ) -> Any:
        """Serializes the exact state tuple using `KVCacheSerializer`."""
        cpu_kv = extract_cpu_kv_layers(past_key_values)
        kv_seq_len = cpu_kv[0][0].shape[-2] if cpu_kv else 0
        assert kv_seq_len == cached_token_ids.shape[1], (
            f"Invariant violation: KV cache seq_len ({kv_seq_len}) != cached_token_ids ({cached_token_ids.shape[1]})"
        )

        state_dict = {
            "model_name": self.model_name,
            "cached_token_ids": cached_token_ids,
            "pending_token_id": pending_token_id,
            "generated_token_ids": generated_token_ids or [],
            "kv_cache": tuple(cpu_kv),
            "num_layers": len(cpu_kv),
            "kv_seq_len": kv_seq_len,
        }

        payload, metrics = KVCacheSerializer.serialize_handover_state(
            state_dict,
            mode=mode,
            compute_error_metrics=compute_error_metrics,
            compress=compress,
        )

        payload_size_kb = len(payload) / 1024.0
        print(
            f"[{self.worker_id}] State exported ({mode}): {payload_size_kb:.2f} KB "
            f"(seq_len={kv_seq_len}) in {metrics['total_serialization_time_ms']:.2f} ms"
        )

        if return_metrics:
            return payload, metrics
        return payload

    def import_state(self, payload: bytes) -> Tuple[torch.Tensor, Any, torch.Tensor, List[int], float]:
        """Deserializes payload, validates model compatibility, and reconstructs KV cache."""
        if self.model is None or self.tokenizer is None:
            self.load_model()

        state_dict, stats = KVCacheSerializer.deserialize_handover_state(
            payload, target_device=self.device
        )

        payload_model = state_dict.get("model_name")
        if payload_model and payload_model != self.model_name:
            print(f"[{self.worker_id}] WARNING: Migrating state from {payload_model} to {self.model_name}")

        cached_token_ids = state_dict["cached_token_ids"]
        pending_token_id = state_dict["pending_token_id"]
        prior_generated_ids = state_dict.get("generated_token_ids", [])
        device_kv = state_dict["kv_cache"]

        expected_layers = self.model.config.num_hidden_layers
        if len(device_kv) != expected_layers:
            raise ValueError(
                f"Layer mismatch: imported {len(device_kv)} layers, destination model requires {expected_layers}"
            )

        kv_seq_len = device_kv[0][0].shape[-2] if device_kv else 0
        if kv_seq_len != cached_token_ids.shape[1]:
            raise ValueError(
                f"State corruption: KV length ({kv_seq_len}) != cached tokens ({cached_token_ids.shape[1]})"
            )

        past_key_values = build_kv_cache(list(device_kv))
        import_time_ms = stats["total_deserialization_time_ms"]

        print(
            f"[{self.worker_id}] State imported ({stats['mode']}): "
            f"{cached_token_ids.shape[1]} tokens in {import_time_ms:.2f} ms"
        )

        return cached_token_ids, past_key_values, pending_token_id, prior_generated_ids, import_time_ms
