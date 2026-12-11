"""Fast unit tests for TCP transport framing and CloudWorkerServer RPC lifecycle."""

import os
import sys
import threading
import unittest
import torch

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from core.serializer import KVCacheSerializer
from core.transport import CloudWorkerServer, EdgeHandoverClient


class _DummyConfig:
    num_hidden_layers = 2


class _DummyModel:
    config = _DummyConfig()


class _FakeWorker:
    """Lightweight stub matching InferenceWorker interface to test TCP transport without loading LLM."""
    def __init__(self):
        self.worker_id = "FakeCloudTCP"
        self.device = "cpu"
        self.model_name = "dummy-model"
        self.model = _DummyModel()
        self.tokenizer = object()

    def load_model(self):
        pass

    def import_state(self, payload: bytes):
        state, stats = KVCacheSerializer.deserialize_handover_state(payload, target_device="cpu")
        return (
            state["cached_token_ids"],
            state["kv_cache"],
            state["pending_token_id"],
            state["generated_token_ids"],
            stats["total_deserialization_time_ms"],
        )

    def generate(self, prompt_token_ids=None, cached_token_ids=None, past_key_values=None, pending_token_id=None, max_new_tokens=1):
        return {
            "generated_token_ids": [10 + i for i in range(max_new_tokens)],
            "full_text": "dummy output",
            "prefill_time_ms": 12.5 if prompt_token_ids is not None else 0.0,
            "step_latencies_ms": [2.0 for _ in range(max_new_tokens)],
        }


class TestTCPTransport(unittest.TestCase):

    def test_ping_resume_and_cold_reprefill_over_tcp(self):
        server = CloudWorkerServer(host="127.0.0.1", port=0)
        server.worker = _FakeWorker()
        port = server.start(preload_model=False)
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()

        try:
            client = EdgeHandoverClient(host="127.0.0.1", port=port)
            pong = client.ping()
            self.assertEqual(pong["status"], "ok")
            self.assertEqual(pong["worker_id"], "FakeCloudTCP")

            # Synthetic 2-layer KV payload
            kv = tuple(
                (torch.randn(1, 2, 16, 32), torch.randn(1, 2, 16, 32))
                for _ in range(2)
            )
            state = {
                "model_name": "dummy-model",
                "cached_token_ids": torch.randint(0, 100, (1, 16)),
                "pending_token_id": torch.tensor([[7]]),
                "generated_token_ids": [],
                "kv_cache": kv,
            }
            payload, metrics = KVCacheSerializer.serialize_handover_state(state, mode="int8_kivi")
            res_stateful = client.handover_stateful(
                payload, export_ms=metrics["total_serialization_time_ms"], max_new_tokens=4
            )
            self.assertEqual(res_stateful["op"], "resume_state")
            self.assertEqual(res_stateful["generated_token_ids"], [10, 11, 12, 13])
            self.assertGreater(res_stateful["measured_ttfrt_ms"], 0.0)

            res_cold = client.handover_cold_reprefill(state["cached_token_ids"], max_new_tokens=4)
            self.assertEqual(res_cold["op"], "cold_reprefill")
            self.assertEqual(res_cold["prefill_ms"], 12.5)
            self.assertEqual(res_cold["generated_token_ids"], [10, 11, 12, 13])

            client.shutdown()
        finally:
            server.stop()
            t.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
