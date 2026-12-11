"""Fast unit tests for all KV-cache quantization and compression modes (no model download)."""

import os
import sys
import unittest
import torch

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from core.serializer import (
    KVCacheSerializer,
    quantize_tensor_int8,
    dequantize_tensor_int8,
    quantize_tensor_int8_axis,
    dequantize_tensor_int8_axis,
    quantize_tensor_int4_group,
    dequantize_tensor_int4_group,
)


class TestKVQuantizationModes(unittest.TestCase):

    def test_kivi_beats_per_tensor_on_channel_outliers(self):
        """Keys with channel-wise outliers should have lower MAE under int8_kivi than per-tensor int8."""
        torch.manual_seed(7)
        # [B=1, H=2, S=128, D=64] with two channels 50x larger than others
        k = torch.randn(1, 2, 128, 64, dtype=torch.float32) * 0.2
        k[:, :, :, 0] *= 100.0
        k[:, :, :, 17] *= 80.0

        t_meta = quantize_tensor_int8(k)
        t_recon = dequantize_tensor_int8(t_meta)
        per_tensor_mae = (k - t_recon).abs().mean().item()

        k_meta = quantize_tensor_int8_axis(k, axis=-2)
        k_recon = dequantize_tensor_int8_axis(k_meta)
        kivi_mae = (k - k_recon).abs().mean().item()

        self.assertEqual(k_recon.shape, k.shape)
        self.assertEqual(k_recon.dtype, k.dtype)
        self.assertLess(kivi_mae, per_tensor_mae * 0.25)

    def test_int4_group_packing_and_non_divisible_shape(self):
        """Verifies 2-nibble-per-byte int4 packing, accuracy, and padding on non-divisible sizes."""
        torch.manual_seed(11)
        x = torch.randn(1, 2, 37, 64, dtype=torch.float32)
        meta = quantize_tensor_int4_group(x, group_size=32)
        recon = dequantize_tensor_int4_group(meta)

        self.assertEqual(recon.shape, x.shape)
        self.assertEqual(recon.dtype, x.dtype)
        self.assertTrue(torch.isfinite(recon).all())
        # Packed uint8 bytes should be ~half the number of elements
        self.assertLessEqual(meta["packed"].numel(), (x.numel() + 32) // 2 + 1)
        self.assertLess((x - recon).abs().mean().item(), 0.25)

    def test_constant_slices_in_axis_and_int4(self):
        x = torch.full((1, 2, 16, 64), 4.25, dtype=torch.float32)
        m_axis = quantize_tensor_int8_axis(x, axis=-2)
        r_axis = dequantize_tensor_int8_axis(m_axis)
        self.assertTrue(torch.equal(x, r_axis))

        m_int4 = quantize_tensor_int4_group(x, group_size=32)
        r_int4 = dequantize_tensor_int4_group(m_int4)
        self.assertTrue(torch.equal(x, r_int4))

    def test_all_serializer_modes_and_zlib_roundtrip(self):
        torch.manual_seed(3)
        layers = 4
        seq_len = 64
        kv = tuple(
            (
                torch.randn(1, 2, seq_len, 64, dtype=torch.float32),
                torch.randn(1, 2, seq_len, 64, dtype=torch.float32),
            )
            for _ in range(layers)
        )
        state = {
            "model_name": "synthetic-test",
            "cached_token_ids": torch.randint(0, 100, (1, seq_len)),
            "pending_token_id": torch.tensor([[42]]),
            "generated_token_ids": [1, 2, 3],
            "kv_cache": kv,
        }

        sizes = {}
        for mode in ("raw", "fp16", "int8", "int8_kivi", "int4_group"):
            for compress in (False, True):
                payload, metrics = KVCacheSerializer.serialize_handover_state(
                    state, mode=mode, compute_error_metrics=True, compress=compress
                )
                restored, stats = KVCacheSerializer.deserialize_handover_state(payload)
                self.assertEqual(stats["mode"], mode)
                self.assertEqual(stats["compressed"], compress)
                self.assertEqual(len(restored["kv_cache"]), layers)
                self.assertEqual(restored["kv_cache"][0][0].shape, (1, 2, seq_len, 64))
                self.assertTrue(torch.equal(restored["cached_token_ids"], state["cached_token_ids"]))
                self.assertTrue(torch.equal(restored["pending_token_id"], state["pending_token_id"]))
                if not compress:
                    sizes[mode] = metrics["total_state_bytes"]

        # Verify compression hierarchy: int4_group < int8_kivi ~ int8 < fp16 < raw
        self.assertLess(sizes["int4_group"], sizes["int8_kivi"])
        self.assertLess(sizes["int8_kivi"], sizes["fp16"])
        self.assertLess(sizes["fp16"], sizes["raw"])


if __name__ == "__main__":
    unittest.main()
