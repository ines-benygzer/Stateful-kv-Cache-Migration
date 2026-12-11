"""Fast unit tests for hardware telemetry and cross-device serialization."""

import os
import sys
import time
import unittest

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from core.telemetry import EnergyMonitor, measure_operation


class TestTelemetry(unittest.TestCase):

    def test_energy_monitor_fallback_on_cpu(self):
        with EnergyMonitor(device="cpu", fallback_power_w=12.5) as mon:
            time.sleep(0.02)

        self.assertIsNotNone(mon.result)
        self.assertGreaterEqual(mon.result.duration_ms, 15.0)
        self.assertEqual(mon.result.mean_power_w, 12.5)
        self.assertGreater(mon.result.energy_joules, 0.0)
        self.assertEqual(mon.result.power_source, "profile_fallback")
        self.assertGreater(mon.result.rss_mb, 0.0)

    def test_measure_operation_helper(self):
        val, sample = measure_operation("cpu", lambda: sum(range(1000)), fallback_power_w=10.0)
        self.assertEqual(val, 499500)
        self.assertGreater(sample.duration_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
