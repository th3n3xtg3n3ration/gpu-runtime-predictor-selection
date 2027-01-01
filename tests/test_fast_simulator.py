"""The fast simulator must give the same schedule as the original one."""
import importlib.util
import unittest

from src.study import ROOT, jobs_of

spec = importlib.util.spec_from_file_location("check_simulator", ROOT / "scripts" / "check_simulator.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


class FastSimulatorTest(unittest.TestCase):
    def test_same_turnaround_times(self):
        for workload, nodes in (("Venus-06", "helios"), ("Alibaba", "alibaba")):
            s = jobs_of(workload, 2.0).iloc[:600]
            s = s.assign(submit_time=s.submit_time / 20)  # a long queue, so that the order matters
            for policy in ("fifo", "fewest_gpus", "true_runtime", "rf_cat"):
                for backfill in (False, True):
                    with self.subTest(workload=workload, policy=policy, backfill=backfill):
                        self.assertLess(check.largest_difference(s, policy, nodes, backfill), 1e-6)


if __name__ == "__main__":
    unittest.main()
