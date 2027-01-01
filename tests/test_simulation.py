"""
tests/test_simulation.py

Unit tests for src.simulation.

Verifies the correctness of the discrete-event simulator and 
scheduling policies (FIFO, SJF) using deterministic workloads.
"""
import unittest
import numpy as np
import pandas as pd
from src.simulation import (
    ClusterSimulator,
    DegeneratePredictionError,
    FIFOScheduler,
    Machine,
    MultiNodeClusterSimulator,
    SJFPredScheduler,
    SJFScheduler,
    SRFScheduler,
    provision_heterogeneous_gpu_cluster,
)
from src.simulation.multi_node_simulator import JobEvent, _finite, _gpu_request

class TestSimulation(unittest.TestCase):
    def test_fifo_logic(self):
        """Test First-In-First-Out (FIFO) scheduling logic."""
        jobs = pd.DataFrame({
            "job_id": [1, 2],
            "submit_time": [0.0, 5.0],
            "runtime": [10.0, 10.0]
        })
        sim = ClusterSimulator(FIFOScheduler())
        res = sim.run(jobs)
        
        # FIFO: Job 1 starts at 0, ends at 10. Job 2 starts at 10 (since 10 > 5), ends at 20.
        self.assertEqual(res.iloc[0]["start_time"], 0.0)
        self.assertEqual(res.iloc[1]["start_time"], 10.0)
        self.assertEqual(res.iloc[1]["completion_time"], 20.0)

    def test_sjf_logic(self):
        """Test Shortest-Job-First (SJF) scheduling logic."""
        jobs = pd.DataFrame({
            "job_id": [1, 2],
            "submit_time": [0.0, 0.0],
            "runtime": [20.0, 5.0]
        })
        sim = ClusterSimulator(SJFScheduler())
        res = sim.run(jobs)
        
        # SJF: Job 2 (runtime 5) should go first
        self.assertEqual(res.iloc[0]["job_id"], 2)
        self.assertEqual(res.iloc[0]["completion_time"], 5.0)
        self.assertEqual(res.iloc[1]["job_id"], 1)
        self.assertEqual(res.iloc[1]["start_time"], 5.0)

    def test_multinode_simulator_uses_additional_machine(self):
        """Multi-node simulator should place concurrent jobs on separate machines when possible."""
        jobs = pd.DataFrame({
            "job_id": [1, 2],
            "submit_time": [0.0, 0.0],
            "runtime": [10.0, 10.0],
            "num_cpu": [2.0, 2.0],
            "num_gpu": [1.0, 1.0],
        })
        machines = [
            Machine(machine_id=0, cpu_capacity=8.0, gpu_capacity=1.0),
            Machine(machine_id=1, cpu_capacity=8.0, gpu_capacity=1.0),
        ]

        sim = MultiNodeClusterSimulator(FIFOScheduler(), machines)
        res = sim.run(jobs).sort_values("job_id").reset_index(drop=True)

        self.assertEqual(res["start_time"].tolist(), [0.0, 0.0])
        self.assertEqual(sorted(res["machine_id"].tolist()), [0, 1])

    def test_provision_heterogeneous_gpu_cluster_counts(self):
        """Provisioned heterogeneous cluster should return the requested machine mix."""
        machines = provision_heterogeneous_gpu_cluster(n_high=2, n_mid=3, n_cpu=1)

        self.assertEqual(len(machines), 6)
        self.assertEqual([m.gpu_capacity for m in machines[:2]], [8.0, 8.0])
        self.assertEqual([m.gpu_capacity for m in machines[2:5]], [2.0, 2.0, 2.0])
        self.assertEqual(machines[5].gpu_capacity, 0.0)

    def test_multinode_simulator_rejects_job_exceeding_every_machine(self):
        """A job that no single machine can ever fit must fail fast, not
        block the queue forever."""
        jobs = pd.DataFrame({
            "job_id": [1],
            "submit_time": [0.0],
            "runtime": [10.0],
            "num_cpu": [16.0],
            "num_gpu": [1.0],
        })
        machines = [Machine(machine_id=0, cpu_capacity=8.0, gpu_capacity=1.0)]
        sim = MultiNodeClusterSimulator(FIFOScheduler(), machines)

        with self.assertRaises(ValueError):
            sim.run(jobs)

    def test_multinode_simulator_rejects_job_no_single_machine_can_satisfy_together(self):
        """A job whose CPU need fits one machine and GPU need fits another,
        but no single machine offers both, must fail the pre-flight check —
        not just a check against each resource's cluster-wide max."""
        jobs = pd.DataFrame({
            "job_id": [1],
            "submit_time": [0.0],
            "runtime": [10.0],
            "num_cpu": [100.0],
            "num_gpu": [8.0],
        })
        machines = [
            Machine(machine_id=0, cpu_capacity=128.0, gpu_capacity=0.0),
            Machine(machine_id=1, cpu_capacity=16.0, gpu_capacity=8.0),
        ]
        sim = MultiNodeClusterSimulator(FIFOScheduler(), machines)

        with self.assertRaises(ValueError):
            sim.run(jobs)

    def test_multinode_simulator_handles_duplicate_input_index(self):
        """pending_df.drop(row.name) removes every row sharing that index
        label. A jobs frame with duplicate index labels (e.g. concatenated
        splits without ignore_index=True) must not silently over-remove
        unrelated jobs when two same-labeled rows are pending together."""
        part1 = pd.DataFrame({
            "job_id": [1, 2], "submit_time": [0.0, 0.0],
            "runtime": [100.0, 100.0], "num_cpu": [1.0, 1.0], "num_gpu": [0.0, 0.0],
        })
        part2 = pd.DataFrame({
            "job_id": [3, 4], "submit_time": [0.0, 0.0],
            "runtime": [100.0, 100.0], "num_cpu": [1.0, 1.0], "num_gpu": [0.0, 0.0],
        })
        jobs = pd.concat([part1, part2])  # index [0, 1, 0, 1] — duplicated
        machines = [Machine(machine_id=0, cpu_capacity=1.0, gpu_capacity=0.0)]
        sim = MultiNodeClusterSimulator(FIFOScheduler(), machines)

        res = sim.run(jobs)

        self.assertEqual(sorted(res["job_id"].tolist()), [1, 2, 3, 4])

    def test_sjfpred_validate_workload_rejects_missing_column(self):
        """SJF-Pred needs 'predicted_runtime' to rank jobs at all."""
        jobs = pd.DataFrame({"job_id": [1, 2], "submit_time": [0.0, 1.0], "runtime": [1.0, 1.0]})
        with self.assertRaises(ValueError):
            SJFPredScheduler().validate_workload(jobs)

    def test_sjfpred_validate_workload_rejects_constant_column(self):
        """A constant predicted_runtime makes idxmin always return the same
        row, silently degenerating SJF-Pred to arrival order."""
        jobs = pd.DataFrame({
            "job_id": [1, 2, 3],
            "predicted_runtime": [5.0, 5.0, 5.0],
        })
        with self.assertRaises(DegeneratePredictionError):
            SJFPredScheduler().validate_workload(jobs)

    def test_sjfpred_validate_workload_rejects_all_nan_column(self):
        """An all-NaN predicted_runtime can rank nothing."""
        jobs = pd.DataFrame({
            "job_id": [1, 2],
            "predicted_runtime": [float("nan"), float("nan")],
        })
        with self.assertRaises(DegeneratePredictionError):
            SJFPredScheduler().validate_workload(jobs)

    def test_sjfpred_validate_workload_accepts_varied_column(self):
        """A column with real spread should pass validation without raising."""
        jobs = pd.DataFrame({
            "job_id": [1, 2, 3],
            "predicted_runtime": [1.0, 5.0, 9.0],
        })
        SJFPredScheduler().validate_workload(jobs)  # must not raise


class TestBackfill(unittest.TestCase):
    """EASY backfilling: a job blocked only by insufficient *current*
    capacity must not stall jobs behind it that (a) fit right now and
    (b) will finish before the blocked job's reservation time."""

    def _three_job_workload(self, c_runtime: float) -> pd.DataFrame:
        # A: submit=0, runs 0->10, uses 2/4 cpu, leaving 2 free.
        # B: submit=1, needs 3 cpu (only 2 free) -> blocked; reservation is
        #    when A frees its 2 cpu at t=10.
        # C: submit=1, needs 2 cpu (fits in the 2 free right now).
        return pd.DataFrame({
            "job_id": ["A", "B", "C"],
            "submit_time": [0.0, 1.0, 1.0],
            "runtime": [10.0, 8.0, c_runtime],
            "num_cpu": [2.0, 3.0, 2.0],
            "num_gpu": [0.0, 0.0, 0.0],
        })

    def test_backfill_false_blocks_behind_the_head_job(self):
        """Without backfill, C never gets a chance while B is stuck, even
        though C alone would fit in the capacity A leaves free."""
        jobs = self._three_job_workload(c_runtime=5.0)
        machines = [Machine(machine_id=0, cpu_capacity=4.0, gpu_capacity=0.0)]
        sim = MultiNodeClusterSimulator(FIFOScheduler(), machines, backfill=False)
        res = sim.run(jobs).set_index("job_id")

        self.assertEqual(res.loc["B", "start_time"], 10.0)
        self.assertEqual(res.loc["C", "start_time"], 18.0)

    def test_backfill_true_starts_eligible_job_early_without_delaying_head(self):
        """With backfill, C (finishes at 6, before B's reservation at 10)
        starts immediately; B's own start time is unchanged."""
        jobs = self._three_job_workload(c_runtime=5.0)
        machines = [Machine(machine_id=0, cpu_capacity=4.0, gpu_capacity=0.0)]
        sim = MultiNodeClusterSimulator(FIFOScheduler(), machines, backfill=True)
        res = sim.run(jobs).set_index("job_id")

        self.assertEqual(res.loc["C", "start_time"], 1.0)
        self.assertEqual(res.loc["B", "start_time"], 10.0)

    def test_backfill_rejects_a_candidate_that_would_delay_the_reservation(self):
        """A candidate that would still be running past the head job's
        reservation must not backfill, even with backfill=True."""
        jobs = self._three_job_workload(c_runtime=20.0)  # would finish at 21, past t=10
        machines = [Machine(machine_id=0, cpu_capacity=4.0, gpu_capacity=0.0)]
        sim = MultiNodeClusterSimulator(FIFOScheduler(), machines, backfill=True)
        res = sim.run(jobs).set_index("job_id")

        self.assertEqual(res.loc["B", "start_time"], 10.0)
        self.assertGreaterEqual(res.loc["C", "start_time"], 10.0)

    def test_backfill_commit_uses_the_backfill_machine_not_the_blocked_one(self):
        """The backfilled job's full result row — not just start_time — must
        reflect the machine it actually landed on. A 2-machine layout where
        the backfill candidate fits only on the machine the head job is NOT
        blocked on catches a _commit call wired to the wrong Machine object."""
        jobs = pd.DataFrame({
            "job_id": ["A", "B", "C"],
            "submit_time": [0.0, 1.0, 1.0],
            "runtime": [10.0, 8.0, 3.0],
            "num_cpu": [2.0, 2.0, 1.0],
            "num_gpu": [0.0, 0.0, 0.0],
        })
        machines = [
            Machine(machine_id=0, cpu_capacity=2.0, gpu_capacity=0.0),  # A/B's machine
            Machine(machine_id=1, cpu_capacity=1.0, gpu_capacity=0.0),  # idle, only C fits here
        ]
        sim = MultiNodeClusterSimulator(FIFOScheduler(), machines, backfill=True)
        res = sim.run(jobs).set_index("job_id")

        c = res.loc["C"]
        self.assertEqual(c["machine_id"], 1)
        self.assertEqual(c["start_time"], 1.0)
        self.assertEqual(c["completion_time"], 4.0)
        self.assertEqual(c["waiting_time"], 0.0)
        self.assertEqual(c["turnaround_time"], 3.0)
        self.assertEqual(c["slowdown"], 1.0)

    def test_try_backfill_walks_past_ineligible_candidates_by_priority(self):
        """_try_backfill must skip a candidate that doesn't currently fit,
        then skip a candidate that fits but would delay the reservation,
        before landing on the one that's actually eligible — not just
        return (or fail to return) the first candidate tried."""
        jobs = pd.DataFrame({
            "job_id": ["H", "B", "D", "E", "F"],
            "submit_time": [0.0, 1.0, 1.0, 1.0, 1.0],
            "runtime": [10.0, 8.0, 5.0, 20.0, 3.0],
            "num_cpu": [2.0, 3.0, 3.0, 2.0, 1.0],
            "num_gpu": [0.0, 0.0, 0.0, 0.0, 0.0],
        })
        # H: 0->10, uses 2/4 cpu. B (head): needs 3, only 2 free -> blocked,
        # reservation at t=10. D: needs 3 (only 2 free) -> doesn't fit now,
        # skip. E: needs 2 (fits) but runs until 21, past reservation ->
        # skip. F: needs 1 (fits) and finishes at 4, before reservation ->
        # backfills.
        machines = [Machine(machine_id=0, cpu_capacity=4.0, gpu_capacity=0.0)]
        sim = MultiNodeClusterSimulator(FIFOScheduler(), machines, backfill=True)
        res = sim.run(jobs).set_index("job_id")

        self.assertEqual(res.loc["F", "start_time"], 1.0)
        self.assertEqual(res.loc["B", "start_time"], 10.0)
        self.assertGreaterEqual(res.loc["D", "start_time"], 10.0)
        self.assertGreaterEqual(res.loc["E", "start_time"], 10.0)

    def test_reservation_time_finds_earliest_single_machine_fit(self):
        """Reservation must be the earliest time ANY single machine can fit
        the job on its own, not the time of the last pending finish event
        overall — two independent machines, freeing at different times,
        where only the earlier one alone already suffices."""
        m0 = Machine(machine_id=0, cpu_capacity=2.0, gpu_capacity=0.0)
        m1 = Machine(machine_id=1, cpu_capacity=2.0, gpu_capacity=0.0)
        m0.cpu_used = 2.0  # fully busy
        m1.cpu_used = 2.0  # fully busy
        sim = MultiNodeClusterSimulator(FIFOScheduler(), [m0, m1])

        job_a = pd.Series({"job_id": "A", "num_cpu": 2.0, "num_gpu": 0.0})
        job_y = pd.Series({"job_id": "Y", "num_cpu": 2.0, "num_gpu": 0.0})
        finishes = [
            JobEvent(10.0, "FINISH", job_a, machine_id=0),
            JobEvent(50.0, "FINISH", job_y, machine_id=1),
        ]

        reservation = sim._reservation_time(job_cpu=2.0, job_gpu=0.0, pending_finishes=finishes)
        self.assertEqual(reservation, 10.0)


class TestSRFScheduler(unittest.TestCase):
    """SRFScheduler had zero test coverage anywhere in the suite."""

    def test_selects_smallest_num_gpu(self):
        queue = pd.DataFrame({"job_id": [1, 2, 3], "num_gpu": [4.0, 1.0, 2.0]})
        selected = SRFScheduler().select_job(queue)
        self.assertEqual(selected["job_id"], 2)

    def test_falls_back_to_gpu_demand_when_num_gpu_absent(self):
        queue = pd.DataFrame({"job_id": [1, 2, 3], "gpu_demand": [4.0, 1.0, 2.0]})
        selected = SRFScheduler().select_job(queue)
        self.assertEqual(selected["job_id"], 2)

    def test_ties_break_by_arrival_order(self):
        """idxmin() returns the first occurrence of the minimum, so a tie
        resolves to the earliest-arrived (first-row) job."""
        queue = pd.DataFrame({"job_id": [1, 2, 3], "num_gpu": [1.0, 1.0, 2.0]})
        selected = SRFScheduler().select_job(queue)
        self.assertEqual(selected["job_id"], 1)

    def test_falls_back_to_fifo_when_no_resource_column(self):
        queue = pd.DataFrame({"job_id": [3, 1, 2]})
        selected = SRFScheduler().select_job(queue)
        self.assertEqual(selected["job_id"], 3)


class TestMachine(unittest.TestCase):
    """Machine.allocate/release had no direct unit test — only exercised
    indirectly through full simulation runs."""

    def test_release_frees_resources_and_untracks_job(self):
        m = Machine(machine_id=0, cpu_capacity=8.0, gpu_capacity=2.0, mem_capacity=16.0)
        job = pd.Series({"job_id": 42})
        m.allocate(job, job_cpu=4.0, job_gpu=1.0, job_mem=8.0)
        self.assertEqual((m.cpu_used, m.gpu_used, m.mem_used), (4.0, 1.0, 8.0))
        self.assertIn(42, m.running_jobs)

        m.release(job, job_cpu=4.0, job_gpu=1.0, job_mem=8.0)
        self.assertEqual((m.cpu_used, m.gpu_used, m.mem_used), (0.0, 0.0, 0.0))
        self.assertNotIn(42, m.running_jobs)

    def test_release_clamps_at_zero_instead_of_going_negative(self):
        """A release larger than what's currently allocated (e.g. from
        floating-point drift) must not leave usage negative."""
        m = Machine(machine_id=0, cpu_capacity=8.0, gpu_capacity=2.0)
        job = pd.Series({"job_id": 1})
        m.allocate(job, job_cpu=2.0, job_gpu=0.5)
        m.release(job, job_cpu=999.0, job_gpu=999.0)
        self.assertEqual(m.cpu_used, 0.0)
        self.assertEqual(m.gpu_used, 0.0)


class TestFinite(unittest.TestCase):
    """_finite() guards every CPU/GPU request site against NaN silently
    poisoning a machine's cpu_used/gpu_used tracking (or 0 does not catch
    NaN, since NaN is truthy)."""

    def test_nan_falls_back_to_default(self):
        self.assertEqual(_finite(float("nan")), 0.0)

    def test_none_falls_back_to_default(self):
        self.assertEqual(_finite(None), 0.0)

    def test_inf_falls_back_to_default(self):
        self.assertEqual(_finite(float("inf")), 0.0)
        self.assertEqual(_finite(float("-inf")), 0.0)

    def test_finite_value_passes_through(self):
        self.assertEqual(_finite(3.5), 3.5)

    def test_gpu_request_reads_gpu_demand_or_the_num_gpu_alias_and_never_defaults(self):
        self.assertEqual(_gpu_request(pd.Series({"gpu_demand": 0.5, "num_gpu": 2.0})), 0.5)
        self.assertEqual(_gpu_request(pd.Series({"num_gpu": 2.0})), 2.0)
        with self.assertRaises(KeyError):
            _gpu_request(pd.Series({"num_cpu": 4.0}))

    def test_gpu_request_falls_back_to_gpu_demand_when_num_gpu_absent(self):
        """Job tables from this simulator's own pipeline carry gpu_demand,
        not num_gpu — the fallback branch was never exercised by any test."""
        job = pd.Series({"gpu_demand": 2.5})
        self.assertEqual(_gpu_request(job), 2.5)


class TestJobEventOrdering(unittest.TestCase):
    """JobEvent.seq breaks ties deterministically between equal-timestamp
    events, matching insertion order instead of leaving heapq's comparison
    undefined for equal (time,) tuples."""

    def test_equal_time_events_order_by_insertion(self):
        job = pd.Series({"job_id": 1})
        first = JobEvent(5.0, "ARRIVAL", job)
        second = JobEvent(5.0, "ARRIVAL", job)
        self.assertLess(first, second)

    def test_earlier_time_always_orders_first_regardless_of_seq(self):
        job = pd.Series({"job_id": 1})
        later_seq_earlier_time = JobEvent(1.0, "ARRIVAL", job)
        earlier_seq_later_time = JobEvent(2.0, "ARRIVAL", job)
        self.assertLess(later_seq_earlier_time, earlier_seq_later_time)


if __name__ == "__main__":
    unittest.main()


def _jobs(**cols):
    base = {"job_id": [1, 2, 3], "submit_time": [0.0, 1.0, 2.0], "runtime": [10.0, 5.0, 5.0],
            "num_cpu": [2.0, 2.0, 2.0], "gpu_demand": [1.0, 1.0, 1.0]}
    base.update(cols)
    return pd.DataFrame(base)


class TestWorkloadValidation(unittest.TestCase):
    """run() rejects tables the simulator used to read through defaulting getters."""

    def _run(self, jobs):
        return MultiNodeClusterSimulator(FIFOScheduler(), provision_heterogeneous_gpu_cluster(1, 1, 0)).run(jobs)

    def test_num_gpu_is_accepted_as_an_alias(self):
        jobs = _jobs().drop(columns="gpu_demand").assign(num_gpu=[1.0, 1.0, 1.0])
        self.assertEqual(len(self._run(jobs)), 3)

    def test_missing_gpu_column_raises(self):
        with self.assertRaisesRegex(ValueError, "gpu_demand"):
            self._run(_jobs().drop(columns="gpu_demand"))

    def test_nan_runtime_raises_instead_of_running_as_zero(self):
        with self.assertRaisesRegex(ValueError, "runtime"):
            self._run(_jobs(runtime=[10.0, float("nan"), 5.0]))

    def test_duplicate_job_id_raises(self):
        with self.assertRaisesRegex(ValueError, "job_id"):
            self._run(_jobs(job_id=[1, 1, 3]))


class TestCollapseRule(unittest.TestCase):
    """A prediction column with a handful of distinct values is a collapse, not a ranking."""

    def test_near_constant_predictor_is_rejected(self):
        n = 5000
        jobs = pd.DataFrame({"job_id": np.arange(n), "submit_time": np.arange(n, dtype=float),
                             "runtime": 1.0, "num_cpu": 1.0, "gpu_demand": 1.0,
                             "predicted_runtime": np.tile([500.0, 501.0, 502.0], n)[:n]})
        with self.assertRaises(DegeneratePredictionError):
            SJFPredScheduler().validate_workload(jobs)

    def test_spread_predictor_passes(self):
        n = 5000
        jobs = pd.DataFrame({"job_id": np.arange(n), "submit_time": np.arange(n, dtype=float),
                             "runtime": 1.0, "num_cpu": 1.0, "gpu_demand": 1.0,
                             "predicted_runtime": np.arange(n, dtype=float) + 1})
        SJFPredScheduler().validate_workload(jobs)


class TestBackfillUsesTheEstimate(unittest.TestCase):
    """EASY backfilling under SJF-Pred must reason with predicted runtimes, not the true ones."""

    def _cluster(self):
        return [Machine(0, cpu_capacity=4.0, gpu_capacity=8.0)]

    def _jobs(self, predicted_c):
        # A holds 2 of 4 CPUs until t=10; B (3 CPU) is blocked until then, so its
        # reservation is t=10; C (2 CPU) fits now and truly runs 5 s.
        return pd.DataFrame({"job_id": ["A", "B", "C"], "submit_time": [0.0, 0.5, 1.0],
                             "runtime": [10.0, 5.0, 5.0], "num_cpu": [2.0, 3.0, 2.0],
                             "gpu_demand": [1.0, 1.0, 1.0],
                             "predicted_runtime": [10.0, 5.0, predicted_c]})

    def _start_of_c(self, scheduler, predicted_c):
        res = MultiNodeClusterSimulator(scheduler, self._cluster(), backfill=True).run(self._jobs(predicted_c))
        return float(res.set_index("job_id").loc["C", "start_time"])

    def test_oracle_backfills_the_truly_short_job(self):
        self.assertAlmostEqual(self._start_of_c(SJFScheduler(), predicted_c=1000.0), 1.0)

    def test_pred_policy_does_not_backfill_a_job_it_predicts_long(self):
        self.assertGreaterEqual(self._start_of_c(SJFPredScheduler(), predicted_c=1000.0), 10.0)

    def test_pred_policy_backfills_a_job_it_predicts_short(self):
        self.assertAlmostEqual(self._start_of_c(SJFPredScheduler(), predicted_c=1.0), 1.0)
