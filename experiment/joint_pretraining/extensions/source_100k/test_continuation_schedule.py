"""CPU-only checks of continuation scheduling; no Torch or model imports."""
import json
import math
import unittest

from continuation_schedule import RestartedPolynomialSchedule


class FakeOptimizer:
    def __init__(self):
        self.param_groups = [{"lr": 0.0}, {"lr": 0.0}]


class ContinuationScheduleTests(unittest.TestCase):
    def make_schedule(self, **kwargs):
        optimizer = FakeOptimizer()
        schedule = RestartedPolynomialSchedule(optimizer, [1e-5, 1e-4], **kwargs)
        return optimizer, schedule

    def assert_lrs(self, optimizer, factor):
        for group, base_lr in zip(optimizer.param_groups, [1e-5, 1e-4]):
            self.assertAlmostEqual(group["lr"], base_lr * factor, places=16)

    def test_restart_recovers_positive_lr_from_completed_zero_lr(self):
        optimizer, schedule = self.make_schedule()
        self.assertEqual(schedule.completed, 20000)
        self.assert_lrs(optimizer, 0.8 ** 0.9 * 0.01)
        self.assertTrue(all(group["lr"] > 0 for group in optimizer.param_groups))

    def test_warmup_and_total_budget_boundaries(self):
        optimizer, schedule = self.make_schedule()
        for completed, warmup in ((20001, 0.01198), (20250, 0.505),
                                  (20499, 0.99802), (20500, 1.0),
                                  (60000, 1.0), (99999, 1.0), (100000, 1.0)):
            with self.subTest(completed=completed):
                schedule.step(completed)
                self.assert_lrs(optimizer, (1 - completed / 100000) ** 0.9 * warmup)
                if completed < 100000:
                    self.assertGreater(optimizer.param_groups[0]["lr"], 0)
                    self.assertAlmostEqual(optimizer.param_groups[1]["lr"] /
                                           optimizer.param_groups[0]["lr"], 10)
        self.assertEqual([group["lr"] for group in optimizer.param_groups], [0.0, 0.0])

    def test_serialized_resume_preserves_next_step_lr(self):
        optimizer, schedule = self.make_schedule()
        schedule.step(20317)
        saved = json.loads(json.dumps(schedule.state_dict()))
        resumed_optimizer, resumed = self.make_schedule()
        resumed.load_state_dict(saved)
        self.assertEqual(resumed.state_dict(), schedule.state_dict())
        self.assertEqual(resumed_optimizer.param_groups, optimizer.param_groups)
        schedule.step(20318)
        resumed.step(20318)
        self.assertEqual(resumed_optimizer.param_groups, optimizer.param_groups)

    def test_resume_rejects_configuration_and_base_lr_changes_without_mutation(self):
        optimizer, schedule = self.make_schedule()
        original = schedule.state_dict()
        original_lrs = [group["lr"] for group in optimizer.param_groups]
        changes = {"max_iter": 120000, "restart_iter": 19999,
                   "warmup_steps": 1000, "warmup_start_factor": 0.1,
                   "power": 1.0, "base_lrs": [1e-4, 1e-5], "completed": 100001}
        for key, value in changes.items():
            with self.subTest(key=key):
                changed = dict(original, **{key: value})
                with self.assertRaises(ValueError):
                    schedule.load_state_dict(changed)
                self.assertEqual(schedule.state_dict(), original)
                self.assertEqual([group["lr"] for group in optimizer.param_groups], original_lrs)
        with self.assertRaises(ValueError):
            schedule.load_state_dict({"completed": 20000})

    def test_invalid_steps_and_zero_saved_base_lr_are_rejected(self):
        _, schedule = self.make_schedule()
        for completed in (19999, 100001, 20000.5, True):
            with self.subTest(completed=completed), self.assertRaises(ValueError):
                schedule.step(completed)
        for base_lrs in ([0.0, 0.0], [1e-5], [1e-5, math.nan]):
            with self.subTest(base_lrs=base_lrs), self.assertRaises(ValueError):
                RestartedPolynomialSchedule(FakeOptimizer(), base_lrs)

    def test_no_warmup_and_state_dict_do_not_alias_base_lr_storage(self):
        optimizer, schedule = self.make_schedule(warmup_steps=0)
        self.assert_lrs(optimizer, 0.8 ** 0.9)
        exported = schedule.state_dict()
        exported["base_lrs"][0] = 999
        self.assertEqual(schedule.base_lrs, [1e-5, 1e-4])


if __name__ == "__main__":
    unittest.main(verbosity=2)
