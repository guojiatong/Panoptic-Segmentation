"""Explicit LR restart for a separate 20k-to-100k source continuation.

``step(completed)`` sets the LR used by the next optimizer update.  The
polynomial envelope uses the total completed iterations; its first 500
continuation steps are multiplied by a linear warmup from 0.01 to 1.
This preserves the completed 20k run and does not claim equivalence to a
100k schedule that was used from the beginning.
"""
import math


class RestartedPolynomialSchedule:
    def __init__(self, optimizer, base_lrs, max_iter=100000, restart_iter=20000,
                 warmup_steps=500, warmup_start_factor=0.01, power=0.9):
        for name, value in (("max_iter", max_iter), ("restart_iter", restart_iter),
                            ("warmup_steps", warmup_steps)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        if not 0 <= restart_iter < max_iter:
            raise ValueError("Require 0 <= restart_iter < max_iter")
        if not 0 <= warmup_steps <= max_iter - restart_iter:
            raise ValueError("Warmup must fit within the continuation budget")
        if not math.isfinite(warmup_start_factor) or not 0 < warmup_start_factor <= 1:
            raise ValueError("warmup_start_factor must be finite and in (0, 1]")
        if not math.isfinite(power) or power <= 0:
            raise ValueError("power must be finite and positive")
        base_lrs = list(base_lrs)
        if not base_lrs or len(base_lrs) != len(optimizer.param_groups):
            raise ValueError("One saved base LR is required per optimizer group")
        if any(not math.isfinite(lr) or lr <= 0 for lr in base_lrs):
            raise ValueError("Saved base LRs must be finite and positive")

        self.optimizer = optimizer
        # Use the original scheduler's base LRs, not the optimizer's final zeros.
        self.base_lrs = [float(lr) for lr in base_lrs]
        self.max_iter = max_iter
        self.restart_iter = restart_iter
        self.warmup_steps = warmup_steps
        self.warmup_start_factor = float(warmup_start_factor)
        self.power = float(power)
        self.step(restart_iter)

    def step(self, completed):
        if isinstance(completed, bool) or not isinstance(completed, int):
            raise ValueError("completed must be an integer")
        if not self.restart_iter <= completed <= self.max_iter:
            raise ValueError("completed is outside the continuation interval")
        if len(self.optimizer.param_groups) != len(self.base_lrs):
            raise ValueError("Optimizer parameter groups changed after initialization")
        factor = (1.0 - completed / self.max_iter) ** self.power
        elapsed = completed - self.restart_iter
        if self.warmup_steps and elapsed < self.warmup_steps:
            factor *= self.warmup_start_factor + (
                1.0 - self.warmup_start_factor) * elapsed / self.warmup_steps
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base_lr * factor
        self.completed = completed

    def state_dict(self):
        return {"max_iter": self.max_iter, "restart_iter": self.restart_iter,
                "warmup_steps": self.warmup_steps,
                "warmup_start_factor": self.warmup_start_factor, "power": self.power,
                "base_lrs": list(self.base_lrs), "completed": self.completed}

    def load_state_dict(self, state):
        expected = self.state_dict()
        if not isinstance(state, dict) or set(state) != set(expected):
            raise ValueError("Continuation scheduler state fields do not match")
        for name, value in expected.items():
            if name != "completed" and state[name] != value:
                raise ValueError(f"Continuation scheduler mismatch: {name}")
        # step validates before changing any group, so invalid state is not applied.
        self.step(state["completed"])
