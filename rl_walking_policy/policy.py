"""Standalone NumPy inference matching the published reference implementation."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class PolicySpec:
    obs_size: int
    action_size: int
    action_scale: float
    default_pose: np.ndarray
    ctrl_lower: np.ndarray
    ctrl_upper: np.ndarray
    ctrl_dt: float
    actuator_names: tuple[str, ...]
    obs_history: int


class NumpyPolicy:
    def __init__(self, obs_mean, obs_std, weights, biases, spec: PolicySpec):
        self.obs_mean = np.asarray(obs_mean, dtype=np.float32)
        self.obs_std = np.asarray(obs_std, dtype=np.float32)
        self.weights = [np.asarray(w, dtype=np.float32) for w in weights]
        self.biases = [np.asarray(b, dtype=np.float32) for b in biases]
        self.spec = spec
        self._validate()

    def _validate(self):
        s = self.spec
        if s.obs_size != self.obs_mean.size or self.obs_std.shape != self.obs_mean.shape:
            raise ValueError("checkpoint observation metadata and normalization dimensions disagree")
        if s.action_size != len(s.actuator_names) or s.action_size != s.default_pose.size:
            raise ValueError("checkpoint action metadata and actuator dimensions disagree")
        if s.ctrl_lower.shape != (s.action_size,) or s.ctrl_upper.shape != (s.action_size,):
            raise ValueError("checkpoint control bounds have invalid dimensions")
        if len(self.weights) != len(self.biases) or not self.weights:
            raise ValueError("checkpoint network layer metadata is invalid")
        expected_in = s.obs_size
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            if w.ndim != 2 or w.shape[0] != expected_in or b.shape != (w.shape[1],):
                raise ValueError(f"invalid network layer {i}: {w.shape}, {b.shape}")
            expected_in = w.shape[1]
        if expected_in != 2 * s.action_size:
            raise ValueError("policy output must contain mean and scale for each action")
        if (not np.isfinite(self.obs_mean).all() or not np.isfinite(self.obs_std).all()
                or np.any(self.obs_std <= 0)):
            raise ValueError("invalid observation normalization statistics")

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as z:
            required = {"obs_mean", "obs_std", "n_layers", "action_size", "obs_size",
                        "action_scale", "default_pose", "ctrl_lower", "ctrl_upper",
                        "ctrl_dt", "actuator_names", "obs_history"}
            if not required.issubset(z.files):
                raise ValueError(f"checkpoint missing keys: {sorted(required - set(z.files))}")
            n = int(z["n_layers"])
            spec = PolicySpec(
                obs_size=int(z["obs_size"]), action_size=int(z["action_size"]),
                action_scale=float(z["action_scale"]), default_pose=z["default_pose"].copy(),
                ctrl_lower=z["ctrl_lower"].copy(), ctrl_upper=z["ctrl_upper"].copy(),
                ctrl_dt=float(z["ctrl_dt"]),
                actuator_names=tuple(str(x) for x in z["actuator_names"]),
                obs_history=int(z["obs_history"]),
            )
            weights = [z[f"w{i}"].copy() for i in range(n)]
            biases = [z[f"b{i}"].copy() for i in range(n)]
            policy = cls(z["obs_mean"].copy(), z["obs_std"].copy(), weights, biases, spec)
        if int(policy.spec.obs_size) != 147 or policy.spec.action_size != 20:
            raise ValueError("this controller requires the published 147-observation, 20-action OP3 policy")
        return policy

    def act(self, obs):
        x = np.asarray(obs, dtype=np.float32)
        if x.shape != (self.spec.obs_size,) or not np.isfinite(x).all():
            raise ValueError(f"expected a finite observation with shape ({self.spec.obs_size},)")
        x = (x - self.obs_mean) / self.obs_std
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            x = x @ w + b
            x = 0.5 * x * (1.0 + np.tanh(0.5 * x))
        out = x @ self.weights[-1] + self.biases[-1]
        action = np.tanh(out[: self.spec.action_size])
        if not np.isfinite(action).all():
            raise ValueError("policy produced non-finite actions")
        return action.astype(np.float32, copy=False)

    def targets(self, action, lower=None, upper=None):
        if np.asarray(action).shape != (self.spec.action_size,) or not np.isfinite(action).all():
            raise ValueError("invalid action vector")
        lo = self.spec.ctrl_lower if lower is None else np.asarray(lower)
        hi = self.spec.ctrl_upper if upper is None else np.asarray(upper)
        result = np.clip(self.spec.default_pose + self.spec.action_scale * action, lo, hi)
        if not np.isfinite(result).all():
            raise ValueError("policy produced non-finite joint targets")
        return result.astype(np.float32, copy=False)
