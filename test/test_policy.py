from pathlib import Path
import os

import numpy as np
import pytest

from rl_walking_policy.observation import ObservationBuilder
from rl_walking_policy.mapping import CONTROLLER_ORDER, reorder_targets
from rl_walking_policy.policy import NumpyPolicy


POLICY_PATH = Path(os.environ.get(
    "OP3_WALK_POLICY",
    Path.home() / ".local/share/blendersfc/rl-walking/baseline/policy.npz",
))


def load_policy():
    return NumpyPolicy.load(POLICY_PATH)


def test_checkpoint_load_and_inference_dimensions():
    policy = load_policy()
    assert policy.spec.obs_size == 147
    assert policy.spec.action_size == 20
    assert policy.spec.obs_history == 3
    action = policy.act(np.zeros(147, np.float32))
    assert action.shape == (20,)
    assert np.isfinite(action).all()
    assert np.all(action >= -1.0) and np.all(action <= 1.0)


def test_numpy_inference_matches_reference_expression():
    policy = load_policy()
    obs = np.linspace(-0.25, 0.25, policy.spec.obs_size, dtype=np.float32)
    z = np.load(POLICY_PATH, allow_pickle=False)
    x = (obs - z["obs_mean"]) / z["obs_std"]
    for i in range(int(z["n_layers"]) - 1):
        x = x @ z[f"w{i}"] + z[f"b{i}"]
        x = 0.5 * x * (1 + np.tanh(0.5 * x))
    expected = np.tanh((x @ z["w4"] + z["b4"])[:int(z["action_size"])])
    np.testing.assert_allclose(policy.act(obs), expected, rtol=0, atol=1e-7)


def test_targets_are_finite_and_stay_inside_gazebo_joint_limits():
    policy = load_policy()
    action = policy.act(np.zeros(policy.spec.obs_size, np.float32))
    targets = policy.targets(action, np.full(20, -0.9*np.pi), np.full(20, 0.9*np.pi))
    assert targets.shape == (20,)
    assert np.isfinite(targets).all()
    assert np.all(targets >= -0.9*np.pi) and np.all(targets <= 0.9*np.pi)


def test_all_policy_actuators_map_once_into_controller_order():
    policy = load_policy()
    targets = np.arange(20, dtype=np.float32)
    mapped = np.asarray(reorder_targets(policy.spec.actuator_names, targets))
    assert sorted(mapped.tolist()) == list(range(20))
    with pytest.raises(ValueError):
        reorder_targets(policy.spec.actuator_names[:-1], targets[:-1])


def test_observation_history_layout_and_action_memory():
    policy = load_policy()
    builder = ObservationBuilder(policy.spec.default_pose, 3)
    gyro = np.array([1, 2, 3], np.float32)
    up = np.array([0, 0, 1], np.float32)
    command = np.array([0.3, 0, 0], np.float32)
    joints = policy.spec.default_pose.copy()
    first = builder.update(gyro, up, command, joints)
    assert first.shape == (147,)
    np.testing.assert_allclose(first[:49], np.r_[gyro, up, command, np.zeros(40)])
    assert np.count_nonzero(first[49:]) == 0
    a0 = np.full(20, 0.25, np.float32)
    builder.record_action(a0)
    second = builder.update(gyro, up, command, joints)
    assert np.count_nonzero(second[29:49]) == 0
    builder.record_action(np.full(20, -0.5, np.float32))
    third = builder.update(gyro, up, command, joints)
    np.testing.assert_allclose(third[29:49], a0)


def test_invalid_observations_fail_closed():
    policy = load_policy()
    with pytest.raises(ValueError):
        policy.act(np.full(147, np.nan, np.float32))
    builder = ObservationBuilder(policy.spec.default_pose, 3)
    with pytest.raises(ValueError):
        builder.update(np.array([np.nan, 0, 0]), np.array([0, 0, 1]),
                       np.zeros(3), policy.spec.default_pose)
