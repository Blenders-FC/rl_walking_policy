from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from rl_walking_policy.node import Op3PpoWalking


def test_controller_uses_each_synchronized_imu_frame_once():
    # Standby publishes one pose per accepted frame through the same scheduler
    # as walking. No ROS graph or wall-clock sleeps are required here.
    clock = Mock()
    clock.now.return_value.nanoseconds = 1_000_000_000
    node = SimpleNamespace(
        failed=False, imu=(np.zeros(3), np.array([0, 0, 1])), joint_state=np.zeros(20),
        get_clock=lambda: clock, joint_stamp=0.990, imu_stamp=1.000,
        transition_start=0.1, max_sensor_age=0.12, last_frame_stamp=0.980,
        walk_start=0.5, phase="standby", max_frame_gap=0.0, max_pair_skew=0.0,
        last_targets=None, max_tilt_seen=0.0, max_tilt_rad=0.55,
        publish_targets=Mock(), stop_with_error=Mock(),
        policy=SimpleNamespace(spec=SimpleNamespace(default_pose=np.zeros(20))),
    )
    Op3PpoWalking.tick(node)
    node.publish_targets.assert_not_called()
    node.joint_stamp = 0.999
    Op3PpoWalking.tick(node)
    Op3PpoWalking.tick(node)
    node.publish_targets.assert_called_once()
    clock.now.return_value.nanoseconds += 20_000_000
    node.joint_stamp = node.imu_stamp = 1.020
    Op3PpoWalking.tick(node)
    assert node.publish_targets.call_count == 2
    clock.now.return_value.nanoseconds += 150_000_000
    Op3PpoWalking.tick(node)
    node.stop_with_error.assert_called_once()
    assert node.publish_targets.call_count == 2


def test_imu_heading_comes_from_same_sample_as_actor_up_vector():
    from sensor_msgs.msg import Imu
    msg = Imu()
    msg.orientation.z = np.sin(0.35)
    msg.orientation.w = np.cos(0.35)
    node = SimpleNamespace(tick=Mock(), stop_with_error=Mock(),
                           stamp_seconds=lambda stamp: 1.0)
    Op3PpoWalking.on_imu(node, msg)
    np.testing.assert_allclose(node.imu_yaw, 0.70)
    np.testing.assert_allclose(node.imu[1], [0, 0, 1])
    node.tick.assert_called_once()
    msg.orientation_covariance[0] = -1.0
    Op3PpoWalking.on_imu(node, msg)
    node.stop_with_error.assert_called_once()
    node.tick.assert_called_once()
