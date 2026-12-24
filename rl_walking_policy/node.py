"""ROS 2 simulation adapter for the existing OP3 forward position controller."""

import math
from pathlib import Path

import numpy as np
import rclpy
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64, Float64MultiArray

from .observation import ObservationBuilder
from .guidance import heading_command
from .mapping import CONTROLLER_ORDER, reorder_targets
from .policy import NumpyPolicy


class Op3PpoWalking(Node):
    def __init__(self):
        super().__init__("op3_ppo_walking")
        self.declare_parameter("policy_path", str(Path.home() / ".local/share/blendersfc/rl-walking/baseline/policy.npz"))
        self.declare_parameter("command_vx", 0.3)
        self.declare_parameter("command_vy", 0.0)
        self.declare_parameter("command_yaw_rate", 0.0)
        self.declare_parameter("duration", 10.0)
        self.declare_parameter("stand_only", False)
        self.declare_parameter("max_sensor_age", 0.12)
        self.declare_parameter("max_tilt_rad", 0.55)
        self.policy = NumpyPolicy.load(Path(self.get_parameter("policy_path").value))
        self.names = tuple(name.removesuffix("_act") for name in self.policy.spec.actuator_names)
        if len(set(self.names)) != len(self.names):
            raise ValueError("policy actuator names are not unique")
        # Current OP3 Xacro uses +-0.9*pi for all revolute joints. Policy targets are
        # clipped here to these model limits, then reordered by name to the configured controller order.
        self.model_lower = np.full(20, -0.9 * math.pi, dtype=np.float32)
        self.model_upper = np.full(20, 0.9 * math.pi, dtype=np.float32)
        if np.any(self.policy.spec.default_pose < self.model_lower) or np.any(self.policy.spec.default_pose > self.model_upper):
            raise ValueError("checkpoint default pose exceeds the current Gazebo OP3 joint limits")
        self.builder = ObservationBuilder(self.policy.spec.default_pose, self.policy.spec.obs_history)
        self.joint_state = None
        self.imu = None
        self.joint_stamp = None
        self.imu_stamp = None
        self.last_frame_stamp = None
        self.max_pair_skew = 0.0
        self.max_frame_gap = 0.0
        self.steps = 0
        self.last_targets = None
        self.max_tilt_seen = 0.0
        self.phase = "waiting_for_sensors"
        self.transition_start = None
        self.transition_from = None
        self.stand_ready_since = None
        self.walk_start = None
        self.cooldown_start = None
        self.cooldown_from = None
        self.failed = False
        self.cmd = np.array([
            self.get_parameter("command_vx").value,
            self.get_parameter("command_vy").value,
            self.get_parameter("command_yaw_rate").value,
        ], dtype=np.float32)
        if not np.isfinite(self.cmd).all():
            raise ValueError("velocity command must be finite")
        self.max_sensor_age = float(self.get_parameter("max_sensor_age").value)
        if self.max_sensor_age <= 0:
            raise ValueError("max_sensor_age must be positive")
        self.max_tilt_rad = float(self.get_parameter("max_tilt_rad").value)
        self.stand_ramp_seconds = 1.0
        self.stand_settle_seconds = 0.5
        self.stand_position_tolerance = 0.08
        self.stand_position_timeout = 8.0
        self.duration = float(self.get_parameter("duration").value)
        self.stand_only = bool(self.get_parameter("stand_only").value)
        sensor_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.joint_sub = self.create_subscription(JointState, "robotis_op3/joint_states", self.on_joint_state, sensor_qos)
        self.track_line = self.declare_parameter("track_line", False).value and (
            self.cmd[0] > 0 and self.cmd[1] == 0 and self.cmd[2] == 0
        )
        self.reference_yaw = None
        self.imu_sub = self.create_subscription(Imu, "robotis_op3/imu", self.on_imu, sensor_qos)
        if set(CONTROLLER_ORDER) != set(self.names) or len(CONTROLLER_ORDER) != self.policy.spec.action_size:
            raise ValueError("policy actuator names do not exactly match the configured OP3 controller joints")
        self.declare_parameter("direct_controller", False)
        self.controller_pub = None
        if self.get_parameter("direct_controller").value:
            self.controller_pub = self.create_publisher(
                Float64MultiArray, "/robotis_op3_position/commands", 1
            )
        else:
            self.joint_publishers = {
                name: self.create_publisher(Float64, f"/robotis_op3/{name}_position/command", 10)
                for name in CONTROLLER_ORDER
            }
        self.timer = self.create_timer(self.policy.spec.ctrl_dt, self.tick)
        self.get_logger().info(
            f"loaded {self.policy.spec.action_size}-action policy; {self.policy.spec.obs_size} observations; "
            f"{self.policy.spec.ctrl_dt:.3f}s period; command={self.cmd.tolist()} m/s,rad/s"
        )

    def stamp_seconds(self, stamp):
        return float(stamp.sec) + float(stamp.nanosec) * 1e-9

    def on_joint_state(self, msg):
        mapping = dict(zip(msg.name, msg.position))
        if not all(n in mapping for n in self.names):
            self.stop_with_error("joint-state message is missing one or more policy joints")
            return
        q = np.asarray([mapping[n] for n in self.names], dtype=np.float32)
        if not np.isfinite(q).all():
            self.stop_with_error("joint-state message contains non-finite positions")
            return
        if np.any(q < self.model_lower) or np.any(q > self.model_upper):
            self.stop_with_error("measured joint outside the OP3 position limits")
            return
        self.joint_state = q
        self.joint_stamp = self.stamp_seconds(msg.header.stamp)
        self.tick()

    def on_imu(self, msg):
        # sensor_msgs/Imu uses -1 to mark an unavailable measurement.
        if msg.orientation_covariance[0] == -1 or msg.angular_velocity_covariance[0] == -1:
            self.stop_with_error("IMU must supply both orientation and angular velocity")
            return
        q = msg.orientation
        norm = math.sqrt(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w)
        gyro = np.asarray([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z], dtype=np.float32)
        if not math.isfinite(norm) or norm < 1e-6 or not np.isfinite(gyro).all():
            self.stop_with_error("IMU quaternion or gyro is invalid")
            return
        x, y, z, w = q.x/norm, q.y/norm, q.z/norm, q.w/norm
        # Third column of R_world_imu, matching MuJoCo's upvector sensor.
        up = np.asarray([2*(x*z + w*y), 2*(y*z - w*x), 1 - 2*(x*x + y*y)], dtype=np.float32)
        self.imu_yaw = math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
        self.imu = (gyro, up)
        self.imu_stamp = self.stamp_seconds(msg.header.stamp)
        self.tick()

    def stop_with_error(self, message):
        if not self.failed:
            self.failed = True
            self.timer.cancel()
            self.get_logger().error(message + "; policy output disabled")
            rclpy.try_shutdown()

    def publish_targets(self, targets):
        ordered = reorder_targets(self.policy.spec.actuator_names, targets)
        if self.controller_pub is not None:
            self.controller_pub.publish(Float64MultiArray(data=ordered))
            return
        for name, value in zip(CONTROLLER_ORDER, ordered):
            msg = Float64()
            msg.data = value
            self.joint_publishers[name].publish(msg)

    def tick(self):
        if self.failed or self.imu is None or self.joint_state is None:
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        joint_age = now - self.joint_stamp
        imu_age = now - self.imu_stamp
        if self.transition_start is None and (
            now <= 0 or min(joint_age, imu_age) < -0.05
            or max(joint_age, imu_age) > self.max_sensor_age
        ):
            # At startup, wait for a fresh pair instead of acting on retained bridge data.
            return
        if joint_age > self.max_sensor_age or imu_age > self.max_sensor_age:
            self.stop_with_error(
                "stale joint-state or IMU sample "
                f"(sim_now={now:.3f}, joint_age={joint_age:.3f}, "
                f"imu_age={imu_age:.3f}, limit={self.max_sensor_age:.3f}s)"
            )
            return
        future_tolerance = 0.05
        if self.joint_stamp > now + future_tolerance or self.imu_stamp > now + future_tolerance:
            self.stop_with_error(
                "sensor timestamp is ahead of simulation clock "
                f"(sim_now={now:.3f}, joint_lead={self.joint_stamp-now:.3f}, "
                f"imu_lead={self.imu_stamp-now:.3f}, limit={future_tolerance:.3f}s)"
            )
            return
        # Both callbacks and the simulation-clock watchdog enter here. Each IMU
        # frame drives at most one step using a joint measurement near its stamp.
        if self.last_frame_stamp is not None and self.imu_stamp < self.last_frame_stamp:
            self.stop_with_error("simulation time moved backwards; restart the policy")
            return
        if self.last_frame_stamp == self.imu_stamp:
            return
        skew = abs(self.joint_stamp - self.imu_stamp)
        if skew > 0.005 or self.imu_stamp > now + 1e-6:
            if self.last_frame_stamp is not None and now - self.last_frame_stamp > self.max_sensor_age:
                self.stop_with_error("no synchronized joint and IMU frame within the sensor age limit")
            return
        if self.last_frame_stamp is not None:
            gap = self.imu_stamp - self.last_frame_stamp
            if self.walk_start is not None and self.phase == "walking":
                self.max_frame_gap = max(self.max_frame_gap, gap)
        self.last_frame_stamp = self.imu_stamp
        self.max_pair_skew = max(self.max_pair_skew, skew)
        now = self.imu_stamp
        gyro, up = self.imu
        if self.last_targets is not None and self.steps % 5 == 0:
            tracking_error = float(np.max(np.abs(self.joint_state - self.last_targets)))
            self.get_logger().info(f"joint_target_error_max={tracking_error:.4f} rad")
        tilt = math.acos(float(np.clip(up[2], -1.0, 1.0)))
        self.max_tilt_seen = max(self.max_tilt_seen, tilt)
        if tilt > self.max_tilt_rad:
            self.stop_with_error(f"fall/tilt stop at {tilt:.3f} rad")
            return
        if self.phase == "cooldown":
            elapsed = now - self.cooldown_start
            alpha = float(np.clip(elapsed / 1.0, 0.0, 1.0))
            targets = self.cooldown_from + alpha * (self.policy.spec.default_pose - self.cooldown_from)
            self.publish_targets(targets)
            if alpha >= 1.0:
                self.phase = "standby"
                self.get_logger().info("cooldown complete; holding checkpoint default pose")
            return
        if self.phase == "standby":
            self.publish_targets(self.policy.spec.default_pose)
            return
        if self.transition_start is None:
            self.transition_start = now
            self.transition_from = self.joint_state.copy()
            self.phase = "standing"
            self.get_logger().info("sensor data valid; ramping existing OP3 toward the checkpoint default pose")
        elapsed = now - self.transition_start
        if self.walk_start is None:
            if elapsed < self.stand_ramp_seconds:
                alpha = float(np.clip(elapsed / self.stand_ramp_seconds, 0.0, 1.0))
                stand_targets = self.transition_from + alpha * (self.policy.spec.default_pose - self.transition_from)
                self.publish_targets(stand_targets)
                return
            self.publish_targets(self.policy.spec.default_pose)
            stand_error = float(np.max(np.abs(self.joint_state - self.policy.spec.default_pose)))
            # A converged joint pose can still be pitching on its feet.
            if stand_error <= self.stand_position_tolerance and np.linalg.norm(gyro) <= 0.10 and tilt <= 0.08:
                if self.stand_ready_since is None:
                    self.stand_ready_since = now
            else:
                self.stand_ready_since = None
            stable_for = 0.0 if self.stand_ready_since is None else now - self.stand_ready_since
            if stable_for < self.stand_settle_seconds:
                if elapsed - self.stand_ramp_seconds > self.stand_position_timeout:
                    self.stop_with_error(
                        "OP3 did not reach the checkpoint default pose before inference "
                        f"(max joint error {stand_error:.3f} rad, tolerance "
                        f"{self.stand_position_tolerance:.3f} rad)"
                    )
                return
            if self.track_line and not self.stand_only:
                self.reference_yaw = self.imu_yaw
            self.walk_start = now
            self.builder.reset()
            self.phase = "standing_test" if self.stand_only else "walking"
            self.get_logger().info(
                f"standing transition complete at sim_time={now:.3f}; holding checkpoint default pose" if self.stand_only
                else f"standing transition complete at sim_time={now:.3f}; starting PPO inference at 50 Hz"
            )
        if self.stand_only:
            self.publish_targets(self.policy.spec.default_pose)
            if self.duration > 0 and now - self.walk_start >= self.duration:
                self.timer.cancel()
                self.phase = "completed"
                self.get_logger().info(
                    f"completed {now-self.walk_start:.2f}s standing test; max_tilt={self.max_tilt_seen:.3f} rad"
                )
                rclpy.try_shutdown()
            return
        command = self.cmd
        if self.track_line:
            command = heading_command(self.cmd, self.reference_yaw, self.imu_yaw)
        obs = self.builder.update(gyro, up, command, self.joint_state)
        action = self.policy.act(obs)
        targets = self.policy.targets(action, self.model_lower, self.model_upper)
        if self.steps == 0:
            self.get_logger().info(
                "first policy sample "
                f"gyro={np.round(gyro, 4).tolist()} up={np.round(up, 4).tolist()} "
                f"joint_delta_max={float(np.max(np.abs(self.joint_state-self.policy.spec.default_pose))):.4f} "
                f"action={np.round(action, 4).tolist()}"
            )
        self.publish_targets(targets)
        self.last_targets = targets.copy()
        self.builder.record_action(action)
        self.steps += 1
        if self.steps % 50 == 0:
            leg_action = action[8:20]
            self.get_logger().info(
                f"policy step={self.steps}, walk_elapsed={now-self.walk_start:.2f}s, "
                f"action_abs_mean={float(np.mean(np.abs(action))):.3f}, "
                f"leg_action_abs_mean={float(np.mean(np.abs(leg_action))):.3f}, "
                f"joint_delta_max={float(np.max(np.abs(self.joint_state-self.policy.spec.default_pose))):.3f}, "
                f"tilt={tilt:.3f} rad"
            )
        if self.duration > 0 and now - self.walk_start >= self.duration:
            self.phase = "cooldown"
            self.cooldown_start = now
            self.cooldown_from = self.last_targets.copy()
            self.get_logger().info(
                f"completed {now-self.walk_start:.2f}s ({self.steps} policy steps); "
                f"max_tilt={self.max_tilt_seen:.3f} rad; max_pair_skew={self.max_pair_skew:.3f}s, "
                f"max_frame_gap={self.max_frame_gap:.3f}s; returning to the checkpoint default pose"
            )


def main(args=None):
    rclpy.init(args=args)
    node = Op3PpoWalking()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

