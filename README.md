# How the OP3 walking policy works

The ROS node owns time and robot state. The observation builder owns history. The NumPy policy maps that history to target angles. To follow a gait update in the debugger, start at the call to `self.builder.update(...)` inside `Op3PpoWalking.tick()` and follow the five calls below.

## From the launch command to a running actor

| User operation | Entry point | What the code does |
|---|---|---|
| Install the package with colcon | [setup.py](setup.py), [setup.cfg](setup.cfg), [package.xml](package.xml) | Registers the package with ament, installs its launch file and exposes two ROS executables through Python console scripts. |
| `ros2 run rl_walking_policy download_op3_walk_policy` | [download.py · main and download](rl_walking_policy/download.py) | Streams the baseline NPZ into a temporary file, checks its SHA-256, then replaces the destination. The launch expects that local file to exist. |
| `ros2 launch rl_walking_policy policy_sim.launch.py command_vx:=0.20 duration:=12.0` | [policy_sim.launch.py · generate_launch_description](launch/policy_sim.launch.py) | Includes the existing [robot simulation launch](../ROBOTIS-OP3-Simulations/op3_gazebo_ros2/launch/robot_sim.launch.py), selects the empty world by default, sets the plugin gain, disables the RF command bridge, and starts the policy node with simulation time and direct array publication. |
| Start the policy process | [node.py · main and Op3PpoWalking.__init__](rl_walking_policy/node.py) | Initializes rclpy, loads the checkpoint, verifies the actuator names and default pose, creates subscriptions, publisher and timer, then spins the node. The velocity request is read into `self.cmd` during construction. |
| Read the network | [policy.py · NumpyPolicy.load and _validate](rl_walking_policy/policy.py) | Reads NPZ arrays with pickle disabled. `PolicySpec` carries joint names, default angles, scale, control bounds, timestep and history length. Weights and biases are loaded by numeric index. Validation checks layer connectivity, output width and normalization statistics. Artifact download verifies the digest. Loading an existing file checks its contents and shapes without recomputing the digest. |

## What causes a policy step?

Both sensor callbacks and the simulation-clock timer call the same method, `tick()`. Only a new, accepted IMU timestamp can advance observation history. If the IMU arrives before its matching joint message, the next joint callback can process the pair. The subscriptions use best-effort delivery with depth one, so the node pairs the latest cached samples. It does not queue and replay a backlog. [node.py · on_joint_state, on_imu and tick](rl_walking_policy/node.py)

| Input | Callback work | State used by tick |
|---|---|---|
| `/robotis_op3/joint_states` · JointState | Build a name-to-position lookup, gather all 20 positions in checkpoint order, check finite values and model limits. | `joint_state` in radians and `joint_stamp` in simulation seconds. |
| `/robotis_op3/imu` · Imu | Normalize the orientation quaternion. Compute the third column of the IMU-to-world rotation. Read angular velocity in IMU coordinates. | `imu = (gyro, up)` and `imu_stamp`. An upright IMU gives `up = [0, 0, 1]`. |

The first half of `tick()` checks the ROS clock, sample ages, monotonic IMU time and pair skew. It remembers the accepted timestamp in `last_frame_stamp`, so the timer and both callbacks can see the same data without running inference three times. Once accepted, the IMU stamp becomes the time used to measure ramp, settling and walking duration.

## Relative heading hold from the onboard IMU

For a forward request, `on_imu()` extracts yaw from the same normalized
body-to-world quaternion used to build the up-vector. At policy activation
`tick()` saves that heading. On each accepted frame,
[heading_command](rl_walking_policy/guidance.py) wraps the difference to the
current yaw and requests a correcting turn (gain 2/s, limited to ±0.40 rad/s).
The requested forward and lateral speeds pass through unchanged. A constant
yaw offset cancels when the initial heading is subtracted. Gyro drift over time,
sensor mounting errors and sideways foot slip can still affect the path.

The policy subscribes only to IMU and joint states. The existing `track_line`
launch option enables relative heading hold by default. Set it to false for a
fixed joystick request. On a future robot the IMU interface must supply valid
orientation and angular velocity aligned to the expected body axes. Hardware
frame calibration, timestamps, actuators and walking stability still need
separate verification. Gazebo world poses recorded by the experiment harness
are used only for offline scoring.

## Follow one accepted walking frame

| Order | Actual call in tick | Input → output and side effect |
|---|---|---|
| 1 | [ObservationBuilder.update](rl_walking_policy/observation.py) | Concatenate gyro (3), up-vector (3), command (3), measured minus default joint angles (20), and stored action (20). Clip to ±100, move the old frames back by 49 places, write the newest frame to the front, and return a copy of the 147-float stack. |
| 2 | [NumpyPolicy.act](rl_walking_policy/policy.py) | Standardize each input using checkpoint mean and standard deviation. Apply four affine layers with swish, then the final linear layer. Apply tanh to the first 20 of its 40 outputs to produce 20 normalized actions in checkpoint order. |
| 3 | [NumpyPolicy.targets](rl_walking_policy/policy.py) | Convert each action to an absolute angle with `default_pose + action_scale * action`. The node passes its Gazebo lower and upper limits to this function. Callers that omit bounds use the checkpoint control range. |
| 4 | [Op3PpoWalking.publish_targets](rl_walking_policy/node.py) → [reorder_targets](rl_walking_policy/mapping.py) | Remove the `_act` suffix, validate the name set and target count, then gather the targets in `CONTROLLER_ORDER`. In the packaged launch, publish one Float64MultiArray to `/robotis_op3_position/commands`. The existing forward position controller applies the angles to Gazebo. |
| 5 | [ObservationBuilder.record_action](rl_walking_policy/observation.py) | Cache the normalized action for future observations. The node separately stores the angle targets in `last_targets` for tracking diagnostics and cooldown, and increments `steps`. |

**Worked example.** The checkpoint places `l_knee_act` at index 11 and gives it a default angle of 1.13098 rad. Suppose the measured left knee is 1.18098 rad. Its observation contribution is +0.05 rad at index 20 of the newest frame (joint block offset 9 plus joint index 11). If the network returns +0.5 for that actuator, the requested angle is `1.13098 + 0.3 × 0.5 = 1.28098` rad. The mapper writes it to controller array index 13 for `l_knee`. These are example values. The complete verified permutation is in the [joint mapping table](../../docs/architecture/rl-walking-policy.md#compatibility-mapping).

**Why action memory has two fields.** At the start of walking, `reset()` zeros the stack, `action_in_obs` and `last_action`. After publishing A, `record_action(A)` copies the former last action (zero) into the observation slot and stores A as last action. After publishing B, the observation slot becomes A. Thus the first three frames report zero, zero, A. Updating that slot directly to the just-published action would change the network input on every subsequent step. [observation.py](rl_walking_policy/observation.py)

## Where lifecycle decisions live

All phase transitions occur in [Op3PpoWalking.tick](rl_walking_policy/node.py). A debugger breakpoint at `self.policy.act(obs)` will only fire after the stand gate opens.

| Phase or event | Code state to inspect | Behavior |
|---|---|---|
| Waiting and standing | `transition_start`, `transition_from`, `stand_ready_since` | Wait for valid sensors and simulation time. Interpolate to the stand pose over 1 s. Require joint error ≤0.08 rad, gyro norm ≤0.10 rad/s and tilt ≤0.08 rad continuously for 0.5 s. Losing convergence restarts that interval. |
| Start of walking | `walk_start`, `builder.reset()`, `phase` | Reset history once. The walking duration starts here. With the node parameter `stand_only`, enter the standing test branch instead. |
| End of timed walk | `duration`, `cooldown_from`, `cooldown_start` | Save the final command, interpolate back to the default pose over 1 s and enter standby. Standby continues publishing the default pose. |
| Invalid sensor state or tilt stop | `stop_with_error()`, `failed` | Cancel the timer, log the reason and shut down the policy node. The existing controller may retain its last accepted target. NumPy input and checkpoint contract errors raise exceptions in their respective modules. |

## Where to look when maintaining the package

- **Command order or renamed joints.** Compare `CONTROLLER_ORDER` with the joint list in the [Gazebo controller YAML](../ROBOTIS-OP3-Simulations/op3_gazebo_ros2/config/robotis_op3_gazebo_config.yaml). The node checks checkpoint names against its Python constant. The permutation test checks coverage. Neither reads the live controller configuration, so a YAML-only reorder needs an explicit comparison.
- **Incorrect inference or history.** The tests build synthetic observations, compare the NumPy output with a reference expression, exercise bounds and mapping, and check the two-step action memory. Start here before diagnosing contact physics. [test_policy.py](test/test_policy.py)
- **Missing or repeated steps.** The controller timing test calls the real `tick()` method with a mock clock and publisher. It covers a skewed pair, an accepted frame, a duplicate, the next frame and stale data. [test_controller.py](test/test_controller.py)
- **Travel distance or heading.** The policy node logs elapsed time, steps, tilt, skew and frame gap. Offline, `summarize()` matches those log boundaries to model poses read by `model_poses()` and calculates world displacement and mean forward speed. This utility runs after a trial and has no effect on the robot. [summarize_trial.py](tools/summarize_trial.py)

For launch diagnostics, see the [operator runbook](../../docs/architecture/rl-walking-operations.md). For observed outcomes, see the [trial ledger](../../docs/architecture/rl-walking-evidence/README.md).
