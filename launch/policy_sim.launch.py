"""Launch the existing BlendersFC Gazebo OP3 and its pretrained policy adapter."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    command_vx = LaunchConfiguration("command_vx")
    duration = LaunchConfiguration("duration")
    spawn_ball = LaunchConfiguration("spawn_ball")
    world = LaunchConfiguration("world")
    simulation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare("op3_gazebo_ros2"), "launch", "robot_sim.launch.py"
            ])
        ),
        launch_arguments={"spawn_ball": spawn_ball, "world": world, "use_rf_bridge": "false"}.items(),
    )
    policy = Node(
        package="rl_walking_policy",
        executable="op3_ppo_walking",
        name="op3_ppo_walking",
        output="screen",
        additional_env={"OPENBLAS_NUM_THREADS": "1"},
        parameters=[{
            "use_sim_time": True,
            "direct_controller": True,
            "track_line": LaunchConfiguration("track_line"),
            "command_vx": command_vx,
            "command_vy": 0.0,
            "command_yaw_rate": 0.0,
            "duration": duration,
        }],
    )
    return LaunchDescription([
        DeclareLaunchArgument("command_vx", default_value="0.20"),
        DeclareLaunchArgument("duration", default_value="10.0"),
        DeclareLaunchArgument("spawn_ball", default_value="false"),
        DeclareLaunchArgument(
            "world",
            default_value=PathJoinSubstitution([
                FindPackageShare("op3_gazebo_ros2"), "worlds", "empty.sdf"
            ]),
            description="Gazebo world used for the policy trial (empty.sdf by default)",
        ),
        DeclareLaunchArgument("position_gain", default_value="0.015",
                              description="Gazebo position proportional gain for the policy trial"),
        DeclareLaunchArgument("track_line", default_value="true", description="Hold the initial forward heading using the IMU"),
        GroupAction([
            SetEnvironmentVariable("OP3_SIM_POSITION_GAIN", LaunchConfiguration("position_gain")),
            simulation,
        ]),
        policy,
    ])
