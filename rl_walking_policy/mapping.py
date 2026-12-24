"""Strict name-based mapping between policy and existing Gazebo controller order."""

CONTROLLER_ORDER = (
    "r_sho_pitch", "l_sho_pitch", "r_sho_roll", "l_sho_roll", "r_el", "l_el",
    "r_hip_yaw", "l_hip_yaw", "r_hip_roll", "l_hip_roll", "r_hip_pitch", "l_hip_pitch",
    "r_knee", "l_knee", "r_ank_pitch", "l_ank_pitch", "r_ank_roll", "l_ank_roll",
    "head_pan", "head_tilt",
)


def reorder_targets(policy_names, policy_targets, controller_order=CONTROLLER_ORDER):
    names = tuple(name.removesuffix("_act") for name in policy_names)
    if len(set(names)) != len(names) or len(names) != len(controller_order):
        raise ValueError("policy and controller joint names must be unique and equal-sized")
    if set(names) != set(controller_order):
        raise ValueError("policy joints do not exactly match controller joints")
    if len(policy_targets) != len(names):
        raise ValueError("target count does not match policy actuator count")
    index = {name: i for i, name in enumerate(names)}
    return [float(policy_targets[index[name]]) for name in controller_order]
