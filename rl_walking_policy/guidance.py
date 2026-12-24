"""Relative heading hold using the orientation from the policy's IMU sample."""
import math

import numpy as np


def heading_command(request, reference_yaw, measured_yaw):
    yaw_error = math.remainder(reference_yaw - measured_yaw, 2 * math.pi)
    command = request.copy()
    command[2] = np.clip(2.0 * yaw_error, -0.40, 0.40)
    return command
