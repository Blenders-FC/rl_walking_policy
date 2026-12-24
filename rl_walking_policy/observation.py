"""Playground Op3Joystick observation contract: newest-first 49-value frames."""

import numpy as np


class ObservationBuilder:
    def __init__(self, default_pose, history=3):
        self.default_pose = np.asarray(default_pose, dtype=np.float32)
        self.n = self.default_pose.size
        self.frame_size = 9 + 2 * self.n
        self.history = int(history)
        self.reset()

    def reset(self):
        self.stack = np.zeros(self.history * self.frame_size, dtype=np.float32)
        self.action_in_obs = np.zeros(self.n, dtype=np.float32)
        self.last_action = np.zeros(self.n, dtype=np.float32)

    def update(self, gyro, upvector, command, joint_pos):
        values = (gyro, upvector, command, joint_pos)
        if any(not np.isfinite(x).all() for x in values):
            raise ValueError("observation inputs contain non-finite values")
        frame = np.concatenate((gyro, upvector, command,
                                joint_pos - self.default_pose, self.action_in_obs))
        if frame.shape != (self.frame_size,):
            raise ValueError(f"expected frame shape ({self.frame_size},), got {frame.shape}")
        frame = np.clip(frame.astype(np.float32), -100.0, 100.0)
        self.stack = np.roll(self.stack, frame.size)
        self.stack[:frame.size] = frame
        return self.stack.copy()

    def record_action(self, action):
        # This two-stage update reproduces the reference's one-step action memory.
        self.action_in_obs = self.last_action
        self.last_action = np.asarray(action, dtype=np.float32).copy()
