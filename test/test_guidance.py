import math

import numpy as np
import pytest

from rl_walking_policy.guidance import heading_command


def test_initial_heading_preserves_request():
    request = np.array([0.2, 0., 0.])
    np.testing.assert_array_equal(heading_command(request, 1.5, 1.5), request)


@pytest.mark.parametrize("yaw, expected", [(0.05, -0.10), (0.9, -0.40), (-0.9, 0.40)])
def test_heading_feedback_is_signed_bounded_and_preserves_translation(yaw, expected):
    request = np.array([0.2, 0., 0.])
    np.testing.assert_allclose(heading_command(request, 0., yaw), [0.2, 0., expected])
    np.testing.assert_array_equal(request, [0.2, 0., 0.])


def test_heading_wrap_uses_the_short_turn():
    result = heading_command(np.array([0.2, 0., 0.]), -math.pi+.01, math.pi-.01)
    assert 0 < result[2] < 0.1
