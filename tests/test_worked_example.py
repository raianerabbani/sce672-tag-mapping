import math
import numpy as np
import pytest

from kf import init_filter, kf_step, summarize_state


WORKED_READINGS = [
    (+0.244979, 2, False),   # start, Tag 2
    (-0.185348, 3, False),   # start, Tag 3
    (+0.484478, 2, True),    # halfway, Tag 2
    (-0.375961, 3, True),    # halfway, Tag 3
]


def test_worked_example_first_update():
    x, P, R = init_filter(
        d_r=2.520, s_o=1.260,
        z_half_2=+0.484478, z_half_3=-0.375961,
        sigma_r=0.126, sigma_s=0.0252, sigma_rel=0.0020,
    )

    assert math.isclose(R, 4e-6, rel_tol=1e-9)
    assert math.isclose(x[2], +0.663158, abs_tol=1e-5)
    assert math.isclose(x[3], -0.497368, abs_tol=1e-5)
    assert np.allclose(np.diag(P), [0.015876, 0.00063504, 0.090, 0.090], atol=1e-6)

    x1, P1, info = kf_step(x, P, R, z=+0.244979, tag=2, at_halfway=False)

    assert math.isclose(info["a"], 2.520, abs_tol=1e-6)
    assert math.isclose(info["q"], 6.790178, abs_tol=1e-5)
    assert math.isclose(info["h"], +0.257324, abs_tol=1e-6)
    assert math.isclose(info["e"], -0.012345, abs_tol=1e-6)
    assert np.allclose(info["H"], [-0.097664, 0.0, +0.371124, 0.0], atol=1e-5)
    assert np.allclose(info["g"], [-0.00155052, 0.0, +0.03340118, 0.0], atol=1e-6)
    assert math.isclose(info["S"], 0.01255142, abs_tol=1e-6)
    assert info["accepted"]
    assert math.isclose(info["d2"], 0.01214, abs_tol=0.005)
    assert np.allclose(info["K"], [-0.1235, 0.0, +2.6611, 0.0], atol=5e-4)

    assert np.allclose(x1, [2.5215, 1.2600, +0.6303, -0.4974], atol=5e-4)
    assert math.isclose(math.sqrt(P1[0, 0]), 0.1252, abs_tol=5e-4)
    assert math.isclose(math.sqrt(P1[2, 2]), 0.0334, abs_tol=5e-4)

    # Substitute back at the new state
    h_after = math.atan2(x1[2], x1[0])
    assert math.isclose(0.244979 - h_after, +0.000028, abs_tol=5e-6)


def test_worked_example_passes():
    x, P, R = init_filter(
        d_r=2.520, s_o=1.260,
        z_half_2=+0.484478, z_half_3=-0.375961,
        sigma_r=0.126, sigma_s=0.0252, sigma_rel=0.0020,
    )

    checkpoints = {}
    for p in range(1, 101):
        for z, tag, half in WORKED_READINGS:
            x, P, info = kf_step(x, P, R, z, tag, half)
            assert info["accepted"]
        if p in (1, 10, 100):
            checkpoints[p] = summarize_state(x, P)

    # 1 pass
    s1 = checkpoints[1]
    assert math.isclose(s1["D"], 2.410, abs_tol=1e-3)
    assert math.isclose(s1["s"], 1.270, abs_tol=1e-3)
    assert math.isclose(s1["sigma_D"], 0.051, abs_tol=1e-3)
    assert math.isclose(s1["d12"], 0.602, abs_tol=1e-3)
    assert math.isclose(s1["sigma_12"], 0.015, abs_tol=1e-3)
    assert math.isclose(s1["d13"], 0.450, abs_tol=1e-3)
    assert math.isclose(s1["sigma_13"], 0.012, abs_tol=1e-3)
    assert math.isclose(s1["d23"], 1.053, abs_tol=1e-3)
    assert math.isclose(s1["sigma_23"], 0.026, abs_tol=1e-3)

    # 10 passes
    s10 = checkpoints[10]
    assert math.isclose(s10["D"], 2.424, abs_tol=1e-3)
    assert math.isclose(s10["s"], 1.273, abs_tol=1e-3)
    assert math.isclose(s10["sigma_D"], 0.044, abs_tol=1e-3)
    assert math.isclose(s10["d12"], 0.606, abs_tol=1e-3)
    assert math.isclose(s10["sigma_12"], 0.011, abs_tol=1e-3)
    assert math.isclose(s10["d13"], 0.454, abs_tol=1e-3)
    assert math.isclose(s10["sigma_13"], 0.008, abs_tol=1e-3)
    assert math.isclose(s10["d23"], 1.060, abs_tol=1e-3)
    assert math.isclose(s10["sigma_23"], 0.020, abs_tol=1e-3)

    # 100 passes
    s100 = checkpoints[100]
    assert math.isclose(s100["D"], 2.424, abs_tol=1e-3)
    assert math.isclose(s100["s"], 1.273, abs_tol=1e-3)
    assert math.isclose(s100["sigma_D"], 0.044, abs_tol=1e-3)
    assert math.isclose(s100["d12"], 0.606, abs_tol=1e-3)
    assert math.isclose(s100["sigma_12"], 0.011, abs_tol=1e-3)
    assert math.isclose(s100["d13"], 0.455, abs_tol=1e-3)
    assert math.isclose(s100["sigma_13"], 0.008, abs_tol=1e-3)
    assert math.isclose(s100["d23"], 1.061, abs_tol=1e-3)
    assert math.isclose(s100["sigma_23"], 0.019, abs_tol=1e-3)


def test_outlier_gate_rejects():
    x, P, R = init_filter(2.400, 1.200, +0.4636, -0.3588, 0.12, 0.025, 0.002)
    # Feed a huge outlier (0.5 rad off)
    x_out, P_out, info = kf_step(x, P, R, z=0.95, tag=2, at_halfway=True)
    assert not info["accepted"]
    assert np.allclose(x_out, x)
    assert np.allclose(P_out, P)
