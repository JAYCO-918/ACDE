import numpy as np
import pytest

from simulations.n_body.integrator import leapfrog_step


def test_positions_change_after_one_step():
    positions = np.array([
        [-0.5, 0.0, 0.0],
        [0.5, 0.0, 0.0],
    ])
    velocities = np.array([
        [0.0, -0.5, 0.0],
        [0.0, 0.5, 0.0],
    ])
    masses = np.array([1.0, 1.0])

    new_positions, new_velocities = leapfrog_step(
        positions, velocities, masses, dt=0.01
    )

    assert not np.allclose(new_positions, positions)
    assert not np.allclose(new_velocities, velocities)


def test_total_momentum_is_conserved():
    positions = np.array([
        [-0.5, 0.0, 0.0],
        [0.5, 0.0, 0.0],
    ])
    velocities = np.array([
        [0.0, -0.5, 0.0],
        [0.0, 0.5, 0.0],
    ])
    masses = np.array([1.0, 1.0])

    initial_momentum = np.sum(
        masses[:, None] * velocities, axis=0
    )

    new_positions, new_velocities = leapfrog_step(
        positions, velocities, masses, dt=0.01
    )

    final_momentum = np.sum(
        masses[:, None] * new_velocities, axis=0
    )

    assert np.allclose(
        initial_momentum, final_momentum, atol=1e-12
    )


def test_leapfrog_is_reversible():
    positions = np.array([
        [-0.5, 0.0, 0.0],
        [0.5, 0.0, 0.0],
    ])
    velocities = np.array([
        [0.0, -0.5, 0.0],
        [0.0, 0.5, 0.0],
    ])
    masses = np.array([1.0, 1.0])

    forward_positions, forward_velocities = leapfrog_step(
        positions, velocities, masses, dt=0.01
    )

    backward_positions, backward_velocities = leapfrog_step(
        forward_positions,
        forward_velocities,
        masses,
        dt=-0.01,
    )

    assert np.allclose(backward_positions, positions, atol=1e-12)
    assert np.allclose(backward_velocities, velocities, atol=1e-12)


def test_single_particle_moves_without_gravity():
    positions = np.array([[0.0, 0.0, 0.0]])
    velocities = np.array([[1.0, 0.0, 0.0]])
    masses = np.array([1.0])

    new_positions, new_velocities = leapfrog_step(
        positions, velocities, masses, dt=0.1
    )

    assert np.allclose(new_positions, [[0.1, 0.0, 0.0]])
    assert np.allclose(new_velocities, velocities)


def test_zero_time_step_is_rejected():
    positions = np.array([[0.0, 0.0, 0.0]])
    velocities = np.array([[1.0, 0.0, 0.0]])
    masses = np.array([1.0])

    with pytest.raises(ValueError, match="dt"):
        leapfrog_step(positions, velocities, masses, dt=0.0)


@pytest.mark.parametrize("dt", [np.nan, np.inf, -np.inf])
def test_non_finite_time_step_is_rejected(dt):
    positions = np.array([[0.0, 0.0, 0.0]])
    velocities = np.array([[1.0, 0.0, 0.0]])
    masses = np.array([1.0])

    with pytest.raises(ValueError, match="dt"):
        leapfrog_step(positions, velocities, masses, dt=dt)


@pytest.mark.parametrize(
    "dt",
    [
        [0.1],
        np.array([0.1]),
        np.array([0.1, 0.2]),
        1.0 + 0.0j,
        True,
    ],
)
def test_non_scalar_or_non_real_time_step_is_rejected(dt):
    positions = np.array([[0.0, 0.0, 0.0]])
    velocities = np.array([[1.0, 0.0, 0.0]])
    masses = np.array([1.0])

    with pytest.raises(ValueError, match="dt"):
        leapfrog_step(positions, velocities, masses, dt=dt)


def test_invalid_position_shape_is_rejected():
    positions = np.array([0.0, 0.0, 0.0])
    velocities = np.array([0.0, 0.0, 0.0])
    masses = np.array([1.0])

    with pytest.raises(ValueError, match="positions"):
        leapfrog_step(positions, velocities, masses, dt=0.01)


def test_velocity_shape_mismatch_is_rejected():
    positions = np.array([[0.0, 0.0, 0.0]])
    velocities = np.array([[1.0, 0.0]])
    masses = np.array([1.0])

    with pytest.raises(ValueError, match="velocities"):
        leapfrog_step(positions, velocities, masses, dt=0.01)


@pytest.mark.parametrize(
    "masses",
    [
        np.array([0.0]),
        np.array([-1.0]),
        np.array([np.nan]),
        np.array([np.inf]),
    ],
)
def test_invalid_masses_are_rejected(masses):
    positions = np.array([[0.0, 0.0, 0.0]])
    velocities = np.array([[1.0, 0.0, 0.0]])

    with pytest.raises(ValueError, match="masses"):
        leapfrog_step(positions, velocities, masses, dt=0.01)


def test_empty_particle_system_is_rejected():
    positions = np.empty((0, 3))
    velocities = np.empty((0, 3))
    masses = np.empty((0,))

    with pytest.raises(ValueError, match="at least one"):
        leapfrog_step(positions, velocities, masses, dt=0.01)


def test_position_overflow_during_drift_is_rejected():
    positions = np.array([[0.0, 0.0, 0.0]])
    velocities = np.array([[1e308, 0.0, 0.0]])
    masses = np.array([1.0])

    with pytest.raises(
        FloatingPointError,
        match="position drift produced non-finite values",
    ):
        leapfrog_step(positions, velocities, masses, dt=2.0)
