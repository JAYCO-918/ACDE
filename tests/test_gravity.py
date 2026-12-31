
import numpy as np
import pytest

from physics.classical_mechanics.gravity import (
    calculate_gravitational_acceleration,
)


def test_two_particles_attract_each_other():
    positions = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ])
    masses = np.array([1.0, 2.0])

    acceleration = calculate_gravitational_acceleration(
        positions, masses, G=1.0, epsilon=1e-3
    )

    assert acceleration[0, 0] > 0
    assert acceleration[1, 0] < 0


def test_newtons_third_law():
    positions = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ])
    masses = np.array([1.0, 2.0])

    acceleration = calculate_gravitational_acceleration(
        positions, masses, G=1.0, epsilon=1e-3
    )

    total_force = np.sum(masses[:, None] * acceleration, axis=0)

    assert np.allclose(total_force, 0.0, atol=1e-10)


def test_single_particle_has_zero_acceleration():
    positions = np.array([[0.0, 0.0, 0.0]])
    masses = np.array([1.0])

    acceleration = calculate_gravitational_acceleration(
        positions, masses
    )

    assert np.allclose(acceleration, 0.0)


def test_acceleration_is_finite():
    positions = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ])
    masses = np.array([1.0, 2.0])

    acceleration = calculate_gravitational_acceleration(
        positions, masses
    )

    assert np.all(np.isfinite(acceleration))


@pytest.mark.parametrize("G", [0, -1, np.nan, np.inf, -np.inf])
def test_invalid_gravitational_constant(G):
    positions = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ])
    masses = np.array([1.0, 1.0])

    with pytest.raises(ValueError):
        calculate_gravitational_acceleration(
            positions, masses, G=G
        )


@pytest.mark.parametrize("epsilon", [0, -1, np.nan, np.inf, -np.inf])
def test_invalid_softening_length(epsilon):
    positions = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ])
    masses = np.array([1.0, 1.0])

    with pytest.raises(ValueError):
        calculate_gravitational_acceleration(
            positions, masses, epsilon=epsilon
        )
