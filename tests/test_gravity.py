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


def test_large_separation_preserves_representable_subnormal_acceleration():
    positions = np.array([
        [0.0, 0.0, 0.0],
        [1e160, 0.0, 0.0],
    ])
    masses = np.array([1.0, 1.0])

    acceleration = calculate_gravitational_acceleration(
        positions, masses, G=1.0, epsilon=1e-3
    )

    expected_magnitude = 1e-320

    assert np.isfinite(acceleration).all()
    assert acceleration[0, 0] > 0.0
    assert np.isclose(
        acceleration[0, 0], expected_magnitude, rtol=1e-2, atol=0.0
    )
    assert np.isclose(
        acceleration[1, 0], -expected_magnitude, rtol=1e-2, atol=0.0
    )


def test_coincident_distinct_particles_have_zero_acceleration():
    positions = np.array([
        [1.0, -2.0, 3.0],
        [1.0, -2.0, 3.0],
    ])
    masses = np.array([1.0, 2.0])

    acceleration = calculate_gravitational_acceleration(
        positions, masses, G=1.0, epsilon=1e-3
    )

    assert np.all(np.isfinite(acceleration))
    assert np.array_equal(acceleration, np.zeros((2, 3)))


def test_unrepresentable_pairwise_displacement_is_rejected():
    positions = np.array([
        [-1e308, 0.0, 0.0],
        [1e308, 0.0, 0.0],
    ])
    masses = np.array([1.0, 1.0])

    with pytest.raises(
        FloatingPointError,
        match="pairwise displacement exceeds the float64 range",
    ):
        calculate_gravitational_acceleration(positions, masses)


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
