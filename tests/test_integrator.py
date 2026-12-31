
import numpy as np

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

    assert np.allclose(
        new_positions, [[0.1, 0.0, 0.0]]
    )
    assert np.allclose(new_velocities, velocities)
