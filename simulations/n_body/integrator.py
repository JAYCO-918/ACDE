
import numpy as np

from physics.classical_mechanics.gravity import (
    calculate_gravitational_acceleration,
)


def leapfrog_step(
    positions: np.ndarray,
    velocities: np.ndarray,
    masses: np.ndarray,
    dt: float,
    G: float = 1.0,
    epsilon: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Advance an N-body gravitational system by one time step
    using the Kick-Drift-Kick Leapfrog method.
    """

    positions = np.asarray(positions, dtype=float)
    velocities = np.asarray(velocities, dtype=float)
    masses = np.asarray(masses, dtype=float)

    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must have shape (N, 3)")

    if len(positions) == 0:
        raise ValueError("at least one particle is required")

    if velocities.shape != positions.shape:
        raise ValueError("velocities must have the same shape as positions")

    if masses.shape != (len(positions),):
        raise ValueError("masses must have shape (N,)")

    if not np.all(np.isfinite(positions)):
        raise ValueError("positions must be finite")

    if not np.all(np.isfinite(velocities)):
        raise ValueError("velocities must be finite")

    if not np.isfinite(dt) or dt == 0:
        raise ValueError("dt must be finite and non-zero")

    # Calculate initial acceleration
    acceleration = calculate_gravitational_acceleration(
        positions, masses, G, epsilon
    )

    # KICK 1: Update velocity by half a time step
    half_step_velocity = velocities + 0.5 * dt * acceleration

    # DRIFT: Update position by one full time step
    new_positions = positions + dt * half_step_velocity

    # Calculate acceleration at the new positions
    new_acceleration = calculate_gravitational_acceleration(
        new_positions, masses, G, epsilon
    )

    # KICK 2: Complete the velocity update
    new_velocities = half_step_velocity + 0.5 * dt * new_acceleration

    return new_positions, new_velocities
