
import numpy as np


def calculate_gravitational_acceleration(
    positions: np.ndarray,
    masses: np.ndarray,
    G: float = 1.0,
    epsilon: float = 1e-3,
) -> np.ndarray:
    """
    Calculate gravitational acceleration for N particles.

    positions: (N, 3) particle coordinates
    masses: (N,) particle masses
    G: gravitational constant
    epsilon: numerical softening length

    Returns:
        Accelerations with shape (N, 3)
    """

    positions = np.asarray(positions, dtype=float)
    masses = np.asarray(masses, dtype=float)

    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must have shape (N, 3)")

    if masses.shape != (len(positions),):
        raise ValueError("masses must have shape (N,)")

    if not np.all(np.isfinite(positions)):
        raise ValueError("positions must be finite")

    if not np.all(np.isfinite(masses)) or np.any(masses <= 0):
        raise ValueError("masses must be positive and finite")

    if not np.isfinite(G) or not np.isfinite(epsilon):
        raise ValueError("G and epsilon must be finite")
    
    if G <= 0 or epsilon <= 0:
        raise ValueError("G and epsilon must be positive")

    # Displacement from particle i to particle j
    displacement = positions[None, :, :] - positions[:, None, :]

    # Squared distances between every pair
    distance_squared = np.sum(displacement**2, axis=2)

    # Exclude self-interactions
    np.fill_diagonal(distance_squared, np.inf)

    # Newtonian gravitational acceleration
    denominator = (distance_squared + epsilon**2) ** 1.5

    contributions = (
        G
        * displacement
        * masses[None, :, None]
        / denominator[:, :, None]
    )

    acceleration = np.sum(contributions, axis=1)

    return acceleration
