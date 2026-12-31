import numpy as np


def calculate_gravitational_acceleration(
    positions: np.ndarray,
    masses: np.ndarray,
    G: float = 1.0,
    epsilon: float = 1e-3,
) -> np.ndarray:
    """
    Calculate Plummer-softened gravitational acceleration for N particles.

    positions: (N, 3) particle coordinates
    masses: (N,) particle masses
    G: gravitational constant
    epsilon: positive numerical softening length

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

    # Displacement from particle i to particle j.
    # Finite coordinates can still produce an unrepresentable difference.
    with np.errstate(over="ignore", invalid="ignore"):
        displacement = positions[None, :, :] - positions[:, None, :]

    if not np.all(np.isfinite(displacement)):
        raise FloatingPointError(
            "pairwise displacement exceeds the float64 range"
        )

    # Compute pairwise distances without directly squaring large components.
    distance = np.hypot(
        np.hypot(displacement[:, :, 0], displacement[:, :, 1]),
        displacement[:, :, 2],
    )

    # Use a harmless finite distance on the diagonal. Self-contributions
    # are zeroed explicitly below.
    pair_mask = ~np.eye(len(positions), dtype=bool)
    safe_distance = np.where(pair_mask, distance, 1.0)

    # Plummer-softened distance, also evaluated with a stable hypot.
    softened_distance = np.hypot(safe_distance, epsilon)

    # Unit direction from each particle i toward each particle j.
    # Coincident distinct particles have zero displacement and therefore
    # contribute zero acceleration, as in the original softened formula.
    direction = np.divide(
        displacement,
        safe_distance[:, :, None],
        out=np.zeros_like(displacement),
        where=safe_distance[:, :, None] > 0,
    )

    # |a_ij| = G*m_j*(r/s)*(1/s)*(1/s), where
    # s = hypot(r, epsilon). This avoids forming r**2 or s**3.
    inverse_softened_distance = 1.0 / softened_distance
    acceleration_magnitude = (
        G
        * masses[None, :]
        * (safe_distance / softened_distance)
        * inverse_softened_distance
        * inverse_softened_distance
    )

    contributions = (
        acceleration_magnitude[:, :, None] * direction
    )

    # Exclude self-interactions.
    contributions[~pair_mask] = 0.0

    acceleration = np.sum(contributions, axis=1)

    return acceleration
