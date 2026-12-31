
import numpy as np

from physics.classical_mechanics.gravity import (
    calculate_gravitational_acceleration,
)
from simulations.n_body.integrator import leapfrog_step


# ============================================================
# ACDE — EXPERIMENT 003
# Scientific validation of the N-body gravitational engine
# ============================================================

G = 1.0
MASS = 1.0
EPSILON = 1e-3

SEPARATION = 1.0
RADIUS = SEPARATION / 2.0

TOTAL_TIME = 20.0
DT = 0.001
NUMBER_OF_STEPS = int(TOTAL_TIME / DT)


# ------------------------------------------------------------
# 1. INITIAL CONDITIONS
# ------------------------------------------------------------

def create_initial_conditions():
    """
    Create two equal-mass bodies in a circular binary orbit.

    Units are dimensionless.
    """

    positions = np.array([
        [-RADIUS, 0.0, 0.0],
        [RADIUS, 0.0, 0.0],
    ])

    # Theoretical circular orbital speed for softened gravity
    orbital_speed = np.sqrt(
        G * MASS * SEPARATION**2
        / (2.0 * (SEPARATION**2 + EPSILON**2)**1.5)
    )

    velocities = np.array([
        [0.0, -orbital_speed, 0.0],
        [0.0, orbital_speed, 0.0],
    ])

    masses = np.array([MASS, MASS])

    return positions, velocities, masses, orbital_speed


# ------------------------------------------------------------
# 2. ANGULAR MOMENTUM
# ------------------------------------------------------------

def calculate_angular_momentum(positions, velocities, masses):
    """
    L = sum(m_i * (r_i cross v_i))
    """

    individual_momenta = np.cross(positions, velocities)

    return np.sum(
        masses[:, None] * individual_momenta,
        axis=0,
    )


# ------------------------------------------------------------
# 3. SIMULATION
# ------------------------------------------------------------

def simulate(dt, total_time, record_trajectory=False):

    positions, velocities, masses, orbital_speed = (
        create_initial_conditions()
    )

    number_of_steps = round(total_time / dt)

    if not np.isclose(number_of_steps * dt, total_time):
        raise ValueError("total_time must be divisible by dt")

    initial_angular_momentum = calculate_angular_momentum(
        positions, velocities, masses
    )

    trajectory = [positions.copy()] if record_trajectory else None

    for _ in range(number_of_steps):

        positions, velocities = leapfrog_step(
            positions,
            velocities,
            masses,
            dt,
            G,
            EPSILON,
        )

        if record_trajectory:
            trajectory.append(positions.copy())

    final_angular_momentum = calculate_angular_momentum(
        positions, velocities, masses
    )

    angular_momentum_error = (
        np.linalg.norm(
            final_angular_momentum - initial_angular_momentum
        )
        / np.linalg.norm(initial_angular_momentum)
    )

    return (
        positions,
        velocities,
        masses,
        orbital_speed,
        angular_momentum_error,
        trajectory,
    )


# ------------------------------------------------------------
# 4. THEORETICAL ORBITAL PERIOD
# ------------------------------------------------------------

def calculate_theoretical_period():

    angular_frequency = np.sqrt(
        2.0 * G * MASS
        / (SEPARATION**2 + EPSILON**2)**1.5
    )

    return 2.0 * np.pi / angular_frequency


# ------------------------------------------------------------
# 5. MEASURED ORBITAL PERIOD
# ------------------------------------------------------------

def measure_orbital_period(trajectory, dt):

    positions = np.asarray(trajectory)

    # Track the angle of the first body around the origin
    angles = np.arctan2(
        positions[:, 0, 1],
        positions[:, 0, 0],
    )

    unwrapped_angles = np.unwrap(angles)

    # Find the first complete revolution
    target_angle = unwrapped_angles[0] + 2.0 * np.pi

    crossing_indices = np.where(
        unwrapped_angles >= target_angle
    )[0]

    if len(crossing_indices) == 0:
        raise RuntimeError("No complete orbit detected")

    index = crossing_indices[0]

    # Linear interpolation between the two surrounding steps
    angle_before = unwrapped_angles[index - 1]
    angle_after = unwrapped_angles[index]

    fraction = (
        (target_angle - angle_before)
        / (angle_after - angle_before)
    )

    crossing_time = (index - 1 + fraction) * dt

    return crossing_time


# ------------------------------------------------------------
# 6. NUMERICAL CONVERGENCE
# ------------------------------------------------------------

def calculate_analytical_position(time, orbital_speed):

    angular_frequency = orbital_speed / RADIUS

    initial_angle = np.pi

    angle = initial_angle + angular_frequency * time

    return np.array([
        RADIUS * np.cos(angle),
        RADIUS * np.sin(angle),
        0.0,
    ])


def run_convergence_test():

    convergence_time = 10.0

    time_steps = [0.01, 0.005, 0.0025]

    _, _, _, orbital_speed = create_initial_conditions()

    analytical_position = calculate_analytical_position(
        convergence_time,
        orbital_speed,
    )

    errors = []

    print("\nNUMERICAL CONVERGENCE")
    print("---------------------")

    for dt in time_steps:

        final_positions, _, _, _, _, _ = simulate(
            dt,
            convergence_time,
        )

        numerical_position = final_positions[0]

        error = np.linalg.norm(
            numerical_position - analytical_position
        )

        errors.append(error)

        print(f"Time step: {dt:.5f} | Position error: {error:.8e}")

    print("\nERROR RATIOS")

    for index in range(len(errors) - 1):

        ratio = errors[index] / errors[index + 1]

        print(
            f"dt {time_steps[index]:.5f} -> "
            f"{time_steps[index + 1]:.5f}: "
            f"{ratio:.4f}"
        )


# ------------------------------------------------------------
# 7. MAIN EXPERIMENT
# ------------------------------------------------------------

def main():

    print("=" * 55)
    print("ACDE — EXPERIMENT 003")
    print("SCIENTIFIC VALIDATION")
    print("=" * 55)

    print("\n1. SIMULATION")

    (
        final_positions,
        final_velocities,
        masses,
        orbital_speed,
        angular_momentum_error,
        trajectory,
    ) = simulate(
        DT,
        TOTAL_TIME,
        record_trajectory=True,
    )

    print(f"Simulation duration: {TOTAL_TIME:.3f}")
    print(f"Time step: {DT:.5f}")
    print(f"Orbital speed: {orbital_speed:.8f}")

    print("\n2. ANGULAR MOMENTUM")

    print(
        "Relative angular momentum error: "
        f"{angular_momentum_error:.8e}"
    )

    print("\n3. ORBITAL PERIOD")

    theoretical_period = calculate_theoretical_period()

    measured_period = measure_orbital_period(
        trajectory,
        DT,
    )

    period_error = abs(
        measured_period - theoretical_period
    ) / theoretical_period

    print(f"Theoretical period: {theoretical_period:.8f}")
    print(f"Measured period:    {measured_period:.8f}")
    print(f"Relative period error: {period_error:.8e}")

    print("\n4. NUMERICAL CONVERGENCE")

    run_convergence_test()

    print("\n" + "=" * 55)
    print("EXPERIMENT 003 COMPLETED")
    print("=" * 55)


if __name__ == "__main__":
    main()

