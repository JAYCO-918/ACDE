import numpy as np

from simulations.n_body.integrator import leapfrog_step


# Independent analytical benchmark: a circular two-body orbit under
# the same Plummer-softened Newtonian potential used by the ACDE engine.
G = 1.0
SOFTENING = 0.05
MASSES = np.array([1.3, 0.7])
SEPARATION = 1.2
TOTAL_TIME = 2.0


def create_circular_binary():
    """Return center-of-mass-frame initial conditions and angular speed."""
    total_mass = np.sum(MASSES)

    angular_speed = np.sqrt(
        G * total_mass / (SEPARATION**2 + SOFTENING**2) ** 1.5
    )

    relative_position = np.array([SEPARATION, 0.0, 0.0])
    relative_velocity = np.array(
        [0.0, angular_speed * SEPARATION, 0.0]
    )

    positions = np.array([
        -(MASSES[1] / total_mass) * relative_position,
        (MASSES[0] / total_mass) * relative_position,
    ])

    velocities = np.array([
        -(MASSES[1] / total_mass) * relative_velocity,
        (MASSES[0] / total_mass) * relative_velocity,
    ])

    return positions, velocities, angular_speed


def analytical_state(time, angular_speed):
    """Exact circular solution for the softened two-body problem."""
    total_mass = np.sum(MASSES)
    angle = angular_speed * time

    relative_position = SEPARATION * np.array([
        np.cos(angle),
        np.sin(angle),
        0.0,
    ])

    relative_velocity = angular_speed * SEPARATION * np.array([
        -np.sin(angle),
        np.cos(angle),
        0.0,
    ])

    positions = np.array([
        -(MASSES[1] / total_mass) * relative_position,
        (MASSES[0] / total_mass) * relative_position,
    ])

    velocities = np.array([
        -(MASSES[1] / total_mass) * relative_velocity,
        (MASSES[0] / total_mass) * relative_velocity,
    ])

    return positions, velocities


def simulate(dt):
    """Integrate to TOTAL_TIME and return the numerical final state."""
    number_of_steps = round(TOTAL_TIME / dt)

    if not np.isclose(number_of_steps * dt, TOTAL_TIME):
        raise ValueError("TOTAL_TIME must be divisible by dt")

    positions, velocities, _ = create_circular_binary()

    for _ in range(number_of_steps):
        positions, velocities = leapfrog_step(
            positions,
            velocities,
            MASSES,
            dt,
            G,
            SOFTENING,
        )

    return positions, velocities


def test_initial_conditions_match_analytical_circular_orbit():
    positions, velocities, angular_speed = create_circular_binary()

    expected_acceleration_magnitude = angular_speed**2 * np.linalg.norm(
        positions[1] - positions[0]
    )

    # For circular motion, each body's acceleration magnitude is omega^2
    # times its distance from the center of mass.
    from physics.classical_mechanics.gravity import (
        calculate_gravitational_acceleration,
    )

    accelerations = calculate_gravitational_acceleration(
        positions, MASSES, G, SOFTENING
    )

    for index in range(2):
        radius_from_com = np.linalg.norm(positions[index])
        expected = angular_speed**2 * radius_from_com
        actual = np.linalg.norm(accelerations[index])
        assert np.isclose(actual, expected, rtol=1e-12, atol=1e-12)

    assert np.all(np.isfinite(velocities))
    assert np.isfinite(expected_acceleration_magnitude)


def test_leapfrog_matches_analytical_two_body_solution():
    _, _, angular_speed = create_circular_binary()

    numerical_positions, numerical_velocities = simulate(dt=0.01)
    exact_positions, exact_velocities = analytical_state(
        TOTAL_TIME, angular_speed
    )

    position_error = np.linalg.norm(
        numerical_positions - exact_positions
    )
    velocity_error = np.linalg.norm(
        numerical_velocities - exact_velocities
    )

    assert position_error < 1e-4
    assert velocity_error < 1e-4


def test_two_body_position_error_converges_at_second_order():
    _, _, angular_speed = create_circular_binary()
    exact_positions, _ = analytical_state(TOTAL_TIME, angular_speed)

    errors = []
    for dt in (0.02, 0.01, 0.005):
        numerical_positions, _ = simulate(dt)
        errors.append(np.linalg.norm(numerical_positions - exact_positions))

    coarse_ratio = errors[0] / errors[1]
    fine_ratio = errors[1] / errors[2]

    assert 3.8 < coarse_ratio < 4.2
    assert 3.8 < fine_ratio < 4.2


def test_two_body_velocity_error_converges_at_second_order():
    _, _, angular_speed = create_circular_binary()
    _, exact_velocities = analytical_state(TOTAL_TIME, angular_speed)

    errors = []
    for dt in (0.02, 0.01, 0.005):
        _, numerical_velocities = simulate(dt)
        errors.append(np.linalg.norm(numerical_velocities - exact_velocities))

    coarse_ratio = errors[0] / errors[1]
    fine_ratio = errors[1] / errors[2]

    assert 3.8 < coarse_ratio < 4.2
    assert 3.8 < fine_ratio < 4.2
