
import numpy as np

from simulations.n_body.integrator import leapfrog_step


# ============================================================
# ACDE — EXPERIMENT 004
# THREE-BODY GRAVITATIONAL DYNAMICS
# ============================================================

G = 1.0
EPSILON = 1e-3

DT = 0.001
TOTAL_TIME = 10.0


def create_initial_conditions():
    """
    Three bodies with unequal masses.
    All values use dimensionless simulation units.
    """

    positions = np.array([
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.5, 0.0],
    ])

    velocities = np.array([
        [0.0, -0.15, 0.0],
        [0.0, 0.15, 0.0],
        [0.0, 0.0, 0.0],
    ])

    masses = np.array([1.0, 0.8, 0.5])

    return positions, velocities, masses


# ------------------------------------------------------------
# CONSERVATION QUANTITIES
# ------------------------------------------------------------

def calculate_kinetic_energy(velocities, masses):
    """
    K = 1/2 * sum(m_i * |v_i|^2)
    """

    return 0.5 * np.sum(
        masses * np.sum(velocities**2, axis=1)
    )


def calculate_potential_energy(positions, masses):
    """
    Softened gravitational potential energy:

    U = -G * sum(i<j) [m_i*m_j / sqrt(r_ij^2 + epsilon^2)]
    """

    potential_energy = 0.0
    number_of_bodies = len(masses)

    for i in range(number_of_bodies):
        for j in range(i + 1, number_of_bodies):

            displacement = positions[j] - positions[i]

            distance_squared = np.dot(
                displacement, displacement
            )

            distance = np.sqrt(
                distance_squared + EPSILON**2
            )

            potential_energy -= (
                G * masses[i] * masses[j] / distance
            )

    return potential_energy


def calculate_total_energy(positions, velocities, masses):

    kinetic = calculate_kinetic_energy(velocities, masses)

    potential = calculate_potential_energy(positions, masses)

    return kinetic + potential


def calculate_total_momentum(velocities, masses):
    """
    P = sum(m_i * v_i)
    """

    return np.sum(
        masses[:, None] * velocities,
        axis=0,
    )


def calculate_angular_momentum(positions, velocities, masses):
    """
    L = sum(m_i * (r_i cross v_i))
    """

    individual_angular_momenta = np.cross(
        positions, velocities
    )

    return np.sum(
        masses[:, None] * individual_angular_momenta,
        axis=0,
    )


def calculate_minimum_distance(positions):
    """
    Find the minimum separation between any two bodies.
    """

    minimum_distance = np.inf

    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):

            distance = np.linalg.norm(
                positions[j] - positions[i]
            )

            minimum_distance = min(
                minimum_distance, distance
            )

    return minimum_distance


# ------------------------------------------------------------
# THREE-BODY SIMULATION
# ------------------------------------------------------------

def run_simulation(
    dt=DT,
    total_time=TOTAL_TIME,
):

    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")

    if not np.isfinite(total_time) or total_time <= 0:
        raise ValueError("total_time must be finite and positive")

    number_of_steps = round(total_time / dt)

    if not np.isclose(number_of_steps * dt, total_time):
        raise ValueError("total_time must be divisible by dt")

    positions, velocities, masses = create_initial_conditions()

    initial_energy = calculate_total_energy(
        positions, velocities, masses
    )

    initial_momentum = calculate_total_momentum(
        velocities, masses
    )

    initial_angular_momentum = calculate_angular_momentum(
        positions, velocities, masses
    )

    minimum_distance = calculate_minimum_distance(positions)

    maximum_energy_error = 0.0

    for _ in range(number_of_steps):

        positions, velocities = leapfrog_step(
            positions,
            velocities,
            masses,
            dt,
            G,
            EPSILON,
        )

        current_energy = calculate_total_energy(
            positions, velocities, masses
        )

        current_energy_error = abs(
            current_energy - initial_energy
        ) / abs(initial_energy)

        maximum_energy_error = max(
            maximum_energy_error,
            current_energy_error,
        )

        current_distance = calculate_minimum_distance(
            positions
        )

        minimum_distance = min(
            minimum_distance, current_distance
        )

    final_energy = calculate_total_energy(
        positions, velocities, masses
    )

    final_momentum = calculate_total_momentum(
        velocities, masses
    )

    final_angular_momentum = calculate_angular_momentum(
        positions, velocities, masses
    )

    relative_energy_error = abs(
        final_energy - initial_energy
    ) / abs(initial_energy)

    momentum_error = np.linalg.norm(
        final_momentum - initial_momentum
    )

    angular_momentum_error = np.linalg.norm(
        final_angular_momentum - initial_angular_momentum
    ) / np.linalg.norm(initial_angular_momentum)

    return {
        "initial_energy": initial_energy,
        "final_energy": final_energy,
        "relative_energy_error": relative_energy_error,
        "maximum_energy_error": maximum_energy_error,
        "momentum_error": momentum_error,
        "angular_momentum_error": angular_momentum_error,
        "minimum_distance": minimum_distance,
        "final_positions": positions,
        "final_velocities": velocities,
    }


# ------------------------------------------------------------
# EXPERIMENT REPORT
# ------------------------------------------------------------

def main():

    print("=" * 60)
    print("ACDE — EXPERIMENT 004")
    print("THREE-BODY GRAVITATIONAL DYNAMICS")
    print("=" * 60)

    results = run_simulation()

    print("\nSIMULATION CONFIGURATION")
    print("------------------------")
    print("Number of bodies: 3")
    print(f"Gravitational constant: {G}")
    print(f"Softening length: {EPSILON}")
    print(f"Time step: {DT}")
    print(f"Total duration: {TOTAL_TIME}")

    print("\nENERGY CONSERVATION")
    print("-------------------")
    print(f"Initial energy: {results['initial_energy']:.12f}")
    print(f"Final energy:   {results['final_energy']:.12f}")
    print(
        "Relative energy error: "
        f"{results['relative_energy_error']:.8e}"
    )

    print("\nMOMENTUM CONSERVATION")
    print("--------------------")
    print(
        "Linear momentum error: "
        f"{results['momentum_error']:.8e}"
    )
    print(
        "Angular momentum error: "
        f"{results['angular_momentum_error']:.8e}"
    )

    print("\nCLOSE ENCOUNTER MONITORING")
    print("--------------------------")
    print(
        "Minimum inter-body distance: "
        f"{results['minimum_distance']:.8f}"
    )

    print("\nFINAL BODY POSITIONS")
    print("--------------------")

    for index, position in enumerate(results["final_positions"]):
        print(f"Body {index + 1}: {position}")

    print("\n" + "=" * 60)
    print("EXPERIMENT 004 COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
