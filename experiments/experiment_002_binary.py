
import numpy as np
import matplotlib.pyplot as plt

from simulations.n_body.integrator import leapfrog_step


# Physical parameters (dimensionless units)
G = 1.0
epsilon = 1e-3

masses = np.array([1.0, 1.0])

# Initial positions: separation = 1
positions = np.array([
    [-0.5, 0.0, 0.0],
    [ 0.5, 0.0, 0.0],
])

# Circular orbital speed for the softened gravitational force
distance = 1.0

orbital_speed = np.sqrt(
    G * masses[0] * distance**2
    / (2.0 * (distance**2 + epsilon**2)**1.5)
)

velocities = np.array([
    [0.0, -orbital_speed, 0.0],
    [0.0,  orbital_speed, 0.0],
])


# Simulation parameters
dt = 0.001
number_of_steps = 20000

positions_history = np.zeros((number_of_steps + 1, 2, 3))
energies = np.zeros(number_of_steps + 1)


def calculate_total_energy(pos, vel):
    kinetic_energy = 0.5 * np.sum(
        masses[:, None] * vel**2
    )

    separation = np.linalg.norm(pos[1] - pos[0])

    potential_energy = (
        -G * masses[0] * masses[1]
        / np.sqrt(separation**2 + epsilon**2)
    )

    return kinetic_energy + potential_energy


# Record initial state
positions_history[0] = positions
energies[0] = calculate_total_energy(positions, velocities)


# Run simulation
for step in range(number_of_steps):

    positions, velocities = leapfrog_step(
        positions,
        velocities,
        masses,
        dt,
        G,
        epsilon,
    )

    positions_history[step + 1] = positions
    energies[step + 1] = calculate_total_energy(
        positions, velocities
    )


# Calculate energy error
relative_energy_error = (
    energies - energies[0]
) / abs(energies[0])

time = np.arange(number_of_steps + 1) * dt


# Display numerical results
print("ACDE — EXPERIMENT 002")
print("=====================")
print(f"Simulation duration: {time[-1]:.3f}")
print(f"Time step: {dt}")
print(f"Orbital speed: {orbital_speed:.8f}")
print(f"Initial energy: {energies[0]:.10f}")
print(f"Final energy: {energies[-1]:.10f}")
print(
    "Maximum absolute relative energy error:",
    f"{np.max(np.abs(relative_energy_error)):.8e}"
)


# Plot orbital trajectories
plt.figure(figsize=(8, 8))
plt.plot(
    positions_history[:, 0, 0],
    positions_history[:, 0, 1],
    label="Star 1",
)
plt.plot(
    positions_history[:, 1, 0],
    positions_history[:, 1, 1],
    label="Star 2",
)

plt.scatter([0], [0], marker="+", label="Center of mass")
plt.xlabel("X position")
plt.ylabel("Y position")
plt.title("ACDE — Binary Star Orbits")
plt.axis("equal")
plt.grid(True)
plt.legend()
plt.savefig("data/experiment_002_orbit.png", dpi=150)


# Plot relative energy error
plt.figure(figsize=(9, 5))
plt.plot(time, relative_energy_error)
plt.xlabel("Simulation time")
plt.ylabel("Relative energy error")
plt.title("ACDE — Energy Conservation")
plt.grid(True)
plt.savefig("data/experiment_002_energy.png", dpi=150)

plt.show()
