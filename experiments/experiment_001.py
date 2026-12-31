
import numpy as np

from physics.classical_mechanics.gravity import (
    calculate_gravitational_acceleration,
)

# Two particles separated by one unit
positions = np.array([
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
])

masses = np.array([1.0, 2.0])

# Use normalized units for the first experiment
G = 1.0
epsilon = 1e-3

accelerations = calculate_gravitational_acceleration(
    positions,
    masses,
    G,
    epsilon,
)

print("ACDE — EXPERIMENT 001")
print("=====================")

for i, acceleration in enumerate(accelerations):
    print(f"Particle {i}: {acceleration}")

print("\nExpected approximate results:")
print("Particle 0: [2, 0, 0]")
print("Particle 1: [-1, 0, 0]")
