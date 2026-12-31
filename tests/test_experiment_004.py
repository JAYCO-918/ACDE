
import numpy as np
import pytest

from experiments.experiment_004_three_body import (
    calculate_angular_momentum,
    calculate_kinetic_energy,
    calculate_minimum_distance,
    calculate_potential_energy,
    calculate_total_energy,
    calculate_total_momentum,
    create_initial_conditions,
    run_simulation,
)


def test_initial_conditions_contain_three_unequal_bodies():

    positions, velocities, masses = create_initial_conditions()

    assert positions.shape == (3, 3)
    assert velocities.shape == (3, 3)
    assert masses.shape == (3,)

    assert np.all(masses > 0)
    assert len(np.unique(masses)) == 3


def test_kinetic_energy_is_positive():

    positions, velocities, masses = create_initial_conditions()

    kinetic_energy = calculate_kinetic_energy(
        velocities, masses
    )

    assert kinetic_energy > 0


def test_gravitational_potential_energy_is_negative():

    positions, velocities, masses = create_initial_conditions()

    potential_energy = calculate_potential_energy(
        positions, masses
    )

    assert potential_energy < 0


def test_total_energy_is_finite():

    positions, velocities, masses = create_initial_conditions()

    energy = calculate_total_energy(
        positions, velocities, masses
    )

    assert np.isfinite(energy)


def test_total_momentum_is_finite():

    positions, velocities, masses = create_initial_conditions()

    momentum = calculate_total_momentum(
        velocities, masses
    )

    assert momentum.shape == (3,)
    assert np.all(np.isfinite(momentum))


def test_angular_momentum_is_finite():

    positions, velocities, masses = create_initial_conditions()

    angular_momentum = calculate_angular_momentum(
        positions, velocities, masses
    )

    assert angular_momentum.shape == (3,)
    assert np.all(np.isfinite(angular_momentum))


def test_minimum_distance_is_positive():

    positions, velocities, masses = create_initial_conditions()

    minimum_distance = calculate_minimum_distance(positions)

    assert minimum_distance > 0



def test_three_body_energy_error_converges_at_second_order():

    coarse_results = run_simulation(
        dt=0.000125,
        total_time=5.0,
    )

    fine_results = run_simulation(
        dt=0.0000625,
        total_time=5.0,
    )

    coarse_error = coarse_results["maximum_energy_error"]
    fine_error = fine_results["maximum_energy_error"]

    assert fine_error < coarse_error

    convergence_ratio = coarse_error / fine_error

    assert 3.5 < convergence_ratio < 4.5



def test_three_body_simulation_conserves_linear_momentum():

    results = run_simulation(
        dt=0.001,
        total_time=5.0,
    )

    assert results["momentum_error"] < 1e-10


def test_three_body_simulation_conserves_angular_momentum():

    results = run_simulation(
        dt=0.001,
        total_time=5.0,
    )

    assert results["angular_momentum_error"] < 1e-9


def test_simulation_returns_three_final_positions():

    results = run_simulation(
        dt=0.001,
        total_time=1.0,
    )

    assert results["final_positions"].shape == (3, 3)
    assert results["final_velocities"].shape == (3, 3)


def test_invalid_time_step_is_rejected():

    with pytest.raises(ValueError):
        run_simulation(dt=0.0, total_time=1.0)


def test_invalid_total_time_is_rejected():

    with pytest.raises(ValueError):
        run_simulation(dt=0.001, total_time=0.0)


def test_incompatible_time_step_is_rejected():

    with pytest.raises(ValueError):
        run_simulation(dt=0.003, total_time=1.0)

