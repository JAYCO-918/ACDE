
from experiments.experiment_004_three_body import run_simulation


TOTAL_TIME = 5.0

TIME_STEPS = [
    0.000125,
    0.0000625,
    0.00003125,
]


def main():

    print("=" * 65)
    print("ACDE — EXPERIMENT 004A")
    print("TIMESTEP CONVERGENCE STUDY")
    print("=" * 65)

    for dt in TIME_STEPS:

        results = run_simulation(
            dt=dt,
            total_time=TOTAL_TIME,
        )

        final_energy_error = results["relative_energy_error"]
        maximum_energy_error = results["maximum_energy_error"]

        print(f"\nTime step: {dt:.7f}")
        print(f"Final energy error:   {final_energy_error:.10e}")
        print(f"Maximum energy error: {maximum_energy_error:.10e}")

        print(
            "Minimum distance: "
            f"{results['minimum_distance']:.10f}"
        )

    print("\n" + "=" * 65)
    print("TIMESTEP STUDY COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
