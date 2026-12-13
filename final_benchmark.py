
import subprocess
import statistics
import random
import csv
import re
from pathlib import Path

ARRAY_SIZE = 5000000
THREADS = 4
RUNS = 5

PROGRAMS = {
    "Fixed_Optimized": "./fixed_test",
    "Sample_Tuned": "./sample_test"
}

results = {name: [] for name in PROGRAMS}

Path("results").mkdir(exist_ok=True)

def run_test(name, program):
    result = subprocess.run(
        [program],
        input=f"{ARRAY_SIZE}\n{THREADS}\n",
        capture_output=True,
        text=True,
        check=True
    )

    output = result.stdout

    if not re.search(
        r"Reference Test\s*:\s*PASSED", output
    ):
        raise RuntimeError(
            f"Validation failed:\n{output}"
        )

    # Total time includes calibration for sample tuner.
    pattern = (
        r"Total Time\s*:\s*([0-9.]+)"
        if name == "Sample_Tuned"
        else r"Execution Time\s*:\s*([0-9.]+)"
    )

    match = re.search(pattern, output)

    if not match:
        raise RuntimeError(
            f"Time not found:\n{output}"
        )

    return float(match.group(1))

print("Warming up programs...")

for name, program in PROGRAMS.items():
    run_test(name, program)

print("\nFINAL CONTROLLED BENCHMARK\n")

random.seed(42)

for run in range(1, RUNS + 1):
    order = list(PROGRAMS.items())
    random.shuffle(order)

    for name, program in order:
        time = run_test(name, program)
        results[name].append(time)

        print(
            f"Run {run} | {name} | {time:.6f} s"
        )

print("\n========== FINAL SUMMARY ==========")

for name, times in results.items():
    print(
        f"{name}: "
        f"Median={statistics.median(times):.6f}s, "
        f"Mean={statistics.mean(times):.6f}s"
    )

fixed = statistics.median(results["Fixed_Optimized"])
sample = statistics.median(results["Sample_Tuned"])

difference = (fixed - sample) / fixed * 100

print(f"\nSample-tuned time reduction: {difference:.2f}%")
print("Positive = sample-tuned faster")
print("Negative = sample-tuned slower")

with open(
    "results/final_benchmark.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)
    writer.writerow([
        "Algorithm", "Run", "Time_seconds"
    ])

    for name, times in results.items():
        for index, time in enumerate(times, 1):
            writer.writerow([name, index, time])

print("\nAll correctness tests PASSED")
print("Saved: results/final_benchmark.csv")
