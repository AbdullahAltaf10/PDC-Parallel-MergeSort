
import subprocess
import csv
import re
import random
import statistics
from pathlib import Path

# Benchmark settings
ARRAY_SIZE = 5000000
THREADS = 4
RUNS = 10
WARMUPS = 2

PROGRAMS = {
    "Fixed": "./fixed_test",
    "Adaptive_Heuristic": "./adaptive_test"
}

RESULT_DIR = Path("results")
RESULT_DIR.mkdir(exist_ok=True)

def run_program(program):
    result = subprocess.run(
        [program],
        input=f"{ARRAY_SIZE}\n{THREADS}\n",
        text=True,
        capture_output=True,
        check=True
    )

    output = result.stdout

    if "Reference Test : PASSED" not in output:
        raise RuntimeError(
            f"Correctness failed for {program}\n{output}"
        )

    # Extract measured execution time
    match = re.search(
        r"(?:Execution Time|Total Time)\s*:\s*([0-9.]+)",
        output
    )

    if not match:
        raise RuntimeError(
            f"Execution time not found:\n{output}"
        )

    return float(match.group(1))

# Warm-up runs
print("Running warm-up tests...")

for name, program in PROGRAMS.items():
    for i in range(WARMUPS):
        run_program(program)

# Actual measurements
data = {name: [] for name in PROGRAMS}

print("\nStarting benchmark...")

for i in range(RUNS):
    # Alternate/randomize order to reduce order bias
    order = list(PROGRAMS.items())
    random.shuffle(order)

    for name, program in order:
        timing = run_program(program)
        data[name].append(timing)

        print(
            f"Round {i+1:02d} | "
            f"{name:23s} | {timing:.6f} s"
        )

# Save raw data
with open(
    RESULT_DIR / "controlled_benchmark.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)
    writer.writerow([
        "Algorithm",
        "Run",
        "Execution Time (s)"
    ])

    for name, times in data.items():
        for i, value in enumerate(times, start=1):
            writer.writerow([name, i, value])

print("\n========== BENCHMARK SUMMARY ==========")

medians = {}

for name, times in data.items():
    medians[name] = statistics.median(times)

    print(
        f"{name:23s} "
        f"Median = {medians[name]:.6f} s | "
        f"Mean = {statistics.mean(times):.6f} s"
    )

fixed = medians["Fixed"]
adaptive = medians["Adaptive_Heuristic"]

difference = ((fixed - adaptive) / fixed) * 100

print(f"\nAdaptive time reduction: {difference:.2f}%")
print("Positive = adaptive faster")
print("Negative = adaptive slower")

print("\nSaved: results/controlled_benchmark.csv")
print("=======================================")
