
# Performance Analysis of Parallel MergeSort

## Project Overview
This research project evaluates sequential and parallel MergeSort
implementations using C and OpenMP.

## Implementations
1. Sequential MergeSort
2. Basic OpenMP MergeSort
3. Parallel Merging
4. Buffer-Optimized Parallel MergeSort
5. Adaptive Cutoff MergeSort
6. Full Calibration MergeSort
7. Sample-Tuned MergeSort

## Requirements
- GCC with OpenMP support
- Ubuntu Linux / WSL
- Python 3

## Compile
gcc -O2 -Wall -Wextra -fopenmp parallel_merge_optimized.c -o fixed_test
gcc -O2 -Wall -Wextra -fopenmp parallel_merge_sample_tuned.c -o sample_test

## Run
./fixed_test
./sample_test

## Benchmark
python3 final_benchmark.py

## Final Results
Input: 5,000,000 integers
Threads: 4

Fixed optimized median: 0.324639 seconds
Sample-tuned median: 0.542382 seconds

Sample tuning increased median total runtime by 67.07%.

## Findings
Fixed buffer-optimized MergeSort performed better for the evaluated
single-sort workload. Sample-based calibration reduced the observed
tuning overhead relative to preliminary full calibration, but the
total cost remained higher.

## Correctness
Results were checked against qsort.
All final benchmark correctness tests passed.

## Output
Benchmark results are saved in the results directory.
