
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#define MAX_N 10000000
#define CANDIDATES 4
#define TRIALS 3

// Runtime cutoff settings
int SORT_CUTOFF = 8192;
int MERGE_CUTOFF = 16384;

const int sortOptions[CANDIDATES] = {
    2048, 4096, 8192, 16384
};

// Standard qsort comparison
int compareInts(const void *a, const void *b) {
    int x = *(const int *)a;
    int y = *(const int *)b;
    return (x > y) - (x < y);
}

// Merge two sorted ranges
void serialMerge(const int *a,
                 int l1, int r1,
                 int l2, int r2,
                 int *out, int k) {

    while (l1 < r1 && l2 < r2) {
        if (a[l1] <= a[l2])
            out[k++] = a[l1++];
        else
            out[k++] = a[l2++];
    }

    while (l1 < r1)
        out[k++] = a[l1++];

    while (l2 < r2)
        out[k++] = a[l2++];
}

// Sequential MergeSort for small portions
void smallSort(int *a, int *temp,
               int left, int right) {

    if (right - left <= 1)
        return;

    int mid = left + (right - left) / 2;

    smallSort(a, temp, left, mid);
    smallSort(a, temp, mid, right);

    serialMerge(
        a, left, mid,
        mid, right, temp, left
    );

    memcpy(
        a + left,
        temp + left,
        (size_t)(right - left) * sizeof(int)
    );
}

// First element >= target
int lowerBound(const int *a,
               int left, int right, int target) {

    while (left < right) {
        int mid = left + (right - left) / 2;

        if (a[mid] < target)
            left = mid + 1;
        else
            right = mid;
    }

    return left;
}

// First element > target
int upperBound(const int *a,
               int left, int right, int target) {

    while (left < right) {
        int mid = left + (right - left) / 2;

        if (a[mid] <= target)
            left = mid + 1;
        else
            right = mid;
    }

    return left;
}

// Parallel merging with binary search
void parallelMerge(const int *src,
                   int l1, int r1,
                   int l2, int r2,
                   int *dst, int out) {

    int n1 = r1 - l1;
    int n2 = r2 - l2;

    if (n1 + n2 <= MERGE_CUTOFF ||
        n1 == 0 || n2 == 0) {

        serialMerge(
            src, l1, r1,
            l2, r2, dst, out
        );
        return;
    }

    if (n1 >= n2) {
        int pivot = l1 + n1 / 2;

        int split = lowerBound(
            src, l2, r2, src[pivot]
        );

        int position =
            out + pivot - l1 + split - l2;

        dst[position] = src[pivot];

        #pragma omp task shared(src, dst) \
            firstprivate(l1, pivot, l2, split, out)
        {
            parallelMerge(
                src, l1, pivot,
                l2, split, dst, out
            );
        }

        parallelMerge(
            src, pivot + 1, r1,
            split, r2,
            dst, position + 1
        );
    }
    else {
        int pivot = l2 + n2 / 2;

        int split = upperBound(
            src, l1, r1, src[pivot]
        );

        int position =
            out + split - l1 + pivot - l2;

        dst[position] = src[pivot];

        #pragma omp task shared(src, dst) \
            firstprivate(l1, split, l2, pivot, out)
        {
            parallelMerge(
                src, l1, split,
                l2, pivot, dst, out
            );
        }

        parallelMerge(
            src, split, r1,
            pivot + 1, r2,
            dst, position + 1
        );
    }

    #pragma omp taskwait
}

// MergeSort with alternating buffers
void calibratedMergeSort(int *src, int *dst,
                         int left, int right) {

    int size = right - left;

    if (size <= SORT_CUTOFF) {
        memcpy(
            dst + left,
            src + left,
            (size_t)size * sizeof(int)
        );

        smallSort(dst, src, left, right);
        return;
    }

    int mid = left + size / 2;

    #pragma omp task shared(src, dst) \
        firstprivate(left, mid)
    {
        calibratedMergeSort(
            dst, src, left, mid
        );
    }

    calibratedMergeSort(
        dst, src, mid, right
    );

    #pragma omp taskwait

    parallelMerge(
        src, left, mid,
        mid, right, dst, left
    );
}

// Run sorting once and measure only sorting
double runSort(int *src, int *dst, int n) {

    double start = omp_get_wtime();

    #pragma omp parallel
    {
        #pragma omp single
        {
            calibratedMergeSort(
                src, dst, 0, n
            );
        }
    }

    return omp_get_wtime() - start;
}

// Median of three values
double median3(double a, double b, double c) {

    if (a > b) {
        double t = a; a = b; b = t;
    }

    if (b > c) {
        double t = b; b = c; c = t;
    }

    if (a > b) {
        double t = a; a = b; b = t;
    }

    return b;
}

int main() {

    int n, threads;

    printf("\n====================================\n");
    printf("    PDC RESEARCH PROJECT - PHASE 6\n");
    printf("     CALIBRATED PARALLEL MERGESORT\n");
    printf("====================================\n");

    printf("Enter number of elements: ");

    if (scanf("%d", &n) != 1 ||
        n <= 0 || n > MAX_N) {
        printf("Invalid array size!\n");
        return 1;
    }

    printf("Enter number of threads (1,2,4,8): ");

    if (scanf("%d", &threads) != 1 ||
        threads < 1 || threads > 8) {
        printf("Invalid thread count!\n");
        return 1;
    }

    size_t bytes = (size_t)n * sizeof(int);

    int *original = malloc(bytes);
    int *src = malloc(bytes);
    int *dst = malloc(bytes);
    int *reference = malloc(bytes);

    if (!original || !src || !dst || !reference) {
        printf("Memory allocation failed!\n");
        free(original);
        free(src);
        free(dst);
        free(reference);
        return 1;
    }

    srand(42);

    for (int i = 0; i < n; i++) {
        original[i] = rand() % 100000;
    }

    memcpy(reference, original, bytes);
    qsort(reference, (size_t)n,
          sizeof(int), compareInts);

    omp_set_dynamic(0);
    omp_set_num_threads(threads);

    double bestMedian = 1e100;
    int bestSortCutoff = 8192;

    // Include all candidate evaluations
    // and verification in calibration overhead
    double calibrationStart = omp_get_wtime();

    printf("\nCALIBRATION RESULTS\n");

    for (int c = 0; c < CANDIDATES; c++) {

        SORT_CUTOFF = sortOptions[c];
        MERGE_CUTOFF = SORT_CUTOFF * 2;

        double times[TRIALS];

        for (int t = 0; t < TRIALS; t++) {

            // Each trial receives identical input
            memcpy(src, original, bytes);
            memcpy(dst, original, bytes);

            times[t] = runSort(src, dst, n);

            // Verify every candidate
            if (memcmp(dst, reference, bytes) != 0) {
                printf("Calibration validation FAILED!\n");
                free(original);
                free(src);
                free(dst);
                free(reference);
                return 1;
            }
        }

        double median = median3(
            times[0], times[1], times[2]
        );

        printf(
            "Sort=%5d Merge=%5d | "
            "Median=%.6f s\n",
            SORT_CUTOFF,
            MERGE_CUTOFF,
            median
        );

        if (median < bestMedian) {
            bestMedian = median;
            bestSortCutoff = SORT_CUTOFF;
        }
    }

    double calibrationTime =
        omp_get_wtime() - calibrationStart;

    // Choose best configuration
    SORT_CUTOFF = bestSortCutoff;
    MERGE_CUTOFF = SORT_CUTOFF * 2;

    // Fresh final input for unbiased correctness
    memcpy(src, original, bytes);
    memcpy(dst, original, bytes);

    double sortingTime = runSort(src, dst, n);

    int matches =
        (memcmp(dst, reference, bytes) == 0);

    double totalTime =
        calibrationTime + sortingTime;

    printf("\n========== FINAL RESULTS ==========\n");
    printf("Algorithm         : Calibrated MergeSort\n");
    printf("Array Size        : %d\n", n);
    printf("Threads           : %d\n", threads);
    printf("Best Sort Cutoff  : %d\n", SORT_CUTOFF);
    printf("Best Merge Cutoff : %d\n", MERGE_CUTOFF);
    printf("Calibration Time  : %.6f seconds\n",
           calibrationTime);
    printf("Sorting Time      : %.6f seconds\n",
           sortingTime);
    printf("Total Time        : %.6f seconds\n",
           totalTime);
    printf("Reference Test    : %s\n",
           matches ? "PASSED" : "FAILED");
    printf("===================================\n");

    free(original);
    free(src);
    free(dst);
    free(reference);

    return matches ? 0 : 1;
}
