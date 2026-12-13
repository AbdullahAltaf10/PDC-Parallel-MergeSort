
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#define MAX_N 10000000
#define MAX_SAMPLE 250000
#define CANDIDATES 4
#define TRIALS 3

static int sortCutoff = 8192;
static int mergeCutoff = 16384;

static const int options[CANDIDATES] = {
    2048, 4096, 8192, 16384
};

int compareInts(const void *a, const void *b) {
    int x = *(const int *)a;
    int y = *(const int *)b;
    return (x > y) - (x < y);
}

// Merge two sorted sections
void serialMerge(const int *a, int l1, int r1,
                 int l2, int r2, int *out, int k) {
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

// Sequential sorting for small sections
void smallSort(int *a, int *temp,
               int left, int right) {
    if (right - left <= 1)
        return;

    int mid = left + (right - left) / 2;

    smallSort(a, temp, left, mid);
    smallSort(a, temp, mid, right);

    serialMerge(a, left, mid, mid, right, temp, left);

    memcpy(a + left, temp + left,
           (size_t)(right - left) * sizeof(int));
}

// Binary search: first value >= target
int lowerBound(const int *a, int left,
               int right, int target) {
    while (left < right) {
        int mid = left + (right - left) / 2;

        if (a[mid] < target)
            left = mid + 1;
        else
            right = mid;
    }
    return left;
}

// Binary search: first value > target
int upperBound(const int *a, int left,
               int right, int target) {
    while (left < right) {
        int mid = left + (right - left) / 2;

        if (a[mid] <= target)
            left = mid + 1;
        else
            right = mid;
    }
    return left;
}

// Parallel merging
void parallelMerge(const int *src,
                   int l1, int r1,
                   int l2, int r2,
                   int *dst, int out) {

    int n1 = r1 - l1;
    int n2 = r2 - l2;

    if (n1 + n2 <= mergeCutoff ||
        n1 == 0 || n2 == 0) {
        serialMerge(src, l1, r1, l2, r2, dst, out);
        return;
    }

    if (n1 >= n2) {
        int pivot = l1 + n1 / 2;
        int split = lowerBound(src, l2, r2, src[pivot]);
        int position = out + pivot - l1 + split - l2;

        dst[position] = src[pivot];

        #pragma omp task shared(src, dst) \
            firstprivate(l1, pivot, l2, split, out)
        {
            parallelMerge(src, l1, pivot,
                          l2, split, dst, out);
        }

        parallelMerge(src, pivot + 1, r1,
                      split, r2, dst, position + 1);
    }
    else {
        int pivot = l2 + n2 / 2;
        int split = upperBound(src, l1, r1, src[pivot]);
        int position = out + split - l1 + pivot - l2;

        dst[position] = src[pivot];

        #pragma omp task shared(src, dst) \
            firstprivate(l1, split, l2, pivot, out)
        {
            parallelMerge(src, l1, split,
                          l2, pivot, dst, out);
        }

        parallelMerge(src, split, r1,
                      pivot + 1, r2, dst, position + 1);
    }

    #pragma omp taskwait
}

// MergeSort with buffer role switching
void sampleTunedMergeSort(int *src, int *dst,
                          int left, int right) {
    int size = right - left;

    if (size <= sortCutoff) {
        memcpy(dst + left, src + left,
               (size_t)size * sizeof(int));

        smallSort(dst, src, left, right);
        return;
    }

    int mid = left + size / 2;

    #pragma omp task shared(src, dst) \
        firstprivate(left, mid)
    {
        sampleTunedMergeSort(dst, src, left, mid);
    }

    sampleTunedMergeSort(dst, src, mid, right);

    #pragma omp taskwait

    parallelMerge(src, left, mid,
                  mid, right, dst, left);
}

// Run the parallel sorting algorithm
double runSort(int *src, int *dst, int n) {
    double start = omp_get_wtime();

    #pragma omp parallel
    {
        #pragma omp single
        {
            sampleTunedMergeSort(src, dst, 0, n);
        }
    }

    return omp_get_wtime() - start;
}

// Median of 3 trials
double median3(double a, double b, double c) {
    if (a > b) {
        double t = a;
        a = b;
        b = t;
    }

    if (b > c) {
        double t = b;
        b = c;
        c = t;
    }

    if (a > b) {
        double t = a;
        a = b;
        b = t;
    }

    return b;
}

int main() {
    int n, threads;

    printf("=====================================\n");
    printf("   PDC RESEARCH PROJECT - PHASE 7\n");
    printf("    SAMPLE-TUNED PARALLEL MERGESORT\n");
    printf("=====================================\n");

    printf("Enter number of elements: ");
    if (scanf("%d", &n) != 1 || n <= 0 || n > MAX_N) {
        printf("Invalid array size!\n");
        return 1;
    }

    printf("Enter number of threads (1, 2, 4, 8): ");
    if (scanf("%d", &threads) != 1 ||
        threads < 1 || threads > 8) {
        printf("Invalid thread count!\n");
        return 1;
    }

    int sampleN = n < MAX_SAMPLE ? n : MAX_SAMPLE;

    size_t bytes = (size_t)n * sizeof(int);
    size_t sampleBytes = (size_t)sampleN * sizeof(int);

    int *original = malloc(bytes);
    int *src = malloc(bytes);
    int *dst = malloc(bytes);
    int *reference = malloc(bytes);

    int *sample = malloc(sampleBytes);
    int *sampleReference = malloc(sampleBytes);

    if (!original || !src || !dst ||
        !reference || !sample || !sampleReference) {

        printf("Memory allocation failed!\n");
        free(original);
        free(src);
        free(dst);
        free(reference);
        free(sample);
        free(sampleReference);
        return 1;
    }

    // Reproducible random input
    srand(42);
    for (int i = 0; i < n; i++)
        original[i] = rand() % 100000;

    memcpy(reference, original, bytes);
    qsort(reference, (size_t)n,
          sizeof(int), compareInts);

    omp_set_dynamic(0);
    omp_set_num_threads(threads);

    // Calibration starts here.
    double calibrationStart = omp_get_wtime();

    // Uniformly sample positions across the input.
    for (int i = 0; i < sampleN; i++) {
        size_t index =
            (size_t)i * (size_t)n / (size_t)sampleN;

        sample[i] = original[index];
    }

    memcpy(sampleReference, sample, sampleBytes);

    qsort(sampleReference, (size_t)sampleN,
          sizeof(int), compareInts);

    // Dedicated sample buffers
    int *sampleSrc = malloc(sampleBytes);
    int *sampleDst = malloc(sampleBytes);

    if (!sampleSrc || !sampleDst) {
        printf("Sample memory allocation failed!\n");

        free(sampleSrc);
        free(sampleDst);
        free(original);
        free(src);
        free(dst);
        free(reference);
        free(sample);
        free(sampleReference);
        return 1;
    }

    double bestMedian = 1e100;
    int bestSort = 8192;

    printf("\nSAMPLE CALIBRATION RESULTS\n");
    printf("Sample Size: %d\n\n", sampleN);

    for (int c = 0; c < CANDIDATES; c++) {

        sortCutoff = options[c];
        mergeCutoff = sortCutoff * 2;

        double times[TRIALS];

        for (int t = 0; t < TRIALS; t++) {

            memcpy(sampleSrc, sample, sampleBytes);
            memcpy(sampleDst, sample, sampleBytes);

            times[t] = runSort(
                sampleSrc, sampleDst, sampleN
            );

            if (memcmp(sampleDst, sampleReference,
                       sampleBytes) != 0) {

                printf("Sample validation FAILED!\n");

                free(sampleSrc);
                free(sampleDst);
                free(original);
                free(src);
                free(dst);
                free(reference);
                free(sample);
                free(sampleReference);
                return 1;
            }
        }

        double median = median3(
            times[0], times[1], times[2]
        );

        printf(
            "Sort=%5d Merge=%5d | Median=%.6f s\n",
            sortCutoff, mergeCutoff, median
        );

        if (median < bestMedian) {
            bestMedian = median;
            bestSort = sortCutoff;
        }
    }

    free(sampleSrc);
    free(sampleDst);

    // Use the selected configuration.
    sortCutoff = bestSort;
    mergeCutoff = bestSort * 2;

    double calibrationTime =
        omp_get_wtime() - calibrationStart;

    // Fresh full-size sorting run
    memcpy(src, original, bytes);
    memcpy(dst, original, bytes);

    double sortingTime = runSort(src, dst, n);

    int matches =
        (memcmp(dst, reference, bytes) == 0);

    double totalTime =
        calibrationTime + sortingTime;

    printf("\n========== FINAL RESULTS ==========\n");
    printf("Algorithm         : Sample-Tuned MergeSort\n");
    printf("Array Size        : %d\n", n);
    printf("Threads           : %d\n", threads);
    printf("Sample Size       : %d\n", sampleN);
    printf("Best Sort Cutoff  : %d\n", sortCutoff);
    printf("Best Merge Cutoff : %d\n", mergeCutoff);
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
    free(sample);
    free(sampleReference);

    return matches ? 0 : 1;
}
