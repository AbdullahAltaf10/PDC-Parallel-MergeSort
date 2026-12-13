
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#define SORT_CUTOFF 8192
#define MERGE_CUTOFF 16384

// Compare two integers for qsort
int compareInts(const void *a, const void *b) {
    int x = *(const int *)a;
    int y = *(const int *)b;

    return (x > y) - (x < y);
}

// Sequential merging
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

// Sequential MergeSort for smaller portions
void smallSort(int *a, int *temp, int left, int right) {
    if (right - left < 2)
        return;

    int mid = left + (right - left) / 2;

    smallSort(a, temp, left, mid);
    smallSort(a, temp, mid, right);

    serialMerge(a, left, mid, mid, right, temp, left);

    memcpy(
        a + left,
        temp + left,
        (size_t)(right - left) * sizeof(int)
    );
}

// Binary search: first value >= target
int lowerBound(const int *a, int left, int right, int target) {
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
int upperBound(const int *a, int left, int right, int target) {
    while (left < right) {
        int mid = left + (right - left) / 2;

        if (a[mid] <= target)
            left = mid + 1;
        else
            right = mid;
    }

    return left;
}

// Parallel merging using OpenMP tasks
void parallelMerge(const int *src, int l1, int r1,
                   int l2, int r2, int *dst, int out) {

    int n1 = r1 - l1;
    int n2 = r2 - l2;

    // Small portions are merged sequentially
    if (n1 + n2 <= MERGE_CUTOFF ||
        n1 == 0 || n2 == 0) {

        serialMerge(src, l1, r1, l2, r2, dst, out);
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
            split, r2, dst, position + 1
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

// Optimized MergeSort using buffer swapping
void optimizedMergeSort(int *src, int *dst,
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

    // Swap source and destination roles
    #pragma omp task shared(src, dst) \
        firstprivate(left, mid)
    {
        optimizedMergeSort(dst, src, left, mid);
    }

    optimizedMergeSort(dst, src, mid, right);

    #pragma omp taskwait

    parallelMerge(
        src, left, mid,
        mid, right, dst, left
    );
}

int main() {
    int n, threads;

    printf("=====================================\n");
    printf("   PDC RESEARCH PROJECT - PHASE 4\n");
    printf("    OPTIMIZED PARALLEL MERGESORT\n");
    printf("=====================================\n");

    printf("Enter number of elements: ");

    if (scanf("%d", &n) != 1 ||
        n <= 0 || n > 10000000) {
        printf("Invalid array size!\n");
        return 1;
    }

    printf("Enter number of threads (1, 2, 4, 8): ");

    if (scanf("%d", &threads) != 1 ||
        threads < 1 || threads > 8) {
        printf("Invalid thread count!\n");
        return 1;
    }

    // Memory allocation
    int *src = malloc((size_t)n * sizeof(int));
    int *dst = malloc((size_t)n * sizeof(int));
    int *reference = malloc((size_t)n * sizeof(int));

    if (src == NULL || dst == NULL || reference == NULL) {
        printf("Memory allocation failed!\n");

        free(src);
        free(dst);
        free(reference);

        return 1;
    }

    // Generate random numbers
    srand(42);

    for (int i = 0; i < n; i++) {
        src[i] = rand() % 100000;
    }

    // Store original data in both arrays
    memcpy(
        dst,
        src,
        (size_t)n * sizeof(int)
    );

    memcpy(
        reference,
        src,
        (size_t)n * sizeof(int)
    );

    // Configure OpenMP
    omp_set_dynamic(0);
    omp_set_num_threads(threads);

    // Start execution timer
    double start = omp_get_wtime();

    #pragma omp parallel
    {
        #pragma omp single
        {
            optimizedMergeSort(src, dst, 0, n);
        }
    }

    // Stop timer
    double executionTime = omp_get_wtime() - start;

    // Verify against standard qsort
    qsort(
        reference,
        (size_t)n,
        sizeof(int),
        compareInts
    );

    int matches = (
        memcmp(
            dst,
            reference,
            (size_t)n * sizeof(int)
        ) == 0
    );

    // Display results
    printf("\n========== RESULTS ==========\n");

    printf("Algorithm      : Optimized Parallel MergeSort\n");
    printf("Array Size     : %d\n", n);
    printf("Threads Used   : %d\n", threads);
    printf("Sort Cutoff    : %d\n", SORT_CUTOFF);
    printf("Merge Cutoff   : %d\n", MERGE_CUTOFF);
    printf("Execution Time : %.6f seconds\n", executionTime);
    printf("Reference Test : %s\n",
           matches ? "PASSED" : "FAILED");

    printf("=============================\n");

    free(src);
    free(dst);
    free(reference);

    return matches ? 0 : 1;
}
