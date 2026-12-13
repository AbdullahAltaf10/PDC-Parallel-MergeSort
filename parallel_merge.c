
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#define SORT_CUTOFF 8192
#define MERGE_CUTOFF 16384

// Compare integers for standard qsort
int compareInts(const void *a, const void *b) {
    int x = *(const int *)a;
    int y = *(const int *)b;

    return (x > y) - (x < y);
}

// Sequential merge of two sorted portions
void serialMerge(int *a, int l1, int r1,
                 int l2, int r2, int *temp, int out) {
    int i = l1;
    int j = l2;
    int k = out;

    while (i < r1 && j < r2) {
        if (a[i] <= a[j])
            temp[k++] = a[i++];
        else
            temp[k++] = a[j++];
    }

    while (i < r1)
        temp[k++] = a[i++];

    while (j < r2)
        temp[k++] = a[j++];
}

// Binary search: first element >= target
int lowerBound(int *a, int left, int right, int target) {
    while (left < right) {
        int mid = left + (right - left) / 2;

        if (a[mid] < target)
            left = mid + 1;
        else
            right = mid;
    }

    return left;
}

// Binary search: first element > target
int upperBound(int *a, int left, int right, int target) {
    while (left < right) {
        int mid = left + (right - left) / 2;

        if (a[mid] <= target)
            left = mid + 1;
        else
            right = mid;
    }

    return left;
}

// Parallel merge using OpenMP tasks
void parallelMerge(int *a, int l1, int r1,
                   int l2, int r2, int *temp, int out) {
    int n1 = r1 - l1;
    int n2 = r2 - l2;

    // Process small portions sequentially
    if (n1 + n2 <= MERGE_CUTOFF) {
        serialMerge(a, l1, r1, l2, r2, temp, out);
        return;
    }

    if (n1 == 0) {
        for (int i = 0; i < n2; i++)
            temp[out + i] = a[l2 + i];
        return;
    }

    if (n2 == 0) {
        for (int i = 0; i < n1; i++)
            temp[out + i] = a[l1 + i];
        return;
    }

    if (n1 >= n2) {
        int mid1 = l1 + n1 / 2;
        int mid2 = lowerBound(a, l2, r2, a[mid1]);

        int position =
            out + (mid1 - l1) + (mid2 - l2);

        temp[position] = a[mid1];

        #pragma omp task shared(a, temp) \
            firstprivate(l1, mid1, l2, mid2, out)
        {
            parallelMerge(a, l1, mid1,
                          l2, mid2, temp, out);
        }

        parallelMerge(a, mid1 + 1, r1,
                      mid2, r2, temp, position + 1);
    }
    else {
        int mid2 = l2 + n2 / 2;
        int mid1 = upperBound(a, l1, r1, a[mid2]);

        int position =
            out + (mid1 - l1) + (mid2 - l2);

        temp[position] = a[mid2];

        #pragma omp task shared(a, temp) \
            firstprivate(l1, mid1, l2, mid2, out)
        {
            parallelMerge(a, l1, mid1,
                          l2, mid2, temp, out);
        }

        parallelMerge(a, mid1, r1,
                      mid2 + 1, r2,
                      temp, position + 1);
    }

    #pragma omp taskwait
}

// Improved MergeSort with parallel sorting and merging
void improvedMergeSort(int *a, int left,
                       int right, int *temp) {
    if (right - left <= 1)
        return;

    int mid = left + (right - left) / 2;

    if (right - left <= SORT_CUTOFF) {
        improvedMergeSort(a, left, mid, temp);
        improvedMergeSort(a, mid, right, temp);

        serialMerge(a, left, mid,
                    mid, right, temp, left);
    }
    else {
        #pragma omp task shared(a, temp) \
            firstprivate(left, mid)
        {
            improvedMergeSort(a, left, mid, temp);
        }

        improvedMergeSort(a, mid, right, temp);

        #pragma omp taskwait

        parallelMerge(a, left, mid,
                      mid, right, temp, left);
    }

    // Copy merged data back into original array
    for (int i = left; i < right; i++)
        a[i] = temp[i];
}

int main() {
    int n, threads;

    printf("=====================================\n");
    printf("   PDC RESEARCH PROJECT - PHASE 3\n");
    printf("      IMPROVED PARALLEL MERGESORT\n");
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

    // Allocate memory
    int *arr = malloc((size_t)n * sizeof(int));
    int *temp = malloc((size_t)n * sizeof(int));
    int *reference = malloc((size_t)n * sizeof(int));

    if (arr == NULL || temp == NULL || reference == NULL) {
        printf("Memory allocation failed!\n");

        free(arr);
        free(temp);
        free(reference);

        return 1;
    }

    // Generate reproducible random data
    srand(42);

    for (int i = 0; i < n; i++) {
        arr[i] = rand() % 100000;
    }

    // Save original data for verification
    memcpy(reference, arr, (size_t)n * sizeof(int));

    // Configure OpenMP
    omp_set_dynamic(0);
    omp_set_num_threads(threads);

    // Start timing
    double start = omp_get_wtime();

    #pragma omp parallel
    {
        #pragma omp single
        {
            improvedMergeSort(arr, 0, n, temp);
        }
    }

    // Stop timing
    double executionTime = omp_get_wtime() - start;

    // Check ascending order
    int sorted = 1;

    for (int i = 1; i < n; i++) {
        if (arr[i] < arr[i - 1]) {
            sorted = 0;
            break;
        }
    }

    // Validate complete output against qsort
    qsort(reference, (size_t)n,
          sizeof(int), compareInts);

    int matches = (
        memcmp(arr, reference,
               (size_t)n * sizeof(int)) == 0
    );

    // Display results
    printf("\n========== RESULTS ==========\n");

    printf("Algorithm      : Improved Parallel MergeSort\n");
    printf("Array Size     : %d\n", n);
    printf("Threads Used   : %d\n", threads);
    printf("Sort Cutoff    : %d\n", SORT_CUTOFF);
    printf("Merge Cutoff   : %d\n", MERGE_CUTOFF);
    printf("Execution Time : %.6f seconds\n",
           executionTime);

    printf("Sorted Correct : %s\n",
           sorted ? "YES" : "NO");

    printf("Reference Test : %s\n",
           matches ? "PASSED" : "FAILED");

    printf("=============================\n");

    // Release memory
    free(arr);
    free(temp);
    free(reference);

    return (sorted && matches) ? 0 : 1;
}
