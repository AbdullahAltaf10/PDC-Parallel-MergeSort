
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <omp.h>

#define CUTOFF 8192

// Merge two sorted parts
void merge(int arr[], int left, int mid, int right, int temp[]) {
    int i = left;
    int j = mid + 1;
    int k = left;

    while (i <= mid && j <= right) {
        if (arr[i] <= arr[j]) {
            temp[k++] = arr[i++];
        } else {
            temp[k++] = arr[j++];
        }
    }

    while (i <= mid) {
        temp[k++] = arr[i++];
    }

    while (j <= right) {
        temp[k++] = arr[j++];
    }

    for (int x = left; x <= right; x++) {
        arr[x] = temp[x];
    }
}

// Normal sequential MergeSort for small parts
void sequentialMergeSort(int arr[], int left, int right,
                         int temp[]) {
    if (left >= right) {
        return;
    }

    int mid = left + (right - left) / 2;

    sequentialMergeSort(arr, left, mid, temp);
    sequentialMergeSort(arr, mid + 1, right, temp);

    merge(arr, left, mid, right, temp);
}

// Parallel MergeSort using OpenMP tasks
void parallelMergeSort(int arr[], int left, int right,
                       int temp[]) {
    if (left >= right) {
        return;
    }

    // Small parts are sorted sequentially
    if (right - left + 1 <= CUTOFF) {
        sequentialMergeSort(arr, left, right, temp);
        return;
    }

    int mid = left + (right - left) / 2;

    // Create tasks for the two halves
    #pragma omp task shared(arr, temp) firstprivate(left, mid)
    {
        parallelMergeSort(arr, left, mid, temp);
    }

    #pragma omp task shared(arr, temp) firstprivate(mid, right)
    {
        parallelMergeSort(arr, mid + 1, right, temp);
    }

    // Wait until both halves are sorted
    #pragma omp taskwait

    merge(arr, left, mid, right, temp);
}

int main() {
    int n, threads;

    printf("=====================================\n");
    printf("    PDC RESEARCH PROJECT - PHASE 2\n");
    printf("       PARALLEL MERGE SORT\n");
    printf("=====================================\n");

    printf("Enter number of elements: ");
    if (scanf("%d", &n) != 1 || n <= 0 || n > 10000000) {
        printf("Invalid array size!\n");
        return 1;
    }

    printf("Enter number of threads (1, 2, 4, 8): ");
    if (scanf("%d", &threads) != 1 || threads < 1 ||
        threads > 8) {
        printf("Invalid thread count!\n");
        return 1;
    }

    int *arr = malloc((size_t)n * sizeof(int));
    int *temp = malloc((size_t)n * sizeof(int));

    if (arr == NULL || temp == NULL) {
        printf("Memory allocation failed!\n");
        free(arr);
        free(temp);
        return 1;
    }

    // Same random seed as sequential version
    srand(42);

    for (int i = 0; i < n; i++) {
        arr[i] = rand() % 100000;
    }

    omp_set_dynamic(0);
    omp_set_num_threads(threads);

    double start = omp_get_wtime();

    #pragma omp parallel
    {
        #pragma omp single
        {
            parallelMergeSort(arr, 0, n - 1, temp);
        }
    }

    double end = omp_get_wtime();
    double executionTime = end - start;

    // Verify the output
    int sorted = 1;

    for (int i = 1; i < n; i++) {
        if (arr[i] < arr[i - 1]) {
            sorted = 0;
            break;
        }
    }

    printf("\n========== RESULTS ==========\n");
    printf("Algorithm      : Parallel MergeSort\n");
    printf("Array Size     : %d\n", n);
    printf("Threads Used   : %d\n", threads);
    printf("Cutoff Value   : %d\n", CUTOFF);
    printf("Execution Time : %.6f seconds\n", executionTime);
    printf("Sorted Correct : %s\n", sorted ? "YES" : "NO");
    printf("=============================\n");

    free(arr);
    free(temp);

    return sorted ? 0 : 1;
}
