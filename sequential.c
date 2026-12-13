
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

// Merge two sorted parts of the array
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

// Sequential MergeSort
void mergeSort(int arr[], int left, int right, int temp[]) {
    if (left >= right) {
        return;
    }

    int mid = left + (right - left) / 2;

    mergeSort(arr, left, mid, temp);
    mergeSort(arr, mid + 1, right, temp);

    merge(arr, left, mid, right, temp);
}

int main() {
    int n;

    printf("=====================================\n");
    printf("    PDC RESEARCH PROJECT - PHASE 1\n");
    printf("       SEQUENTIAL MERGE SORT\n");
    printf("=====================================\n");

    printf("Enter number of elements: ");
    if (scanf("%d", &n) != 1 || n <= 0 || n > 10000000) {
        printf("Invalid array size!\n");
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

    srand(42);

    for (int i = 0; i < n; i++) {
        arr[i] = rand() % 100000;
    }

    // Measure sorting time
    struct timespec start, end;

    clock_gettime(CLOCK_MONOTONIC, &start);

    mergeSort(arr, 0, n - 1, temp);

    clock_gettime(CLOCK_MONOTONIC, &end);

    double executionTime =
        (end.tv_sec - start.tv_sec) +
        (end.tv_nsec - start.tv_nsec) / 1000000000.0;

    // Verify correct sorting
    int sorted = 1;

    for (int i = 1; i < n; i++) {
        if (arr[i] < arr[i - 1]) {
            sorted = 0;
            break;
        }
    }

    printf("\n========== RESULTS ==========\n");
    printf("Algorithm      : Sequential MergeSort\n");
    printf("Array Size     : %d\n", n);
    printf("Threads Used   : 1\n");
    printf("Execution Time : %.6f seconds\n", executionTime);
    printf("Sorted Correct : %s\n", sorted ? "YES" : "NO");
    printf("=============================\n");

    free(arr);
    free(temp);

    return sorted ? 0 : 1;
}
