
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>
#include <cuda_runtime.h>
#include "image_utils.h"

#define BLOCK_SIZE 256

#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t err = call;                               \
        if (err != cudaSuccess) {                             \
            fprintf(stderr, "CUDA error on rank %d: %s\n",   \
                    rank, cudaGetErrorString(err));           \
            MPI_Abort(MPI_COMM_WORLD, 1);                     \
        }                                                     \
    } while (0)

// ============================================================
// CUDA KERNELS
// ============================================================

// 1. Blend two grayscale images
__global__ void blendKernel(
    int n, const int *image1, const int *image2,
    int *image3, float alpha)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n)
    {
        image3[idx] =
            alpha * image1[idx] + (1.0f - alpha) * image2[idx];
    }
}

// 2. Increase brightness of grayscale image
__global__ void brightnessKernel(int n, int *image)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n)
    {
        if (image[idx] < 255)
            image[idx] += 1;
    }
}

// 3. Increase brightness of RGB image
__global__ void brightnessRGBKernel(int n, RGB *image)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n)
    {
        if (image[idx].r < 255)
            image[idx].r += 1;

        if (image[idx].g < 255)
            image[idx].g += 1;

        if (image[idx].b < 255)
            image[idx].b += 1;
    }
}

// 4. Convert RGB image to grayscale
__global__ void RGBtoGreyKernel(
    int n, const RGB *image, float *gray)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n)
    {
        gray[idx] =
            0.299f * image[idx].r +
            0.587f * image[idx].g +
            0.114f * image[idx].b;
    }
}

// ============================================================
// INITIALIZATION
// ============================================================

void initializeImage(int rows, int cols, int (*image)[cols])
{
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            image[i][j] = (i + j) % 256;
}

void initializeImageRGB(int rows, int cols, RGB (*image)[cols])
{
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            image[i][j].r = (i + j) % 256;
            image[i][j].g = (i * 2 + j) % 256;
            image[i][j].b = (i + j * 2) % 256;
        }
    }
}

// ============================================================
// MAIN
// ============================================================

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int rows = 10000;
    const int cols = 10000;
    const int totalPixels = rows * cols;

    const float alpha = 0.5f;

    // --------------------------------------------------------
    // Select GPU
    // --------------------------------------------------------

    int deviceCount = 0;

    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));

    if (deviceCount == 0)
    {
        if (rank == 0)
            printf("No CUDA-capable GPU found.\n");

        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    CUDA_CHECK(cudaSetDevice(rank % deviceCount));

    // --------------------------------------------------------
    // Distribute rows among MPI processes
    // Handles rows that are not evenly divisible by size.
    // --------------------------------------------------------

    int *counts = malloc(size * sizeof(int));
    int *displs = malloc(size * sizeof(int));

    int *rgbCounts = malloc(size * sizeof(int));
    int *rgbDispls = malloc(size * sizeof(int));

    int offset = 0;
    int rgbOffset = 0;

    for (int p = 0; p < size; p++)
    {
        int processRows = rows / size +
                          (p < rows % size ? 1 : 0);

        counts[p] = processRows * cols;
        displs[p] = offset;

        rgbCounts[p] = processRows * cols * sizeof(RGB);
        rgbDispls[p] = rgbOffset;

        offset += counts[p];
        rgbOffset += rgbCounts[p];
    }

    int localRows = rows / size +
                    (rank < rows % size ? 1 : 0);

    int localPixels = localRows * cols;

    // --------------------------------------------------------
    // Host memory
    // --------------------------------------------------------

    int (*image1)[cols] = NULL;
    int (*image2)[cols] = NULL;
    int (*image3)[cols] = NULL;

    RGB (*RGBImage1)[cols] = NULL;

    float (*gray)[cols] = NULL;

    if (rank == 0)
    {
        image1 = malloc(rows * sizeof(*image1));
        image2 = malloc(rows * sizeof(*image2));
        image3 = malloc(rows * sizeof(*image3));

        RGBImage1 = malloc(rows * sizeof(*RGBImage1));
        gray = malloc(rows * sizeof(*gray));

        initializeImage(rows, cols, image1);
        initializeImage(rows, cols, image2);
        initializeImageRGB(rows, cols, RGBImage1);
    }

    // Local host partitions
    int (*localImage1)[cols] =
        malloc(localRows * sizeof(*localImage1));

    int (*localImage2)[cols] =
        malloc(localRows * sizeof(*localImage2));

    int (*localImage3)[cols] =
        malloc(localRows * sizeof(*localImage3));

    RGB (*RGBlocalImage1)[cols] =
        malloc(localRows * sizeof(*RGBlocalImage1));

    float (*localGray)[cols] =
        malloc(localRows * sizeof(*localGray));

    // --------------------------------------------------------
    // MPI SCATTER
    // --------------------------------------------------------

    MPI_Scatterv(
        image1, counts, displs, MPI_INT,
        localImage1, localPixels, MPI_INT,
        0, MPI_COMM_WORLD);

    MPI_Scatterv(
        image2, counts, displs, MPI_INT,
        localImage2, localPixels, MPI_INT,
        0, MPI_COMM_WORLD);

    // Use bytes for RGB to avoid assuming its MPI datatype.
    MPI_Scatterv(
        RGBImage1, rgbCounts, rgbDispls, MPI_BYTE,
        RGBlocalImage1, localPixels * sizeof(RGB), MPI_BYTE,
        0, MPI_COMM_WORLD);

    // --------------------------------------------------------
    // DEVICE MEMORY
    // --------------------------------------------------------

    int *d_image1, *d_image2, *d_image3;
    RGB *d_RGBImage1;
    float *d_gray;

    CUDA_CHECK(cudaMalloc(
        &d_image1, localPixels * sizeof(int)));

    CUDA_CHECK(cudaMalloc(
        &d_image2, localPixels * sizeof(int)));

    CUDA_CHECK(cudaMalloc(
        &d_image3, localPixels * sizeof(int)));

    CUDA_CHECK(cudaMalloc(
        &d_RGBImage1, localPixels * sizeof(RGB)));

    CUDA_CHECK(cudaMalloc(
        &d_gray, localPixels * sizeof(float)));

    // --------------------------------------------------------
    // COMPUTATION
    // --------------------------------------------------------

    MPI_Barrier(MPI_COMM_WORLD);

    double start = MPI_Wtime();

    // Copy input partitions from host to GPU
    CUDA_CHECK(cudaMemcpy(
        d_image1, localImage1,
        localPixels * sizeof(int),
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(
        d_image2, localImage2,
        localPixels * sizeof(int),
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(
        d_RGBImage1, RGBlocalImage1,
        localPixels * sizeof(RGB),
        cudaMemcpyHostToDevice));

    int blocks = (localPixels + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // 1. Blend
    blendKernel<<<blocks, BLOCK_SIZE>>>(
        localPixels, d_image1, d_image2,
        d_image3, alpha);

    CUDA_CHECK(cudaGetLastError());

    // 2. Increase grayscale brightness
    brightnessKernel<<<blocks, BLOCK_SIZE>>>(
        localPixels, d_image3);

    CUDA_CHECK(cudaGetLastError());

    // 3. Increase RGB brightness
    brightnessRGBKernel<<<blocks, BLOCK_SIZE>>>(
        localPixels, d_RGBImage1);

    CUDA_CHECK(cudaGetLastError());

    // 4. RGB to grayscale
    RGBtoGreyKernel<<<blocks, BLOCK_SIZE>>>(
        localPixels, d_RGBImage1, d_gray);

    CUDA_CHECK(cudaGetLastError());

    // Wait for GPU computations to finish
    CUDA_CHECK(cudaDeviceSynchronize());

    // --------------------------------------------------------
    // COPY RESULTS FROM GPU TO HOST
    // --------------------------------------------------------

    CUDA_CHECK(cudaMemcpy(
        localImage3, d_image3,
        localPixels * sizeof(int),
        cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(
        RGBlocalImage1, d_RGBImage1,
        localPixels * sizeof(RGB),
        cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(
        localGray, d_gray,
        localPixels * sizeof(float),
        cudaMemcpyDeviceToHost));

    double end = MPI_Wtime();

    double localTime = end - start;
    double maxTime;

    MPI_Reduce(
        &localTime, &maxTime, 1,
        MPI_DOUBLE, MPI_MAX,
        0, MPI_COMM_WORLD);

    // --------------------------------------------------------
    // MPI GATHER
    // --------------------------------------------------------

    MPI_Gatherv(
        localImage3, localPixels, MPI_INT,
        image3, counts, displs, MPI_INT,
        0, MPI_COMM_WORLD);

    MPI_Gatherv(
        RGBlocalImage1, localPixels * sizeof(RGB), MPI_BYTE,
        RGBImage1, rgbCounts, rgbDispls, MPI_BYTE,
        0, MPI_COMM_WORLD);

    MPI_Gatherv(
        localGray, localPixels, MPI_FLOAT,
        gray, counts, displs, MPI_FLOAT,
        0, MPI_COMM_WORLD);

    // --------------------------------------------------------
    // SAVE RESULTS
    // --------------------------------------------------------

    if (rank == 0)
    {
        printf("CUDA + MPI Execution time: %.3f ms\n",
               maxTime * 1000.0);

        saveRGB(rows, cols, RGBImage1,
                "original_parallel.ppm");

        saveGrayInt(rows, cols, image3,
                    "brightness_parallel.pgm");

        saveGray(rows, cols, gray,
                 "grayscale_parallel.pgm");
    }

    // --------------------------------------------------------
    // CLEANUP
    // --------------------------------------------------------

    cudaFree(d_image1);
    cudaFree(d_image2);
    cudaFree(d_image3);
    cudaFree(d_RGBImage1);
    cudaFree(d_gray);

    free(localImage1);
    free(localImage2);
    free(localImage3);
    free(RGBlocalImage1);
    free(localGray);

    if (rank == 0)
    {
        free(image1);
        free(image2);
        free(image3);
        free(RGBImage1);
        free(gray);
    }

    free(counts);
    free(displs);
    free(rgbCounts);
    free(rgbDispls);

    MPI_Finalize();

    return 0;
}
