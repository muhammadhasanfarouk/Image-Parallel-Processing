#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "image_utils.h"

#define BLOCK_SIZE 256


__global__ void blendKernel(int rows, int cols, const uint8_t *image1, const uint8_t *image2, uint8_t *image3, float alpha)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < rows && j < cols)
    {
        int idx = i * cols + j;

        image3[idx] =
            alpha * image1[idx] +
            (1.0f - alpha) * image2[idx];
    }
}

// 2. Increase grayscale brightness
__global__ void increaseBrightnessKernel(int n, uint8_t *image)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n && image[idx] < 255)
        image[idx] += 1;
}

// 3. Increase RGB brightness
__global__ void increaseBrightnessRGBKernel(int n, RGB *image)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n)
    {
        if (image[idx].r < 255)
            image[idx].r++;

        if (image[idx].g < 255)
            image[idx].g++;

        if (image[idx].b < 255)
            image[idx].b++;
    }
}

// 4. Convert RGB to grayscale
__global__ void RGBtoGreyKernel(
    int n, const RGB *image, uint8_t *gray)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n)
    {
        gray[idx] = (uint8_t)(0.5f +
            0.299f * image[idx].r +
            0.587f * image[idx].g +
            0.114f * image[idx].b);
    }
}

// ============================================================
// INITIALIZATION
// ============================================================

void initializeImage(int rows, int cols, uint8_t (*image)[cols])
{
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
            image[i][j] = (i + j) % 256;
    }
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

int main()
{
    const int rows = 10000;
    const int cols = 10000;

    const int totalPixels = rows * cols;
    const float alpha = 0.5f;

    int blocks = (totalPixels + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // --------------------------------------------------------
    // HOST MEMORY
    // --------------------------------------------------------

    uint8_t (*image1)[cols] = malloc(rows * sizeof(*image1));
    uint8_t (*image2)[cols] = malloc(rows * sizeof(*image2));
    uint8_t (*image3)[cols] = malloc(rows * sizeof(*image3));

    RGB(*RGBImage1)
    [cols] = malloc(rows * sizeof(*RGBImage1));

    uint8_t (*gray)[cols] = malloc(rows * sizeof(*gray));

    if (!image1 || !image2 || !image3 ||
        !RGBImage1 || !gray)
    {
        printf("Host memory allocation failed!\n");
        return EXIT_FAILURE;
    }

    initializeImage(rows, cols, image1);
    initializeImage(rows, cols, image2);
    initializeImageRGB(rows, cols, RGBImage1);

    // --------------------------------------------------------
    // DEVICE MEMORY
    // --------------------------------------------------------

    uint8_t *d_image1, *d_image2, *d_image3;
    RGB *d_RGBImage1;
    uint8_t *d_gray;

    cudaMalloc(&d_image1, rows * cols * sizeof(uint8_t));

    cudaMalloc(&d_image2, rows * cols * sizeof(uint8_t));

    cudaMalloc(&d_image3, rows * cols * sizeof(uint8_t));

    cudaMalloc(&d_RGBImage1, rows * cols * sizeof(RGB));

    cudaMalloc(&d_gray, rows * cols * sizeof(uint8_t));

    // --------------------------------------------------------
    // START TIMING
    // --------------------------------------------------------

    cudaEvent_t start, stop;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    // --------------------------------------------------------
    // HOST TO DEVICE
    // --------------------------------------------------------

    cudaMemcpy(d_image1, image1, rows * cols * sizeof(uint8_t), cudaMemcpyHostToDevice);

    cudaMemcpy(d_image2, image2, rows * cols * sizeof(uint8_t), cudaMemcpyHostToDevice);

    cudaMemcpy(d_RGBImage1, RGBImage1, rows * cols * sizeof(RGB), cudaMemcpyHostToDevice);

    // --------------------------------------------------------
    // GPU COMPUTATION
    // --------------------------------------------------------

    // 1. Blend
    blendKernel<<<blocks, BLOCK_SIZE>>>(totalPixels, d_image1, d_image2, d_image3, alpha);

    CUDA_CHECK(cudaGetLastError());

    // 2. Increase grayscale brightness
    increaseBrightnessKernel<<<blocks, BLOCK_SIZE>>>(totalPixels, d_image3);

    CUDA_CHECK(cudaGetLastError());

    // 3. Increase RGB brightness
    increaseBrightnessRGBKernel<<<blocks, BLOCK_SIZE>>>(totalPixels, d_RGBImage1);

    CUDA_CHECK(cudaGetLastError());

    // 4. RGB to grayscale
    RGBtoGreyKernel<<<blocks, BLOCK_SIZE>>>(totalPixels, d_RGBImage1, d_gray);

    CUDA_CHECK(cudaGetLastError());

    // --------------------------------------------------------
    // DEVICE TO HOST
    // --------------------------------------------------------

    CUDA_CHECK(cudaMemcpy(
        image3, d_image3,
        totalPixels * sizeof(uint8_t),
        cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(
        RGBImage1, d_RGBImage1,
        totalPixels * sizeof(RGB),
        cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(
        gray, d_gray,
        totalPixels * sizeof(uint8_t),
        cudaMemcpyDeviceToHost));

    // --------------------------------------------------------
    // STOP TIMING
    // --------------------------------------------------------

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsedTime;

    CUDA_CHECK(cudaEventElapsedTime(
        &elapsedTime, start, stop));

    printf("CUDA Execution time: %.3f ms\n", elapsedTime);

    // --------------------------------------------------------
    // SAVE RESULTS
    // --------------------------------------------------------

    saveRGB1D(rows, cols, &RGBImage1[0][0], "original_cuda.ppm");

    saveGrayU81D(rows, cols, &image3[0][0], "brightness_cuda.pgm");

    saveGrayU81D(rows, cols, &gray[0][0], "grayscale_cuda.pgm");

    // --------------------------------------------------------
    // CLEANUP
    // --------------------------------------------------------

    cudaFree(d_image1);
    cudaFree(d_image2);
    cudaFree(d_image3);
    cudaFree(d_RGBImage1);
    cudaFree(d_gray);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    free(image1);
    free(image2);
    free(image3);
    free(RGBImage1);
    free(gray);

    return 0;
}
