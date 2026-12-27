
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "image_utils.h"

#define TILE_SIZE 16
#define BLOCK_SIZE 256

__device__ int clampValue(int value)
{
    if (value < 0) return 0;
    if (value > 255) return 255;
    return value;
}

__global__ void blendKernel(int rows, int cols, const uint8_t *input1, const uint8_t *input2, uint8_t *output, float alpha)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < rows && j < cols)
    {
        int idx = i * cols + j;

        output[idx] = clampValue((int)(alpha * input1[idx] + (1.0f - alpha) * input2[idx]));
    }
}

__global__ void increaseBrightnessKernel(int rows, int cols, const uint8_t *input, uint8_t *output, int amount)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < rows && j < cols)
    {
        int idx = i * cols + j;

        output[idx] = clampValue(input[idx] + amount);
    }
}

__global__ void increaseBrightnessRGBKernel(int rows, int cols, RGB *input, RGB *output, int amount)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < rows && j < cols)
    {
        int idx = i * cols + j;

        output[idx].r = clampValue(input[idx].r + amount);
        output[idx].g = clampValue(input[idx].g + amount);
        output[idx].b = clampValue(input[idx].b + amount);
    }
}

__global__ void RGBtoGreyKernel(int rows, int cols, const RGB *image, uint8_t *gray)
{
    float M[3] = {0.299f, 0.587f, 0.114f};

    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < rows && j < cols)
    {
        int idx = i * cols + j;

        gray[idx] = (uint8_t)(0.5f +
            M[0] * image[idx].r +
            M[1] * image[idx].g +
            M[2] * image[idx].b);
    }
}
__global__ void blurKernel(int rows, int cols, const uint8_t *input, uint8_t *output)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < rows && j < cols)
    {
        int sum = 0;

        for (int dy = -1; dy <= 1; dy++)
        {
            for (int dx = -1; dx <= 1; dx++)
            {
                int x = j + dx;
                int y = i + dy;

                x = max(0, min(cols - 1, x));
                y = max(0, min(rows - 1, y));

                sum += input[y * cols + x];
            }
        }

        output[i * cols + j] = sum / 9;
    }
}



void initializeImageRGB(int rows, int cols, RGB *image)
{
    for (int i = 0; i < rows * cols; i++)
    {
        int row = i / cols;
        int col = i % cols;

        image[i].r = (row + col) % 256;
        image[i].g = (row * 2 + col) % 256;
        image[i].b = (row + col * 2) % 256;
    }
}

void initializeImage(int rows, int cols, uint8_t *image)
{
    for (int i = 0; i < rows * cols; i++)
    {
        int row = i / cols;
        int col = i % cols;

        image[i] = (row + col) % 256;
    }
}

void displayMatrix(int rows, int cols, const uint8_t *arr)
{
    for (int i = 0; i < rows * cols; i++)
    {
        printf("%4d ", arr[i]);

        if ((i + 1) % cols == 0)
            printf("\n");
    }
}

void displayMatrixFloat(int rows, int cols, float *arr)
{
    for (int i = 0; i < rows * cols; i++)
    {
        printf("%4.2f ", arr[i]);

        if ((i + 1) % cols == 0)
            printf("\n");
    }
}

void displayRGB(int rows, int cols, RGB *arr)
{
    for (int i = 0; i < rows * cols; i++)
    {
        printf("{%3d, %3d, %3d} ", arr[i].r, arr[i].g, arr[i].b);

        if ((i + 1) % cols == 0)
            printf("\n");
    }
}

// --------------------------------------------------
// Main
// --------------------------------------------------

int main(int argc, char **argv)
{
    int rows = 1000, cols = 1000;
    int totalPixels = rows * cols;

    float alpha = 0.5f;

    // Host allocations
    uint8_t *image1 = (uint8_t *)malloc(totalPixels * sizeof(uint8_t));
    uint8_t *image2 = (uint8_t *)malloc(totalPixels * sizeof(uint8_t));
    uint8_t *image3 = (uint8_t *)malloc(totalPixels * sizeof(uint8_t));
    uint8_t *blur = (uint8_t *)malloc(totalPixels * sizeof(uint8_t));

    uint8_t *gray = (uint8_t *)malloc(totalPixels * sizeof(uint8_t));

    RGB *RGBImage1 = (RGB *)malloc(totalPixels * sizeof(RGB));

    if (!image1 || !image2 || !image3 || !blur || !gray || !RGBImage1)
    {
        fprintf(stderr, "Host memory allocation failed\n");
        return EXIT_FAILURE;
    }

    // Initialize host images
    initializeImage(rows, cols, image1);
    initializeImage(rows, cols, image2);
    initializeImage(rows, cols, image3);
    initializeImageRGB(rows, cols, RGBImage1);

    // Save original RGB image
    saveRGB1D(rows, cols, RGBImage1, "original.ppm");

    // Device allocations
    uint8_t *d_image1, *d_image2, *d_image3, *d_blur;
    RGB *d_RGBImage1, *d_RGBOutput;
    uint8_t *d_gray;

    CUDA_CHECK(cudaMalloc(&d_image1, totalPixels * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_image2, totalPixels * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_image3, totalPixels * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_blur, totalPixels * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_RGBImage1, totalPixels * sizeof(RGB)));
    CUDA_CHECK(cudaMalloc(&d_RGBOutput, totalPixels * sizeof(RGB)));
    CUDA_CHECK(cudaMalloc(&d_gray, totalPixels * sizeof(uint8_t)));

    // Copy input images to device global memory
    CUDA_CHECK(cudaMemcpy(d_image1, image1, totalPixels * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_image2, image2, totalPixels * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_image3, image3, totalPixels * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_RGBImage1, RGBImage1, totalPixels * sizeof(RGB), cudaMemcpyHostToDevice));

    // 2D grid configuration
    dim3 threads(TILE_SIZE, TILE_SIZE);
    dim3 blocks((cols + threads.x - 1) / threads.x, (rows + threads.y - 1) / threads.y);

    // Launch kernels
    blendKernel<<<blocks, threads>>>(rows, cols, d_image1, d_image2, d_image1, alpha);
    increaseBrightnessKernel<<<blocks, threads>>>(rows, cols, d_image3, d_image2, 50);
    increaseBrightnessRGBKernel<<<blocks, threads>>>(rows, cols, d_RGBImage1, d_RGBOutput, 50);
    RGBtoGreyKernel<<<blocks, threads>>>(rows, cols, d_RGBImage1, d_gray, M[0], M[1], M[2]);
    blurKernel<<<blocks, threads>>>(rows, cols, d_image3, d_blur);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Copy results back to host
    CUDA_CHECK(cudaMemcpy(image1, d_image1, totalPixels * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(image2, d_image2, totalPixels * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(RGBImage1, d_RGBOutput, totalPixels * sizeof(RGB), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gray, d_gray, totalPixels * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(blur, d_blur, totalPixels * sizeof(uint8_t), cudaMemcpyDeviceToHost));

    // Save results
    saveGrayU81D(rows, cols, image1, "blended.pgm");
    saveGrayU81D(rows, cols, image2, "brightness.pgm");
    saveRGB1D(rows, cols, RGBImage1, "brightness_rgb.ppm");
    saveGrayU81D(rows, cols, gray, "grayscale.pgm");
    saveGrayU81D(rows, cols, blur, "blur.pgm");

    // Free device memory
    CUDA_CHECK(cudaFree(d_image1));
    CUDA_CHECK(cudaFree(d_image2));
    CUDA_CHECK(cudaFree(d_image3));
    CUDA_CHECK(cudaFree(d_blur));
    CUDA_CHECK(cudaFree(d_RGBImage1));
    CUDA_CHECK(cudaFree(d_RGBOutput));
    CUDA_CHECK(cudaFree(d_gray));

    // Free host memory
    free(image1);
    free(image2);
    free(image3);
    free(blur);
    free(RGBImage1);
    free(gray);

    return 0;
}
