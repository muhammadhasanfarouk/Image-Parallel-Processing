#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include "image_utils.h"

__device__ int clampValue(int value)
{
    return max(0, min(255, value));
}

// --------------------------------------------------
// Blend
// --------------------------------------------------

__global__ void blendKernel(int rows, int cols, int *image1, const int *image2, float alpha)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < rows && j < cols)
    {
        int idx = i * cols + j;

        image1[idx] = clampValue((int)roundf(alpha * image1[idx] + (1.0f - alpha) * image2[idx]));
    }
}

// --------------------------------------------------
// Brightness
// --------------------------------------------------

__global__ void increaseBrightnessKernel(int rows, int cols, int *image, int amount)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < rows && j < cols)
    {
        int idx = i * cols + j;

        image[idx] = clampValue(image[idx] + amount);
    }
}

__global__ void increaseBrightnessRGBKernel(int rows, int cols, RGB *image, int amount)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < rows && j < cols)
    {
        int idx = i * cols + j;

        image[idx].r = clampValue(image[idx].r + amount);
        image[idx].g = clampValue(image[idx].g + amount);
        image[idx].b = clampValue(image[idx].b + amount);
    }
}

// --------------------------------------------------
// RGB to Gray
// --------------------------------------------------

__global__ void RGBtoGreyKernel(int rows, int cols, const RGB *input, int *output)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    float M[3] = {0.299f, 0.587f, 0.114f};

    if (i < rows && j < cols)
    {
        int idx = i * cols + j;

        float gray = M[0] * input[idx].r +
                     M[1] * input[idx].g +
                     M[2] * input[idx].b;

        output[idx] = clampValue((int)roundf(gray));
    }
}

// --------------------------------------------------
// Blur
// --------------------------------------------------

__global__ void blurKernel(int rows, int cols, const int *input, int *output)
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
                int x = max(0, min(cols - 1, j + dx));
                int y = max(0, min(rows - 1, i + dy));

                sum += input[y * cols + x];
            }
        }

        output[i * cols + j] = (sum + 4) / 9;
    }
}

// --------------------------------------------------
// Host initialization functions
// --------------------------------------------------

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

void initializeImage2(int rows, int cols, int *image)
{
    for (int i = 0; i < rows * cols; i++)
    {
        int row = i / cols;
        int col = i % cols;

        image[i] = (row * 2 + col) % 256;
    }
}

// --------------------------------------------------
// Main
// --------------------------------------------------

int main(int argc, char **argv)
{
    int rows = 17000, cols = 17000;
    size_t totalPixels = (size_t)rows * cols;

    float alpha = 0.5f;

    // Host memory
    int *image2 = (int *)malloc(totalPixels * sizeof(int));
    int *blur = (int *)malloc(totalPixels * sizeof(int));
    int *gray = (int *)malloc(totalPixels * sizeof(int));

    RGB *RGBImage1 = (RGB *)malloc(totalPixels * sizeof(RGB));

    if (!image2 || !blur || !gray || !RGBImage1)
    {
        fprintf(stderr, "Host memory allocation failed\n");
        return EXIT_FAILURE;
    }

    initializeImage2(rows, cols, image2);
    initializeImageRGB(rows, cols, RGBImage1);

    // Device memory
    int *d_image2;
    int *d_blur;
    int *d_gray;

    RGB *d_RGBImage1;

    cudaMalloc(&d_image2, totalPixels * sizeof(int));
    cudaMalloc(&d_blur, totalPixels * sizeof(int));
    cudaMalloc(&d_gray, totalPixels * sizeof(int));

    cudaMalloc(&d_RGBImage1, totalPixels * sizeof(RGB));

    cudaMemcpy(d_image2, image2, totalPixels * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_RGBImage1, RGBImage1, totalPixels * sizeof(RGB), cudaMemcpyHostToDevice);

    // Kernel configuration
    dim3 threadsPerBlock(16, 16);

    dim3 blocksPerGrid(
        (cols + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (rows + threadsPerBlock.y - 1) / threadsPerBlock.y);

    cudaEvent_t start, stop;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    // Operations: RGB brightness -> Gray -> Gray brightness -> Blend -> Blur

    increaseBrightnessRGBKernel<<<blocksPerGrid, threadsPerBlock>>>(
        rows, cols, d_RGBImage1, 50);

    RGBtoGreyKernel<<<blocksPerGrid, threadsPerBlock>>>(
        rows, cols, d_RGBImage1, d_gray);

    increaseBrightnessKernel<<<blocksPerGrid, threadsPerBlock>>>(
        rows, cols, d_gray, 50);

    blendKernel<<<blocksPerGrid, threadsPerBlock>>>(
        rows, cols, d_gray, d_image2, alpha);

    blurKernel<<<blocksPerGrid, threadsPerBlock>>>(
        rows, cols, d_gray, d_blur);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float milliseconds = 0.0f;

    cudaEventElapsedTime(&milliseconds, start, stop);

    printf("Total kernel execution time: %.4f ms\n", milliseconds);

    // Copy results back to host
    cudaMemcpy(RGBImage1, d_RGBImage1, totalPixels * sizeof(RGB), cudaMemcpyDeviceToHost);
    cudaMemcpy(gray, d_gray, totalPixels * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(blur, d_blur, totalPixels * sizeof(int), cudaMemcpyDeviceToHost);

    // Save results
    saveRGB1D(rows, cols, RGBImage1, "brightness_rgb.ppm");
    saveGrayInt1D(rows, cols, gray, "blend.pgm");
    saveGrayInt1D(rows, cols, blur, "blur.pgm");

    // Cleanup
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(d_image2);
    cudaFree(d_blur);
    cudaFree(d_gray);
    cudaFree(d_RGBImage1);

    free(image2);
    free(blur);
    free(gray);
    free(RGBImage1);

    printf("CUDA image processing completed successfully.\n");

    return 0;
}