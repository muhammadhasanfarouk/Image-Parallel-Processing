#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "image_utils.h"

__device__ int clampValue(int value)
{
    return max(0, min(255, value));
}

__global__ void blendKernel(int rows, int cols, const int *image1, const int *image2, int *output, float alpha)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < rows && j < cols)
    {
        int idx = i * cols + j;

        output[idx] = clampValue((int)(alpha * image1[idx] + (1.0f - alpha) * image2[idx]));
    }
}

__global__ void increaseBrightnessKernel(int rows, int cols, const int *input, int *output, int amount)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < rows && j < cols)
    {
        int idx = i * cols + j;

        output[idx] = clampValue(input[idx] + amount);
    }
}

__global__ void increaseBrightnessRGBKernel(int rows, int cols, const RGB *input, RGB *output, int amount)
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

__global__ void RGBtoGreyKernel(int rows, int cols, const RGB *input, float *output)
{

    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    float M[3] = {0.299, 0.587, 0.114};

    if (i < rows && j < cols)
    {
        int idx = i * cols + j;

        output[idx] =
            M[0] * input[idx].r +
            M[1] * input[idx].g +
            M[2] * input[idx].b;
    }
}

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

        output[i * cols + j] = sum / 9;
    }
}

// __global__ void sobelKernel(int rows, int cols, const int *input, int *output)
// {
//     int j = blockIdx.x * blockDim.x + threadIdx.x;
//     int i = blockIdx.y * blockDim.y + threadIdx.y;

//     if (i < rows && j < cols)
//     {
//         // Clamp coordinates to image boundaries
//         int left = max(0, j - 1);
//         int right = min(cols - 1, j + 1);
//         int top = max(0, i - 1);
//         int bottom = min(rows - 1, i + 1);

//         // Read the 3x3 neighborhood from global memory
//         int p00 = input[top * cols + left];
//         int p01 = input[top * cols + j];
//         int p02 = input[top * cols + right];

//         int p10 = input[i * cols + left];
//         int p12 = input[i * cols + right];

//         int p20 = input[bottom * cols + left];
//         int p21 = input[bottom * cols + j];
//         int p22 = input[bottom * cols + right];

//         // Horizontal gradient
//         int gx = -p00 + p02 - 2 * p10 + 2 * p12 - p20 + p22;

//         // Vertical gradient
//         int gy = -p00 - 2 * p01 - p02 + p20 + 2 * p21 + p22;

//         // Gradient magnitude
//         int magnitude = (int)sqrtf((float)(gx * gx + gy * gy));

//         // Clamp result to [0, 255]
//         output[i * cols + j] = min(255, magnitude);
//     }
// }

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

void initializeImage(int rows, int cols, int *image)
{
    for (int i = 0; i < rows * cols; i++)
    {
        int row = i / cols;
        int col = i % cols;

        image[i] = (row + col) % 256;
    }
}

int main(int argc, char **argv)
{
    int rows = 17000, cols = 17000;
    size_t totalPixels = (size_t)rows * cols;

    float alpha = 0.5f;

    // Host memory
    int *image1 = (int *)malloc(totalPixels * sizeof(int));
    int *image2 = (int *)malloc(totalPixels * sizeof(int));
    int *image3 = (int *)malloc(totalPixels * sizeof(int));
    int *blend = (int *)malloc(totalPixels * sizeof(int));
    int *brightness = (int *)malloc(totalPixels * sizeof(int));
    int *blur = (int *)malloc(totalPixels * sizeof(int));

    float *gray = (float *)malloc(totalPixels * sizeof(float));

    RGB *RGBImage1 = (RGB *)malloc(totalPixels * sizeof(RGB));
    RGB *RGBBrightness = (RGB *)malloc(totalPixels * sizeof(RGB));

    initializeImage(rows, cols, image1);
    initializeImage(rows, cols, image2);
    initializeImage(rows, cols, image3);
    initializeImageRGB(rows, cols, RGBImage1);

    saveRGB1D(rows, cols, RGBImage1, "original.ppm");

    int *d_image1;
    int *d_image2;
    int *d_image3;
    int *d_blend;
    int *d_brightness;
    int *d_blur;

    RGB *d_RGBImage1;
    RGB *d_RGBBrightness;

    float *d_gray;

    cudaMalloc(&d_image1, totalPixels * sizeof(int));
    cudaMalloc(&d_image2, totalPixels * sizeof(int));
    cudaMalloc(&d_image3, totalPixels * sizeof(int));
    cudaMalloc(&d_blend, totalPixels * sizeof(int));
    cudaMalloc(&d_brightness, totalPixels * sizeof(int));
    cudaMalloc(&d_blur, totalPixels * sizeof(int));

    cudaMalloc(&d_RGBImage1, totalPixels * sizeof(RGB));
    cudaMalloc(&d_RGBBrightness, totalPixels * sizeof(RGB));

    cudaMalloc(&d_gray, totalPixels * sizeof(float));

    cudaMemcpy(d_image1, image1, totalPixels * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_image2, image2, totalPixels * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_image3, image3, totalPixels * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_RGBImage1, RGBImage1, totalPixels * sizeof(RGB), cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(16, 16);

    dim3 blocksPerGrid(
        (cols + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (rows + threadsPerBlock.y - 1) / threadsPerBlock.y);

    cudaEvent_t start, stop;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    blendKernel<<<blocksPerGrid, threadsPerBlock>>>(rows, cols, d_image1, d_image2, d_blend, alpha);

    increaseBrightnessKernel<<<blocksPerGrid, threadsPerBlock>>>(rows, cols, d_image3, d_brightness, 50);

    increaseBrightnessRGBKernel<<<blocksPerGrid, threadsPerBlock>>>(rows, cols, d_RGBImage1, d_RGBBrightness, 50);

    RGBtoGreyKernel<<<blocksPerGrid, threadsPerBlock>>>(rows, cols, d_RGBImage1, d_gray);

    blurKernel<<<blocksPerGrid, threadsPerBlock>>>(rows, cols, d_image3, d_blur);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float milliseconds = 0.0f;

    cudaEventElapsedTime(&milliseconds, start, stop);

    printf("Total kernel execution time: %.4f ms\n", milliseconds);

    cudaMemcpy(blend, d_blend, totalPixels * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(brightness, d_brightness, totalPixels * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(RGBBrightness, d_RGBBrightness, totalPixels * sizeof(RGB), cudaMemcpyDeviceToHost);
    cudaMemcpy(gray, d_gray, totalPixels * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(blur, d_blur, totalPixels * sizeof(int), cudaMemcpyDeviceToHost);

    saveGrayInt1D(rows, cols, blend, "blended.pgm");
    saveGrayInt1D(rows, cols, brightness, "brightness.pgm");
    saveRGB1D(rows, cols, RGBBrightness, "brightness_rgb.ppm");
    saveGray1D(rows, cols, gray, "grayscale.pgm");
    saveGrayInt1D(rows, cols, blur, "blur.pgm");

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(d_image1);
    cudaFree(d_image2);
    cudaFree(d_image3);
    cudaFree(d_blend);
    cudaFree(d_brightness);
    cudaFree(d_blur);
    cudaFree(d_RGBImage1);
    cudaFree(d_RGBBrightness);
    cudaFree(d_gray);

    free(image1);
    free(image2);
    free(image3);
    free(blend);
    free(brightness);
    free(blur);
    free(gray);
    free(RGBImage1);
    free(RGBBrightness);

    printf("CUDA image processing completed successfully.\n");

    return 0;
}
