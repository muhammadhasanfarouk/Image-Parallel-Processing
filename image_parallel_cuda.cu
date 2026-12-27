#ifndef IMAGE_SIZE
#define IMAGE_SIZE 30000
#endif

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include "image_utils.h"

__device__ int clampValue(int value)
{
    return max(0, min(255, value));
}

__global__ void blendKernel(int rows, int cols, uint8_t *image1, const uint8_t *image2, float alpha)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < rows && j < cols)
    {
        int idx = i * cols + j;

        image1[idx] = clampValue((int)roundf(alpha * image1[idx] + (1.0f - alpha) * image2[idx]));
    }
}


__global__ void increaseBrightnessKernel(int rows, int cols, uint8_t *image, int amount)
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


__global__ void RGBtoGreyKernel(int rows, int cols, const RGB *input, uint8_t *output)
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
                int x = max(0, min(cols - 1, j + dx));
                int y = max(0, min(rows - 1, i + dy));

                sum += input[y * cols + x];
            }
        }

        output[i * cols + j] = (sum + 4) / 9;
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

void initializeImage2(int rows, int cols, uint8_t *image)
{
    for (int i = 0; i < rows * cols; i++)
    {
        int row = i / cols;
        int col = i % cols;

        image[i] = (row * 2 + col) % 256;
    }
}


typedef struct
{
    int rows, cols;
    size_t totalPixels;
    float alpha;
    RGB *RGBImage;
    uint8_t *graySource, *grayFromRGB, *blur;
    RGB *d_RGBImage;
    uint8_t *d_graySource, *d_grayFromRGB, *d_blur;
    dim3 threadsPerBlock, blocksPerGrid;
    cudaEvent_t start, stop;
    float milliseconds;
} ImageContext;

int allocateMemory(ImageContext *context)
{
    context->rows = IMAGE_SIZE;
    context->cols = IMAGE_SIZE;
    context->totalPixels = (size_t)context->rows * context->cols;
    context->alpha = 0.5f;

    context->RGBImage = (RGB *)malloc(context->totalPixels * sizeof(RGB));
    context->graySource = (uint8_t *)malloc(context->totalPixels * sizeof(uint8_t));
    context->grayFromRGB = (uint8_t *)malloc(context->totalPixels * sizeof(uint8_t));
    context->blur = (uint8_t *)malloc(context->totalPixels * sizeof(uint8_t));

    if (!context->RGBImage || !context->graySource || !context->grayFromRGB || !context->blur)
    {
        fprintf(stderr, "Host memory allocation failed\n");
        return 0;
    }

    cudaMalloc(&context->d_RGBImage, context->totalPixels * sizeof(RGB));
    cudaMalloc(&context->d_graySource, context->totalPixels * sizeof(uint8_t));
    cudaMalloc(&context->d_grayFromRGB, context->totalPixels * sizeof(uint8_t));
    cudaMalloc(&context->d_blur, context->totalPixels * sizeof(uint8_t));
    return 1;
}

void initializeImages(ImageContext *context)
{
    initializeImage2(context->rows, context->cols, context->graySource);
    initializeImageRGB(context->rows, context->cols, context->RGBImage);

    cudaMemcpy(context->d_graySource, context->graySource, context->totalPixels * sizeof(uint8_t), cudaMemcpyHostToDevice);
    cudaMemcpy(context->d_RGBImage, context->RGBImage, context->totalPixels * sizeof(RGB), cudaMemcpyHostToDevice);
}

void processImages(ImageContext *context)
{
    context->threadsPerBlock = dim3(16, 16);
    context->blocksPerGrid = dim3((context->cols + context->threadsPerBlock.x - 1) / context->threadsPerBlock.x, (context->rows + context->threadsPerBlock.y - 1) / context->threadsPerBlock.y);
    cudaEvent_t kernelStart[6], kernelStop[6];
    for (int i = 0; i < 6; i++)
    {
        cudaEventCreate(&kernelStart[i]);
        cudaEventCreate(&kernelStop[i]);
    }

    cudaEventCreate(&context->start);
    cudaEventCreate(&context->stop);
    cudaEventRecord(context->start);

    cudaEventRecord(kernelStart[0]);
    increaseBrightnessRGBKernel<<<context->blocksPerGrid, context->threadsPerBlock>>>(context->rows, context->cols, context->d_RGBImage, 50);
    cudaEventRecord(kernelStop[0]);
    cudaEventRecord(kernelStart[1]);
    RGBtoGreyKernel<<<context->blocksPerGrid, context->threadsPerBlock>>>(context->rows, context->cols, context->d_RGBImage, context->d_grayFromRGB);
    cudaEventRecord(kernelStop[1]);
    cudaEventRecord(kernelStart[2]);
    increaseBrightnessKernel<<<context->blocksPerGrid, context->threadsPerBlock>>>(context->rows, context->cols, context->d_grayFromRGB, 50);
    cudaEventRecord(kernelStop[2]);
    cudaEventRecord(kernelStart[3]);
    blendKernel<<<context->blocksPerGrid, context->threadsPerBlock>>>(context->rows, context->cols, context->d_graySource, context->d_grayFromRGB, context->alpha);
    cudaEventRecord(kernelStop[3]);
    cudaEventRecord(kernelStart[4]);
    increaseBrightnessKernel<<<context->blocksPerGrid, context->threadsPerBlock>>>(context->rows, context->cols, context->d_graySource, 50);
    cudaEventRecord(kernelStop[4]);
    cudaEventRecord(kernelStart[5]);
    blurKernel<<<context->blocksPerGrid, context->threadsPerBlock>>>(context->rows, context->cols, context->d_graySource, context->d_blur);
    cudaEventRecord(kernelStop[5]);

    cudaEventRecord(context->stop);
    cudaEventSynchronize(context->stop);
    context->milliseconds = 0.0f;
    cudaEventElapsedTime(&context->milliseconds, context->start, context->stop);
    float kernelMilliseconds = 0.0f;
    for (int i = 0; i < 6; i++)
    {
        float elapsed = 0.0f;
        cudaEventElapsedTime(&elapsed, kernelStart[i], kernelStop[i]);
        kernelMilliseconds += elapsed;
        cudaEventDestroy(kernelStart[i]);
        cudaEventDestroy(kernelStop[i]);
    }
    printf("Process interval: %.4f ms\n", context->milliseconds);
    printf("Processing kernels only: %.4f ms\n", kernelMilliseconds);
}

void saveImages(ImageContext *context)
{
    char filename[128];

    cudaMemcpy(context->RGBImage, context->d_RGBImage, context->totalPixels * sizeof(RGB), cudaMemcpyDeviceToHost);
    cudaMemcpy(context->grayFromRGB, context->d_grayFromRGB, context->totalPixels * sizeof(uint8_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(context->graySource, context->d_graySource, context->totalPixels * sizeof(uint8_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(context->blur, context->d_blur, context->totalPixels * sizeof(uint8_t), cudaMemcpyDeviceToHost);

    snprintf(filename, sizeof(filename), "image_parallel_cuda_%dx%d_rgb_brightness.ppm", context->rows, context->cols);
    saveRGB1D(context->rows, context->cols, context->RGBImage, filename);
    snprintf(filename, sizeof(filename), "image_parallel_cuda_%dx%d_grayscale_brightness.pgm", context->rows, context->cols);
    saveGrayU81D(context->rows, context->cols, context->grayFromRGB, filename);
    snprintf(filename, sizeof(filename), "image_parallel_cuda_%dx%d_blend_brightness.pgm", context->rows, context->cols);
    saveGrayU81D(context->rows, context->cols, context->graySource, filename);
    initializeImage2(context->rows, context->cols, context->graySource);
    snprintf(filename, sizeof(filename), "image_parallel_cuda_%dx%d_second_grayscale.pgm", context->rows, context->cols);
    saveGrayU81D(context->rows, context->cols, context->graySource, filename);
    snprintf(filename, sizeof(filename), "image_parallel_cuda_%dx%d_blur.pgm", context->rows, context->cols);
    saveGrayU81D(context->rows, context->cols, context->blur, filename);
}

void freeMemory(ImageContext *context)
{
    cudaEventDestroy(context->start);
    cudaEventDestroy(context->stop);

    cudaFree(context->d_graySource);
    cudaFree(context->d_grayFromRGB);
    cudaFree(context->d_blur);
    cudaFree(context->d_RGBImage);

    free(context->RGBImage);
    free(context->graySource);
    free(context->grayFromRGB);
    free(context->blur);
}

int init(void)
{
    ImageContext context = {};
    if (!allocateMemory(&context))
        return EXIT_FAILURE;

    initializeImages(&context);
    processImages(&context);
    saveImages(&context);
    freeMemory(&context);
    printf("CUDA image processing completed successfully.\n");
    return 0;
}

int main(int argc, char **argv)
{
    (void)argc;
    (void)argv;
    return init();
}