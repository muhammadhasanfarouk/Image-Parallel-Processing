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

__global__ void increaseBrightnessRGBKernel(int rows, int cols, RGB *image, int amount)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < cols && y < rows)
    {
        int idx = y * cols + x;
        image[idx].r = clampValue(image[idx].r + amount);
        image[idx].g = clampValue(image[idx].g + amount);
        image[idx].b = clampValue(image[idx].b + amount);
    }
}

__global__ void RGBtoGreyKernel(int rows, int cols, const RGB *input, uint8_t *output)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < cols && y < rows)
    {
        int idx = y * cols + x;
        float gray = 0.299f * input[idx].r + 0.587f * input[idx].g + 0.114f * input[idx].b;
        output[idx] = clampValue((int)roundf(gray));
    }
}

__global__ void increaseBrightnessKernel(int rows, int cols, uint8_t *image, int amount)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < cols && y < rows)
    {
        int idx = y * cols + x;
        image[idx] = clampValue(image[idx] + amount);
    }
}

__global__ void blendKernel(int rows, int cols, uint8_t *image1, const uint8_t *image2, float alpha)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < cols && y < rows)
    {
        int idx = y * cols + x;
        image1[idx] = clampValue((int)roundf(alpha * image1[idx] + (1.0f - alpha) * image2[idx]));
    }
}

__global__ void blurKernel(int rows, int cols, const uint8_t *input, uint8_t *output)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < cols && y < rows)
    {
        int sum = 0;

        for (int dy = -1; dy <= 1; dy++)
        {
            for (int dx = -1; dx <= 1; dx++)
            {
                int sampleX = max(0, min(cols - 1, x + dx));
                int sampleY = max(0, min(rows - 1, y + dy));
                sum += input[sampleY * cols + sampleX];
            }
        }

        output[y * cols + x] = (sum + 4) / 9;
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
        image[i] = (row * 2 + col) % 256;
    }
}

typedef struct
{
    int rows, cols;
    size_t totalPixels;
    float alpha;
    RGB *RGBImage;
    uint8_t *graySource, *grayScratch;
    RGB *d_RGBImage;
    uint8_t *d_graySource, *d_grayFromRGB, *d_blur;
    float processMilliseconds, kernelMilliseconds;
} ImageContext;

int checkCuda(cudaError_t status, const char *operation)
{
    if (status != cudaSuccess)
    {
        fprintf(stderr, "%s failed: %s\n", operation, cudaGetErrorString(status));
        return 0;
    }
    return 1;
}

int allocateMemory(ImageContext *context)
{
    context->rows = IMAGE_SIZE;
    context->cols = IMAGE_SIZE;
    context->totalPixels = (size_t)context->rows * context->cols;
    context->alpha = 0.5f;

    context->RGBImage = (RGB *)malloc(context->totalPixels * sizeof(RGB));
    context->graySource = (uint8_t *)malloc(context->totalPixels * sizeof(uint8_t));
    context->grayScratch = (uint8_t *)malloc(context->totalPixels * sizeof(uint8_t));

    if (!context->RGBImage || !context->graySource || !context->grayScratch)
    {
        fprintf(stderr, "Host memory allocation failed\n");
        return 0;
    }

    if (!checkCuda(cudaMalloc(&context->d_RGBImage, context->totalPixels * sizeof(RGB)), "cudaMalloc RGB image") ||
        !checkCuda(cudaMalloc(&context->d_graySource, context->totalPixels * sizeof(uint8_t)), "cudaMalloc grayscale source") ||
        !checkCuda(cudaMalloc(&context->d_grayFromRGB, context->totalPixels * sizeof(uint8_t)), "cudaMalloc converted grayscale") ||
        !checkCuda(cudaMalloc(&context->d_blur, context->totalPixels * sizeof(uint8_t)), "cudaMalloc blur output"))
        return 0;

    return 1;
}

int initializeImages(ImageContext *context)
{
    initializeImage(context->rows, context->cols, context->graySource);
    initializeImageRGB(context->rows, context->cols, context->RGBImage);

    if (!checkCuda(cudaMemcpy(context->d_graySource, context->graySource, context->totalPixels * sizeof(uint8_t), cudaMemcpyHostToDevice), "copy grayscale source to device") ||
        !checkCuda(cudaMemcpy(context->d_RGBImage, context->RGBImage, context->totalPixels * sizeof(RGB), cudaMemcpyHostToDevice), "copy RGB image to device"))
        return 0;

    return 1;
}

int processImages(ImageContext *context)
{
    dim3 threads(16, 16);
    dim3 blocks((context->cols + threads.x - 1) / threads.x, (context->rows + threads.y - 1) / threads.y);
    cudaEvent_t processStart = {}, processStop = {};
    cudaEvent_t kernelStart[6] = {}, kernelStop[6] = {};
    int success = 0;

    if (!checkCuda(cudaEventCreate(&processStart), "create process start event") ||
        !checkCuda(cudaEventCreate(&processStop), "create process stop event"))
        goto cleanup;

    for (int i = 0; i < 6; i++)
    {
        if (!checkCuda(cudaEventCreate(&kernelStart[i]), "create kernel start event") ||
            !checkCuda(cudaEventCreate(&kernelStop[i]), "create kernel stop event"))
            goto cleanup;
    }

    if (!checkCuda(cudaEventRecord(processStart), "record process start event") ||
        !checkCuda(cudaEventRecord(kernelStart[0]), "record RGB brightness start event"))
        goto cleanup;
    increaseBrightnessRGBKernel<<<blocks, threads>>>(context->rows, context->cols, context->d_RGBImage, 50);
    if (!checkCuda(cudaGetLastError(), "launch RGB brightness kernel") ||
        !checkCuda(cudaEventRecord(kernelStop[0]), "record RGB brightness stop event") ||
        !checkCuda(cudaEventRecord(kernelStart[1]), "record RGB-to-grayscale start event"))
        goto cleanup;
    RGBtoGreyKernel<<<blocks, threads>>>(context->rows, context->cols, context->d_RGBImage, context->d_grayFromRGB);
    if (!checkCuda(cudaGetLastError(), "launch RGB-to-grayscale kernel") ||
        !checkCuda(cudaEventRecord(kernelStop[1]), "record RGB-to-grayscale stop event") ||
        !checkCuda(cudaEventRecord(kernelStart[2]), "record grayscale brightness start event"))
        goto cleanup;
    increaseBrightnessKernel<<<blocks, threads>>>(context->rows, context->cols, context->d_grayFromRGB, 50);
    if (!checkCuda(cudaGetLastError(), "launch grayscale brightness kernel") ||
        !checkCuda(cudaEventRecord(kernelStop[2]), "record grayscale brightness stop event") ||
        !checkCuda(cudaEventRecord(kernelStart[3]), "record blend start event"))
        goto cleanup;
    blendKernel<<<blocks, threads>>>(context->rows, context->cols, context->d_graySource, context->d_grayFromRGB, context->alpha);
    if (!checkCuda(cudaGetLastError(), "launch blend kernel") ||
        !checkCuda(cudaEventRecord(kernelStop[3]), "record blend stop event") ||
        !checkCuda(cudaEventRecord(kernelStart[4]), "record blended brightness start event"))
        goto cleanup;
    increaseBrightnessKernel<<<blocks, threads>>>(context->rows, context->cols, context->d_graySource, 50);
    if (!checkCuda(cudaGetLastError(), "launch blended brightness kernel") ||
        !checkCuda(cudaEventRecord(kernelStop[4]), "record blended brightness stop event") ||
        !checkCuda(cudaEventRecord(kernelStart[5]), "record blur kernel start event"))
        goto cleanup;
    blurKernel<<<blocks, threads>>>(context->rows, context->cols, context->d_graySource, context->d_blur);
    if (!checkCuda(cudaGetLastError(), "launch blur kernel") ||
        !checkCuda(cudaEventRecord(kernelStop[5]), "record blur kernel stop event") ||
        !checkCuda(cudaEventRecord(processStop), "record process stop event") ||
        !checkCuda(cudaEventSynchronize(processStop), "wait for image processing"))
        goto cleanup;

    if (!checkCuda(cudaEventElapsedTime(&context->processMilliseconds, processStart, processStop), "measure process interval"))
        goto cleanup;

    context->kernelMilliseconds = 0.0f;
    for (int i = 0; i < 6; i++)
    {
        float elapsed = 0.0f;
        if (!checkCuda(cudaEventElapsedTime(&elapsed, kernelStart[i], kernelStop[i]), "measure kernel execution"))
            goto cleanup;
        context->kernelMilliseconds += elapsed;
    }
    success = 1;

cleanup:
    if (!success)
        cudaDeviceSynchronize();
    if (processStart)
        cudaEventDestroy(processStart);
    if (processStop)
        cudaEventDestroy(processStop);
    for (int i = 0; i < 3; i++)
    {
        if (kernelStart[i])
            cudaEventDestroy(kernelStart[i]);
        if (kernelStop[i])
            cudaEventDestroy(kernelStop[i]);
    }

    if (success)
    {
        printf("Process interval (6 kernels): %.4f ms\n", context->processMilliseconds);
        printf("Processing kernels only: %.4f ms\n", context->kernelMilliseconds);
    }
    return success;
}

int saveImages(ImageContext *context)
{
    char filename[128];

    if (!checkCuda(cudaMemcpy(context->RGBImage, context->d_RGBImage, context->totalPixels * sizeof(RGB), cudaMemcpyDeviceToHost), "copy brightened RGB image to host"))
        return 0;

    snprintf(filename, sizeof(filename), "image_parallel_cuda3_%dx%d_rgb_brightness.ppm", context->rows, context->cols);
    saveRGB1D(context->rows, context->cols, context->RGBImage, filename);

    if (!checkCuda(cudaMemcpy(context->grayScratch, context->d_grayFromRGB, context->totalPixels * sizeof(uint8_t), cudaMemcpyDeviceToHost), "copy grayscale image to host"))
        return 0;
    snprintf(filename, sizeof(filename), "image_parallel_cuda3_%dx%d_grayscale_brightness.pgm", context->rows, context->cols);
    saveGrayU81D(context->rows, context->cols, context->grayScratch, filename);

    if (!checkCuda(cudaMemcpy(context->grayScratch, context->d_graySource, context->totalPixels * sizeof(uint8_t), cudaMemcpyDeviceToHost), "copy blended image to host"))
        return 0;
    snprintf(filename, sizeof(filename), "image_parallel_cuda3_%dx%d_blend_brightness.pgm", context->rows, context->cols);
    saveGrayU81D(context->rows, context->cols, context->grayScratch, filename);

    snprintf(filename, sizeof(filename), "image_parallel_cuda3_%dx%d_second_grayscale.pgm", context->rows, context->cols);
    saveGrayU81D(context->rows, context->cols, context->graySource, filename);

    if (!checkCuda(cudaMemcpy(context->grayScratch, context->d_blur, context->totalPixels * sizeof(uint8_t), cudaMemcpyDeviceToHost), "copy blur output to host"))
        return 0;
    snprintf(filename, sizeof(filename), "image_parallel_cuda3_%dx%d_blur.pgm", context->rows, context->cols);
    saveGrayU81D(context->rows, context->cols, context->grayScratch, filename);

    return 1;
}

void freeMemory(ImageContext *context)
{
    if (context->d_graySource)
        checkCuda(cudaFree(context->d_graySource), "free grayscale source");
    if (context->d_grayFromRGB)
        checkCuda(cudaFree(context->d_grayFromRGB), "free converted grayscale");
    if (context->d_blur)
        checkCuda(cudaFree(context->d_blur), "free blur output");
    if (context->d_RGBImage)
        checkCuda(cudaFree(context->d_RGBImage), "free RGB image");

    free(context->RGBImage);
    free(context->graySource);
    free(context->grayScratch);
}

int main(void)
{
    ImageContext context = {};
    if (!allocateMemory(&context))
    {
        freeMemory(&context);
        return EXIT_FAILURE;
    }

    if (!initializeImages(&context) || !processImages(&context) || !saveImages(&context))
    {
        freeMemory(&context);
        return EXIT_FAILURE;
    }

    freeMemory(&context);
    printf("CUDA image processing completed successfully.\n");
    return EXIT_SUCCESS;
}
