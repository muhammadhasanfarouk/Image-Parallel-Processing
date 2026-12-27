#ifndef IMAGE_SIZE
#define IMAGE_SIZE 20000
#endif

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include "image_utils.h"

#define TILE_SIZE 16

__constant__ float M[3];
__constant__ float d_alpha;

__device__ int clampValue(int value)
{
    return max(0, min(255, value));
}

__global__ void packRGBKernel(int rows, int cols, const RGB *input, uchar4 *output)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < rows && j < cols)
    {
        int idx = i * cols + j;
        output[idx] = make_uchar4(input[idx].r, input[idx].g, input[idx].b, 0);
    }
}

__global__ void increaseBrightnessRGBKernel(int rows, int cols, cudaTextureObject_t tex, RGB *output, int amount)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < rows && j < cols)
    {
        int idx = i * cols + j;
        uchar4 pixel = tex2D<uchar4>(tex, j + 0.5f, i + 0.5f);

        output[idx].r = clampValue(pixel.x + amount);
        output[idx].g = clampValue(pixel.y + amount);
        output[idx].b = clampValue(pixel.z + amount);
    }
}

__global__ void RGBtoGreyKernel(int rows, int cols, cudaTextureObject_t tex, uint8_t *output)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < rows && j < cols)
    {
        int idx = i * cols + j;
        uchar4 pixel = tex2D<uchar4>(tex, j + 0.5f, i + 0.5f);

        float gray = M[0] * pixel.x + M[1] * pixel.y + M[2] * pixel.z;

        output[idx] = clampValue((int)roundf(gray));
    }
}

__global__ void increaseBrightnessKernel(int rows, int cols, cudaTextureObject_t tex, uint8_t *output, int amount)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < rows && j < cols)
    {
        int idx = i * cols + j;
        int pixel = tex2D<unsigned char>(tex, j + 0.5f, i + 0.5f);

        output[idx] = clampValue(pixel + amount);
    }
}

__global__ void blendKernel(int rows, int cols, cudaTextureObject_t tex1, cudaTextureObject_t tex2, uint8_t *output)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < rows && j < cols)
    {
        int idx = i * cols + j;

        int a = tex2D<unsigned char>(tex1, j + 0.5f, i + 0.5f);
        int b = tex2D<unsigned char>(tex2, j + 0.5f, i + 0.5f);

        output[idx] = clampValue((int)roundf(d_alpha * a + (1.0f - d_alpha) * b));
    }
}

__global__ void blurKernel(int rows, int cols, const uint8_t *input, uint8_t *output)
{
    __shared__ uint8_t tile[TILE_SIZE + 2][TILE_SIZE + 2];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int baseX = blockIdx.x * TILE_SIZE;
    int baseY = blockIdx.y * TILE_SIZE;

    int threadId = ty * TILE_SIZE + tx;
    int totalThreads = TILE_SIZE * TILE_SIZE;
    int tileSize = (TILE_SIZE + 2) * (TILE_SIZE + 2);

    // Load tile and halo into shared memory
    for (int k = threadId; k < tileSize; k += totalThreads)
    {
        int tileX = k % (TILE_SIZE + 2);
        int tileY = k / (TILE_SIZE + 2);

        int x = max(0, min(cols - 1, baseX + tileX - 1));
        int y = max(0, min(rows - 1, baseY + tileY - 1));

        tile[tileY][tileX] = input[y * cols + x];
    }

    __syncthreads();

    int x = baseX + tx;
    int y = baseY + ty;

    if (x < cols && y < rows)
    {
        int sum = 0;

        for (int dy = -1; dy <= 1; dy++)
        {
            for (int dx = -1; dx <= 1; dx++)
            {
                sum += tile[ty + dy + 1][tx + dx + 1];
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

void displayMatrix(int rows, int cols, const uint8_t *arr)
{
    for (int i = 0; i < rows * cols; i++)
    {
        printf("%4d ", arr[i]);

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

cudaTextureObject_t createRGBTexture(int rows, int cols, RGB *image, cudaArray_t *d_RGBArray)
{
    int totalPixels = rows * cols;

    uchar4 *packedRGB = (uchar4 *)malloc(totalPixels * sizeof(uchar4));

    if (!packedRGB)
    {
        fprintf(stderr, "Host allocation failed\n");
        exit(EXIT_FAILURE);
    }

    for (int i = 0; i < totalPixels; i++)
    {
        packedRGB[i] = make_uchar4(image[i].r, image[i].g, image[i].b, 0);
    }

    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<uchar4>();

    cudaMallocArray(d_RGBArray, &channelDesc, cols, rows);
    cudaMemcpy2DToArray(*d_RGBArray, 0, 0, packedRGB, cols * sizeof(uchar4), cols * sizeof(uchar4), rows, cudaMemcpyHostToDevice);

    free(packedRGB);

    cudaResourceDesc resDesc = {};
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = *d_RGBArray;

    cudaTextureDesc texDesc = {};
    texDesc.readMode = cudaReadModeElementType;
    texDesc.filterMode = cudaFilterModePoint;
    texDesc.addressMode[0] = cudaAddressModeClamp;
    texDesc.addressMode[1] = cudaAddressModeClamp;

    cudaTextureObject_t tex;

    cudaCreateTextureObject(&tex, &resDesc, &texDesc, nullptr);

    return tex;
}

cudaTextureObject_t createRGBTextureFromDevice(int rows, int cols, uchar4 *image, cudaArray_t *d_RGBArray)
{
    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<uchar4>();

    cudaMallocArray(d_RGBArray, &channelDesc, cols, rows);
    cudaMemcpy2DToArray(*d_RGBArray, 0, 0, image, cols * sizeof(uchar4), cols * sizeof(uchar4), rows, cudaMemcpyDeviceToDevice);

    cudaResourceDesc resDesc = {};
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = *d_RGBArray;

    cudaTextureDesc texDesc = {};
    texDesc.readMode = cudaReadModeElementType;
    texDesc.filterMode = cudaFilterModePoint;
    texDesc.addressMode[0] = cudaAddressModeClamp;
    texDesc.addressMode[1] = cudaAddressModeClamp;

    cudaTextureObject_t tex;

    cudaCreateTextureObject(&tex, &resDesc, &texDesc, nullptr);

    return tex;
}

cudaTextureObject_t createUInt8Texture(int rows, int cols, uint8_t *image, cudaArray_t *d_array)
{
    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<unsigned char>();

    cudaMallocArray(d_array, &channelDesc, cols, rows);
    cudaMemcpy2DToArray(*d_array, 0, 0, image, cols * sizeof(uint8_t), cols * sizeof(uint8_t), rows, cudaMemcpyHostToDevice);

    cudaResourceDesc resDesc = {};
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = *d_array;

    cudaTextureDesc texDesc = {};
    texDesc.readMode = cudaReadModeElementType;
    texDesc.filterMode = cudaFilterModePoint;
    texDesc.addressMode[0] = cudaAddressModeClamp;
    texDesc.addressMode[1] = cudaAddressModeClamp;

    cudaTextureObject_t tex;

    cudaCreateTextureObject(&tex, &resDesc, &texDesc, nullptr);

    return tex;
}

cudaTextureObject_t createUInt8TextureFromDevice(int rows, int cols, uint8_t *image, cudaArray_t *d_array)
{
    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<unsigned char>();

    cudaMallocArray(d_array, &channelDesc, cols, rows);
    cudaMemcpy2DToArray(*d_array, 0, 0, image, cols * sizeof(uint8_t), cols * sizeof(uint8_t), rows, cudaMemcpyDeviceToDevice);

    cudaResourceDesc resDesc = {};
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = *d_array;

    cudaTextureDesc texDesc = {};
    texDesc.readMode = cudaReadModeElementType;
    texDesc.filterMode = cudaFilterModePoint;
    texDesc.addressMode[0] = cudaAddressModeClamp;
    texDesc.addressMode[1] = cudaAddressModeClamp;

    cudaTextureObject_t tex;

    cudaCreateTextureObject(&tex, &resDesc, &texDesc, nullptr);

    return tex;
}

typedef struct
{
    int rows, cols;
    size_t totalPixels;
    float hostM[3], alpha;
    uint8_t *image2, *gray, *blur;
    RGB *RGBImage1, *d_RGBImage1;
    uchar4 *d_packedRGB;
    uint8_t *d_gray, *d_blended, *d_blur;
    cudaArray_t d_RGBArray, d_brightRGBArray, d_image2Array, d_grayArray, d_blendedArray;
    cudaTextureObject_t texRGB, texImage2, texBrightRGB, texGray, texBlended;
    cudaEvent_t start, stop;
    float milliseconds;
} ImageContext;

int allocateMemory(ImageContext *context)
{
    context->rows = IMAGE_SIZE;
    context->cols = IMAGE_SIZE;
    context->totalPixels = (size_t)context->rows * context->cols;
    context->hostM[0] = 0.299f;
    context->hostM[1] = 0.587f;
    context->hostM[2] = 0.114f;
    context->alpha = 0.5f;

    cudaMemcpyToSymbol(M, context->hostM, sizeof(context->hostM));
    cudaMemcpyToSymbol(d_alpha, &context->alpha, sizeof(float));

    context->image2 = (uint8_t *)malloc(context->totalPixels * sizeof(uint8_t));
    context->gray = (uint8_t *)malloc(context->totalPixels * sizeof(uint8_t));
    context->blur = (uint8_t *)malloc(context->totalPixels * sizeof(uint8_t));
    context->RGBImage1 = (RGB *)malloc(context->totalPixels * sizeof(RGB));

    if (!context->image2 || !context->gray || !context->blur || !context->RGBImage1)
    {
        fprintf(stderr, "Host memory allocation failed\n");
        return 0;
    }

    cudaMalloc(&context->d_RGBImage1, context->totalPixels * sizeof(RGB));
    cudaMalloc(&context->d_packedRGB, context->totalPixels * sizeof(uchar4));
    cudaMalloc(&context->d_gray, context->totalPixels * sizeof(uint8_t));
    cudaMalloc(&context->d_blended, context->totalPixels * sizeof(uint8_t));
    cudaMalloc(&context->d_blur, context->totalPixels * sizeof(uint8_t));
    return 1;
}

void initializeImages(ImageContext *context)
{
    initializeImage(context->rows, context->cols, context->image2);
    initializeImageRGB(context->rows, context->cols, context->RGBImage1);

    context->texRGB = createRGBTexture(context->rows, context->cols, context->RGBImage1, &context->d_RGBArray);
    context->texImage2 = createUInt8Texture(context->rows, context->cols, context->image2, &context->d_image2Array);
    cudaEventCreate(&context->start);
    cudaEventCreate(&context->stop);
}

void processImages(ImageContext *context)
{
    dim3 threads(16, 16);
    dim3 blocks((context->cols + threads.x - 1) / threads.x, (context->rows + threads.y - 1) / threads.y);
    cudaEvent_t kernelStart[6], kernelStop[6];
    for (int i = 0; i < 6; i++)
    {
        cudaEventCreate(&kernelStart[i]);
        cudaEventCreate(&kernelStop[i]);
    }

    cudaEventRecord(context->start);

    cudaEventRecord(kernelStart[0]);
    increaseBrightnessRGBKernel<<<blocks, threads>>>(context->rows, context->cols, context->texRGB, context->d_RGBImage1, 50);
    cudaEventRecord(kernelStop[0]);
    packRGBKernel<<<blocks, threads>>>(context->rows, context->cols, context->d_RGBImage1, context->d_packedRGB);
    context->texBrightRGB = createRGBTextureFromDevice(context->rows, context->cols, context->d_packedRGB, &context->d_brightRGBArray);
    cudaEventRecord(kernelStart[1]);
    RGBtoGreyKernel<<<blocks, threads>>>(context->rows, context->cols, context->texBrightRGB, context->d_gray);
    cudaEventRecord(kernelStop[1]);
    context->texGray = createUInt8TextureFromDevice(context->rows, context->cols, context->d_gray, &context->d_grayArray);
    cudaEventRecord(kernelStart[2]);
    increaseBrightnessKernel<<<blocks, threads>>>(context->rows, context->cols, context->texGray, context->d_gray, 50);
    cudaEventRecord(kernelStop[2]);
    cudaDeviceSynchronize();
    cudaDestroyTextureObject(context->texGray);
    cudaFreeArray(context->d_grayArray);
    context->texGray = createUInt8TextureFromDevice(context->rows, context->cols, context->d_gray, &context->d_grayArray);
    cudaEventRecord(kernelStart[3]);
    blendKernel<<<blocks, threads>>>(context->rows, context->cols, context->texGray, context->texImage2, context->d_blended);
    cudaEventRecord(kernelStop[3]);
    cudaDeviceSynchronize();
    cudaDestroyTextureObject(context->texImage2);
    cudaFreeArray(context->d_image2Array);
    cudaDestroyTextureObject(context->texGray);
    cudaFreeArray(context->d_grayArray);
    context->texBlended = createUInt8TextureFromDevice(context->rows, context->cols, context->d_blended, &context->d_blendedArray);
    cudaEventRecord(kernelStart[4]);
    increaseBrightnessKernel<<<blocks, threads>>>(context->rows, context->cols, context->texBlended, context->d_blended, 50);
    cudaEventRecord(kernelStop[4]);
    cudaDeviceSynchronize();
    cudaDestroyTextureObject(context->texBlended);
    cudaFreeArray(context->d_blendedArray);
    cudaEventRecord(kernelStart[5]);
    blurKernel<<<blocks, threads>>>(context->rows, context->cols, context->d_blended, context->d_blur);
    cudaEventRecord(kernelStop[5]);

    cudaEventRecord(context->stop);
    cudaEventSynchronize(context->stop);
    cudaGetLastError();
    cudaDeviceSynchronize();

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
    printf("Process interval (includes texture copies/setup): %.4f ms\n", context->milliseconds);
    printf("Processing kernels only (excludes RGB packing): %.4f ms\n", kernelMilliseconds);
}

void saveImages(ImageContext *context)
{
    char filename[128];

    cudaMemcpy(context->RGBImage1, context->d_RGBImage1, context->totalPixels * sizeof(RGB), cudaMemcpyDeviceToHost);
    cudaMemcpy(context->gray, context->d_gray, context->totalPixels * sizeof(uint8_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(context->image2, context->d_blended, context->totalPixels * sizeof(uint8_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(context->blur, context->d_blur, context->totalPixels * sizeof(uint8_t), cudaMemcpyDeviceToHost);

    snprintf(filename, sizeof(filename), "image_parallel_cuda2_%dx%d_rgb_brightness.ppm", context->rows, context->cols);
    saveRGB1D(context->rows, context->cols, context->RGBImage1, filename);
    snprintf(filename, sizeof(filename), "image_parallel_cuda2_%dx%d_grayscale_brightness.pgm", context->rows, context->cols);
    saveGrayU81D(context->rows, context->cols, context->gray, filename);
    snprintf(filename, sizeof(filename), "image_parallel_cuda2_%dx%d_blend_brightness.pgm", context->rows, context->cols);
    saveGrayU81D(context->rows, context->cols, context->image2, filename);
    initializeImage(context->rows, context->cols, context->image2);
    snprintf(filename, sizeof(filename), "image_parallel_cuda2_%dx%d_second_grayscale.pgm", context->rows, context->cols);
    saveGrayU81D(context->rows, context->cols, context->image2, filename);
    snprintf(filename, sizeof(filename), "image_parallel_cuda2_%dx%d_blur.pgm", context->rows, context->cols);
    saveGrayU81D(context->rows, context->cols, context->blur, filename);
}

void freeMemory(ImageContext *context)
{
    cudaDestroyTextureObject(context->texRGB);
    cudaDestroyTextureObject(context->texBrightRGB);

    cudaFreeArray(context->d_RGBArray);
    cudaFreeArray(context->d_brightRGBArray);

    cudaFree(context->d_RGBImage1);
    cudaFree(context->d_packedRGB);
    cudaFree(context->d_gray);
    cudaFree(context->d_blended);
    cudaFree(context->d_blur);

    free(context->image2);
    free(context->gray);
    free(context->blur);
    free(context->RGBImage1);

    cudaEventDestroy(context->start);
    cudaEventDestroy(context->stop);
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
    return 0;
}

int main(int argc, char **argv)
{
    (void)argc;
    (void)argv;
    return init();
}