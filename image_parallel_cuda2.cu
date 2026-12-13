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

__global__ void packRGBKernel(int rows, int cols, const RGB *input, int4 *output)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < rows && j < cols)
    {
        int idx = i * cols + j;
        output[idx] = make_int4(input[idx].r, input[idx].g, input[idx].b, 0);
    }
}

__global__ void increaseBrightnessRGBKernel(int rows, int cols, cudaTextureObject_t tex, RGB *output, int amount)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < rows && j < cols)
    {
        int idx = i * cols + j;
        int4 pixel = tex2D<int4>(tex, j + 0.5f, i + 0.5f);

        output[idx].r = clampValue(pixel.x + amount);
        output[idx].g = clampValue(pixel.y + amount);
        output[idx].b = clampValue(pixel.z + amount);
    }
}

__global__ void RGBtoGreyKernel(int rows, int cols, cudaTextureObject_t tex, int *output)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < rows && j < cols)
    {
        int idx = i * cols + j;
        int4 pixel = tex2D<int4>(tex, j + 0.5f, i + 0.5f);

        float gray = M[0] * pixel.x + M[1] * pixel.y + M[2] * pixel.z;

        output[idx] = clampValue((int)roundf(gray));
    }
}

__global__ void increaseBrightnessKernel(int rows, int cols, cudaTextureObject_t tex, int *output, int amount)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < rows && j < cols)
    {
        int idx = i * cols + j;
        int pixel = tex2D<int>(tex, j + 0.5f, i + 0.5f);

        output[idx] = clampValue(pixel + amount);
    }
}

__global__ void blendKernel(int rows, int cols, cudaTextureObject_t tex1, cudaTextureObject_t tex2, int *output)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < rows && j < cols)
    {
        int idx = i * cols + j;

        int a = tex2D<int>(tex1, j + 0.5f, i + 0.5f);
        int b = tex2D<int>(tex2, j + 0.5f, i + 0.5f);

        output[idx] = clampValue((int)roundf(d_alpha * a + (1.0f - d_alpha) * b));
    }
}

__global__ void blurKernel(int rows, int cols, const int *input, int *output)
{
    __shared__ int tile[TILE_SIZE + 2][TILE_SIZE + 2];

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

void initializeImage(int rows, int cols, int *image)
{
    for (int i = 0; i < rows * cols; i++)
    {
        int row = i / cols;
        int col = i % cols;

        image[i] = (row + col) % 256;
    }
}

void displayMatrix(int rows, int cols, int *arr)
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

    int4 *packedRGB = (int4 *)malloc(totalPixels * sizeof(int4));

    if (!packedRGB)
    {
        fprintf(stderr, "Host allocation failed\n");
        exit(EXIT_FAILURE);
    }

    for (int i = 0; i < totalPixels; i++)
    {
        packedRGB[i] = make_int4(image[i].r, image[i].g, image[i].b, 0);
    }

    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<int4>();

    cudaMallocArray(d_RGBArray, &channelDesc, cols, rows);
    cudaMemcpy2DToArray(*d_RGBArray, 0, 0, packedRGB, cols * sizeof(int4), cols * sizeof(int4), rows, cudaMemcpyHostToDevice);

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

cudaTextureObject_t createRGBTextureFromDevice(int rows, int cols, int4 *image, cudaArray_t *d_RGBArray)
{
    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<int4>();

    cudaMallocArray(d_RGBArray, &channelDesc, cols, rows);
    cudaMemcpy2DToArray(*d_RGBArray, 0, 0, image, cols * sizeof(int4), cols * sizeof(int4), rows, cudaMemcpyDeviceToDevice);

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

cudaTextureObject_t createIntTexture(int rows, int cols, int *image, cudaArray_t *d_array)
{
    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<int>();

    cudaMallocArray(d_array, &channelDesc, cols, rows);
    cudaMemcpy2DToArray(*d_array, 0, 0, image, cols * sizeof(int), cols * sizeof(int), rows, cudaMemcpyHostToDevice);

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

cudaTextureObject_t createIntTextureFromDevice(int rows, int cols, int *image, cudaArray_t *d_array)
{
    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<int>();

    cudaMallocArray(d_array, &channelDesc, cols, rows);
    cudaMemcpy2DToArray(*d_array, 0, 0, image, cols * sizeof(int), cols * sizeof(int), rows, cudaMemcpyDeviceToDevice);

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

int main(int argc, char **argv)
{
    int rows = 20000, cols = 20000;
    size_t totalPixels = (size_t)rows * cols;

    float hostM[3] = {0.299f, 0.587f, 0.114f};
    float alpha = 0.5f;

    cudaMemcpyToSymbol(M, hostM, sizeof(hostM));
    cudaMemcpyToSymbol(d_alpha, &alpha, sizeof(float));

    // Host allocations
    int *image2 = (int *)malloc(totalPixels * sizeof(int));
    int *gray = (int *)malloc(totalPixels * sizeof(int));
    int *brightness = (int *)malloc(totalPixels * sizeof(int));
    int *blended = (int *)malloc(totalPixels * sizeof(int));
    int *blur = (int *)malloc(totalPixels * sizeof(int));

    RGB *RGBImage1 = (RGB *)malloc(totalPixels * sizeof(RGB));

    if (!image2 || !gray || !brightness || !blended || !blur || !RGBImage1)
    {
        fprintf(stderr, "Host memory allocation failed\n");
        return EXIT_FAILURE;
    }

    // Initialize host images
    initializeImage(rows, cols, image2);
    initializeImageRGB(rows, cols, RGBImage1);

    // Save original RGB image
    saveRGB1D(rows, cols, RGBImage1, "original.ppm");

    // Device output allocations
    RGB *d_RGBImage1;
    int4 *d_packedRGB;
    int *d_gray, *d_brightness, *d_blended, *d_blur;

    cudaMalloc(&d_RGBImage1, totalPixels * sizeof(RGB));
    cudaMalloc(&d_packedRGB, totalPixels * sizeof(int4));
    cudaMalloc(&d_gray, totalPixels * sizeof(int));
    cudaMalloc(&d_brightness, totalPixels * sizeof(int));
    cudaMalloc(&d_blended, totalPixels * sizeof(int));
    cudaMalloc(&d_blur, totalPixels * sizeof(int));

    // Texture arrays and objects
    cudaArray_t d_RGBArray, d_brightRGBArray, d_image2Array, d_grayArray, d_brightnessArray;

    cudaTextureObject_t texRGB = createRGBTexture(rows, cols, RGBImage1, &d_RGBArray);
    cudaTextureObject_t texImage2 = createIntTexture(rows, cols, image2, &d_image2Array);

    cudaEvent_t start, stop;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // 2D grid configuration
    dim3 threads(16, 16);
    dim3 blocks((cols + threads.x - 1) / threads.x, (rows + threads.y - 1) / threads.y);

    cudaEventRecord(start);

    // RGB brightness
    increaseBrightnessRGBKernel<<<blocks, threads>>>(rows, cols, texRGB, d_RGBImage1, 50);

    // Pack brightened RGB image for texture access
    packRGBKernel<<<blocks, threads>>>(rows, cols, d_RGBImage1, d_packedRGB);

    cudaTextureObject_t texBrightRGB = createRGBTextureFromDevice(rows, cols, d_packedRGB, &d_brightRGBArray);

    // Convert brightened RGB image to grayscale
    RGBtoGreyKernel<<<blocks, threads>>>(rows, cols, texBrightRGB, d_gray);

    // Create grayscale texture
    cudaTextureObject_t texGray = createIntTextureFromDevice(rows, cols, d_gray, &d_grayArray);

    // Increase grayscale brightness
    increaseBrightnessKernel<<<blocks, threads>>>(rows, cols, texGray, d_brightness, 50);

    // Create brightness texture
    cudaTextureObject_t texBrightness = createIntTextureFromDevice(rows, cols, d_brightness, &d_brightnessArray);

    // Blend brightened grayscale image with second grayscale image
    blendKernel<<<blocks, threads>>>(rows, cols, texBrightness, texImage2, d_blended);

    // Blur blended grayscale image
    blurKernel<<<blocks, threads>>>(rows, cols, d_blended, d_blur);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    cudaGetLastError();
    cudaDeviceSynchronize();

    float milliseconds = 0.0f;

    cudaEventElapsedTime(&milliseconds, start, stop);

    printf("Total kernel execution time: %.4f ms\n", milliseconds);

    // Copy results back to host
    cudaMemcpy(RGBImage1, d_RGBImage1, totalPixels * sizeof(RGB), cudaMemcpyDeviceToHost);
    cudaMemcpy(gray, d_gray, totalPixels * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(brightness, d_brightness, totalPixels * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(blended, d_blended, totalPixels * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(blur, d_blur, totalPixels * sizeof(int), cudaMemcpyDeviceToHost);

    // Save results
    saveRGB1D(rows, cols, RGBImage1, "brightness_rgb.ppm");
    saveGrayInt1D(rows, cols, gray, "grayscale.pgm");
    saveGrayInt1D(rows, cols, brightness, "brightness.pgm");
    saveGrayInt1D(rows, cols, blended, "blended.pgm");
    saveGrayInt1D(rows, cols, blur, "blur.pgm");

    // Destroy texture objects
    cudaDestroyTextureObject(texRGB);
    cudaDestroyTextureObject(texImage2);
    cudaDestroyTextureObject(texBrightRGB);
    cudaDestroyTextureObject(texGray);
    cudaDestroyTextureObject(texBrightness);

    // Free CUDA arrays
    cudaFreeArray(d_RGBArray);
    cudaFreeArray(d_image2Array);
    cudaFreeArray(d_brightRGBArray);
    cudaFreeArray(d_grayArray);
    cudaFreeArray(d_brightnessArray);

    // Free device memory
    cudaFree(d_RGBImage1);
    cudaFree(d_packedRGB);
    cudaFree(d_gray);
    cudaFree(d_brightness);
    cudaFree(d_blended);
    cudaFree(d_blur);

    // Free host memory
    free(image2);
    free(gray);
    free(brightness);
    free(blended);
    free(blur);
    free(RGBImage1);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}