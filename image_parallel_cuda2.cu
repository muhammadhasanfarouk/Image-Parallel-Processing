#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "image_utils.h"

#define TILE_SIZE 16

__constant__ float M[3];
__constant__ float d_alpha;


__device__ int clampValue(int value)
{
    return max(0, min(255, value));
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

        output[idx] = clampValue((int)(d_alpha * a + (1.0f - d_alpha) * b));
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

__global__ void RGBtoGreyKernel(int rows, int cols, cudaTextureObject_t tex, float *output)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < rows && j < cols)
    {
        int idx = i * cols + j;
        int4 pixel = tex2D<int4>(tex, j + 0.5f, i + 0.5f);

        output[idx] = M[0] * pixel.x + M[1] * pixel.y + M[2] * pixel.z;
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

        output[y * cols + x] = sum / 9;
    }
}


// __global__ void sobelKernel(int rows, int cols,
//                             const int *input, int *output)
// {
//     __shared__ int tile[TILE_SIZE + 2][TILE_SIZE + 2];

//     int tx = threadIdx.x;
//     int ty = threadIdx.y;

//     int baseX = blockIdx.x * TILE_SIZE;
//     int baseY = blockIdx.y * TILE_SIZE;

//     int threadId = ty * TILE_SIZE + tx;
//     int totalThreads = TILE_SIZE * TILE_SIZE;
//     int tileSize = (TILE_SIZE + 2) * (TILE_SIZE + 2);

//     // Load tile and halo into shared memory
//     for (int k = threadId; k < tileSize; k += totalThreads)
//     {
//         int tileX = k % (TILE_SIZE + 2);
//         int tileY = k / (TILE_SIZE + 2);

//         int x = max(0, min(cols - 1, baseX + tileX - 1));
//         int y = max(0, min(rows - 1, baseY + tileY - 1));

//         tile[tileY][tileX] = input[y * cols + x];
//     }

//     __syncthreads();

//     int x = baseX + tx;
//     int y = baseY + ty;

//     if (x < cols && y < rows)
//     {
//         int gx =
//             -tile[ty][tx]     + tile[ty][tx + 2]
//             - 2 * tile[ty+1][tx] + 2 * tile[ty+1][tx+2]
//             - tile[ty+2][tx] + tile[ty+2][tx+2];

//         int gy =
//             -tile[ty][tx] - 2 * tile[ty][tx+1] - tile[ty][tx+2]
//             + tile[ty+2][tx] + 2 * tile[ty+2][tx+1] + tile[ty+2][tx+2];

//         int magnitude = (int)sqrtf((float)(gx * gx + gy * gy));

//         output[y * cols + x] = min(255, magnitude);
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

void displayMatrix(int rows, int cols, int *arr)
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
// Texture creation functions
// --------------------------------------------------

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

// --------------------------------------------------
// Main
// --------------------------------------------------

int main(int argc, char **argv)
{
    int rows = 20000, cols = 20000;
    int totalPixels = rows * cols;

    float hostM[3] = {0.299f, 0.587f, 0.114f};
    float alpha = 0.5f;

    cudaMemcpyToSymbol(M, hostM, sizeof(hostM));
    cudaMemcpyToSymbol(d_alpha, &alpha, sizeof(float));

    // Host allocations
    int *image1 = (int *)malloc(totalPixels * sizeof(int));
    int *image2 = (int *)malloc(totalPixels * sizeof(int));
    int *image3 = (int *)malloc(totalPixels * sizeof(int));
    int *blur = (int *)malloc(totalPixels * sizeof(int));

    float *gray = (float *)malloc(totalPixels * sizeof(float));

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

    // Device output allocations
    int *d_image1, *d_image2, *d_blurInput, *d_blur;
    RGB *d_RGBImage1;
    float *d_gray;

    cudaMalloc(&d_image1, totalPixels * sizeof(int));
    cudaMalloc(&d_image2, totalPixels * sizeof(int));
    cudaMalloc(&d_blurInput, totalPixels * sizeof(int));
    cudaMalloc(&d_blur, totalPixels * sizeof(int));
    cudaMalloc(&d_RGBImage1, totalPixels * sizeof(RGB));
    cudaMalloc(&d_gray, totalPixels * sizeof(float));

    // Texture arrays and objects
    cudaArray_t d_image1Array, d_image2Array, d_image3Array, d_RGBArray;

    cudaTextureObject_t texImage1 = createIntTexture(rows, cols, image1, &d_image1Array);
    cudaTextureObject_t texImage2 = createIntTexture(rows, cols, image2, &d_image2Array);
    cudaTextureObject_t texImage3 = createIntTexture(rows, cols, image3, &d_image3Array);
    cudaTextureObject_t texRGB = createRGBTexture(rows, cols, RGBImage1, &d_RGBArray);

    // Copy blur input to device global memory
    cudaMemcpy(d_blurInput, image3, totalPixels * sizeof(int), cudaMemcpyHostToDevice);

    cudaEvent_t start, stop;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // 2D grid configuration
    dim3 threads(16, 16);
    dim3 blocks((cols + threads.x - 1) / threads.x, (rows + threads.y - 1) / threads.y);

    cudaEventRecord(start);

    // Launch kernels
    blendKernel<<<blocks, threads>>>(rows, cols, texImage1, texImage2, d_image1);
    increaseBrightnessKernel<<<blocks, threads>>>(rows, cols, texImage3, d_image2, 50);
    increaseBrightnessRGBKernel<<<blocks, threads>>>(rows, cols, texRGB, d_RGBImage1, 50);
    RGBtoGreyKernel<<<blocks, threads>>>(rows, cols, texRGB, d_gray);
    blurKernel<<<blocks, threads>>>(rows, cols, d_blurInput, d_blur);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    cudaGetLastError();
    cudaDeviceSynchronize();

    float milliseconds = 0.0f;

    cudaEventElapsedTime(&milliseconds, start, stop);

    printf("Total kernel execution time: %.4f ms\n", milliseconds);

    // Copy results back to host
    cudaMemcpy(image1, d_image1, totalPixels * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(image2, d_image2, totalPixels * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(RGBImage1, d_RGBImage1, totalPixels * sizeof(RGB), cudaMemcpyDeviceToHost);
    cudaMemcpy(gray, d_gray, totalPixels * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(blur, d_blur, totalPixels * sizeof(int), cudaMemcpyDeviceToHost);

    // Save results
    saveGrayInt1D(rows, cols, image1, "blended.pgm");
    saveGrayInt1D(rows, cols, image2, "brightness.pgm");
    saveRGB1D(rows, cols, RGBImage1, "brightness_rgb.ppm");
    saveGray1D(rows, cols, gray, "grayscale.pgm");
    saveGrayInt1D(rows, cols, blur, "blur.pgm");

    // Destroy texture objects
    cudaDestroyTextureObject(texImage1);
    cudaDestroyTextureObject(texImage2);
    cudaDestroyTextureObject(texImage3);
    cudaDestroyTextureObject(texRGB);

    // Free CUDA arrays
    cudaFreeArray(d_image1Array);
    cudaFreeArray(d_image2Array);
    cudaFreeArray(d_image3Array);
    cudaFreeArray(d_RGBArray);

    // Free device memory
    cudaFree(d_image1);
    cudaFree(d_image2);
    cudaFree(d_blurInput);
    cudaFree(d_blur);
    cudaFree(d_RGBImage1);
    cudaFree(d_gray);

    // Free host memory
    free(image1);
    free(image2);
    free(image3);
    free(blur);
    free(RGBImage1);
    free(gray);

    return 0;
}
