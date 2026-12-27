#include "image_processing.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>

__global__ static void increase_rgb_kernel(const uint8_t *input, uint8_t *output,
                                           size_t count, unsigned amount)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        unsigned value = (unsigned)input[i] + amount;
        output[i] = (uint8_t)(value > 255 ? 255 : value);
    }
}

__global__ static void rgb_to_gray_kernel(const uint8_t *rgb, uint8_t *gray,
                                          size_t pixels)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < pixels) {
        unsigned r = rgb[3 * i], g = rgb[3 * i + 1], b = rgb[3 * i + 2];
        gray[i] = (uint8_t)((77 * r + 150 * g + 29 * b + 128) >> 8);
    }
}

__global__ static void blend_increase_kernel(const uint8_t *first,
                                             const uint8_t *second,
                                             uint8_t *output, size_t count,
                                             unsigned amount)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        unsigned value = ((unsigned)first[i] + second[i] + 1) / 2 + amount;
        output[i] = (uint8_t)(value > 255 ? 255 : value);
    }
}

__global__ static void blur_kernel(const uint8_t *input, uint8_t *output,
                                   size_t width, size_t height)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t count = width * height;
    if (i < count) {
        size_t x = i % width, y = i / width;
        size_t x0 = x == 0 ? 0 : x - 1, x1 = x + 1 < width ? x + 1 : width - 1;
        size_t y0 = y == 0 ? 0 : y - 1, y1 = y + 1 < height ? y + 1 : height - 1;
        unsigned sum = 0, samples = 0;
        for (size_t ky = y0; ky <= y1; ++ky) {
            for (size_t kx = x0; kx <= x1; ++kx) {
                sum += input[ky * width + kx];
                ++samples;
            }
        }
        output[i] = (uint8_t)((sum + samples / 2) / samples);
    }
}

extern "C" int image_process_pipeline(const uint8_t *rgb_first,
                                      const uint8_t *rgb_second,
                                      uint8_t *output_gray, size_t width,
                                      size_t height, unsigned rgb_increase,
                                      unsigned gray_increase)
{
    if (rgb_first == nullptr || rgb_second == nullptr || output_gray == nullptr ||
        width == 0 || height == 0 || width > SIZE_MAX / height ||
        width * height > SIZE_MAX / 3 || rgb_increase > 255 ||
        gray_increase > 255) {
        return IMAGE_INVALID_ARGUMENT;
    }
    const size_t pixels = width * height, rgb_bytes = pixels * 3;
    uint8_t *d_first = nullptr, *d_second = nullptr, *d_first_up = nullptr;
    uint8_t *d_second_up = nullptr, *d_first_gray = nullptr, *d_second_gray = nullptr;
    uint8_t *d_combined = nullptr, *d_output = nullptr;
    bool ok = cudaMalloc(&d_first, rgb_bytes) == cudaSuccess &&
              cudaMalloc(&d_second, rgb_bytes) == cudaSuccess &&
              cudaMalloc(&d_first_up, rgb_bytes) == cudaSuccess &&
              cudaMalloc(&d_second_up, rgb_bytes) == cudaSuccess &&
              cudaMalloc(&d_first_gray, pixels) == cudaSuccess &&
              cudaMalloc(&d_second_gray, pixels) == cudaSuccess &&
              cudaMalloc(&d_combined, pixels) == cudaSuccess &&
              cudaMalloc(&d_output, pixels) == cudaSuccess;
    if (ok) {
        ok = cudaMemcpy(d_first, rgb_first, rgb_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(d_second, rgb_second, rgb_bytes, cudaMemcpyHostToDevice) == cudaSuccess;
    }
    const unsigned blocks_rgb = (unsigned)(rgb_bytes / 256 + (rgb_bytes % 256 != 0));
    const unsigned blocks_gray = (unsigned)(pixels / 256 + (pixels % 256 != 0));
    if (ok) {
        increase_rgb_kernel<<<blocks_rgb, 256>>>(d_first, d_first_up, rgb_bytes, rgb_increase);
        increase_rgb_kernel<<<blocks_rgb, 256>>>(d_second, d_second_up, rgb_bytes, rgb_increase);
        rgb_to_gray_kernel<<<blocks_gray, 256>>>(d_first_up, d_first_gray, pixels);
        rgb_to_gray_kernel<<<blocks_gray, 256>>>(d_second_up, d_second_gray, pixels);
        blend_increase_kernel<<<blocks_gray, 256>>>(d_first_gray, d_second_gray,
                                                    d_combined, pixels, gray_increase);
        blur_kernel<<<blocks_gray, 256>>>(d_combined, d_output, width, height);
        ok = cudaGetLastError() == cudaSuccess &&
             cudaDeviceSynchronize() == cudaSuccess &&
             cudaMemcpy(output_gray, d_output, pixels, cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    cudaFree(d_first);
    cudaFree(d_second);
    cudaFree(d_first_up);
    cudaFree(d_second_up);
    cudaFree(d_first_gray);
    cudaFree(d_second_gray);
    cudaFree(d_combined);
    cudaFree(d_output);
    return ok ? IMAGE_OK : IMAGE_BACKEND_ERROR;
}
