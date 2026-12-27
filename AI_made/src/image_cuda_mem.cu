#include "image_cuda_mem.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>

__global__ static void mem_increase_rgb(const uint8_t *input, uint8_t *output,
                                        size_t count, unsigned amount)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        unsigned value = (unsigned)input[i] + amount;
        output[i] = (uint8_t)(value > 255 ? 255 : value);
    }
}

__global__ static void mem_rgb_to_gray(const uint8_t *rgb, uint8_t *gray,
                                       size_t pixels)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < pixels) {
        unsigned r = rgb[3 * i], g = rgb[3 * i + 1], b = rgb[3 * i + 2];
        gray[i] = (uint8_t)((77 * r + 150 * g + 29 * b + 128) >> 8);
    }
}

__global__ static void mem_blend_increase(const uint8_t *first,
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

__global__ static void mem_blur(const uint8_t *input, uint8_t *output,
                                size_t width, size_t height)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width * height) {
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

extern "C" int image_process_pipeline_mem(
    const uint8_t *rgb_first, const uint8_t *rgb_second, uint8_t *output_gray,
    size_t width, size_t height, unsigned rgb_increase, unsigned gray_increase,
    image_cuda_memory_type memory_type)
{
    if (rgb_first == nullptr || rgb_second == nullptr || output_gray == nullptr ||
        width == 0 || height == 0 || width > SIZE_MAX / height ||
        width * height > SIZE_MAX / 3 || memory_type < IMAGE_CUDA_PAGEABLE ||
        memory_type > IMAGE_CUDA_MANAGED || rgb_increase > 255 ||
        gray_increase > 255) {
        return IMAGE_INVALID_ARGUMENT;
    }
    const size_t pixels = width * height, rgb_bytes = pixels * 3;
    uint8_t *first = nullptr, *second = nullptr, *first_up = nullptr, *second_up = nullptr;
    uint8_t *gray_first = nullptr, *gray_second = nullptr, *combined = nullptr, *result = nullptr;
    bool ok = true;
    auto allocate = [memory_type, &ok](uint8_t **ptr, size_t bytes) {
        cudaError_t status = memory_type == IMAGE_CUDA_MANAGED
            ? cudaMallocManaged(reinterpret_cast<void **>(ptr), bytes)
            : cudaMalloc(reinterpret_cast<void **>(ptr), bytes);
        ok = ok && status == cudaSuccess;
    };
    allocate(&first, rgb_bytes);
    allocate(&second, rgb_bytes);
    allocate(&first_up, rgb_bytes);
    allocate(&second_up, rgb_bytes);
    allocate(&gray_first, pixels);
    allocate(&gray_second, pixels);
    allocate(&combined, pixels);
    allocate(&result, pixels);

    uint8_t *host_first = nullptr, *host_second = nullptr, *host_output = nullptr;
    if (ok && memory_type == IMAGE_CUDA_PINNED) {
        ok = cudaHostAlloc(&host_first, rgb_bytes, cudaHostAllocDefault) == cudaSuccess &&
             cudaHostAlloc(&host_second, rgb_bytes, cudaHostAllocDefault) == cudaSuccess &&
             cudaHostAlloc(&host_output, pixels, cudaHostAllocDefault) == cudaSuccess;
    }
    if (ok) {
        const uint8_t *source_first = rgb_first, *source_second = rgb_second;
        if (memory_type == IMAGE_CUDA_PINNED) {
            std::memcpy(host_first, rgb_first, rgb_bytes);
            std::memcpy(host_second, rgb_second, rgb_bytes);
            source_first = host_first;
            source_second = host_second;
        }
        if (memory_type == IMAGE_CUDA_MANAGED) {
            std::memcpy(first, source_first, rgb_bytes);
            std::memcpy(second, source_second, rgb_bytes);
        } else {
            ok = cudaMemcpy(first, source_first, rgb_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
                 cudaMemcpy(second, source_second, rgb_bytes, cudaMemcpyHostToDevice) == cudaSuccess;
        }
    }
    const unsigned blocks_rgb = (unsigned)(rgb_bytes / 256 + (rgb_bytes % 256 != 0));
    const unsigned blocks_gray = (unsigned)(pixels / 256 + (pixels % 256 != 0));
    if (ok) {
        mem_increase_rgb<<<blocks_rgb, 256>>>(first, first_up, rgb_bytes, rgb_increase);
        mem_increase_rgb<<<blocks_rgb, 256>>>(second, second_up, rgb_bytes, rgb_increase);
        mem_rgb_to_gray<<<blocks_gray, 256>>>(first_up, gray_first, pixels);
        mem_rgb_to_gray<<<blocks_gray, 256>>>(second_up, gray_second, pixels);
        mem_blend_increase<<<blocks_gray, 256>>>(gray_first, gray_second,
                                                 combined, pixels, gray_increase);
        mem_blur<<<blocks_gray, 256>>>(combined, result, width, height);
        ok = cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
    }
    if (ok) {
        if (memory_type == IMAGE_CUDA_MANAGED) {
            std::memcpy(output_gray, result, pixels);
        } else if (memory_type == IMAGE_CUDA_PINNED) {
            ok = cudaMemcpy(host_output, result, pixels, cudaMemcpyDeviceToHost) == cudaSuccess;
            if (ok) {
                std::memcpy(output_gray, host_output, pixels);
            }
        } else {
            ok = cudaMemcpy(output_gray, result, pixels, cudaMemcpyDeviceToHost) == cudaSuccess;
        }
    }
    if (host_first != nullptr) cudaFreeHost(host_first);
    if (host_second != nullptr) cudaFreeHost(host_second);
    if (host_output != nullptr) cudaFreeHost(host_output);
    cudaFree(first);
    cudaFree(second);
    cudaFree(first_up);
    cudaFree(second_up);
    cudaFree(gray_first);
    cudaFree(gray_second);
    cudaFree(combined);
    cudaFree(result);
    return ok ? IMAGE_OK : IMAGE_BACKEND_ERROR;
}
