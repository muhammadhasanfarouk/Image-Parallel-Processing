#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>

#include "image_types.h"

static void set_error(
    char *error,
    size_t error_size,
    const char *operation,
    cudaError_t status
) {
    if (error && error_size > 0) {
        std::snprintf(
            error,
            error_size,
            "%s: %s",
            operation,
            cudaGetErrorString(status)
        );
    }
}

static int check_cuda(
    cudaError_t status,
    char *error,
    size_t error_size,
    const char *operation
) {
    if (status == cudaSuccess) {
        return 0;
    }

    set_error(error, error_size, operation, status);
    return -1;
}

static int validate_dimensions(
    int rows,
    int cols,
    char *error,
    size_t error_size
) {
    if (rows <= 0 || cols <= 0) {
        if (error && error_size > 0) {
            std::snprintf(error, error_size, "Invalid image dimensions");
        }
        return -1;
    }

    if (static_cast<size_t>(rows) >
        std::numeric_limits<size_t>::max() / static_cast<size_t>(cols)) {
        if (error && error_size > 0) {
            std::snprintf(error, error_size, "Image dimensions overflow");
        }
        return -1;
    }

    return 0;
}

/* Original V1 kernels, adapted to have unique names. */

__device__ static int v1_clamp(int value)
{
    return max(0, min(255, value));
}

__global__ static void v1_increase_brightness_kernel(
    int rows,
    int cols,
    uint8_t *image,
    int amount
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (y < rows && x < cols) {
        int index = y * cols + x;
        image[index] = v1_clamp(image[index] + amount);
    }
}

__global__ static void v1_increase_brightness_rgb_kernel(
    int rows,
    int cols,
    RGB *image,
    int amount
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (y < rows && x < cols) {
        int index = y * cols + x;

        image[index].r = v1_clamp(image[index].r + amount);
        image[index].g = v1_clamp(image[index].g + amount);
        image[index].b = v1_clamp(image[index].b + amount);
    }
}

__global__ static void v1_blend_kernel(
    int rows,
    int cols,
    uint8_t *image1,
    const uint8_t *image2,
    float alpha
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (y < rows && x < cols) {
        int index = y * cols + x;

        image1[index] = v1_clamp(
            static_cast<int>(
                roundf(
                    alpha * image1[index] +
                    (1.0f - alpha) * image2[index]
                )
            )
        );
    }
}

__global__ static void v1_rgb_to_gray_kernel(
    int rows,
    int cols,
    const RGB *input,
    uint8_t *output
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (y < rows && x < cols) {
        int index = y * cols + x;

        float gray =
            0.299f * input[index].r +
            0.587f * input[index].g +
            0.114f * input[index].b;

        output[index] = v1_clamp(static_cast<int>(roundf(gray)));
    }
}

__global__ static void v1_blur_kernel(
    int rows,
    int cols,
    const uint8_t *input,
    uint8_t *output
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (y < rows && x < cols) {
        int sum = 0;

        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                int px = max(0, min(cols - 1, x + dx));
                int py = max(0, min(rows - 1, y + dy));

                sum += input[py * cols + px];
            }
        }

        output[y * cols + x] = (sum + 4) / 9;
    }
}

static dim3 v1_blocks(int rows, int cols)
{
    return dim3((cols + 15) / 16, (rows + 15) / 16);
}

static dim3 v1_threads()
{
    return dim3(16, 16);
}

/* 1. Grayscale brightness: modifies the input image. */

extern "C" int pip_cuda_v1_increase_brightness(
    int rows,
    int cols,
    uint8_t *image,
    int amount,
    char *error,
    size_t error_size
) {
    if (validate_dimensions(rows, cols, error, error_size) != 0 || !image) {
        return -1;
    }

    size_t bytes = static_cast<size_t>(rows) * cols;
    uint8_t *device_image = nullptr;
    int result = -1;

    do {
        if (check_cuda(
            cudaMalloc(&device_image, bytes),
            error, error_size, "Allocate grayscale image"
        ) != 0) break;

        if (check_cuda(
            cudaMemcpy(device_image, image, bytes, cudaMemcpyHostToDevice),
            error, error_size, "Copy grayscale image to GPU"
        ) != 0) break;

        v1_increase_brightness_kernel<<<
            v1_blocks(rows, cols), v1_threads()
        >>>(rows, cols, device_image, amount);

        if (check_cuda(
            cudaGetLastError(),
            error, error_size, "Launch grayscale brightness kernel"
        ) != 0) break;

        if (check_cuda(
            cudaDeviceSynchronize(),
            error, error_size, "Execute grayscale brightness kernel"
        ) != 0) break;

        if (check_cuda(
            cudaMemcpy(image, device_image, bytes, cudaMemcpyDeviceToHost),
            error, error_size, "Copy grayscale result to CPU"
        ) != 0) break;

        result = 0;
    } while (false);

    if (device_image) cudaFree(device_image);
    return result;
}

/* 2. RGB brightness: modifies the input image. */

extern "C" int pip_cuda_v1_increase_brightness_rgb(
    int rows,
    int cols,
    uint8_t *image,
    int amount,
    char *error,
    size_t error_size
) {
    if (validate_dimensions(rows, cols, error, error_size) != 0 || !image) {
        return -1;
    }

    size_t pixels = static_cast<size_t>(rows) * cols;
    size_t bytes = pixels * sizeof(RGB);

    RGB *device_image = nullptr;
    int result = -1;

    do {
        if (check_cuda(
            cudaMalloc(&device_image, bytes),
            error, error_size, "Allocate RGB image"
        ) != 0) break;

        if (check_cuda(
            cudaMemcpy(device_image, image, bytes, cudaMemcpyHostToDevice),
            error, error_size, "Copy RGB image to GPU"
        ) != 0) break;

        v1_increase_brightness_rgb_kernel<<<
            v1_blocks(rows, cols), v1_threads()
        >>>(rows, cols, device_image, amount);

        if (check_cuda(
            cudaGetLastError(),
            error, error_size, "Launch RGB brightness kernel"
        ) != 0) break;

        if (check_cuda(
            cudaDeviceSynchronize(),
            error, error_size, "Execute RGB brightness kernel"
        ) != 0) break;

        if (check_cuda(
            cudaMemcpy(image, device_image, bytes, cudaMemcpyDeviceToHost),
            error, error_size, "Copy RGB result to CPU"
        ) != 0) break;

        result = 0;
    } while (false);

    if (device_image) cudaFree(device_image);
    return result;
}

/* 3. Blend: modifies image1; image2 remains unchanged. */

extern "C" int pip_cuda_v1_blend(
    int rows,
    int cols,
    uint8_t *image1,
    const uint8_t *image2,
    float alpha,
    char *error,
    size_t error_size
) {
    if (validate_dimensions(rows, cols, error, error_size) != 0 ||
        !image1 || !image2) {
        return -1;
    }

    size_t bytes = static_cast<size_t>(rows) * cols;

    uint8_t *device_image1 = nullptr;
    uint8_t *device_image2 = nullptr;
    int result = -1;

    do {
        if (check_cuda(
            cudaMalloc(&device_image1, bytes),
            error, error_size, "Allocate first blend image"
        ) != 0) break;

        if (check_cuda(
            cudaMalloc(&device_image2, bytes),
            error, error_size, "Allocate second blend image"
        ) != 0) break;

        if (check_cuda(
            cudaMemcpy(device_image1, image1, bytes, cudaMemcpyHostToDevice),
            error, error_size, "Copy first blend image to GPU"
        ) != 0) break;

        if (check_cuda(
            cudaMemcpy(device_image2, image2, bytes, cudaMemcpyHostToDevice),
            error, error_size, "Copy second blend image to GPU"
        ) != 0) break;

        v1_blend_kernel<<<
            v1_blocks(rows, cols), v1_threads()
        >>>(rows, cols, device_image1, device_image2, alpha);

        if (check_cuda(
            cudaGetLastError(),
            error, error_size, "Launch blend kernel"
        ) != 0) break;

        if (check_cuda(
            cudaDeviceSynchronize(),
            error, error_size, "Execute blend kernel"
        ) != 0) break;

        if (check_cuda(
            cudaMemcpy(image1, device_image1, bytes, cudaMemcpyDeviceToHost),
            error, error_size, "Copy blend result to CPU"
        ) != 0) break;

        result = 0;
    } while (false);

    if (device_image1) cudaFree(device_image1);
    if (device_image2) cudaFree(device_image2);
    return result;
}

/* 4. RGB to grayscale: writes to a separate output image. */

extern "C" int pip_cuda_v1_rgb_to_gray(
    int rows,
    int cols,
    const uint8_t *rgb,
    uint8_t *gray,
    char *error,
    size_t error_size
) {
    if (validate_dimensions(rows, cols, error, error_size) != 0 ||
        !rgb || !gray) {
        return -1;
    }

    size_t pixels = static_cast<size_t>(rows) * cols;
    size_t rgb_bytes = pixels * sizeof(RGB);
    size_t gray_bytes = pixels;

    RGB *device_rgb = nullptr;
    uint8_t *device_gray = nullptr;
    int result = -1;

    do {
        if (check_cuda(
            cudaMalloc(&device_rgb, rgb_bytes),
            error, error_size, "Allocate RGB input"
        ) != 0) break;

        if (check_cuda(
            cudaMalloc(&device_gray, gray_bytes),
            error, error_size, "Allocate grayscale output"
        ) != 0) break;

        if (check_cuda(
            cudaMemcpy(device_rgb, rgb, rgb_bytes, cudaMemcpyHostToDevice),
            error, error_size, "Copy RGB input to GPU"
        ) != 0) break;

        v1_rgb_to_gray_kernel<<<
            v1_blocks(rows, cols), v1_threads()
        >>>(rows, cols, device_rgb, device_gray);

        if (check_cuda(
            cudaGetLastError(),
            error, error_size, "Launch RGB to grayscale kernel"
        ) != 0) break;

        if (check_cuda(
            cudaDeviceSynchronize(),
            error, error_size, "Execute RGB to grayscale kernel"
        ) != 0) break;

        if (check_cuda(
            cudaMemcpy(gray, device_gray, gray_bytes, cudaMemcpyDeviceToHost),
            error, error_size, "Copy grayscale result to CPU"
        ) != 0) break;

        result = 0;
    } while (false);

    if (device_rgb) cudaFree(device_rgb);
    if (device_gray) cudaFree(device_gray);
    return result;
}

/* 5. Blur: writes to a separate output image. */

extern "C" int pip_cuda_v1_blur(
    int rows,
    int cols,
    const uint8_t *input,
    uint8_t *output,
    char *error,
    size_t error_size
) {
    if (validate_dimensions(rows, cols, error, error_size) != 0 ||
        !input || !output) {
        return -1;
    }

    size_t bytes = static_cast<size_t>(rows) * cols;

    uint8_t *device_input = nullptr;
    uint8_t *device_output = nullptr;
    int result = -1;

    do {
        if (check_cuda(
            cudaMalloc(&device_input, bytes),
            error, error_size, "Allocate blur input"
        ) != 0) break;

        if (check_cuda(
            cudaMalloc(&device_output, bytes),
            error, error_size, "Allocate blur output"
        ) != 0) break;

        if (check_cuda(
            cudaMemcpy(device_input, input, bytes, cudaMemcpyHostToDevice),
            error, error_size, "Copy blur input to GPU"
        ) != 0) break;

        v1_blur_kernel<<<
            v1_blocks(rows, cols), v1_threads()
        >>>(rows, cols, device_input, device_output);

        if (check_cuda(
            cudaGetLastError(),
            error, error_size, "Launch blur kernel"
        ) != 0) break;

        if (check_cuda(
            cudaDeviceSynchronize(),
            error, error_size, "Execute blur kernel"
        ) != 0) break;

        if (check_cuda(
            cudaMemcpy(output, device_output, bytes, cudaMemcpyDeviceToHost),
            error, error_size, "Copy blur result to CPU"
        ) != 0) break;

        result = 0;
    } while (false);

    if (device_input) cudaFree(device_input);
    if (device_output) cudaFree(device_output);
    return result;
}
