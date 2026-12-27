#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "image_types.h"

#define V2_TILE_SIZE 16

__constant__ float v2_gray_coefficients[3];
__constant__ float v2_blend_alpha;

__device__ static int v2_clamp(int value)
{
    return max(0, min(255, value));
}

/* ============================================================
   V2 kernels: texture-based image operations
   ============================================================ */

__global__ static void v2_brightness_rgb_kernel(
    int rows,
    int cols,
    cudaTextureObject_t texture,
    RGB *output,
    int amount
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (y < rows && x < cols) {
        int index = y * cols + x;
        uchar4 pixel = tex2D<uchar4>(
            texture, x + 0.5f, y + 0.5f
        );

        output[index].r = v2_clamp(pixel.x + amount);
        output[index].g = v2_clamp(pixel.y + amount);
        output[index].b = v2_clamp(pixel.z + amount);
    }
}

__global__ static void v2_rgb_to_gray_kernel(
    int rows,
    int cols,
    cudaTextureObject_t texture,
    uint8_t *output
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (y < rows && x < cols) {
        int index = y * cols + x;
        uchar4 pixel = tex2D<uchar4>(
            texture, x + 0.5f, y + 0.5f
        );

        float gray =
            v2_gray_coefficients[0] * pixel.x +
            v2_gray_coefficients[1] * pixel.y +
            v2_gray_coefficients[2] * pixel.z;

        output[index] = v2_clamp(static_cast<int>(roundf(gray)));
    }
}

__global__ static void v2_brightness_kernel(
    int rows,
    int cols,
    cudaTextureObject_t texture,
    uint8_t *output,
    int amount
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (y < rows && x < cols) {
        int index = y * cols + x;

        int pixel = tex2D<unsigned char>(
            texture, x + 0.5f, y + 0.5f
        );

        output[index] = v2_clamp(pixel + amount);
    }
}

__global__ static void v2_blend_kernel(
    int rows,
    int cols,
    cudaTextureObject_t texture1,
    cudaTextureObject_t texture2,
    uint8_t *output
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (y < rows && x < cols) {
        int index = y * cols + x;

        int a = tex2D<unsigned char>(
            texture1, x + 0.5f, y + 0.5f
        );

        int b = tex2D<unsigned char>(
            texture2, x + 0.5f, y + 0.5f
        );

        output[index] = v2_clamp(
            static_cast<int>(
                roundf(v2_blend_alpha * a +
                      (1.0f - v2_blend_alpha) * b)
            )
        );
    }
}

/* ============================================================
   V2 shared-memory blur kernel
   ============================================================ */

__global__ static void v2_blur_kernel(
    int rows,
    int cols,
    const uint8_t *input,
    uint8_t *output
) {
    __shared__ uint8_t tile[V2_TILE_SIZE + 2][V2_TILE_SIZE + 2];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int base_x = blockIdx.x * V2_TILE_SIZE;
    int base_y = blockIdx.y * V2_TILE_SIZE;

    int thread_id = ty * V2_TILE_SIZE + tx;
    int total_threads = V2_TILE_SIZE * V2_TILE_SIZE;
    int tile_size = (V2_TILE_SIZE + 2) * (V2_TILE_SIZE + 2);

    for (int k = thread_id; k < tile_size; k += total_threads) {
        int tile_x = k % (V2_TILE_SIZE + 2);
        int tile_y = k / (V2_TILE_SIZE + 2);

        int x = max(0, min(cols - 1, base_x + tile_x - 1));
        int y = max(0, min(rows - 1, base_y + tile_y - 1));

        tile[tile_y][tile_x] = input[y * cols + x];
    }

    __syncthreads();

    int x = base_x + tx;
    int y = base_y + ty;

    if (x < cols && y < rows) {
        int sum = 0;

        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                sum += tile[ty + dy + 1][tx + dx + 1];
            }
        }

        output[y * cols + x] = (sum + 4) / 9;
    }
}

/* ============================================================
   Common CUDA helpers
   ============================================================ */

static dim3 v2_threads()
{
    return dim3(V2_TILE_SIZE, V2_TILE_SIZE);
}

static dim3 v2_blocks(int rows, int cols)
{
    return dim3(
        (cols + V2_TILE_SIZE - 1) / V2_TILE_SIZE,
        (rows + V2_TILE_SIZE - 1) / V2_TILE_SIZE
    );
}

static int v2_error(
    char *error,
    size_t error_size,
    const char *operation,
    cudaError_t status
) {
    if (status == cudaSuccess) {
        return 0;
    }

    if (error && error_size > 0) {
        std::snprintf(
            error,
            error_size,
            "%s: %s",
            operation,
            cudaGetErrorString(status)
        );
    }

    return -1;
}

static int v2_validate(
    int rows,
    int cols,
    const void *first,
    const void *second,
    char *error,
    size_t error_size
) {
    if (rows <= 0 || cols <= 0 || !first || !second) {
        if (error && error_size > 0) {
            std::snprintf(
                error,
                error_size,
                "Invalid dimensions or null image pointer"
            );
        }
        return -1;
    }

    return 0;
}

static int v2_create_texture(
    cudaArray_t *array,
    cudaTextureObject_t *texture,
    const void *host_data,
    size_t element_size,
    int rows,
    int cols,
    cudaChannelFormatDesc channel_desc,
    char *error,
    size_t error_size
) {
    *array = nullptr;
    *texture = 0;

    cudaError_t status = cudaMallocArray(
        array, &channel_desc, cols, rows
    );

    if (v2_error(error, error_size, "Allocate texture array", status)) {
        return -1;
    }

    status = cudaMemcpy2DToArray(
        *array,
        0,
        0,
        host_data,
        static_cast<size_t>(cols) * element_size,
        static_cast<size_t>(cols) * element_size,
        rows,
        cudaMemcpyHostToDevice
    );

    if (v2_error(error, error_size, "Copy texture data", status)) {
        cudaFreeArray(*array);
        *array = nullptr;
        return -1;
    }

    cudaResourceDesc resource = {};
    resource.resType = cudaResourceTypeArray;
    resource.res.array.array = *array;

    cudaTextureDesc description = {};
    description.readMode = cudaReadModeElementType;
    description.filterMode = cudaFilterModePoint;
    description.addressMode[0] = cudaAddressModeClamp;
    description.addressMode[1] = cudaAddressModeClamp;

    status = cudaCreateTextureObject(
        texture, &resource, &description, nullptr
    );

    if (v2_error(error, error_size, "Create texture object", status)) {
        cudaFreeArray(*array);
        *array = nullptr;
        return -1;
    }

    return 0;
}

static void v2_destroy_texture(
    cudaArray_t array,
    cudaTextureObject_t texture
) {
    if (texture) {
        cudaDestroyTextureObject(texture);
    }

    if (array) {
        cudaFreeArray(array);
    }
}

/* ============================================================
   1. Grayscale brightness
   ============================================================ */

extern "C" int pip_cuda_v2_increase_brightness(
    int rows,
    int cols,
    uint8_t *image,
    int amount,
    char *error,
    size_t error_size
) {
    if (v2_validate(rows, cols, image, image, error, error_size)) {
        return -1;
    }

    size_t bytes = static_cast<size_t>(rows) * cols;

    cudaArray_t array = nullptr;
    cudaTextureObject_t texture = 0;
    uint8_t *device_output = nullptr;
    int result = -1;

    do {
        cudaChannelFormatDesc channel = cudaCreateChannelDesc<unsigned char>();

        if (v2_create_texture(
            &array, &texture, image, sizeof(uint8_t),
            rows, cols, channel, error, error_size
        )) break;

        cudaError_t status = cudaMalloc(&device_output, bytes);
        if (v2_error(error, error_size, "Allocate brightness output", status)) {
            break;
        }

        v2_brightness_kernel<<<v2_blocks(rows, cols), v2_threads()>>>(
            rows, cols, texture, device_output, amount
        );

        if (v2_error(
            error, error_size, "Launch brightness kernel", cudaGetLastError()
        )) break;

        if (v2_error(
            error, error_size, "Execute brightness kernel", cudaDeviceSynchronize()
        )) break;

        if (v2_error(
            error, error_size, "Copy brightness result",
            cudaMemcpy(image, device_output, bytes, cudaMemcpyDeviceToHost)
        )) break;

        result = 0;
    } while (false);

    if (device_output) cudaFree(device_output);
    v2_destroy_texture(array, texture);
    return result;
}

/* ============================================================
   2. RGB brightness
   ============================================================ */

extern "C" int pip_cuda_v2_increase_brightness_rgb(
    int rows,
    int cols,
    uint8_t *image,
    int amount,
    char *error,
    size_t error_size
) {
    if (v2_validate(rows, cols, image, image, error, error_size)) {
        return -1;
    }

    size_t pixels = static_cast<size_t>(rows) * cols;
    size_t bytes = pixels * sizeof(RGB);

    const RGB *rgb = reinterpret_cast<const RGB *>(image);

    std::vector<uchar4> packed(pixels);

    for (size_t i = 0; i < pixels; i++) {
        packed[i] = make_uchar4(
            rgb[i].r, rgb[i].g, rgb[i].b, 0
        );
    }

    cudaArray_t array = nullptr;
    cudaTextureObject_t texture = 0;
    RGB *device_output = nullptr;
    int result = -1;

    do {
        cudaChannelFormatDesc channel = cudaCreateChannelDesc<uchar4>();

        if (v2_create_texture(
            &array, &texture, packed.data(), sizeof(uchar4),
            rows, cols, channel, error, error_size
        )) break;

        cudaError_t status = cudaMalloc(&device_output, bytes);
        if (v2_error(error, error_size, "Allocate RGB output", status)) {
            break;
        }

        v2_brightness_rgb_kernel<<<v2_blocks(rows, cols), v2_threads()>>>(
            rows, cols, texture, device_output, amount
        );

        if (v2_error(
            error, error_size, "Launch RGB brightness kernel", cudaGetLastError()
        )) break;

        if (v2_error(
            error, error_size, "Execute RGB brightness kernel", cudaDeviceSynchronize()
        )) break;

        if (v2_error(
            error, error_size, "Copy RGB brightness result",
            cudaMemcpy(image, device_output, bytes, cudaMemcpyDeviceToHost)
        )) break;

        result = 0;
    } while (false);

    if (device_output) cudaFree(device_output);
    v2_destroy_texture(array, texture);
    return result;
}

/* ============================================================
   3. RGB to grayscale
   ============================================================ */

extern "C" int pip_cuda_v2_rgb_to_gray(
    int rows,
    int cols,
    const uint8_t *rgb_data,
    uint8_t *gray,
    char *error,
    size_t error_size
) {
    if (v2_validate(rows, cols, rgb_data, gray, error, error_size)) {
        return -1;
    }

    size_t pixels = static_cast<size_t>(rows) * cols;
    size_t rgb_bytes = pixels * sizeof(RGB);

    const RGB *rgb = reinterpret_cast<const RGB *>(rgb_data);

    std::vector<uchar4> packed(pixels);

    for (size_t i = 0; i < pixels; i++) {
        packed[i] = make_uchar4(
            rgb[i].r, rgb[i].g, rgb[i].b, 0
        );
    }

    const float coefficients[3] = {
        0.299f, 0.587f, 0.114f
    };

    cudaArray_t array = nullptr;
    cudaTextureObject_t texture = 0;
    uint8_t *device_output = nullptr;
    int result = -1;

    do {
        cudaError_t status = cudaMemcpyToSymbol(
            v2_gray_coefficients,
            coefficients,
            sizeof(coefficients)
        );

        if (v2_error(
            error, error_size, "Set grayscale coefficients", status
        )) break;

        cudaChannelFormatDesc channel = cudaCreateChannelDesc<uchar4>();

        if (v2_create_texture(
            &array, &texture, packed.data(), sizeof(uchar4),
            rows, cols, channel, error, error_size
        )) break;

        status = cudaMalloc(&device_output, pixels);
        if (v2_error(error, error_size, "Allocate grayscale output", status)) {
            break;
        }

        v2_rgb_to_gray_kernel<<<v2_blocks(rows, cols), v2_threads()>>>(
            rows, cols, texture, device_output
        );

        if (v2_error(
            error, error_size, "Launch RGB to grayscale kernel", cudaGetLastError()
        )) break;

        if (v2_error(
            error, error_size, "Execute RGB to grayscale kernel", cudaDeviceSynchronize()
        )) break;

        if (v2_error(
            error, error_size, "Copy grayscale result",
            cudaMemcpy(gray, device_output, pixels, cudaMemcpyDeviceToHost)
        )) break;

        result = 0;
    } while (false);

    if (device_output) cudaFree(device_output);
    v2_destroy_texture(array, texture);
    return result;
}

/* ============================================================
   4. Blend
   ============================================================ */

extern "C" int pip_cuda_v2_blend(
    int rows,
    int cols,
    uint8_t *image1,
    const uint8_t *image2,
    float alpha,
    char *error,
    size_t error_size
) {
    if (v2_validate(rows, cols, image1, image2, error, error_size)) {
        return -1;
    }

    size_t bytes = static_cast<size_t>(rows) * cols;

    cudaArray_t array1 = nullptr;
    cudaArray_t array2 = nullptr;
    cudaTextureObject_t texture1 = 0;
    cudaTextureObject_t texture2 = 0;
    uint8_t *device_output = nullptr;
    int result = -1;

    do {
        cudaError_t status = cudaMemcpyToSymbol(
            v2_blend_alpha, &alpha, sizeof(alpha)
        );

        if (v2_error(error, error_size, "Set blend alpha", status)) {
            break;
        }

        cudaChannelFormatDesc channel = cudaCreateChannelDesc<unsigned char>();

        if (v2_create_texture(
            &array1, &texture1, image1, sizeof(uint8_t),
            rows, cols, channel, error, error_size
        )) break;

        if (v2_create_texture(
            &array2, &texture2, image2, sizeof(uint8_t),
            rows, cols, channel, error, error_size
        )) break;

        status = cudaMalloc(&device_output, bytes);
        if (v2_error(error, error_size, "Allocate blend output", status)) {
            break;
        }

        v2_blend_kernel<<<v2_blocks(rows, cols), v2_threads()>>>(
            rows, cols, texture1, texture2, device_output
        );

        if (v2_error(
            error, error_size, "Launch blend kernel", cudaGetLastError()
        )) break;

        if (v2_error(
            error, error_size, "Execute blend kernel", cudaDeviceSynchronize()
        )) break;

        if (v2_error(
            error, error_size, "Copy blend result",
            cudaMemcpy(image1, device_output, bytes, cudaMemcpyDeviceToHost)
        )) break;

        result = 0;
    } while (false);

    if (device_output) cudaFree(device_output);
    v2_destroy_texture(array1, texture1);
    v2_destroy_texture(array2, texture2);
    return result;
}

/* ============================================================
   5. Shared-memory blur
   ============================================================ */

extern "C" int pip_cuda_v2_blur(
    int rows,
    int cols,
    const uint8_t *input,
    uint8_t *output,
    char *error,
    size_t error_size
) {
    if (v2_validate(rows, cols, input, output, error, error_size)) {
        return -1;
    }

    size_t bytes = static_cast<size_t>(rows) * cols;

    uint8_t *device_input = nullptr;
    uint8_t *device_output = nullptr;
    int result = -1;

    do {
        cudaError_t status = cudaMalloc(&device_input, bytes);
        if (v2_error(error, error_size, "Allocate blur input", status)) {
            break;
        }

        status = cudaMalloc(&device_output, bytes);
        if (v2_error(error, error_size, "Allocate blur output", status)) {
            break;
        }

        status = cudaMemcpy(
            device_input, input, bytes, cudaMemcpyHostToDevice
        );

        if (v2_error(error, error_size, "Copy blur input", status)) {
            break;
        }

        v2_blur_kernel<<<v2_blocks(rows, cols), v2_threads()>>>(
            rows, cols, device_input, device_output
        );

        if (v2_error(
            error, error_size, "Launch shared-memory blur kernel", cudaGetLastError()
        )) break;

        if (v2_error(
            error, error_size, "Execute shared-memory blur kernel",
            cudaDeviceSynchronize()
        )) break;

        if (v2_error(
            error, error_size, "Copy blur result",
            cudaMemcpy(output, device_output, bytes, cudaMemcpyDeviceToHost)
        )) break;

        result = 0;
    } while (false);

    if (device_input) cudaFree(device_input);
    if (device_output) cudaFree(device_output);
    return result;
}
