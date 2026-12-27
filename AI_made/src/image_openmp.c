#include "image_processing.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint8_t saturating_add(uint8_t value, unsigned amount)
{
    return amount >= 255U - value ? 255U : (uint8_t)(value + amount);
}

void image_increase_u8(uint8_t *pixels, size_t count, unsigned amount)
{
    if (pixels == NULL) {
        return;
    }
    #pragma omp parallel for
    for (size_t i = 0; i < count; ++i) {
        pixels[i] = saturating_add(pixels[i], amount);
    }
}

void image_increase_rgb(uint8_t *rgb, size_t pixel_count, unsigned amount)
{
    if (pixel_count > SIZE_MAX / 3) {
        return;
    }
    image_increase_u8(rgb, pixel_count * 3, amount);
}

void image_rgb_to_gray(const uint8_t *rgb, uint8_t *gray,
                       size_t width, size_t height)
{
    if (rgb == NULL || gray == NULL) {
        return;
    }
    const size_t pixels = width * height;
    #pragma omp parallel for
    for (size_t i = 0; i < pixels; ++i) {
        const unsigned red = rgb[3 * i];
        const unsigned green = rgb[3 * i + 1];
        const unsigned blue = rgb[3 * i + 2];
        gray[i] = (uint8_t)((77U * red + 150U * green + 29U * blue + 128U) >> 8);
    }
}

void image_blend_gray(const uint8_t *first, const uint8_t *second,
                      uint8_t *output, size_t count)
{
    if (first == NULL || second == NULL || output == NULL) {
        return;
    }
    #pragma omp parallel for
    for (size_t i = 0; i < count; ++i) {
        output[i] = (uint8_t)(((unsigned)first[i] + second[i] + 1U) / 2U);
    }
}

void image_increase_gray(uint8_t *gray, size_t count, unsigned amount)
{
    image_increase_u8(gray, count, amount);
}

void image_blur_gray(const uint8_t *input, uint8_t *output,
                     size_t width, size_t height)
{
    if (input == NULL || output == NULL) {
        return;
    }
    #pragma omp parallel for
    for (size_t y = 0; y < height; ++y) {
        for (size_t x = 0; x < width; ++x) {
            unsigned sum = 0;
            unsigned samples = 0;
            const size_t y_start = y == 0 ? 0 : y - 1;
            const size_t y_end = y + 1 < height ? y + 1 : height - 1;
            const size_t x_start = x == 0 ? 0 : x - 1;
            const size_t x_end = x + 1 < width ? x + 1 : width - 1;
            for (size_t ky = y_start; ky <= y_end; ++ky) {
                for (size_t kx = x_start; kx <= x_end; ++kx) {
                    sum += input[ky * width + kx];
                    ++samples;
                }
            }
            output[y * width + x] = (uint8_t)((sum + samples / 2U) / samples);
        }
    }
}

int image_process_pipeline(const uint8_t *rgb_first, const uint8_t *rgb_second,
                           uint8_t *output_gray, size_t width, size_t height,
                           unsigned rgb_increase, unsigned gray_increase)
{
    if (rgb_first == NULL || rgb_second == NULL || output_gray == NULL ||
        width == 0 || height == 0 || width > SIZE_MAX / height ||
        width * height > SIZE_MAX / 3 || rgb_increase > 255 ||
        gray_increase > 255) {
        return IMAGE_INVALID_ARGUMENT;
    }
    const size_t pixels = width * height;
    uint8_t *first = malloc(pixels * 3);
    uint8_t *second = malloc(pixels * 3);
    uint8_t *first_gray = malloc(pixels);
    uint8_t *second_gray = malloc(pixels);
    uint8_t *blended = malloc(pixels);
    if (first == NULL || second == NULL || first_gray == NULL ||
        second_gray == NULL || blended == NULL) {
        free(first);
        free(second);
        free(first_gray);
        free(second_gray);
        free(blended);
        return IMAGE_BACKEND_ERROR;
    }

    memcpy(first, rgb_first, pixels * 3);
    memcpy(second, rgb_second, pixels * 3);
    image_increase_rgb(first, pixels, rgb_increase);
    image_increase_rgb(second, pixels, rgb_increase);
    image_rgb_to_gray(first, first_gray, width, height);
    image_rgb_to_gray(second, second_gray, width, height);
    image_blend_gray(first_gray, second_gray, blended, pixels);
    image_increase_gray(blended, pixels, gray_increase);
    image_blur_gray(blended, output_gray, width, height);

    free(first);
    free(second);
    free(first_gray);
    free(second_gray);
    free(blended);
    return IMAGE_OK;
}
