#ifndef IMAGE_PROCESSING_H
#define IMAGE_PROCESSING_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    IMAGE_OK = 0,
    IMAGE_INVALID_ARGUMENT = 1,
    IMAGE_BACKEND_ERROR = 2
};

void image_increase_u8(uint8_t *pixels, size_t count, unsigned amount);
void image_increase_rgb(uint8_t *rgb, size_t pixel_count, unsigned amount);
void image_rgb_to_gray(const uint8_t *rgb, uint8_t *gray,
                       size_t width, size_t height);
void image_blend_gray(const uint8_t *first, const uint8_t *second,
                      uint8_t *output, size_t count);
void image_increase_gray(uint8_t *gray, size_t count, unsigned amount);
void image_blur_gray(const uint8_t *input, uint8_t *output,
                     size_t width, size_t height);

int image_process_pipeline(const uint8_t *rgb_first, const uint8_t *rgb_second,
                           uint8_t *output_gray, size_t width, size_t height,
                           unsigned rgb_increase, unsigned gray_increase);

#ifdef __cplusplus
}
#endif

#endif
