#ifndef IMAGE_CUDA_MEM_H
#define IMAGE_CUDA_MEM_H

#include "image_processing.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum image_cuda_memory_type {
    IMAGE_CUDA_PAGEABLE = 0,
    IMAGE_CUDA_PINNED = 1,
    IMAGE_CUDA_MANAGED = 2
} image_cuda_memory_type;

int image_process_pipeline_mem(const uint8_t *rgb_first, const uint8_t *rgb_second,
                               uint8_t *output_gray, size_t width, size_t height,
                               unsigned rgb_increase, unsigned gray_increase,
                               image_cuda_memory_type memory_type);

#ifdef __cplusplus
}
#endif

#endif
