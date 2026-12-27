#include "image_processing.h"

#include <assert.h>
#include <stdint.h>

int main(void)
{
    uint8_t rgb[] = {255, 0, 0, 0, 255, 0, 0, 0, 255};
    uint8_t gray[3] = {0};
    image_rgb_to_gray(rgb, gray, 3, 1);
    assert(gray[0] == 77);
    assert(gray[1] == 149);
    assert(gray[2] == 29);
    uint8_t rgb_bright[] = {250, 1, 2, 3, 4, 5};
    image_increase_rgb(rgb_bright, 2, 10);
    assert(rgb_bright[0] == 255 && rgb_bright[1] == 11 &&
           rgb_bright[5] == 15);

    uint8_t first[] = {0, 1, 255};
    uint8_t second[] = {1, 2, 255};
    uint8_t blended[3] = {0};
    image_blend_gray(first, second, blended, 3);
    assert(blended[0] == 1 && blended[1] == 2 && blended[2] == 255);
    image_increase_gray(blended, 3, 10);
    assert(blended[0] == 11 && blended[1] == 12 && blended[2] == 255);

    uint8_t impulse[] = {
        0, 0, 0,
        0, 255, 0,
        0, 0, 0
    };
    uint8_t blurred[9] = {0};
    image_blur_gray(impulse, blurred, 3, 3);
    assert(blurred[0] == 64);
    assert(blurred[1] == 43);
    assert(blurred[4] == 28);

    const uint8_t red[] = {255, 0, 0};
    const uint8_t blue[] = {0, 0, 255};
    uint8_t output = 0;
    assert(image_process_pipeline(red, blue, &output, 1, 1, 0, 0) == IMAGE_OK);
    assert(output == 53);
    assert(image_process_pipeline(red, blue, &output, 0, 1, 0, 0) ==
           IMAGE_INVALID_ARGUMENT);
    assert(image_process_pipeline(red, blue, &output, 1, 1, 256, 0) ==
           IMAGE_INVALID_ARGUMENT);
    return 0;
}
