#include <stdint.h>
#include "image_types.h"

/* Existing functions from image_library.c */
void increaseBrightnes(int rows, int cols, uint8_t (*image)[cols], int amount);

void increaseBrightnesRGB(int rows, int cols, RGB (*image)[cols], int amount);

void blend(
    int rows,
    int cols,
    uint8_t (*image1)[cols],
    uint8_t (*image2)[cols],
    float alpha
);

void RGBtoGrey(
    int rows,
    int cols,
    RGB (*image)[cols],
    uint8_t (*gray)[cols]
);

void blur(
    int rows,
    int cols,
    const uint8_t (*input)[cols],
    uint8_t (*output)[cols]
);

/* Flat-pointer wrappers for Python bindings */

void pip_brightness_u8(int rows, int cols, uint8_t *image, int amount)
{
    increaseBrightnes(rows, cols, (uint8_t (*)[cols])image, amount);
}

void pip_brightness_rgb(int rows, int cols, uint8_t *image, int amount)
{
    increaseBrightnesRGB(rows, cols, (RGB (*)[cols])image, amount);
}

void pip_blend(int rows, int cols, uint8_t *image1, uint8_t *image2, float alpha)
{
    blend(
        rows,
        cols,
        (uint8_t (*)[cols])image1,
        (uint8_t (*)[cols])image2,
        alpha
    );
}

void pip_rgb_to_gray(int rows, int cols, uint8_t *rgb, uint8_t *gray)
{
    RGBtoGrey(
        rows,
        cols,
        (RGB (*)[cols])rgb,
        (uint8_t (*)[cols])gray
    );
}

void pip_blur(int rows, int cols, const uint8_t *input, uint8_t *output)
{
    blur(
        rows,
        cols,
        (const uint8_t (*)[cols])input,
        (uint8_t (*)[cols])output
    );
}
