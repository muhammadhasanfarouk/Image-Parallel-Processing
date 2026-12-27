#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "image_utils.h"

void increaseBrightnes(int rows, int cols, uint8_t (*image)[cols])
{
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            if (image[i][j] < 255)
                image[i][j] += 1;
        }
    }
}

void increaseBrightnesRGB(int rows, int cols, RGB (*image)[cols])
{
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            if (image[i][j].r < 255)
                image[i][j].r += 1;

            if (image[i][j].g < 255)
                image[i][j].g += 1;

            if (image[i][j].b < 255)
                image[i][j].b += 1;
        }
    }
}

void blend(int rows, int cols,
           const uint8_t (*image1)[cols],
           const uint8_t (*image2)[cols],
           uint8_t (*image3)[cols],
           float alpha)
{
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            image3[i][j] =
                alpha * image1[i][j] +
                (1 - alpha) * image2[i][j];
        }
    }
}

void RGBtoGrey(int rows, int cols,
               const RGB (*image)[cols],
               uint8_t (*gray)[cols])
{
    float M[3] = {0.299f, 0.587f, 0.114f};

    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            gray[i][j] = (uint8_t)(0.5f +
                M[0] * image[i][j].r +
                M[1] * image[i][j].g +
                M[2] * image[i][j].b);
        }
    }
}

int main(void)
{
    int rows, cols;
    int r, c;

    float alpha = 0.5f;

    struct timespec start, end;

    /* Read dimensions from grey1.pgm. */
    if (!readPGMHeader("grey1.pgm", &rows, &cols))
    {
        printf("Cannot read grey1.pgm\n");
        return 1;
    }

    /* Check dimensions of the other three images. */
    if (!readPGMHeader("grey2.pgm", &r, &c) ||
        r != rows || c != cols ||
        !readPPMHeader("colord1.ppm", &r, &c) ||
        r != rows || c != cols ||
        !readPPMHeader("colord2.ppm", &r, &c) ||
        r != rows || c != cols)
    {
        printf("All four images must have matching dimensions.\n");
        return 1;
    }

    printf("Image dimensions: %d x %d\n", rows, cols);

    /* Allocate grayscale images. */
    uint8_t (*image1)[cols] = malloc((size_t)rows * sizeof(*image1));
    uint8_t (*image2)[cols] = malloc((size_t)rows * sizeof(*image2));
    uint8_t (*image3)[cols] = malloc((size_t)rows * sizeof(*image3));

    /* Allocate RGB images. */
    RGB (*RGBImage1)[cols] = malloc((size_t)rows * sizeof(*RGBImage1));
    RGB (*RGBImage2)[cols] = malloc((size_t)rows * sizeof(*RGBImage2));

    /* Allocate grayscale conversion outputs. */
    uint8_t (*gray1)[cols] = malloc((size_t)rows * sizeof(*gray1));
    uint8_t (*gray2)[cols] = malloc((size_t)rows * sizeof(*gray2));

    if (!image1 || !image2 || !image3 ||
        !RGBImage1 || !RGBImage2 || !gray1 || !gray2)
    {
        printf("Memory allocation failed.\n");
        free(image1);
        free(image2);
        free(image3);
        free(RGBImage1);
        free(RGBImage2);
        free(gray1);
        free(gray2);
        return 1;
    }

    /* Load the four input images. */
    if (!loadPGM("grey1.pgm", rows, cols, image1) ||
        !loadPGM("grey2.pgm", rows, cols, image2) ||
        !loadPPM("colord1.ppm", rows, cols, RGBImage1) ||
        !loadPPM("colord2.ppm", rows, cols, RGBImage2))
    {
        printf("Failed to load one or more images.\n");
        free(image1);
        free(image2);
        free(image3);
        free(RGBImage1);
        free(RGBImage2);
        free(gray1);
        free(gray2);
        return 1;
    }

    printf("All images loaded successfully.\n");

    /* Start timing only the processing operations. */
    clock_gettime(CLOCK_MONOTONIC, &start);

    blend(rows, cols, image1, image2, image3, alpha);
    increaseBrightnes(rows, cols, image3);

    increaseBrightnesRGB(rows, cols, RGBImage1);
    increaseBrightnesRGB(rows, cols, RGBImage2);

    RGBtoGrey(rows, cols, RGBImage1, gray1);
    RGBtoGrey(rows, cols, RGBImage2, gray2);

    clock_gettime(CLOCK_MONOTONIC, &end);

    double elapsed =
        (end.tv_sec - start.tv_sec) * 1000.0 +
        (end.tv_nsec - start.tv_nsec) / 1000000.0;

    printf("Execution time: %.3f ms\n", elapsed);

    /* Save results. */
    saveGrayU8(rows, cols, image3, "blend_brightness.pgm");

    saveRGB(rows, cols, RGBImage1, "colord1_brightness.ppm");
    saveRGB(rows, cols, RGBImage2, "colord2_brightness.ppm");

    saveGrayU8(rows, cols, gray1, "colord1_grayscale.pgm");
    saveGrayU8(rows, cols, gray2, "colord2_grayscale.pgm");

    /* Free memory. */
    free(image1);
    free(image2);
    free(image3);

    free(RGBImage1);
    free(RGBImage2);

    free(gray1);
    free(gray2);

    return 0;
}