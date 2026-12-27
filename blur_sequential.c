#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "image_types.h"
#include "image_utils.h"

static void initializeImages(int rows, int cols, uint8_t *image1, uint8_t *image2,
                             uint8_t *image3, RGB *rgbImage)
{
    for (int row = 0; row < rows; row++)
    {
        for (int col = 0; col < cols; col++)
        {
            size_t index = (size_t)row * cols + col;
            image1[index] = (row + col) % 256;
            image2[index] = (row + col) % 256;
            image3[index] = (row + col) % 256;
            rgbImage[index].r = (row + col) % 256;
            rgbImage[index].g = (row * 2 + col) % 256;
            rgbImage[index].b = (row + col * 2) % 256;
        }
    }
}

static void blendImages(int rows, int cols, const uint8_t *image1,
                        const uint8_t *image2, uint8_t *image3, float alpha)
{
    for (int row = 0; row < rows; row++)
        for (int col = 0; col < cols; col++)
        {
            size_t index = (size_t)row * cols + col;
            image3[index] = alpha * image1[index] + (1.0f - alpha) * image2[index];
        }
}

static void increaseBrightness(int rows, int cols, uint8_t *image)
{
    size_t pixelCount = (size_t)rows * cols;
    for (size_t i = 0; i < pixelCount; i++)
        if (image[i] < 255)
            image[i]++;
}

static void increaseBrightnessRGB(int rows, int cols, RGB *image)
{
    size_t pixelCount = (size_t)rows * cols;
    for (size_t i = 0; i < pixelCount; i++)
    {
        if (image[i].r < 255)
            image[i].r++;
        if (image[i].g < 255)
            image[i].g++;
        if (image[i].b < 255)
            image[i].b++;
    }
}

static void rgbToGray(int rows, int cols, const RGB *rgb, uint8_t *gray)
{
    size_t pixelCount = (size_t)rows * cols;
    for (size_t i = 0; i < pixelCount; i++)
        gray[i] = (uint8_t)(0.5f + 0.299f * rgb[i].r +
                            0.587f * rgb[i].g +
                            0.114f * rgb[i].b);
}

static void blur3x3(int rows, int cols, const uint8_t *input, uint8_t *output)
{
    for (int row = 0; row < rows; row++)
    {
        for (int col = 0; col < cols; col++)
        {
            int sum = 0;

            for (int dy = -1; dy <= 1; dy++)
            {
                int y = row + dy;
                if (y < 0)
                    y = 0;
                else if (y >= rows)
                    y = rows - 1;

                for (int dx = -1; dx <= 1; dx++)
                {
                    int x = col + dx;
                    if (x < 0)
                        x = 0;
                    else if (x >= cols)
                        x = cols - 1;

                    sum += input[y * cols + x];
                }
            }

            output[row * cols + col] = sum / 9;
        }
    }
}

int main(int argc, char **argv)
{
    int rows = (argc > 1) ? atoi(argv[1]) : 1000;
    int cols = rows;
    if (rows <= 0)
    {
        fprintf(stderr, "Image size must be a positive integer.\n");
        return EXIT_FAILURE;
    }

    size_t pixelCount = (size_t)rows * cols;
    if (pixelCount > (size_t)-1 / sizeof(RGB))
    {
        fprintf(stderr, "Image size is too large.\n");
        return EXIT_FAILURE;
    }

    uint8_t *image1 = malloc(pixelCount * sizeof(*image1));
    uint8_t *image2 = malloc(pixelCount * sizeof(*image2));
    uint8_t *image3 = malloc(pixelCount * sizeof(*image3));
    uint8_t *blur = malloc(pixelCount * sizeof(*blur));
    uint8_t *gray = malloc(pixelCount * sizeof(*gray));
    RGB *rgbImage = malloc(pixelCount * sizeof(*rgbImage));
    if (!image1 || !image2 || !image3 || !blur || !gray || !rgbImage)
    {
        fprintf(stderr, "Image allocation failed.\n");
        free(image1);
        free(image2);
        free(image3);
        free(blur);
        free(gray);
        free(rgbImage);
        return EXIT_FAILURE;
    }

    initializeImages(rows, cols, image1, image2, image3, rgbImage);

    struct timespec start, end;
    if (clock_gettime(CLOCK_MONOTONIC, &start) != 0)
    {
        perror("clock_gettime");
        free(image1);
        free(image2);
        free(image3);
        free(blur);
        free(gray);
        free(rgbImage);
        return EXIT_FAILURE;
    }

    blendImages(rows, cols, image1, image2, image3, 0.5f);
    increaseBrightness(rows, cols, image3);
    increaseBrightnessRGB(rows, cols, rgbImage);
    rgbToGray(rows, cols, rgbImage, gray);
    blur3x3(rows, cols, image3, blur);

    if (clock_gettime(CLOCK_MONOTONIC, &end) != 0)
    {
        perror("clock_gettime");
        free(image1);
        free(image2);
        free(image3);
        free(blur);
        free(gray);
        free(rgbImage);
        return EXIT_FAILURE;
    }

    double elapsedMs =
        (end.tv_sec - start.tv_sec) * 1000.0 +
        (end.tv_nsec - start.tv_nsec) / 1000000.0;
    long long checksum = 0;
    for (size_t i = 0; i < pixelCount; i++)
        checksum += blur[i];

    printf("Elapsed: %.3f ms (blur checksum: %lld)\n", elapsedMs, checksum);

    saveRGB1D(rows, cols, rgbImage, "original.ppm");
    saveGrayU81D(rows, cols, image3, "brightness.pgm");
    saveGrayU81D(rows, cols, gray, "grayscale.pgm");
    saveGrayU81D(rows, cols, blur, "blur.pgm");

    free(image1);
    free(image2);
    free(image3);
    free(blur);
    free(gray);
    free(rgbImage);
    return EXIT_SUCCESS;
}
