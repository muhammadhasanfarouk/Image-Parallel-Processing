#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "image_utils.h"

// --------------------------------------------------
// Brightness
// --------------------------------------------------

void increaseBrightnes(int rows, int cols, int (*image)[cols])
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

// --------------------------------------------------
// Blend
// --------------------------------------------------

void blend(int rows, int cols, int (*image1)[cols], int (*image2)[cols], float alpha)
{
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            image1[i][j] = (int)roundf(alpha * image1[i][j] + (1.0f - alpha) * image2[i][j]);
        }
    }
}

// --------------------------------------------------
// RGB to Gray
// --------------------------------------------------

void RGBtoGrey(int rows, int cols, RGB (*image)[cols], float (*gray)[cols])
{
    float M[3] = {0.299f, 0.587f, 0.114f};

    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            gray[i][j] = roundf(M[0] * image[i][j].r + M[1] * image[i][j].g + M[2] * image[i][j].b);
        }
    }
}

// --------------------------------------------------
// Blur
// --------------------------------------------------

void blur(int rows, int cols, int (*input)[cols], int (*output)[cols])
{
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            int sum = 0;

            for (int dy = -1; dy <= 1; dy++)
            {
                for (int dx = -1; dx <= 1; dx++)
                {
                    int y = i + dy;
                    int x = j + dx;

                    if (x < 0)
                        x = 0;
                    else if (x >= cols)
                        x = cols - 1;

                    if (y < 0)
                        y = 0;
                    else if (y >= rows)
                        y = rows - 1;

                    sum += input[y][x];
                }
            }

            output[i][j] = (sum + 4) / 9;
        }
    }
}

// --------------------------------------------------
// Initialization
// --------------------------------------------------

void initializeImageRGB(int rows, int cols, RGB (*image)[cols])
{
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            image[i][j].r = (i + j) % 256;
            image[i][j].g = (i * 2 + j) % 256;
            image[i][j].b = (i + j * 2) % 256;
        }
    }
}

void initializeImage(int rows, int cols, int (*image)[cols])
{
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
            image[i][j] = (i + j) % 256;
    }
}

void initializeImage2(int rows, int cols, int (*image)[cols])
{
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
            image[i][j] = (i * 2 + j) % 256;
    }
}

// --------------------------------------------------
// Main
// --------------------------------------------------

void allocateMemory(
    int rows,
    int cols,
    int (**image)[cols],
    int (**image2)[cols],
    int (**tempImage)[cols],
    float (**gray)[cols],
    RGB (**RGBImage)[cols])
{
    *image = malloc(rows * sizeof(**image));
    *image2 = malloc(rows * sizeof(**image2));
    *tempImage = malloc(rows * sizeof(**tempImage));
    *gray = malloc(rows * sizeof(**gray));
    *RGBImage = malloc(rows * sizeof(**RGBImage));
}

void initializeImages(
    int rows,
    int cols,
    int (*image)[cols],
    int (*image2)[cols],
    RGB (*RGBImage)[cols])
{
    initializeImage(rows, cols, image);
    initializeImage2(rows, cols, image2);
    initializeImageRGB(rows, cols, RGBImage);
}

void processImages(
    int rows,
    int cols,
    int (*image)[cols],
    int (*image2)[cols],
    int (*tempImage)[cols],
    float (*gray)[cols],
    RGB (*RGBImage)[cols],
    float alpha)
{
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);

    increaseBrightnesRGB(rows, cols, RGBImage);
    RGBtoGrey(rows, cols, RGBImage, gray);
    increaseBrightnes(rows, cols, image);
    blend(rows, cols, image, image2, alpha);
    blur(rows, cols, image, tempImage);

    clock_gettime(CLOCK_MONOTONIC, &end);

    double elapsed = (end.tv_sec - start.tv_sec) * 1000.0 + (end.tv_nsec - start.tv_nsec) / 1000000.0;

    printf("Elapsed: %.3f ms\n", elapsed);
}

void saveImages(
    int rows,
    int cols,
    int (*image)[cols],
    int (*tempImage)[cols],
    float (*gray)[cols],
    RGB (*RGBImage)[cols])
{
    saveRGB(rows, cols, RGBImage, "original.ppm");
    saveGray(rows, cols, gray, "grayscale.pgm");
    saveGrayInt(rows, cols, image, "blend.pgm");
    saveGrayInt(rows, cols, tempImage, "blur.pgm");
}

void freeMemory(void *image, void *image2, void *tempImage, void *gray, void *RGBImage)
{
    free(image);
    free(image2);
    free(tempImage);
    free(RGBImage);
    free(gray);
}

void init(void)
{
    int rows = 17000, cols = 17000;
    int (*image)[cols];
    int (*image2)[cols];
    int (*tempImage)[cols];
    float (*gray)[cols];
    RGB (*RGBImage)[cols];
    float alpha = 0.5f;

    allocateMemory(rows, cols, &image, &image2, &tempImage, &gray, &RGBImage);
    initializeImages(rows, cols, image, image2, RGBImage);
    processImages(rows, cols, image, image2, tempImage, gray, RGBImage, alpha);
    saveImages(rows, cols, image, tempImage, gray, RGBImage);
    freeMemory(image, image2, tempImage, gray, RGBImage);
}

int main(int argc, char **argv)
{
    (void)argc;
    (void)argv;
    init();
    return 0;
}