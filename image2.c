#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "image_utils.h"

void increaseBrightnes(int rows, int cols, int (*image)[cols])
{
    for (int j = 0; j < cols; j++)
    {
        for (int i = 0; i < rows; i++)
        {
            if (image[i][j] < 255)
                image[i][j] += 1;
        }
    }
}

void increaseBrightnesRGB(int rows, int cols, RGB (*image)[cols])
{
    for (int j = 0; j < cols; j++)
    {
        for (int i = 0; i < rows; i++)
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

void blend(int rows, int cols, int (*image1)[cols], int (*image2)[cols], float alpha)
{
    for (int j = 0; j < cols; j++)
    {
        for (int i = 0; i < rows; i++)
        {
            image1[i][j] = (int)roundf(alpha * image1[i][j] + (1.0f - alpha) * image2[i][j]);
        }
    }
}

void RGBtoGrey(int rows, int cols, RGB (*image)[cols], float (*gray)[cols])
{
    float M[3] = {0.299f, 0.587f, 0.114f};

    for (int j = 0; j < cols; j++)
    {
        for (int i = 0; i < rows; i++)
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
    for (int j = 0; j < cols; j++)
    {
        for (int i = 0; i < rows; i++)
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

void displayMatrix(int rows, int cols, int (*arr)[cols])
{
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
            printf("%4d ", arr[i][j]);

        printf("\n");
    }
}

void displayMatrixFloat(int rows, int cols, float (*arr)[cols])
{
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
            printf("%4f ", arr[i][j]);

        printf("\n");
    }
}

void displayRGB(int rows, int cols, RGB (*arr)[cols])
{
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
            printf("{%3d, %3d, %3d} ", arr[i][j].r, arr[i][j].g, arr[i][j].b);

        printf("\n");
    }
}

// --------------------------------------------------
// Main
// --------------------------------------------------

void allocateMemory(
    int rows,
    int cols,
    int (**image1)[cols],
    int (**image2)[cols],
    int (**blurImage)[cols],
    float (**gray)[cols],
    RGB (**RGBImage1)[cols])
{
    *image1 = malloc(rows * sizeof(**image1));
    *image2 = malloc(rows * sizeof(**image2));
    *blurImage = malloc(rows * sizeof(**blurImage));
    *gray = malloc(rows * sizeof(**gray));
    *RGBImage1 = malloc(rows * sizeof(**RGBImage1));
}

void initializeImages(
    int rows,
    int cols,
    int (*image1)[cols],
    int (*image2)[cols],
    RGB (*RGBImage1)[cols])
{
    initializeImage(rows, cols, image1);
    initializeImage2(rows, cols, image2);
    initializeImageRGB(rows, cols, RGBImage1);
}

void processImages(
    int rows,
    int cols,
    int (*image1)[cols],
    int (*image2)[cols],
    int (*blurImage)[cols],
    float (*gray)[cols],
    RGB (*RGBImage1)[cols],
    float alpha)
{
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);

    increaseBrightnes(rows, cols, image1);
    blend(rows, cols, image1, image2, alpha);
    increaseBrightnesRGB(rows, cols, RGBImage1);
    RGBtoGrey(rows, cols, RGBImage1, gray);

    blur(rows, cols, image1, blurImage);

    clock_gettime(CLOCK_MONOTONIC, &end);

    double elapsed = (end.tv_sec - start.tv_sec) * 1000.0 + (end.tv_nsec - start.tv_nsec) / 1000000.0;

    printf("Elapsed: %.3f ms\n", elapsed);
}

void saveImages(
    int rows,
    int cols,
    int (*image1)[cols],
    int (*blurImage)[cols],
    float (*gray)[cols],
    RGB (*RGBImage1)[cols])
{
    saveRGB(rows, cols, RGBImage1, "original.ppm");
    saveGrayInt(rows, cols, image1, "blend.pgm");
    saveGray(rows, cols, gray, "grayscale.pgm");
    saveGrayInt(rows, cols, blurImage, "blur.pgm");
}

void freeMemory(void *image1, void *image2, void *blurImage, void *gray, void *RGBImage1)
{
    free(image1);
    free(image2);
    free(blurImage);
    free(RGBImage1);
    free(gray);
}

void init(int argc, char **argv)
{
    int sizeArg = (argc > 1) ? atoi(argv[1]) : 1000;
    int rows = sizeArg, cols = sizeArg;
    int (*image1)[cols];
    int (*image2)[cols];
    int (*blurImage)[cols];
    float (*gray)[cols];
    RGB (*RGBImage1)[cols];
    float alpha = 0.5f;

    allocateMemory(rows, cols, &image1, &image2, &blurImage, &gray, &RGBImage1);
    initializeImages(rows, cols, image1, image2, RGBImage1);
    processImages(rows, cols, image1, image2, blurImage, gray, RGBImage1, alpha);
    saveImages(rows, cols, image1, blurImage, gray, RGBImage1);
    freeMemory(image1, image2, blurImage, gray, RGBImage1);
}

int main(int argc, char **argv)
{
    init(argc, argv);
    return 0;
}