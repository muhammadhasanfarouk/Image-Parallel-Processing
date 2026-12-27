#ifndef IMAGE_SIZE
#define IMAGE_SIZE 1000
#endif

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "image_utils.h"

void increaseBrightnes(int rows, int cols, uint8_t (*image)[cols], int amount)
{
    for (int j = 0; j < cols; j++)
    {
        for (int i = 0; i < rows; i++)
        {
            image[i][j] = (image[i][j] + amount > 255) ? 255 : image[i][j] + amount;
        }
    }
}

void increaseBrightnesRGB(int rows, int cols, RGB (*image)[cols], int amount)
{
    for (int j = 0; j < cols; j++)
    {
        for (int i = 0; i < rows; i++)
        {
            image[i][j].r = (image[i][j].r + amount > 255) ? 255 : image[i][j].r + amount;
            image[i][j].g = (image[i][j].g + amount > 255) ? 255 : image[i][j].g + amount;
            image[i][j].b = (image[i][j].b + amount > 255) ? 255 : image[i][j].b + amount;
        }
    }
}

void blend(int rows, int cols, uint8_t (*image1)[cols], uint8_t (*image2)[cols], float alpha)
{
    for (int j = 0; j < cols; j++)
    {
        for (int i = 0; i < rows; i++)
        {
            image1[i][j] = (int)roundf(alpha * image1[i][j] + (1.0f - alpha) * image2[i][j]);
        }
    }
}

void RGBtoGrey(int rows, int cols, RGB (*image)[cols], uint8_t (*gray)[cols])
{
    float M[3] = {0.299f, 0.587f, 0.114f};

    for (int j = 0; j < cols; j++)
    {
        for (int i = 0; i < rows; i++)
        {
            gray[i][j] = (int)roundf(M[0] * image[i][j].r + M[1] * image[i][j].g + M[2] * image[i][j].b);
        }
    }
}

// --------------------------------------------------
// Blur
// --------------------------------------------------

void blur(int rows, int cols, const uint8_t (*input)[cols], uint8_t (*output)[cols])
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

void initializeImage(int rows, int cols, uint8_t (*image)[cols])
{
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
            image[i][j] = (i + j) % 256;
    }
}

void initializeImage2(int rows, int cols, uint8_t (*image)[cols])
{
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
            image[i][j] = (i * 2 + j) % 256;
    }
}

void displayMatrix(int rows, int cols, const uint8_t (*arr)[cols])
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

typedef struct
{
    int rows, cols;
    float alpha;
    RGB *RGBImage;
    uint8_t *grayFromRGB, *graySource, *blurImage;
} ImageContext;

void allocateMemory(ImageContext *context)
{
    context->RGBImage = malloc(context->rows * sizeof(RGB[context->cols]));
    context->grayFromRGB = malloc(context->rows * sizeof(uint8_t[context->cols]));
    context->graySource = malloc(context->rows * sizeof(uint8_t[context->cols]));
    context->blurImage = malloc(context->rows * sizeof(uint8_t[context->cols]));
}

void initializeImages(ImageContext *context)
{
    initializeImage2(context->rows, context->cols, (uint8_t (*)[context->cols])context->graySource);
    initializeImageRGB(context->rows, context->cols, (RGB (*)[context->cols])context->RGBImage);
}

void processImages(ImageContext *context)
{
    RGB (*RGBImage)[context->cols] = (RGB (*)[context->cols])context->RGBImage;
    uint8_t (*grayFromRGB)[context->cols] = (uint8_t (*)[context->cols])context->grayFromRGB;
    uint8_t (*graySource)[context->cols] = (uint8_t (*)[context->cols])context->graySource;
    uint8_t (*blurImage)[context->cols] = (uint8_t (*)[context->cols])context->blurImage;
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);

    increaseBrightnesRGB(context->rows, context->cols, RGBImage, 50);
    RGBtoGrey(context->rows, context->cols, RGBImage, grayFromRGB);
    increaseBrightnes(context->rows, context->cols, grayFromRGB, 50);
    blend(context->rows, context->cols, graySource, grayFromRGB, context->alpha);
    increaseBrightnes(context->rows, context->cols, graySource, 50);
    blur(context->rows, context->cols, graySource, blurImage);

    clock_gettime(CLOCK_MONOTONIC, &end);
    double elapsed = (end.tv_sec - start.tv_sec) * 1000.0 + (end.tv_nsec - start.tv_nsec) / 1000000.0;
    printf("Elapsed: %.3f ms\n", elapsed);
}

void saveImages(ImageContext *context)
{
    char filename[128];

    snprintf(filename, sizeof(filename), "image2_%dx%d_rgb_brightness.ppm", context->rows, context->cols);
    saveRGB(context->rows, context->cols, (RGB (*)[context->cols])context->RGBImage, filename);
    snprintf(filename, sizeof(filename), "image2_%dx%d_grayscale_brightness.pgm", context->rows, context->cols);
    saveGrayU8(context->rows, context->cols, (uint8_t (*)[context->cols])context->grayFromRGB, filename);
    snprintf(filename, sizeof(filename), "image2_%dx%d_blend_brightness.pgm", context->rows, context->cols);
    saveGrayU8(context->rows, context->cols, (uint8_t (*)[context->cols])context->graySource, filename);
    initializeImage2(context->rows, context->cols, (uint8_t (*)[context->cols])context->graySource);
    snprintf(filename, sizeof(filename), "image2_%dx%d_second_grayscale.pgm", context->rows, context->cols);
    saveGrayU8(context->rows, context->cols, (uint8_t (*)[context->cols])context->graySource, filename);
    snprintf(filename, sizeof(filename), "image2_%dx%d_blur.pgm", context->rows, context->cols);
    saveGrayU8(context->rows, context->cols, (uint8_t (*)[context->cols])context->blurImage, filename);
}

void freeMemory(ImageContext *context)
{
    free(context->RGBImage);
    free(context->grayFromRGB);
    free(context->graySource);
    free(context->blurImage);
}

int init(void)
{
    ImageContext context = {0};
    context.rows = IMAGE_SIZE;
    context.cols = IMAGE_SIZE;
    context.alpha = 0.5f;

    allocateMemory(&context);
    initializeImages(&context);
    processImages(&context);
    saveImages(&context);
    freeMemory(&context);
    return 0;
}

int main(int argc, char **argv)
{
    (void)argc;
    (void)argv;
    return init();
}