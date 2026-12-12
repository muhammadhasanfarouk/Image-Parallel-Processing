#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "image_utils.h"

void increaseBrightnes(int rows, int cols, int (*image)[cols])
{
    // for (int i = 0; i < rows; i++)
    // {
    //     for (int j = 0; j < cols; j++)
    //     {
    //         if (image[i][j] < 255)
    //             image[i][j] += 1;
    //     }
    // }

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
    // for (int i = 0; i < rows; i++)
    // {
    //     for (int j = 0; j < cols; j++)
    //     {
    //         if (image[i][j].r < 255)
    //             image[i][j].r += 1;

    //         if (image[i][j].g < 255)
    //             image[i][j].g += 1;

    //         if (image[i][j].b < 255)
    //             image[i][j].b += 1;
    //     }
    // }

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

void blend(int rows, int cols, int (*image1)[cols], int (*image2)[cols], int (*image3)[cols], float alpha)
{
    // for (int i = 0; i < rows; i++)
    // {
    //     for (int j = 0; j < cols; j++)
    //     {
    //         image3[i][j] = alpha * image1[i][j] + (1 - alpha) * image2[i][j];
    //     }
    // }

    for (int j = 0; j < cols; j++)
    {
        for (int i = 0; i < rows; i++)
        {
            image3[i][j] = alpha * image1[i][j] + (1 - alpha) * image2[i][j];
        }
    }
}

void RGBtoGrey(int rows, int cols, RGB (*image)[cols], float (*gray)[cols])
{
    float M[3] = {0.299, 0.587, 0.114};

    // for (int i = 0; i < rows; i++)
    // {
    //     for (int j = 0; j < cols; j++)
    //     {
    //         gray[i][j] =
    //             M[0] * image[i][j].r +
    //             M[1] * image[i][j].g +
    //             M[2] * image[i][j].b;
    //     }
    // }

    for (int j = 0; j < cols; j++)
    {
        for (int i = 0; i < rows; i++)
        {
            gray[i][j] =
                M[0] * image[i][j].r +
                M[1] * image[i][j].g +
                M[2] * image[i][j].b;
        }
    }
}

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

void displayMatrix(int rows, int cols, int (*arr)[cols])
{
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            printf("%4d ", arr[i][j]);
        }
        printf("\n");
    }
}

void displayMatrixFloat(int rows, int cols, float (*arr)[cols])
{
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            printf("%4d ", arr[i][j]);
        }
        printf("\n");
    }
}

void displayRGB(int rows, int cols, RGB (*arr)[cols])
{
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            printf("{%3d, %3d, %3d} ",
                   arr[i][j].r,
                   arr[i][j].g,
                   arr[i][j].b);
        }
        printf("\n");
    }
}

int main(int argc, char **argv)
{
    int sizeArg = (argc > 1) ? atoi(argv[1]) : 1000;
    int rows = sizeArg, cols = sizeArg;
    struct timespec start, end;

    int (*image1)[cols] = malloc(rows * sizeof(*image1));
    int (*image2)[cols] = malloc(rows * sizeof(*image2));
    int (*image3)[cols] = malloc(rows * sizeof(*image3));

    float (*gray)[cols] = malloc(rows * sizeof(*gray));

    RGB(*RGBImage1)
    [cols] = malloc(rows * sizeof(*RGBImage1));

    float alpha = 0.5;

    initializeImage(rows, cols, image1);
    initializeImage(rows, cols, image2);
    initializeImage(rows, cols, image3);
    initializeImageRGB(rows, cols, RGBImage1);

    clock_gettime(CLOCK_MONOTONIC, &start);
    blend(rows, cols, image1, image2, image3, alpha);
    increaseBrightnes(rows, cols, image3);

    increaseBrightnesRGB(rows, cols, RGBImage1);
    RGBtoGrey(rows, cols, RGBImage1, gray);

    clock_gettime(CLOCK_MONOTONIC, &end);
    double elapsed = (end.tv_sec - start.tv_sec) * 1000.0 + (end.tv_nsec - start.tv_nsec) / 1000000.0;

    printf("Elapsed: %.3f ms\n", elapsed);
    // displayMatrix(rows, cols, image3);
    // displayRGB(rows, cols, RGBImage1);
    // displayMatrixFloat(rows, cols, gray);

    saveRGB(rows, cols, RGBImage1, "original.ppm");
    saveGrayInt(rows, cols, image3, "brightness.pgm");
    saveGray(rows, cols, gray, "grayscale.pgm");

    free(image1);
    free(image2);
    free(image3);
    free(RGBImage1);
    free(gray);

    return 0;
}