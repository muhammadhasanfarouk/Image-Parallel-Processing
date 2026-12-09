#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "image_utils.h"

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

    int rows = 20000, cols = 20000;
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

    int *d_image1, *d_image2, *d_image3;
    RGB *d_RGBImage1;
    float *d_gray;

    cudaMalloc(&d_image1, rows * cols * sizeof(int)));

    cudaMalloc(
        &d_image2, totalPixels * sizeof(int)));

    CUDA_CHECK(cudaMalloc(
        &d_image3, totalPixels * sizeof(int)));

    CUDA_CHECK(cudaMalloc(
        &d_RGBImage1, totalPixels * sizeof(RGB)));

    CUDA_CHECK(cudaMalloc(&d_gray, totalPixels * sizeof(float)));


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