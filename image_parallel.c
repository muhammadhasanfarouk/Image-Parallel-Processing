#ifndef IMAGE_SIZE
#define IMAGE_SIZE 1000
#endif

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>
#include <mpi.h>
#include <string.h>
#include "image_utils.h"

void increaseBrightnes(int rows, int cols, uint8_t (*image)[cols], int amount)
{
#pragma omp parallel for schedule(static)
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            image[i][j] = (image[i][j] + amount > 255) ? 255 : image[i][j] + amount;
        }
    }
}

void increaseBrightnesRGB(int rows, int cols, RGB (*image)[cols], int amount)
{
#pragma omp parallel for schedule(static)
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            image[i][j].r = (image[i][j].r + amount > 255) ? 255 : image[i][j].r + amount;
            image[i][j].g = (image[i][j].g + amount > 255) ? 255 : image[i][j].g + amount;
            image[i][j].b = (image[i][j].b + amount > 255) ? 255 : image[i][j].b + amount;
        }
    }
}

void blend(int rows, int cols, uint8_t (*image1)[cols], uint8_t (*image2)[cols], float alpha)
{
#pragma omp parallel for schedule(static)
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            image1[i][j] = (int)roundf(alpha * image1[i][j] + (1.0f - alpha) * image2[i][j]);
        }
    }

    // for (int j = 0; j < cols; j++)
    // {
    //     for (int i = 0; i < rows; i++)
    //     {
    //             image1[i][j] = (int)roundf(alpha * image1[i][j] + (1.0f - alpha) * image2[i][j]);
    //     }
    // }
}

void RGBtoGrey(int rows, int cols, RGB (*image)[cols], uint8_t (*gray)[cols])
{
    float M[3] = {0.299f, 0.587f, 0.114f};

#pragma omp parallel for schedule(static)
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            gray[i][j] = (int)roundf(M[0] * image[i][j].r + M[1] * image[i][j].g + M[2] * image[i][j].b);
        }
    }
}

// --------------------------------------------------
// MPI Halo Exchange
// --------------------------------------------------

void exchangeHalos(int rows, int cols, uint8_t (*image)[cols], uint8_t *topHalo, uint8_t *bottomHalo, int rank, int size)
{
    int prev = (rank == 0) ? MPI_PROC_NULL : rank - 1;
    int next = (rank == size - 1) ? MPI_PROC_NULL : rank + 1;

    // Send first row to previous rank, receive next rank's first row.
    MPI_Sendrecv(image[0], cols, MPI_BYTE, prev, 0, bottomHalo, cols, MPI_BYTE, next, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    // Send last row to next rank, receive previous rank's last row.
    MPI_Sendrecv(image[rows - 1], cols, MPI_BYTE, next, 1, topHalo, cols, MPI_BYTE, prev, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    // Replicate the physical top boundary.
    if (rank == 0)
        memcpy(topHalo, image[0], cols * sizeof(*topHalo));

    // Replicate the physical bottom boundary.
    if (rank == size - 1)
        memcpy(bottomHalo, image[rows - 1], cols * sizeof(*bottomHalo));
}

// --------------------------------------------------
// Blur
// --------------------------------------------------

void blurLocal(int rows, int cols, const uint8_t (*input)[cols], uint8_t (*output)[cols], const uint8_t *topHalo, const uint8_t *bottomHalo)
{
#pragma omp parallel for schedule(static)
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            int sum = 0;

            for (int dy = -1; dy <= 1; dy++)
            {
                for (int dx = -1; dx <= 1; dx++)
                {
                    int x = j + dx;

                    if (x < 0)
                        x = 0;
                    else if (x >= cols)
                        x = cols - 1;

                    int pixel;

                    if (dy == -1 && i == 0)
                        pixel = topHalo[x];
                    else if (dy == 1 && i == rows - 1)
                        pixel = bottomHalo[x];
                    else
                        pixel = input[i + dy][x];

                    sum += pixel;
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

// --------------------------------------------------
// Main
// --------------------------------------------------

typedef struct
{
    int rows, cols, localRows, rank, size;
    float alpha;
    RGB *RGBImage, *localRGB;
    uint8_t *grayFromRGB, *graySource, *blurImage;
    uint8_t *localGrayFromRGB, *localGraySource, *localBlur;
    uint8_t *topHalo, *bottomHalo;
    double maxTime;
} ImageContext;

void allocateMemory(ImageContext *context)
{
    size_t pixelCount = (size_t)context->rows * context->cols;

    if (context->rank == 0)
    {
        context->RGBImage = malloc(pixelCount * sizeof(RGB));
        context->grayFromRGB = malloc(pixelCount * sizeof(uint8_t));
        context->graySource = malloc(pixelCount * sizeof(uint8_t));
        context->blurImage = malloc(pixelCount * sizeof(uint8_t));
    }

    size_t localPixelCount = (size_t)context->localRows * context->cols;
    context->localRGB = malloc(localPixelCount * sizeof(RGB));
    context->localGrayFromRGB = malloc(localPixelCount * sizeof(uint8_t));
    context->localGraySource = malloc(localPixelCount * sizeof(uint8_t));
    context->localBlur = malloc(localPixelCount * sizeof(uint8_t));
    context->topHalo = malloc(context->cols * sizeof(uint8_t));
    context->bottomHalo = malloc(context->cols * sizeof(uint8_t));
}

void initializeImages(ImageContext *context)
{
    if (context->rank == 0)
    {
        initializeImage2(context->rows, context->cols, (uint8_t (*)[context->cols])context->graySource);
        initializeImageRGB(context->rows, context->cols, (RGB (*)[context->cols])context->RGBImage);
    }
}

void scatterImages(ImageContext *context)
{
    int localPixelCount = context->localRows * context->cols;

    MPI_Scatter(context->RGBImage, localPixelCount * (int)sizeof(RGB), MPI_BYTE, context->localRGB, localPixelCount * (int)sizeof(RGB), MPI_BYTE, 0, MPI_COMM_WORLD);
    MPI_Scatter(context->graySource, localPixelCount, MPI_BYTE, context->localGraySource, localPixelCount, MPI_BYTE, 0, MPI_COMM_WORLD);
}

void processImages(ImageContext *context)
{
    double start, end;
    int rows = context->localRows;
    int cols = context->cols;

    MPI_Barrier(MPI_COMM_WORLD);
    start = MPI_Wtime();

    increaseBrightnesRGB(rows, cols, (RGB (*)[cols])context->localRGB, 50);
    RGBtoGrey(rows, cols, (RGB (*)[cols])context->localRGB, (uint8_t (*)[cols])context->localGrayFromRGB);
    increaseBrightnes(rows, cols, (uint8_t (*)[cols])context->localGrayFromRGB, 50);
    blend(rows, cols, (uint8_t (*)[cols])context->localGraySource, (uint8_t (*)[cols])context->localGrayFromRGB, context->alpha);
    increaseBrightnes(rows, cols, (uint8_t (*)[cols])context->localGraySource, 50);

    exchangeHalos(rows, cols, (uint8_t (*)[cols])context->localGraySource, context->topHalo, context->bottomHalo, context->rank, context->size);
    blurLocal(rows, cols, (uint8_t (*)[cols])context->localGraySource, (uint8_t (*)[cols])context->localBlur, context->topHalo, context->bottomHalo);

    end = MPI_Wtime();
    double localTime = end - start;
    MPI_Reduce(&localTime, &context->maxTime, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
}

void gatherImages(ImageContext *context)
{
    int localPixelCount = context->localRows * context->cols;

    MPI_Gather(context->localRGB, localPixelCount * (int)sizeof(RGB), MPI_BYTE, context->RGBImage, localPixelCount * (int)sizeof(RGB), MPI_BYTE, 0, MPI_COMM_WORLD);
    MPI_Gather(context->localGrayFromRGB, localPixelCount, MPI_BYTE, context->grayFromRGB, localPixelCount, MPI_BYTE, 0, MPI_COMM_WORLD);
    MPI_Gather(context->localGraySource, localPixelCount, MPI_BYTE, context->graySource, localPixelCount, MPI_BYTE, 0, MPI_COMM_WORLD);

    MPI_Gather(context->localBlur, localPixelCount, MPI_BYTE, context->blurImage, localPixelCount, MPI_BYTE, 0, MPI_COMM_WORLD);
}

void saveImages(ImageContext *context)
{
    if (context->rank == 0)
    {
        char filename[128];
        printf("Execution time: %.3f ms\n", context->maxTime * 1000.0);
        snprintf(filename, sizeof(filename), "image_parallel_%dx%d_rgb_brightness.ppm", context->rows, context->cols);
        saveRGB(context->rows, context->cols, (RGB (*)[context->cols])context->RGBImage, filename);
        snprintf(filename, sizeof(filename), "image_parallel_%dx%d_grayscale_brightness.pgm", context->rows, context->cols);
        saveGrayU8(context->rows, context->cols, (uint8_t (*)[context->cols])context->grayFromRGB, filename);
        snprintf(filename, sizeof(filename), "image_parallel_%dx%d_blend_brightness.pgm", context->rows, context->cols);
        saveGrayU8(context->rows, context->cols, (uint8_t (*)[context->cols])context->graySource, filename);
        initializeImage2(context->rows, context->cols, (uint8_t (*)[context->cols])context->graySource);
        snprintf(filename, sizeof(filename), "image_parallel_%dx%d_second_grayscale.pgm", context->rows, context->cols);
        saveGrayU8(context->rows, context->cols, (uint8_t (*)[context->cols])context->graySource, filename);
        snprintf(filename, sizeof(filename), "image_parallel_%dx%d_blur.pgm", context->rows, context->cols);
        saveGrayU8(context->rows, context->cols, (uint8_t (*)[context->cols])context->blurImage, filename);
    }
}

void freeMemory(ImageContext *context)
{
    free(context->RGBImage);
    free(context->grayFromRGB);
    free(context->graySource);
    free(context->blurImage);
    free(context->localRGB);
    free(context->localGrayFromRGB);
    free(context->localGraySource);
    free(context->localBlur);
    free(context->topHalo);
    free(context->bottomHalo);
}

int init(int argc, char **argv)
{
    ImageContext context = {0};
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &context.rank);
    MPI_Comm_size(MPI_COMM_WORLD, &context.size);

    context.rows = IMAGE_SIZE;
    context.cols = IMAGE_SIZE;
    context.alpha = 0.5f;
    context.localRows = context.rows / context.size;
    if (context.rows % context.size != 0 || context.localRows < 2)
    {
        if (context.rank == 0)
            printf("Rows must be divisible by the number of processes, with at least 2 rows per process.\n");

        MPI_Finalize();
        return 1;
    }

    allocateMemory(&context);
    initializeImages(&context);
    scatterImages(&context);
    processImages(&context);
    gatherImages(&context);
    saveImages(&context);
    freeMemory(&context);

    MPI_Finalize();
    return 0;
}

int main(int argc, char **argv)
{
    return init(argc, argv);
}