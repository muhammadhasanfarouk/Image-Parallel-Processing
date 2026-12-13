#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>
#include <mpi.h>
#include <string.h>
#include "image_utils.h"

void increaseBrightnes(int rows, int cols, int (*image)[cols])
{
#pragma omp parallel for schedule(static)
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
#pragma omp parallel for schedule(static)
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

void blend(int rows, int cols, int (*image1)[cols], int (*image2)[cols], int (*image3)[cols], float alpha)
{
#pragma omp parallel for schedule(static)
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            image3[i][j] = (int)roundf(alpha * image1[i][j] + (1.0f - alpha) * image2[i][j]);
        }
    }

    // for (int j = 0; j < cols; j++)
    // {
    //     for (int i = 0; i < rows; i++)
    //     {
    //         image3[i][j] = (int)roundf(alpha * image1[i][j] + (1.0f - alpha) * image2[i][j]);
    //     }
    // }
}

void RGBtoGrey(int rows, int cols, RGB (*image)[cols], float (*gray)[cols])
{
    float M[3] = {0.299f, 0.587f, 0.114f};

#pragma omp parallel for schedule(static)
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            gray[i][j] = roundf(
                M[0] * image[i][j].r +
                M[1] * image[i][j].g +
                M[2] * image[i][j].b
            );
        }
    }
}

// --------------------------------------------------
// MPI Halo Exchange
// --------------------------------------------------

void exchangeHalos(int rows, int cols, int (*image)[cols], int *topHalo, int *bottomHalo, int rank, int size)
{
    int prev = (rank == 0) ? MPI_PROC_NULL : rank - 1;
    int next = (rank == size - 1) ? MPI_PROC_NULL : rank + 1;

    // Send first row to previous rank, receive next rank's first row.
    MPI_Sendrecv(
        image[0], cols, MPI_INT, prev, 0,
        bottomHalo, cols, MPI_INT, next, 0,
        MPI_COMM_WORLD, MPI_STATUS_IGNORE
    );

    // Send last row to next rank, receive previous rank's last row.
    MPI_Sendrecv(
        image[rows - 1], cols, MPI_INT, next, 1,
        topHalo, cols, MPI_INT, prev, 1,
        MPI_COMM_WORLD, MPI_STATUS_IGNORE
    );

    // Replicate the physical top boundary.
    if (rank == 0)
        memcpy(topHalo, image[0], cols * sizeof(int));

    // Replicate the physical bottom boundary.
    if (rank == size - 1)
        memcpy(bottomHalo, image[rows - 1], cols * sizeof(int));
}

// --------------------------------------------------
// Blur
// --------------------------------------------------

void blurLocal(int rows, int cols, int (*input)[cols], int (*output)[cols], int *topHalo, int *bottomHalo)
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

void initializeImage(int rows, int cols, int (*image)[cols])
{
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
            image[i][j] = (i + j) % 256;
    }
}

// --------------------------------------------------
// Main
// --------------------------------------------------

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int rows = 15000, cols = 15000, localRows = rows / size;
    double start, end, maxTime, alpha = 0.5;

    if (rows % size != 0 || localRows < 2)
    {
        if (rank == 0)
            printf("Rows must be divisible by the number of processes, with at least 2 rows per process.\n");

        MPI_Finalize();
        return 1;
    }

    int (*image1)[cols] = NULL;
    int (*image2)[cols] = NULL;
    int (*image3)[cols] = NULL;

    int (*blurImage)[cols] = NULL;

    float (*gray)[cols] = NULL;

    RGB (*RGBImage1)[cols] = NULL;

    if (rank == 0)
    {
        image1 = malloc(rows * sizeof(*image1));
        image2 = malloc(rows * sizeof(*image2));
        image3 = malloc(rows * sizeof(*image3));

        blurImage = malloc(rows * sizeof(*blurImage));

        gray = malloc(rows * sizeof(*gray));

        RGBImage1 = malloc(rows * sizeof(*RGBImage1));

        initializeImage(rows, cols, image1);
        initializeImage(rows, cols, image2);
        initializeImageRGB(rows, cols, RGBImage1);
    }

    int (*localImage1)[cols] = malloc(localRows * sizeof(*localImage1));
    int (*localImage2)[cols] = malloc(localRows * sizeof(*localImage2));
    int (*localImage3)[cols] = malloc(localRows * sizeof(*localImage3));

    int (*localBlur)[cols] = malloc(localRows * sizeof(*localBlur));

    RGB (*RGBlocalImage1)[cols] = malloc(localRows * sizeof(*RGBlocalImage1));

    float (*localGray)[cols] = malloc(localRows * sizeof(*localGray));

    int *topHalo = malloc(cols * sizeof(int));
    int *bottomHalo = malloc(cols * sizeof(int));

    // --------------------------------------------------
    // Scatter
    // --------------------------------------------------

    MPI_Scatter(image1, localRows * cols, MPI_INT, localImage1, localRows * cols, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Scatter(image2, localRows * cols, MPI_INT, localImage2, localRows * cols, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Scatter(RGBImage1, 3 * localRows * cols, MPI_INT, RGBlocalImage1, 3 * localRows * cols, MPI_INT, 0, MPI_COMM_WORLD);

    // --------------------------------------------------
    // Computation
    // --------------------------------------------------

    MPI_Barrier(MPI_COMM_WORLD);
    start = MPI_Wtime();

    blend(localRows, cols, localImage1, localImage2, localImage3, alpha);
    increaseBrightnes(localRows, cols, localImage3);
    increaseBrightnesRGB(localRows, cols, RGBlocalImage1);
    RGBtoGrey(localRows, cols, RGBlocalImage1, localGray);

    // Exchange boundary rows of the original image.
    exchangeHalos(localRows, cols, localImage1, topHalo, bottomHalo, rank, size);

    // Blur using the exchanged halo rows.
    blurLocal(localRows, cols, localImage1, localBlur, topHalo, bottomHalo);

    end = MPI_Wtime();

    double localTime = end - start;

    MPI_Reduce(&localTime, &maxTime, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    // --------------------------------------------------
    // Gather
    // --------------------------------------------------

    MPI_Gather(localImage1, localRows * cols, MPI_INT, image1, localRows * cols, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Gather(localImage2, localRows * cols, MPI_INT, image2, localRows * cols, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Gather(localImage3, localRows * cols, MPI_INT, image3, localRows * cols, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Gather(RGBlocalImage1, 3 * localRows * cols, MPI_INT, RGBImage1, 3 * localRows * cols, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Gather(localGray, localRows * cols, MPI_FLOAT, gray, localRows * cols, MPI_FLOAT, 0, MPI_COMM_WORLD);

    MPI_Gather(localBlur, localRows * cols, MPI_INT, blurImage, localRows * cols, MPI_INT, 0, MPI_COMM_WORLD);

    // --------------------------------------------------
    // Save
    // --------------------------------------------------

    if (rank == 0)
    {
        printf("Execution time: %.3f ms\n", maxTime * 1000.0);

        saveRGB(rows, cols, RGBImage1, "original_parallel.ppm");
        saveGrayInt(rows, cols, image3, "brightness_parallel.pgm");
        saveGray(rows, cols, gray, "grayscale_parallel.pgm");

        saveGrayInt(rows, cols, blurImage, "blur_parallel.pgm");
    }

    // --------------------------------------------------
    // Free
    // --------------------------------------------------

    free(image1);
    free(image2);
    free(image3);

    free(blurImage);

    free(RGBImage1);
    free(gray);

    free(localImage1);
    free(localImage2);
    free(localImage3);

    free(localBlur);

    free(RGBlocalImage1);
    free(localGray);

    free(topHalo);
    free(bottomHalo);

    MPI_Finalize();
    return 0;
}