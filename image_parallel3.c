#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include <mpi.h>
#include "image_utils.h"

void increaseBrightnes(int rows, int cols, uint8_t (*image)[cols])
{
    #pragma omp parallel for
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
    #pragma omp parallel for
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
    #pragma omp parallel for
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

    #pragma omp parallel for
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

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int rows = 2160, cols = 2160;
    int r, c;

    double start, end, maxTime;
    double alpha = 0.5;

    /* Root reads image dimensions and validates all inputs. */
    if (rank == 0)
    {
        if (!readPGMHeader("grey1.pgm", &rows, &cols))
        {
            printf("Cannot read grey1.pgm\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        if (!readPGMHeader("grey2.pgm", &r, &c) ||
            r != rows || c != cols ||
            !readPPMHeader("colord1.ppm", &r, &c) ||
            r != rows || c != cols ||
            !readPPMHeader("colord2.ppm", &r, &c) ||
            r != rows || c != cols)
        {
            printf("All four images must have matching dimensions.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        printf("Image dimensions: %d x %d\n", rows, cols);
    }

    /* Share dimensions with all processes. */
    MPI_Bcast(&rows, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&cols, 1, MPI_INT, 0, MPI_COMM_WORLD);

    /* Current implementation requires equal row blocks. */
    if (rows % size != 0)
    {
        if (rank == 0)
            printf("Image height must be divisible by MPI process count.\n");

        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int localRows = rows / size;

    /* Full images exist only on rank 0. */
    uint8_t (*image1)[cols] = NULL;
    uint8_t (*image2)[cols] = NULL;
    uint8_t (*image3)[cols] = NULL;

    RGB (*RGBImage1)[cols] = NULL;
    RGB (*RGBImage2)[cols] = NULL;

    uint8_t (*gray1)[cols] = NULL;
    uint8_t (*gray2)[cols] = NULL;

    if (rank == 0)
    {
        image1 = malloc((size_t)rows * sizeof(*image1));
        image2 = malloc((size_t)rows * sizeof(*image2));
        image3 = malloc((size_t)rows * sizeof(*image3));

        RGBImage1 = malloc((size_t)rows * sizeof(*RGBImage1));
        RGBImage2 = malloc((size_t)rows * sizeof(*RGBImage2));

        gray1 = malloc((size_t)rows * sizeof(*gray1));
        gray2 = malloc((size_t)rows * sizeof(*gray2));

        if (!image1 || !image2 || !image3 ||
            !RGBImage1 || !RGBImage2 || !gray1 || !gray2)
        {
            printf("Root memory allocation failed.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        if (!loadPGM("grey1.pgm", rows, cols, image1) ||
            !loadPGM("grey2.pgm", rows, cols, image2) ||
            !loadPPM("colord1.ppm", rows, cols, RGBImage1) ||
            !loadPPM("colord2.ppm", rows, cols, RGBImage2))
        {
            printf("Failed to load one or more images.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    /* Local image blocks allocated by every process. */
    uint8_t (*localImage1)[cols] =
        malloc((size_t)localRows * sizeof(*localImage1));

    uint8_t (*localImage2)[cols] =
        malloc((size_t)localRows * sizeof(*localImage2));

    uint8_t (*localImage3)[cols] =
        malloc((size_t)localRows * sizeof(*localImage3));

    RGB (*localRGB1)[cols] =
        malloc((size_t)localRows * sizeof(*localRGB1));

    RGB (*localRGB2)[cols] =
        malloc((size_t)localRows * sizeof(*localRGB2));

    uint8_t (*localGray1)[cols] =
        malloc((size_t)localRows * sizeof(*localGray1));

    uint8_t (*localGray2)[cols] =
        malloc((size_t)localRows * sizeof(*localGray2));

    if (!localImage1 || !localImage2 || !localImage3 ||
        !localRGB1 || !localRGB2 ||
        !localGray1 || !localGray2)
    {
        printf("Rank %d: local memory allocation failed.\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /*
       Scatter grayscale images.
       Each process receives localRows * cols bytes.
    */
    MPI_Scatter(image1, localRows * cols, MPI_BYTE,
                localImage1, localRows * cols, MPI_BYTE,
                0, MPI_COMM_WORLD);

    MPI_Scatter(image2, localRows * cols, MPI_BYTE,
                localImage2, localRows * cols, MPI_BYTE,
                0, MPI_COMM_WORLD);

    /*
       Scatter RGB images as bytes.
       This transfers the complete RGB structures.
    */
    int rgbCount = localRows * cols * (int)sizeof(RGB);

    MPI_Scatter(RGBImage1, rgbCount, MPI_BYTE,
                localRGB1, rgbCount, MPI_BYTE,
                0, MPI_COMM_WORLD);

    MPI_Scatter(RGBImage2, rgbCount, MPI_BYTE,
                localRGB2, rgbCount, MPI_BYTE,
                0, MPI_COMM_WORLD);

    /* Begin measuring computation. */
    MPI_Barrier(MPI_COMM_WORLD);

    start = MPI_Wtime();

    /* Process local image blocks using OpenMP. */
    blend(localRows, cols,
          localImage1, localImage2, localImage3, (float)alpha);

    increaseBrightnes(localRows, cols, localImage3);

    increaseBrightnesRGB(localRows, cols, localRGB1);
    increaseBrightnesRGB(localRows, cols, localRGB2);

    RGBtoGrey(localRows, cols, localRGB1, localGray1);
    RGBtoGrey(localRows, cols, localRGB2, localGray2);

    end = MPI_Wtime();

    double localTime = end - start;

    /* Get the slowest process's execution time. */
    MPI_Reduce(&localTime, &maxTime, 1, MPI_DOUBLE,
               MPI_MAX, 0, MPI_COMM_WORLD);

    /* Collect processed results on root. */
    MPI_Gather(localImage3, localRows * cols, MPI_BYTE,
               image3, localRows * cols, MPI_BYTE,
               0, MPI_COMM_WORLD);

    MPI_Gather(localRGB1, rgbCount, MPI_BYTE,
               RGBImage1, rgbCount, MPI_BYTE,
               0, MPI_COMM_WORLD);

    MPI_Gather(localRGB2, rgbCount, MPI_BYTE,
               RGBImage2, rgbCount, MPI_BYTE,
               0, MPI_COMM_WORLD);

    MPI_Gather(localGray1, localRows * cols, MPI_BYTE,
               gray1, localRows * cols, MPI_BYTE,
               0, MPI_COMM_WORLD);

    MPI_Gather(localGray2, localRows * cols, MPI_BYTE,
               gray2, localRows * cols, MPI_BYTE,
               0, MPI_COMM_WORLD);

    /* Only root saves the complete images. */
    if (rank == 0)
    {
        printf("Execution time: %.3f ms\n", maxTime * 1000.0);

        saveGrayU8(rows, cols, image3,
                    "blend_brightness_parallel.pgm");

        saveRGB(rows, cols, RGBImage1,
                "colord1_brightness_parallel.ppm");

        saveRGB(rows, cols, RGBImage2,
                "colord2_brightness_parallel.ppm");

        saveGrayU8(rows, cols, gray1,
                 "colord1_grayscale_parallel.pgm");

        saveGrayU8(rows, cols, gray2,
                 "colord2_grayscale_parallel.pgm");
    }

    /* Free root arrays. */
    free(image1);
    free(image2);
    free(image3);

    free(RGBImage1);
    free(RGBImage2);

    free(gray1);
    free(gray2);

    /* Free local arrays on every process. */
    free(localImage1);
    free(localImage2);
    free(localImage3);

    free(localRGB1);
    free(localRGB2);

    free(localGray1);
    free(localGray2);

    MPI_Finalize();

    return 0;
}