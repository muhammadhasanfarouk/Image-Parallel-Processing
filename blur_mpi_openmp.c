#include <limits.h>
#include <mpi.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "image_types.h"
#include "image_utils.h"

static void blendLocal(int localRows, int cols, const uint8_t *image1,
                       const uint8_t *image2, uint8_t *image3, float alpha)
{
#pragma omp parallel for schedule(static)
    for (int row = 0; row < localRows; row++)
        for (int col = 0; col < cols; col++)
        {
            size_t index = (size_t)row * cols + col;
            image3[index] = alpha * image1[index] + (1.0f - alpha) * image2[index];
        }
}

static void increaseBrightness(int localRows, int cols, uint8_t *image)
{
#pragma omp parallel for schedule(static)
    for (int row = 0; row < localRows; row++)
        for (int col = 0; col < cols; col++)
        {
            size_t index = (size_t)row * cols + col;
            if (image[index] < 255)
                image[index]++;
        }
}

static void increaseBrightnessRGB(int localRows, int cols, RGB *image)
{
#pragma omp parallel for schedule(static)
    for (int row = 0; row < localRows; row++)
        for (int col = 0; col < cols; col++)
        {
            size_t index = (size_t)row * cols + col;
            if (image[index].r < 255)
                image[index].r++;
            if (image[index].g < 255)
                image[index].g++;
            if (image[index].b < 255)
                image[index].b++;
        }
}

static void rgbToGray(int localRows, int cols, const RGB *rgb, uint8_t *gray)
{
#pragma omp parallel for schedule(static)
    for (int row = 0; row < localRows; row++)
        for (int col = 0; col < cols; col++)
        {
            size_t index = (size_t)row * cols + col;
            gray[index] = (uint8_t)(0.5f + 0.299f * rgb[index].r +
                                    0.587f * rgb[index].g +
                                    0.114f * rgb[index].b);
        }
}

void blurLocal(int rows, int cols,
const uint8_t (*input)[cols], uint8_t (*output)[cols])
{
#pragma omp parallel for schedule(static)
    for (int localRow = 0; localRow < rows; localRow++)
    {
        for (int col = 0; col < cols; col++)
        {
            int sum = 0;

            for (int dy = -1; dy <= 1; dy++)
            {
                int inputRow = localRow + 1 + dy;

                for (int dx = -1; dx <= 1; dx++)
                {
                    int x = col + dx;

                    // Horizontal boundary handling.
                    if (x < 0)
                        x = 0;
                    else if (x >= cols)
                        x = cols - 1;

                    sum += input[inputRow][x];
                }
            }

            output[localRow][col] = sum / 9;
        }
    }
}

void exchangeHalos(int rows, int cols, uint8_t (*image)[cols],
                   int rank, int size)
{
    int prev = (rank == 0) ? MPI_PROC_NULL : rank - 1;
    int next = (rank == size - 1) ? MPI_PROC_NULL : rank + 1;

    MPI_Sendrecv(
        image[1], cols, MPI_BYTE, prev, 0,
        image[rows + 1], cols, MPI_BYTE, next, 0,
        MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    MPI_Sendrecv(
        image[rows], cols, MPI_BYTE, next, 1,
        image[0], cols, MPI_BYTE, prev, 1,
        MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    if (rank == 0)
        for (int j = 0; j < cols; j++)
            image[0][j] = image[1][j];

    if (rank == size - 1)
        for (int j = 0; j < cols; j++)
            image[rows + 1][j] = image[rows][j];
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, processCount;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processCount);

    int rows = (argc > 1) ? atoi(argv[1]) : 1000;
    if (rows <= 0 || processCount > rows ||
        (size_t)rows * rows > INT_MAX)
    {
        if (rank == 0)
            fprintf(stderr, "Image size must be positive, fit MPI counts, and have at least one row per process.\n");
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
    int cols = rows;

    int *counts = malloc((size_t)processCount * sizeof(*counts));
    int *displacements = malloc((size_t)processCount * sizeof(*displacements));
    if (!counts || !displacements)
    {
        fprintf(stderr, "MPI scatter metadata allocation failed on rank %d.\n", rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    int nextGlobalRow = 0;
    int localRows = 0;
    for (int process = 0; process < processCount; process++)
    {
        int processRows = rows / processCount + (process < rows % processCount);
        counts[process] = processRows * cols;
        displacements[process] = nextGlobalRow * cols;
        if (process == rank)
            localRows = processRows;
        nextGlobalRow += processRows;
    }

    uint8_t *globalImage1 = NULL;
    uint8_t *globalImage2 = NULL;
    uint8_t *globalImage3 = NULL;
    uint8_t *globalBlur = NULL;
    uint8_t *globalGray = NULL;
    RGB *globalRGB = NULL;
    if (rank == 0)
    {
        size_t pixelCount = (size_t)rows * cols;
        globalImage1 = malloc(pixelCount * sizeof(*globalImage1));
        globalImage2 = malloc(pixelCount * sizeof(*globalImage2));
        globalImage3 = malloc(pixelCount * sizeof(*globalImage3));
        globalBlur = malloc(pixelCount * sizeof(*globalBlur));
        globalGray = malloc(pixelCount * sizeof(*globalGray));
        globalRGB = malloc(pixelCount * sizeof(*globalRGB));
        if (!globalImage1 || !globalImage2 || !globalImage3 ||
            !globalBlur || !globalGray || !globalRGB)
        {
            fprintf(stderr, "Input allocation failed.\n");
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
        for (int row = 0; row < rows; row++)
            for (int col = 0; col < cols; col++)
            {
                size_t index = (size_t)row * cols + col;
                globalImage1[index] = (row + col) % 256;
                globalImage2[index] = (row + col) % 256;
                globalImage3[index] = (row + col) % 256;
                globalRGB[index].r = (row + col) % 256;
                globalRGB[index].g = (row * 2 + col) % 256;
                globalRGB[index].b = (row + col * 2) % 256;
            }
    }

    size_t localPixelCount = (size_t)localRows * cols;
    uint8_t *localImage1 = malloc(localPixelCount * sizeof(*localImage1));
    uint8_t *localImage2 = malloc(localPixelCount * sizeof(*localImage2));
    uint8_t *localImage3 = calloc(localPixelCount, sizeof(*localImage3));
    uint8_t *localBlur = malloc(localPixelCount * sizeof(*localBlur));
    uint8_t *localGray = malloc(localPixelCount * sizeof(*localGray));
    RGB *localRGB = malloc(localPixelCount * sizeof(*localRGB));
    uint8_t *blurInput = calloc((size_t)(localRows + 2) * cols, sizeof(*blurInput));
    if (!localImage1 || !localImage2 || !localImage3 || !localBlur ||
        !localGray || !localRGB || !blurInput)
    {
        fprintf(stderr, "Local image allocation failed on rank %d.\n", rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    MPI_Scatterv(globalImage1, counts, displacements, MPI_BYTE,
                 localImage1, counts[rank], MPI_BYTE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(globalImage2, counts, displacements, MPI_BYTE,
                 localImage2, counts[rank], MPI_BYTE, 0, MPI_COMM_WORLD);

    int *rgbCounts = malloc((size_t)processCount * sizeof(*rgbCounts));
    int *rgbDisplacements = malloc((size_t)processCount * sizeof(*rgbDisplacements));
    if (!rgbCounts || !rgbDisplacements)
    {
        fprintf(stderr, "RGB scatter metadata allocation failed on rank %d.\n", rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
    for (int process = 0; process < processCount; process++)
    {
        rgbCounts[process] = counts[process] * (int)sizeof(RGB);
        rgbDisplacements[process] = displacements[process] * (int)sizeof(RGB);
    }
    MPI_Scatterv(globalRGB, rgbCounts, rgbDisplacements, MPI_BYTE,
                 localRGB, localPixelCount * sizeof(RGB), MPI_BYTE,
                 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    blendLocal(localRows, cols, localImage1, localImage2, localImage3, 0.5f);
    increaseBrightness(localRows, cols, localImage3);
    increaseBrightnessRGB(localRows, cols, localRGB);
    rgbToGray(localRows, cols, localRGB, localGray);

    memcpy(blurInput + cols, localImage3,
           localPixelCount * sizeof(*localImage3));

    uint8_t *firstRow = blurInput + cols;
    uint8_t *lastRow = blurInput + (size_t)localRows * cols;
    uint8_t *topHalo = blurInput;
    uint8_t *bottomHalo = blurInput + (size_t)(localRows + 1) * cols;
    if (rank == 0)
        for (int col = 0; col < cols; col++)
            topHalo[col] = firstRow[col];
    if (rank == processCount - 1)
        for (int col = 0; col < cols; col++)
            bottomHalo[col] = lastRow[col];

    int previousRank = (rank > 0) ? rank - 1 : MPI_PROC_NULL;
    int nextRank = (rank + 1 < processCount) ? rank + 1 : MPI_PROC_NULL;
    MPI_Sendrecv(firstRow, cols, MPI_BYTE, previousRank, 0,
                 bottomHalo, cols, MPI_BYTE, nextRank, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Sendrecv(lastRow, cols, MPI_BYTE, nextRank, 1,
                 topHalo, cols, MPI_BYTE, previousRank, 1,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    blurLocal(localRows, cols, (const uint8_t (*)[cols])blurInput,
              (uint8_t (*)[cols])localBlur);

    double localElapsed = MPI_Wtime() - start;
    double maxElapsed;
    MPI_Reduce(&localElapsed, &maxElapsed, 1, MPI_DOUBLE, MPI_MAX,
               0, MPI_COMM_WORLD);

    long long localChecksum = 0, checksum = 0;
    for (size_t i = 0; i < localPixelCount; i++)
        localChecksum += localBlur[i];
    MPI_Reduce(&localChecksum, &checksum, 1, MPI_LONG_LONG, MPI_SUM,
               0, MPI_COMM_WORLD);

    MPI_Gatherv(localImage1, counts[rank], MPI_BYTE,
                rank == 0 ? globalImage1 : NULL, counts, displacements,
                MPI_BYTE, 0, MPI_COMM_WORLD);
    MPI_Gatherv(localImage2, counts[rank], MPI_BYTE,
                rank == 0 ? globalImage2 : NULL, counts, displacements,
                MPI_BYTE, 0, MPI_COMM_WORLD);
    MPI_Gatherv(localImage3, counts[rank], MPI_BYTE,
                rank == 0 ? globalImage3 : NULL, counts, displacements,
                MPI_BYTE, 0, MPI_COMM_WORLD);
    MPI_Gatherv(localBlur, counts[rank], MPI_BYTE,
                rank == 0 ? globalBlur : NULL, counts, displacements,
                MPI_BYTE, 0, MPI_COMM_WORLD);
    MPI_Gatherv(localGray, counts[rank], MPI_BYTE,
                rank == 0 ? globalGray : NULL, counts, displacements,
                MPI_BYTE, 0, MPI_COMM_WORLD);
    MPI_Gatherv(localRGB, localPixelCount * sizeof(RGB), MPI_BYTE,
                rank == 0 ? globalRGB : NULL,
                rgbCounts, rgbDisplacements, MPI_BYTE,
                0, MPI_COMM_WORLD);

    if (rank == 0)
    {
        printf("Execution time: %.3f ms (blur checksum: %lld)\n",
               maxElapsed * 1000.0, checksum);
        saveRGB1D(rows, cols, globalRGB, "original.ppm");
        saveGrayU81D(rows, cols, globalImage3, "brightness.pgm");
        saveGrayU81D(rows, cols, globalGray, "grayscale.pgm");
        saveGrayU81D(rows, cols, globalBlur, "blur.pgm");
    }

    free(globalImage1);
    free(globalImage2);
    free(globalImage3);
    free(globalBlur);
    free(globalGray);
    free(globalRGB);
    free(localImage1);
    free(localImage2);
    free(localImage3);
    free(localBlur);
    free(localGray);
    free(localRGB);
    free(blurInput);
    free(counts);
    free(displacements);
    free(rgbCounts);
    free(rgbDisplacements);
    MPI_Finalize();
    return EXIT_SUCCESS;
}
