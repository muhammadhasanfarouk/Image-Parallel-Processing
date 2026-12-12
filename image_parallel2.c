#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>
#include <mpi.h>
#include "image_utils.h"

void increaseBrightnes(int rows, int cols, int (*image)[cols])
{
    // #pragma omp parallel for
    //     for (int i = 0; i < rows; i++)
    //     {
    //         for (int j = 0; j < cols; j++)
    //         {
    //             if (image[i][j] < 255)
    //                 image[i][j] += 1;
    //         }
    //     }

#pragma omp parallel for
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
    // #pragma omp parallel for
    //     for (int i = 0; i < rows; i++)
    //     {
    //         for (int j = 0; j < cols; j++)
    //         {
    //             if (image[i][j].r < 255)
    //                 image[i][j].r += 1;

    //             if (image[i][j].g < 255)
    //                 image[i][j].g += 1;

    //             if (image[i][j].b < 255)
    //                 image[i][j].b += 1;
    //         }
    //     }

#pragma omp parallel for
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
    // #pragma omp parallel for
    //     for (int i = 0; i < rows; i++)
    //     {
    //         for (int j = 0; j < cols; j++)
    //         {
    //             image3[i][j] = alpha * image1[i][j] + (1 - alpha) * image2[i][j];
    //         }
    //     }

#pragma omp parallel for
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

    // #pragma omp parallel for
    //     for (int i = 0; i < rows; i++)
    //     {
    //         for (int j = 0; j < cols; j++)
    //         {
    //             gray[i][j] =
    //                 M[0] * image[i][j].r +
    //                 M[1] * image[i][j].g +
    //                 M[2] * image[i][j].b;
    //         }
    //     }

#pragma omp parallel for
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

// void displayMatrix(int rows, int cols, int (*arr)[cols])
// {
//     for (int i = 0; i < rows; i++)
//     {
//         for (int j = 0; j < cols; j++)
//         {
//             printf("%4d ", arr[i][j]);
//         }
//         printf("\n");
//     }
// }

// void displayRGB(int rows, int cols, RGB (*arr)[cols])
// {

//     for (int i = 0; i < rows; i++)
//     {
//         for (int j = 0; j < cols; j++)
//         {
//             printf("{%3d, %3d, %3d} ",
//                    arr[i][j].r,
//                    arr[i][j].g,
//                    arr[i][j].b);
//         }
//         printf("\n");
//     }
// }

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int sizeArg = (argc > 1) ? atoi(argv[1]) : 1000;
    int rows = sizeArg, cols = sizeArg, localRows = rows / size, locaCols;
    double start, end, maxTime, alpha = 0.5;

    int (*image1)[cols] = NULL;
    int (*image2)[cols] = NULL;
    int (*image3)[cols] = NULL;

    float (*gray)[cols] = NULL;

    RGB(*RGBImage1)
    [cols] = NULL;

    if (rank == 0)
    {
        image1 = malloc(rows * sizeof(*image1));
        image2 = malloc(rows * sizeof(*image2));
        image3 = malloc(rows * sizeof(*image3));

        gray = malloc(rows * sizeof(*gray));

        RGBImage1 = malloc(rows * sizeof(*RGBImage1));

        initializeImage(rows, cols, image1);
        initializeImage(rows, cols, image2);
        initializeImageRGB(rows, cols, RGBImage1);
    }

    int (*localImage1)[cols] = malloc(localRows * sizeof(*localImage1));
    int (*localImage2)[cols] = malloc(localRows * sizeof(*localImage2));
    int (*localImage3)[cols] = malloc(localRows * sizeof(*localImage3));

    // RGB(*RGBimage2) [cols] = malloc(rows * sizeof(*RGBimage2));
    // RGB(*RGBimage3) [cols] = malloc(rows * sizeof(*RGBimage3));

    RGB(*RGBlocalImage1)
    [cols] = malloc(localRows * sizeof(*RGBlocalImage1));

    float (*localGray)[cols] = malloc(localRows * sizeof(*localGray));

    // RGB(*RGBlocalImage2)[cols] = malloc(localRows * sizeof(*RGBlocalImage2));
    // RGB(*RGBlocalImage3)[cols] = malloc(localRows * sizeof(*RGBlocalImage3));

    MPI_Scatter(image1, localRows * cols, MPI_INT, localImage1, localRows * cols, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Scatter(image2, localRows * cols, MPI_INT, localImage2, localRows * cols, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Scatter(RGBImage1, 3 * localRows * cols, MPI_INT, RGBlocalImage1, 3 * localRows * cols, MPI_INT, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    start = MPI_Wtime();

    blend(localRows, cols, localImage1, localImage2, localImage3, alpha);
    increaseBrightnes(localRows, cols, localImage3);
    increaseBrightnesRGB(localRows, cols, RGBlocalImage1);
    RGBtoGrey(localRows, cols, RGBlocalImage1, localGray);

    end = MPI_Wtime();

    double localTime = end - start;

    MPI_Reduce(&localTime, &maxTime, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    MPI_Gather(localImage1, localRows * cols, MPI_INT, image1, localRows * cols, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Gather(localImage2, localRows * cols, MPI_INT, image2, localRows * cols, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Gather(RGBlocalImage1, 3 * localRows * cols, MPI_INT, RGBImage1, 3 * localRows * cols, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Gather(localGray, localRows * cols, MPI_FLOAT, gray, localRows * cols, MPI_FLOAT, 0, MPI_COMM_WORLD);
    if (rank == 0)
    {
        // printf("Execution time: %.3f ms\n", (end - start) * 1000.0);
        printf("Execution time: %.3f ms\n", maxTime * 1000.0);
        saveRGB(rows, cols, RGBImage1, "original.ppm");
        saveGrayInt(rows, cols, image3, "brightness.pgm");
        saveGray(rows, cols, gray, "grayscale.pgm");
    }

    free(image1);
    free(image2);
    free(image3);
    free(RGBImage1);
    // free(RGBimage2);
    // free(RGBimage3);
    free(localImage1);
    free(localImage2);
    free(localImage3);
    free(RGBlocalImage1);
    free(gray);
    free(localGray);
    // free(RGBlocalImage2);
    // free(RGBlocalImage3);

    MPI_Finalize();
    return 0;
}