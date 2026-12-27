#include <stdint.h>
#include <math.h>
#include <omp.h>
#include "image_types.h"

void increaseBrightnes(int rows, int cols, uint8_t (*image)[cols], int amount)
{
#pragma omp parallel for schedule(static)
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            image[i][j] = (image[i][j] + amount > 255)
                ? 255
                : image[i][j] + amount;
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
            image[i][j].r = (image[i][j].r + amount > 255)
                ? 255 : image[i][j].r + amount;
            image[i][j].g = (image[i][j].g + amount > 255)
                ? 255 : image[i][j].g + amount;
            image[i][j].b = (image[i][j].b + amount > 255)
                ? 255 : image[i][j].b + amount;
        }
    }
}

void blend(int rows, int cols, uint8_t (*image1)[cols],
           uint8_t (*image2)[cols], float alpha)
{
#pragma omp parallel for schedule(static)
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            image1[i][j] = (int)roundf(
                alpha * image1[i][j] +
                (1.0f - alpha) * image2[i][j]
            );
        }
    }
}

void RGBtoGrey(int rows, int cols, RGB (*image)[cols],
               uint8_t (*gray)[cols])
{
    const float M[3] = {0.299f, 0.587f, 0.114f};

#pragma omp parallel for schedule(static)
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            gray[i][j] = (int)roundf(
                M[0] * image[i][j].r +
                M[1] * image[i][j].g +
                M[2] * image[i][j].b
            );
        }
    }
}

void blur(int rows, int cols, const uint8_t (*input)[cols],
          uint8_t (*output)[cols])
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
