
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

#include "image_utils.h"

/* =========================
   Helper functions
   ========================= */

static int readToken(FILE *file, char *buffer, int maxLength)
{
    int c;
    int i = 0;

    do
    {
        c = fgetc(file);

        if (c == '#')
        {
            while (c != '\n' && c != EOF)
                c = fgetc(file);
        }
    }
    while (isspace(c));

    if (c == EOF)
        return 0;

    while (c != EOF && !isspace(c) && c != '#')
    {
        if (i < maxLength - 1)
            buffer[i++] = (char)c;

        c = fgetc(file);
    }

    buffer[i] = '\0';

    if (c == '#')
    {
        while (c != '\n' && c != EOF)
            c = fgetc(file);
    }
    else if (c == '\r')
    {
        int next = fgetc(file);

        if (next != '\n' && next != EOF)
            ungetc(next, file);
    }

    return 1;
}

static int readPNMHeader(
    const char *filename,
    int *rows,
    int *cols,
    int expectedType)
{
    FILE *file = fopen(filename, "rb");

    if (!file)
        return 0;

    char token[64];
    int width, height, maxValue;

    if (!readToken(file, token, sizeof(token)))
        goto error;

    if (expectedType == 5 && strcmp(token, "P5") != 0)
        goto error;

    if (expectedType == 6 && strcmp(token, "P6") != 0)
        goto error;

    if (!readToken(file, token, sizeof(token)))
        goto error;

    width = atoi(token);

    if (!readToken(file, token, sizeof(token)))
        goto error;

    height = atoi(token);

    if (!readToken(file, token, sizeof(token)))
        goto error;

    maxValue = atoi(token);

    if (width <= 0 || height <= 0 || maxValue <= 0 || maxValue > 255)
        goto error;

    *cols = width;
    *rows = height;

    fclose(file);
    return 1;

error:
    fclose(file);
    return 0;
}

static unsigned char clampPixel(int value)
{
    if (value < 0)
        value = 0;

    if (value > 255)
        value = 255;

    return (unsigned char)value;
}

/* =========================
   Header reading
   ========================= */

int readPGMHeader(const char *filename, int *rows, int *cols)
{
    return readPNMHeader(filename, rows, cols, 5);
}

int readPPMHeader(const char *filename, int *rows, int *cols)
{
    return readPNMHeader(filename, rows, cols, 6);
}

/* =========================
   Loading 2D images (CPU)
   ========================= */

#ifndef __CUDACC__

int loadPGM(
    const char *filename,
    int rows,
    int cols,
    int (*image)[cols])
{
    FILE *file = fopen(filename, "rb");

    if (!file)
        return 0;

    char token[64];

    if (!readToken(file, token, sizeof(token)) ||
        strcmp(token, "P5") != 0)
    {
        fclose(file);
        return 0;
    }

    if (!readToken(file, token, sizeof(token)))
    {
        fclose(file);
        return 0;
    }

    int width = atoi(token);

    if (!readToken(file, token, sizeof(token)))
    {
        fclose(file);
        return 0;
    }

    int height = atoi(token);

    if (!readToken(file, token, sizeof(token)))
    {
        fclose(file);
        return 0;
    }

    int maxValue = atoi(token);

    if (width != cols || height != rows || maxValue <= 0 || maxValue > 255)
    {
        fclose(file);
        return 0;
    }

    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            int pixel = fgetc(file);

            if (pixel == EOF)
            {
                fclose(file);
                return 0;
            }

            image[i][j] = pixel;
        }
    }

    fclose(file);
    return 1;
}

int loadPPM(
    const char *filename,
    int rows,
    int cols,
    RGB (*image)[cols])
{
    FILE *file = fopen(filename, "rb");

    if (!file)
        return 0;

    char token[64];

    if (!readToken(file, token, sizeof(token)) ||
        strcmp(token, "P6") != 0)
    {
        fclose(file);
        return 0;
    }

    if (!readToken(file, token, sizeof(token)))
    {
        fclose(file);
        return 0;
    }

    int width = atoi(token);

    if (!readToken(file, token, sizeof(token)))
    {
        fclose(file);
        return 0;
    }

    int height = atoi(token);

    if (!readToken(file, token, sizeof(token)))
    {
        fclose(file);
        return 0;
    }

    int maxValue = atoi(token);

    if (width != cols || height != rows || maxValue <= 0 || maxValue > 255)
    {
        fclose(file);
        return 0;
    }

    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            int r = fgetc(file);
            int g = fgetc(file);
            int b = fgetc(file);

            if (r == EOF || g == EOF || b == EOF)
            {
                fclose(file);
                return 0;
            }

            image[i][j].r = r;
            image[i][j].g = g;
            image[i][j].b = b;
        }
    }

    fclose(file);
    return 1;
}

/* =========================
   Saving 2D images (CPU)
   ========================= */

void saveRGB(
    int rows,
    int cols,
    RGB (*image)[cols],
    const char *filename)
{
    FILE *file = fopen(filename, "wb");

    if (!file)
        return;

    fprintf(file, "P6\n%d %d\n255\n", cols, rows);

    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            unsigned char pixel[3] = {
                clampPixel(image[i][j].r),
                clampPixel(image[i][j].g),
                clampPixel(image[i][j].b)
            };

            fwrite(pixel, 1, 3, file);
        }
    }

    fclose(file);
}

void saveGrayInt(
    int rows,
    int cols,
    int (*image)[cols],
    const char *filename)
{
    FILE *file = fopen(filename, "wb");

    if (!file)
        return;

    fprintf(file, "P5\n%d %d\n255\n", cols, rows);

    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            unsigned char pixel = clampPixel(image[i][j]);
            fwrite(&pixel, 1, 1, file);
        }
    }

    fclose(file);
}

void saveGray(
    int rows,
    int cols,
    float (*image)[cols],
    const char *filename)
{
    FILE *file = fopen(filename, "wb");

    if (!file)
        return;

    fprintf(file, "P5\n%d %d\n255\n", cols, rows);

    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            float value = image[i][j];

            if (value < 0.0f)
                value = 0.0f;

            if (value > 255.0f)
                value = 255.0f;

            unsigned char pixel = (unsigned char)(value + 0.5f);
            fwrite(&pixel, 1, 1, file);
        }
    }

    fclose(file);
}

#endif

/* =========================
   Saving 1D images (CUDA)
   ========================= */

void saveRGB1D(
    int rows,
    int cols,
    RGB *image,
    const char *filename)
{
    FILE *file = fopen(filename, "wb");

    if (!file)
        return;

    fprintf(file, "P6\n%d %d\n255\n", cols, rows);

    for (int i = 0; i < rows * cols; i++)
    {
        unsigned char pixel[3] = {
            clampPixel(image[i].r),
            clampPixel(image[i].g),
            clampPixel(image[i].b)
        };

        fwrite(pixel, 1, 3, file);
    }

    fclose(file);
}

void saveGrayInt1D(
    int rows,
    int cols,
    int *image,
    const char *filename)
{
    FILE *file = fopen(filename, "wb");

    if (!file)
        return;

    fprintf(file, "P5\n%d %d\n255\n", cols, rows);

    for (int i = 0; i < rows * cols; i++)
    {
        unsigned char pixel = clampPixel(image[i]);
        fwrite(&pixel, 1, 1, file);
    }

    fclose(file);
}

void saveGray1D(
    int rows,
    int cols,
    float *image,
    const char *filename)
{
    FILE *file = fopen(filename, "wb");

    if (!file)
        return;

    fprintf(file, "P5\n%d %d\n255\n", cols, rows);

    for (int i = 0; i < rows * cols; i++)
    {
        float value = image[i];

        if (value < 0.0f)
            value = 0.0f;

        if (value > 255.0f)
            value = 255.0f;

        unsigned char pixel = (unsigned char)(value + 0.5f);
        fwrite(&pixel, 1, 1, file);
    }

    fclose(file);
}
