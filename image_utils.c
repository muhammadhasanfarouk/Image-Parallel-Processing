
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include "image_utils.h"

/* Read one PNM header token, skipping whitespace and comments. */
static int readToken(FILE *file, char *token, int maxLength)
{
    int ch;
    int i = 0;

    while ((ch = fgetc(file)) != EOF)
    {
        if (isspace((unsigned char)ch))
            continue;

        if (ch == '#')
        {
            while ((ch = fgetc(file)) != EOF && ch != '\n')
                ;
            continue;
        }

        break;
    }

    if (ch == EOF)
        return 0;

    do
    {
        if (i < maxLength - 1)
            token[i++] = (char)ch;

        ch = fgetc(file);

    } while (ch != EOF && !isspace((unsigned char)ch));

    /* Treat CRLF as one header line ending. */
    if (ch == '\r')
    {
        int next = fgetc(file);

        if (next != '\n' && next != EOF)
            ungetc(next, file);
    }

    token[i] = '\0';
    return 1;
}

static int readPNMHeader(FILE *file, const char *format,
                         int *rows, int *cols)
{
    char token[64];

    if (!readToken(file, token, sizeof(token)) ||
        strcmp(token, format) != 0)
        return 0;

    if (!readToken(file, token, sizeof(token)))
        return 0;

    *cols = atoi(token);

    if (!readToken(file, token, sizeof(token)))
        return 0;

    *rows = atoi(token);

    if (!readToken(file, token, sizeof(token)))
        return 0;

    int maxValue = atoi(token);

    return *rows > 0 && *cols > 0 && maxValue == 255;
}

/* Read PGM image header. */
int readPGMHeader(const char *filename, int *rows, int *cols)
{
    FILE *file = fopen(filename, "rb");

    if (!file)
        return 0;

    int result = readPNMHeader(file, "P5", rows, cols);

    fclose(file);
    return result;
}

/* Read PPM image header. */
int readPPMHeader(const char *filename, int *rows, int *cols)
{
    FILE *file = fopen(filename, "rb");

    if (!file)
        return 0;

    int result = readPNMHeader(file, "P6", rows, cols);

    fclose(file);
    return result;
}

/* Load grayscale PGM image. */
int loadPGM(const char *filename, int rows, int cols,
            int (*image)[cols])
{
    FILE *file = fopen(filename, "rb");

    if (!file)
        return 0;

    int fileRows, fileCols;

    if (!readPNMHeader(file, "P5", &fileRows, &fileCols) ||
        fileRows != rows || fileCols != cols)
    {
        fclose(file);
        return 0;
    }

    unsigned char *buffer = malloc((size_t)cols);

    if (!buffer)
    {
        fclose(file);
        return 0;
    }

    for (int i = 0; i < rows; i++)
    {
        if (fread(buffer, 1, (size_t)cols, file) != (size_t)cols)
        {
            free(buffer);
            fclose(file);
            return 0;
        }

        for (int j = 0; j < cols; j++)
            image[i][j] = buffer[j];
    }

    free(buffer);
    fclose(file);
    return 1;
}

/* Load RGB PPM image. */
int loadPPM(const char *filename, int rows, int cols,
            RGB (*image)[cols])
{
    FILE *file = fopen(filename, "rb");

    if (!file)
        return 0;

    int fileRows, fileCols;

    if (!readPNMHeader(file, "P6", &fileRows, &fileCols) ||
        fileRows != rows || fileCols != cols)
    {
        fclose(file);
        return 0;
    }

    unsigned char *buffer = malloc(3 * (size_t)cols);

    if (!buffer)
    {
        fclose(file);
        return 0;
    }

    for (int i = 0; i < rows; i++)
    {
        if (fread(buffer, 3, (size_t)cols, file) != (size_t)cols)
        {
            free(buffer);
            fclose(file);
            return 0;
        }

        for (int j = 0; j < cols; j++)
        {
            image[i][j].r = buffer[3 * j];
            image[i][j].g = buffer[3 * j + 1];
            image[i][j].b = buffer[3 * j + 2];
        }
    }

    free(buffer);
    fclose(file);
    return 1;
}

/* Clamp an integer pixel value to the valid 8-bit range. */
static unsigned char clampPixel(int value)
{
    if (value < 0)
        return 0;

    if (value > 255)
        return 255;

    return (unsigned char)value;
}

/* Save RGB image as binary PPM (P6). */
void saveRGB(int rows, int cols, RGB (*image)[cols],
             const char *filename)
{
    FILE *file = fopen(filename, "wb");

    if (!file)
    {
        perror(filename);
        return;
    }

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

/* Save integer grayscale image as binary PGM (P5). */
void saveGrayInt(int rows, int cols, int (*image)[cols],
                 const char *filename)
{
    FILE *file = fopen(filename, "wb");

    if (!file)
    {
        perror(filename);
        return;
    }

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

/* Save floating-point grayscale image as binary PGM (P5). */
void saveGray(int rows, int cols, float (*image)[cols],
              const char *filename)
{
    FILE *file = fopen(filename, "wb");

    if (!file)
    {
        perror(filename);
        return;
    }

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


/* Save RGB image as binary PPM (P6) - 1D array. */
void saveRGB(int rows, int cols, RGB *image, const char *filename)
{
    FILE *file = fopen(filename, "wb");

    if (!file)
    {
        perror(filename);
        return;
    }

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

/* Save integer grayscale image as binary PGM (P5) - 1D array. */
void saveGrayInt(int rows, int cols, int *image, const char *filename)
{
    FILE *file = fopen(filename, "wb");

    if (!file)
    {
        perror(filename);
        return;
    }

    fprintf(file, "P5\n%d %d\n255\n", cols, rows);

    for (int i = 0; i < rows * cols; i++)
    {
        unsigned char pixel = clampPixel(image[i]);
        fwrite(&pixel, 1, 1, file);
    }

    fclose(file);
}

/* Save floating-point grayscale image as binary PGM (P5) - 1D array. */
void saveGray(int rows, int cols, float *image, const char *filename)
{
    FILE *file = fopen(filename, "wb");

    if (!file)
    {
        perror(filename);
        return;
    }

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
