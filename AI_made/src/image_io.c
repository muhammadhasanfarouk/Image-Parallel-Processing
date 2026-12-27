#include "image_io.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int read_token(FILE *file, char *buffer, size_t capacity)
{
    int ch;
    do {
        ch = fgetc(file);
        if (ch == '#') {
            while (ch != '\n' && ch != EOF) {
                ch = fgetc(file);
            }
        }
    } while (ch != EOF && isspace((unsigned char)ch));

    if (ch == EOF) {
        return 0;
    }
    size_t length = 0;
    do {
        if (length + 1 >= capacity) {
            return 0;
        }
        buffer[length++] = (char)ch;
        ch = fgetc(file);
    } while (ch != EOF && !isspace((unsigned char)ch) && ch != '#');
    buffer[length] = '\0';
    if (ch == '#') {
        while (ch != '\n' && ch != EOF) {
            ch = fgetc(file);
        }
    } else if (ch == '\r') {
        int next = fgetc(file);
        if (next != '\n' && next != EOF) {
            ungetc(next, file);
        }
    }
    return 1;
}

static int parse_size_token(FILE *file, size_t *value)
{
    char token[64];
    char *end = NULL;
    if (!read_token(file, token, sizeof(token))) {
        return 0;
    }
    unsigned long long parsed = strtoull(token, &end, 10);
    if (*token == '\0' || *end != '\0' || parsed == 0 ||
        parsed > (unsigned long long)SIZE_MAX) {
        return 0;
    }
    *value = (size_t)parsed;
    return 1;
}

int image_read_ppm(const char *path, uint8_t **rgb, size_t *width, size_t *height)
{
    if (path == NULL || rgb == NULL || width == NULL || height == NULL) {
        return 0;
    }
    *rgb = NULL;
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        return 0;
    }
    char magic[8];
    size_t w, h;
    int ok = read_token(file, magic, sizeof(magic)) &&
             strcmp(magic, "P6") == 0 &&
             parse_size_token(file, &w) &&
             parse_size_token(file, &h);
    char max_token[64];
    char *end = NULL;
    if (ok) {
        ok = read_token(file, max_token, sizeof(max_token));
        if (ok) {
            unsigned long max_value = strtoul(max_token, &end, 10);
            ok = *max_token != '\0' && *end == '\0' && max_value == 255;
        }
    }
    if (ok && (w > SIZE_MAX / h || w * h > SIZE_MAX / 3)) {
        ok = 0;
    }
    uint8_t *data = NULL;
    if (ok) {
        data = malloc(w * h * 3);
        ok = data != NULL && fread(data, 1, w * h * 3, file) == w * h * 3;
    }
    if (fclose(file) != 0) {
        ok = 0;
    }
    if (!ok) {
        free(data);
        return 0;
    }
    *rgb = data;
    *width = w;
    *height = h;
    return 1;
}

int image_write_pgm(const char *path, const uint8_t *gray,
                    size_t width, size_t height)
{
    if (path == NULL || gray == NULL || width == 0 || height == 0 ||
        width > SIZE_MAX / height) {
        return 0;
    }
    FILE *file = fopen(path, "wb");
    if (file == NULL) {
        return 0;
    }
    int ok = fprintf(file, "P5\n%zu %zu\n255\n", width, height) > 0 &&
             fwrite(gray, 1, width * height, file) == width * height;
    if (fclose(file) != 0) {
        ok = 0;
    }
    return ok;
}
