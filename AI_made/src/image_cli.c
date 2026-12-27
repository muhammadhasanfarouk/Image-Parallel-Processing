#include "image_io.h"
#include "image_processing.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>

static int parse_amount(const char *text, unsigned *amount)
{
    char *end = NULL;
    errno = 0;
    unsigned long value = strtoul(text, &end, 10);
    if (errno != 0 || text[0] == '\0' || *end != '\0' || value > 255) {
        return 0;
    }
    *amount = (unsigned)value;
    return 1;
}

int main(int argc, char **argv)
{
    if (argc < 4 || argc > 6) {
        fprintf(stderr, "Usage: %s input1.ppm input2.ppm output.pgm [rgb-increase] [gray-increase]\n",
                argv[0]);
        return 2;
    }
    unsigned rgb_increase = 20;
    unsigned gray_increase = 10;
    if ((argc >= 5 && !parse_amount(argv[4], &rgb_increase)) ||
        (argc >= 6 && !parse_amount(argv[5], &gray_increase))) {
        fprintf(stderr, "Brightness amounts must be integers from 0 to 255\n");
        return 2;
    }

    uint8_t *first = NULL;
    uint8_t *second = NULL;
    uint8_t *output = NULL;
    size_t width, height, second_width, second_height;
    if (!image_read_ppm(argv[1], &first, &width, &height) ||
        !image_read_ppm(argv[2], &second, &second_width, &second_height)) {
        fprintf(stderr, "Could not read both input files as 8-bit binary PPM (P6)\n");
        free(first);
        free(second);
        return 1;
    }
    if (width != second_width || height != second_height) {
        fprintf(stderr, "Input images must have identical dimensions\n");
        free(first);
        free(second);
        return 1;
    }
    output = malloc(width * height);
    if (output == NULL) {
        fprintf(stderr, "Could not allocate output image\n");
        free(first);
        free(second);
        return 1;
    }
    int status = image_process_pipeline(first, second, output, width, height,
                                        rgb_increase, gray_increase);
    if (status != IMAGE_OK) {
        fprintf(stderr, "Image pipeline failed (status %d)\n", status);
        free(first);
        free(second);
        free(output);
        return 1;
    }
    if (!image_write_pgm(argv[3], output, width, height)) {
        fprintf(stderr, "Could not write output file: %s\n", argv[3]);
        free(first);
        free(second);
        free(output);
        return 1;
    }
    free(first);
    free(second);
    free(output);
    return 0;
}
