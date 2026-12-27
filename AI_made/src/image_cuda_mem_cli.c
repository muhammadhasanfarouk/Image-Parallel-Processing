#include "image_cuda_mem.h"
#include "image_io.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int parse_amount(const char *text, unsigned *amount)
{
    char *end = NULL;
    errno = 0;
    unsigned long value = strtoul(text, &end, 10);
    if (errno != 0 || text[0] == '\0' || *end != '\0' || value > 255) return 0;
    *amount = (unsigned)value;
    return 1;
}

int main(int argc, char **argv)
{
    if (argc < 5 || argc > 8) {
        fprintf(stderr, "Usage: %s pageable|pinned|managed input1.ppm input2.ppm output.pgm [rgb-increase] [gray-increase]\n",
                argv[0]);
        return 2;
    }
    image_cuda_memory_type memory_type;
    if (strcmp(argv[1], "pageable") == 0) memory_type = IMAGE_CUDA_PAGEABLE;
    else if (strcmp(argv[1], "pinned") == 0) memory_type = IMAGE_CUDA_PINNED;
    else if (strcmp(argv[1], "managed") == 0) memory_type = IMAGE_CUDA_MANAGED;
    else {
        fprintf(stderr, "Memory type must be pageable, pinned, or managed\n");
        return 2;
    }
    unsigned rgb_increase = 20, gray_increase = 10;
    if ((argc >= 6 && !parse_amount(argv[5], &rgb_increase)) ||
        (argc >= 7 && !parse_amount(argv[6], &gray_increase))) {
        fprintf(stderr, "Brightness amounts must be integers from 0 to 255\n");
        return 2;
    }
    uint8_t *first = NULL, *second = NULL, *output = NULL;
    size_t width, height, second_width, second_height;
    if (!image_read_ppm(argv[2], &first, &width, &height) ||
        !image_read_ppm(argv[3], &second, &second_width, &second_height) ||
        width != second_width || height != second_height) {
        fprintf(stderr, "Could not read matching 8-bit binary PPM inputs\n");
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
    int status = image_process_pipeline_mem(first, second, output, width, height,
                                            rgb_increase, gray_increase, memory_type);
    int ok = status == IMAGE_OK;
    if (!ok) fprintf(stderr, "CUDA image pipeline failed (status %d)\n", status);
    if (ok && !image_write_pgm(argv[4], output, width, height)) {
        fprintf(stderr, "Could not write output file: %s\n", argv[4]);
        ok = 0;
    }
    free(first);
    free(second);
    free(output);
    return ok ? 0 : 1;
}
