#include "image_io.h"
#include "image_processing.h"

#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int parse_amount(const char *text, unsigned *amount)
{
    char *end = NULL;
    unsigned long value = strtoul(text, &end, 10);
    if (text[0] == '\0' || *end != '\0' || value > 255) {
        return 0;
    }
    *amount = (unsigned)value;
    return 1;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, processes;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);

    int exit_code = 0;
    uint8_t *first = NULL, *second = NULL, *output = NULL;
    uint8_t *gray_first = NULL, *gray_second = NULL, *combined = NULL;
    size_t width = 0, height = 0, second_width = 0, second_height = 0;
    unsigned rgb_increase = 20, gray_increase = 10;
    int valid = argc >= 4 && argc <= 6;
    if (valid && argc >= 5) {
        valid = parse_amount(argv[4], &rgb_increase);
    }
    if (valid && argc >= 6) {
        valid = parse_amount(argv[5], &gray_increase);
    }
    if (rank == 0 && !valid) {
        fprintf(stderr, "Usage: %s input1.ppm input2.ppm output.pgm [rgb-increase] [gray-increase]\n",
                argv[0]);
    }
    int root_ok = valid;
    if (rank == 0 && root_ok) {
        root_ok = image_read_ppm(argv[1], &first, &width, &height) &&
                  image_read_ppm(argv[2], &second, &second_width, &second_height) &&
                  width == second_width && height == second_height;
        if (!root_ok) {
            fprintf(stderr, "Could not read matching 8-bit binary PPM inputs\n");
        }
    }
    MPI_Bcast(&root_ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!root_ok) {
        exit_code = 2;
        goto cleanup;
    }

    unsigned long long dimensions[2] = {(unsigned long long)width,
                                         (unsigned long long)height};
    MPI_Bcast(dimensions, 2, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    width = (size_t)dimensions[0];
    height = (size_t)dimensions[1];
    if (width > SIZE_MAX / height || width * height > SIZE_MAX / 3 ||
        width * height > (size_t)2147483647 / 3) {
        if (rank == 0) {
            fprintf(stderr, "Image is too large for this MPI implementation\n");
        }
        exit_code = 1;
        goto cleanup;
    }
    const size_t pixels = width * height;
    const int rgb_bytes = (int)(pixels * 3);
    const int gray_bytes = (int)pixels;
    if (rank != 0) {
        first = malloc((size_t)rgb_bytes);
        second = malloc((size_t)rgb_bytes);
    }
    gray_first = malloc(pixels);
    gray_second = malloc(pixels);
    combined = malloc(pixels);
    output = rank == 0 ? malloc(pixels) : NULL;
    int allocations_ok = first != NULL && second != NULL &&
                         gray_first != NULL && gray_second != NULL &&
                         combined != NULL && (rank != 0 || output != NULL);
    int all_allocations_ok = 0;
    MPI_Allreduce(&allocations_ok, &all_allocations_ok, 1, MPI_INT, MPI_MIN,
                  MPI_COMM_WORLD);
    if (!all_allocations_ok) {
        if (rank == 0) {
            fprintf(stderr, "Could not allocate image buffers\n");
        }
        exit_code = 1;
        goto cleanup;
    }
    MPI_Bcast(first, rgb_bytes, MPI_BYTE, 0, MPI_COMM_WORLD);
    MPI_Bcast(second, rgb_bytes, MPI_BYTE, 0, MPI_COMM_WORLD);

    int *counts = malloc((size_t)processes * sizeof(*counts));
    int *displacements = malloc((size_t)processes * sizeof(*displacements));
    allocations_ok = counts != NULL && displacements != NULL;
    MPI_Allreduce(&allocations_ok, &all_allocations_ok, 1, MPI_INT, MPI_MIN,
                  MPI_COMM_WORLD);
    if (!all_allocations_ok) {
        fprintf(stderr, "Rank %d could not allocate MPI partition metadata\n", rank);
        free(counts);
        free(displacements);
        exit_code = 1;
        goto cleanup;
    }
    for (int process = 0; process < processes; ++process) {
        size_t start = pixels * (size_t)process / (size_t)processes;
        size_t end = pixels * (size_t)(process + 1) / (size_t)processes;
        counts[process] = (int)(end - start);
        displacements[process] = (int)start;
    }
    size_t start = pixels * (size_t)rank / (size_t)processes;
    size_t end = pixels * (size_t)(rank + 1) / (size_t)processes;
    for (size_t i = start; i < end; ++i) {
        for (size_t channel = 0; channel < 3; ++channel) {
            unsigned a = (unsigned)first[3 * i + channel] + rgb_increase;
            unsigned b = (unsigned)second[3 * i + channel] + rgb_increase;
            first[3 * i + channel] = (uint8_t)(a > 255 ? 255 : a);
            second[3 * i + channel] = (uint8_t)(b > 255 ? 255 : b);
        }
        unsigned ar = first[3 * i], ag = first[3 * i + 1], ab = first[3 * i + 2];
        unsigned br = second[3 * i], bg = second[3 * i + 1], bb = second[3 * i + 2];
        gray_first[i] = (uint8_t)((77 * ar + 150 * ag + 29 * ab + 128) >> 8);
        gray_second[i] = (uint8_t)((77 * br + 150 * bg + 29 * bb + 128) >> 8);
    }
    MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_BYTE, gray_first, counts, displacements,
                   MPI_BYTE, MPI_COMM_WORLD);
    MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_BYTE, gray_second, counts, displacements,
                   MPI_BYTE, MPI_COMM_WORLD);

    for (size_t i = start; i < end; ++i) {
        unsigned blended = ((unsigned)gray_first[i] + gray_second[i] + 1) / 2;
        blended += gray_increase;
        combined[i] = (uint8_t)(blended > 255 ? 255 : blended);
    }
    MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_BYTE, combined, counts, displacements,
                   MPI_BYTE, MPI_COMM_WORLD);

    uint8_t *local_output = malloc((end - start) ? (end - start) : 1);
    allocations_ok = local_output != NULL;
    MPI_Allreduce(&allocations_ok, &all_allocations_ok, 1, MPI_INT, MPI_MIN,
                  MPI_COMM_WORLD);
    if (!all_allocations_ok) {
        fprintf(stderr, "Could not allocate blur output on all MPI ranks\n");
        free(local_output);
        free(counts);
        free(displacements);
        exit_code = 1;
        goto cleanup;
    }
    for (size_t i = start; i < end; ++i) {
        size_t x = i % width, y = i / width;
        size_t x0 = x == 0 ? 0 : x - 1, x1 = x + 1 < width ? x + 1 : width - 1;
        size_t y0 = y == 0 ? 0 : y - 1, y1 = y + 1 < height ? y + 1 : height - 1;
        unsigned sum = 0, samples = 0;
        for (size_t ky = y0; ky <= y1; ++ky) {
            for (size_t kx = x0; kx <= x1; ++kx) {
                sum += combined[ky * width + kx];
                ++samples;
            }
        }
        local_output[i - start] = (uint8_t)((sum + samples / 2) / samples);
    }
    MPI_Gatherv(local_output, (int)(end - start), MPI_BYTE, output, counts,
                displacements, MPI_BYTE, 0, MPI_COMM_WORLD);
    free(local_output);
    free(counts);
    free(displacements);

    if (rank == 0 && !image_write_pgm(argv[3], output, width, height)) {
        fprintf(stderr, "Could not write output file: %s\n", argv[3]);
        exit_code = 1;
    }
    MPI_Bcast(&exit_code, 1, MPI_INT, 0, MPI_COMM_WORLD);

cleanup:
    free(first);
    free(second);
    free(output);
    free(gray_first);
    free(gray_second);
    free(combined);
    MPI_Finalize();
    return exit_code;
}
