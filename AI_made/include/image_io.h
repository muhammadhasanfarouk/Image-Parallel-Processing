#ifndef IMAGE_IO_H
#define IMAGE_IO_H

#include <stddef.h>
#include <stdint.h>

int image_read_ppm(const char *path, uint8_t **rgb, size_t *width, size_t *height);
int image_write_pgm(const char *path, const uint8_t *gray,
                    size_t width, size_t height);

#endif
