
#ifndef IMAGE_UTILS_H
#define IMAGE_UTILS_H

#include "image_types.h"

#ifdef __cplusplus
extern "C" {
#endif

// 2D functions (CPU)
#ifndef __CUDACC__

void saveRGB(int rows, int cols, RGB (*image)[cols], const char *filename);
void saveGrayInt(int rows, int cols, int (*image)[cols], const char *filename);
void saveGray(int rows, int cols, float (*image)[cols], const char *filename);

int loadPGM(const char *filename, int rows, int cols, int (*image)[cols]);
int loadPPM(const char *filename, int rows, int cols, RGB (*image)[cols]);

#endif

// 1D functions (CUDA and CPU)
void saveRGB1D(int rows, int cols, RGB *image, const char *filename);
void saveGrayInt1D(int rows, int cols, int *image, const char *filename);
void saveGray1D(int rows, int cols, float *image, const char *filename);

int readPGMHeader(const char *filename, int *rows, int *cols);
int readPPMHeader(const char *filename, int *rows, int *cols);

#ifdef __cplusplus
}
#endif

#endif
