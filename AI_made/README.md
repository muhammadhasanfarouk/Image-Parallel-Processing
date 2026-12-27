# C image-processing pipeline

This project implements the same image pipeline in sequential C, OpenMP, MPI,
CUDA, and a CUDA memory-type variant. It also exposes the sequential (or CUDA)
C shared library to CPU PyTorch tensors through `ctypes`.

## Pipeline

1. Saturating brightness increase on every RGB channel of each color input.
2. Convert both RGB images to grayscale with integer BT.601-style luminance
   weights (`77/256`, `150/256`, `29/256`).
3. Blend the grayscale inputs equally, rounding to the nearest integer.
4. Apply a saturating grayscale brightness increase.
5. Apply a 3x3 box blur. At image edges, average only the in-bounds pixels.

Both inputs must be same-sized 8-bit binary PPM (`P6`) files. Output is an
8-bit binary grayscale PGM (`P5`). Brightness amounts are integer additions
from 0 to 255; defaults are 20 for RGB and 10 for grayscale.
The C API also exposes `image_increase_rgb`, `image_increase_gray`,
`image_rgb_to_gray`, `image_blend_gray`, and `image_blur_gray` as standalone
operations.

## Build

```sh
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
```

OpenMP and MPI targets are included when their compilers/libraries are found.
CUDA targets are included when `nvcc` is available. Disable optional backends
with `-DIMAGE_BUILD_OPENMP=OFF`, `-DIMAGE_BUILD_MPI=OFF`, or
`-DIMAGE_BUILD_CUDA=OFF`.

## Run

```sh
build/image-seq first.ppm second.ppm output.pgm [rgb-increase] [gray-increase]
build/image-openmp first.ppm second.ppm output.pgm
mpirun -np 4 build/image-mpi first.ppm second.ppm output.pgm
build/image-cuda first.ppm second.ppm output.pgm
build/image-cuda-mem pinned first.ppm second.ppm output.pgm
```

The CUDA memory-type executable accepts `pageable`, `pinned`, or `managed`.
`pageable` transfers ordinary host buffers to device allocations; `pinned`
stages through pinned host buffers; `managed` uses CUDA unified/managed
allocations. The regular CUDA target uses device allocations with pageable
host inputs.

## Use from PyTorch

Build the sequential library with CMake, then:

```python
import torch
from image_pipeline import process_pipeline

first = torch.randint(0, 256, (480, 640, 3), dtype=torch.uint8)
second = torch.randint(0, 256, (480, 640, 3), dtype=torch.uint8)
gray = process_pipeline(first, second)
```

Set `PYTHONPATH=python`. By default, the wrapper loads
`build/libimage_processing.so`. Set `IMAGE_PROCESSING_LIBRARY` to load a
different compatible library, such as `build/libimage_processing_cuda.so`.
Inputs to this `ctypes` wrapper must be CPU tensors; CUDA tensors are not
implicitly copied to host.
