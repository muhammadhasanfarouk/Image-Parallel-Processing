# Image Processing: Sequential vs. MPI + OpenMP + CUDA

## Overview

This project explores parallel image processing using **MPI**, **OpenMP**, and **CUDA**, comparing their execution performance against a sequential implementation.

It also investigates how **loop traversal order** affects performance and memory access patterns, as well as how different CUDA memory mechanisms influence GPU kernel performance.

The project evaluates computation time and system CPU time. CUDA measurements additionally distinguish between GPU kernel execution time and total application runtime.

## Project Structure

```text
Image-Parallel-Processing/
├── image.c                  # Sequential implementation
├── image_parallel.c        # MPI + OpenMP implementation
├── image2.c                 # Sequential, reversed loop order
├── image_parallel2.c       # MPI + OpenMP, reversed loop order
├── image_parallel_cuda.cu  # CUDA Version 1
├── image_parallel_cuda2.cu # CUDA Version 2
├── image_utils.c            # Image processing utilities
├── image_utils.h
└── image_types.h            # RGB pixel structure
```

## Compilation

Compile the sequential implementation:

```bash
gcc -O3 -march=native -Wall -Wextra \
    image.c image_utils.c -o image
```

Compile the MPI + OpenMP implementation:

```bash
mpicc -O3 -march=native -Wall -Wextra -fopenmp \
    image_parallel.c image_utils.c -o image_parallel
```

Compile the reversed-loop implementations:

```bash
gcc -O3 -march=native -Wall -Wextra \
    image2.c image_utils.c -o image2

mpicc -O3 -march=native -Wall -Wextra -fopenmp \
    image_parallel2.c image_utils.c -o image_parallel2
```

Compile the CUDA implementations:

```bash
gcc -O3 -c image_utils.c -o image_utils.o

nvcc -O3 image_parallel_cuda.cu image_utils.o \
    -o image_parallel_cuda

nvcc -O3 image_parallel_cuda2.cu image_utils.o \
    -o image_parallel_cuda2
```

## Benchmarking Methodology

Each configuration was executed five times where possible.

Three different timing measurements are relevant:

### 1. Internal elapsed/execution time

**Sequential implementation**

Uses `clock_gettime(CLOCK_MONOTONIC)` to measure the elapsed time of the image-processing computation.

**MPI + OpenMP implementation**

Uses `MPI_Wtime()` to measure computation time on each MPI rank. The individual elapsed times are combined using `MPI_Reduce()` with `MPI_MAX`, selecting the maximum elapsed time across all ranks.

This represents the completion time of the slowest rank.

**CUDA implementations**

CUDA events measure the elapsed time of the GPU kernels. This does not represent complete application runtime, which also includes memory allocation, data transfers, texture creation, and other setup operations.

### 2. Linux `time` measurements

The external Linux `time` command provides three measurements:

- **real:** Wall-clock time from program start to completion.
- **user:** CPU time spent executing user-space code.
- **sys:** CPU time spent executing kernel code on behalf of the process.

For example:

```bash
time ./image
```

For MPI + OpenMP:

```bash
time env OMP_NUM_THREADS=4 mpirun -np 8 ./image_parallel
```

For CUDA:

```bash
time ./image_parallel_cuda
```

The `real` value measures the complete application runtime, whereas `user` and `sys` measure CPU time.

For MPI, CPU times can accumulate across processes. Therefore, `sys` is not the same as elapsed computation time and should not be used to calculate parallel speedup.

### 3. CUDA application runtime

The CUDA event timing interval measures GPU kernel execution. Linux `real` measures the complete application runtime, including CPU-side preparation, memory allocation, data transfers, and other overhead.

These measurements are presented separately and should not be directly compared as equivalent quantities.

---

## CPU and MPI + OpenMP Results

### Original loop order

The following measurements compare sequential execution against MPI + OpenMP using eight MPI processes and different OpenMP thread counts.

All values are in milliseconds.

| Image size | Configuration | Average (ms) | Median (ms) |
|---|---|---:|---:|
| 1K × 1K | Sequential | 13.620 | 13.674 |
| 1K × 1K | MPI 8 × 2 | 3.408 | 3.152 |
| 1K × 1K | MPI 8 × 4 | 2.427 | 2.432 |
| 1K × 1K | MPI 8 × 6 | 3.459 | 2.789 |
| 1K × 1K | MPI 8 × 8 | 3.384 | 3.225 |
| 1K × 1K | MPI 8 × 10 | 4.929 | 4.835 |
| 10K × 10K | Sequential | 619.632 | 475.168 |
| 10K × 10K | MPI 8 × 2 | 226.864 | 223.029 |
| 10K × 10K | MPI 8 × 4 | 204.698 | 202.526 |
| 10K × 10K | MPI 8 × 6 | 214.686 | 215.680 |
| 10K × 10K | MPI 8 × 8 | 216.079 | 217.939 |
| 10K × 10K | MPI 8 × 10 | 217.883 | 214.743 |
| 15K × 15K | Sequential | 1510.663 | 1445.371 |
| 15K × 15K | MPI 8 × 2 | 751.612 | 784.956 |
| 17K × 17K | Sequential | 2090.087 | 2241.016 |
| 17K × 17K | MPI 8 × 2 | 683.612 | 686.538 |
| 20K × 20K | Sequential | 1743.667 | 1742.417 |
| 20K × 20K | MPI 8 × 2 | 767.800 | 767.660 |
| 20K × 20K | MPI 8 × 4 | 770.819 | 769.175 |
| 20K × 20K | MPI 8 × 6 | 799.872 | 768.599 |
| 20K × 20K | MPI 8 × 8 | 769.780 | 770.003 |
| 20K × 20K | MPI 8 × 10 | 810.874 | 771.144 |

The first sequential run at 10K is an outlier, explaining the difference between the average and median.

The additional 15K and 17K measurements use five runs each. The MPI + OpenMP configuration was `OMP_NUM_THREADS=2` with eight MPI processes. The first MPI batch in the supplied log was run before recompilation and is assigned to 17K; the second batch followed recompilation of the source configured for 15K.

### Reversed loop order

The loop traversal order was reversed to investigate how memory access patterns affect performance.

| Image size | Configuration | Average (ms) | Median (ms) |
|---|---|---:|---:|
| 20K × 20K | Sequential | 3976.190 | 3983.262 |
| 20K × 20K | MPI 8 × 2 | 2178.742 | 2193.993 |
| 20K × 20K | MPI 8 × 4 | 2123.408 | 2136.186 |
| 20K × 20K | MPI 8 × 6 | 2022.512 | 2019.599 |
| 20K × 20K | MPI 8 × 8 | 2045.043 | 1995.982 |
| 20K × 20K | MPI 8 × 10 | 1956.354 | 1960.781 |

### Loop-order observations

For the 20K sequential implementation:

- Original loop order: approximately 1742 ms median.
- Reversed loop order: approximately 3983 ms median.

This illustrates the importance of memory access patterns. Accessing memory in an order that matches the underlying row-major layout generally improves spatial locality and cache utilization.

---

## CUDA Implementations

Two CUDA implementations were developed to investigate different GPU memory-access strategies.

### CUDA Version 1 — Baseline

Version 1 uses conventional global-memory accesses.

Its characteristics include:

- Input and output arrays allocated using `cudaMalloc`.
- Data transferred using `cudaMemcpy`.
- Kernel parameters used to pass values such as `alpha`.
- RGB-to-grayscale coefficients declared inside the kernel.
- Blur operations read neighboring pixels directly from global memory.
- No explicitly declared shared memory.
- No texture objects.
- No explicitly declared constant memory.

The implementation provides a baseline for evaluating the effect of additional CUDA memory mechanisms.

### CUDA Version 2 — Texture, Constant, and Shared Memory

Version 2 introduces texture memory, constant memory, and shared memory.

**Texture memory**

Texture objects are used for read-only input data in:

- Image blending.
- Brightness adjustment.
- RGB brightness adjustment.
- RGB-to-grayscale conversion.

The texture objects use point filtering and clamp addressing.

Texture memory provides a specialized read-only access path with texture caching. It is not a separate physical memory pool; the texture objects use CUDA arrays as their backing storage.

**Constant memory**

The RGB-to-grayscale coefficients and alpha value are stored in constant memory:

```cpp
__constant__ float M[3];
__constant__ float d_alpha;
```

**Shared memory**

Shared memory is used in the blur kernel:

```cpp
#define TILE_SIZE 16

__shared__ int tile[TILE_SIZE + 2][TILE_SIZE + 2];
```

Each block processes a 16 × 16 tile. The additional two rows and columns provide the halo required for the 3 × 3 blur neighborhood.

The tile therefore contains 18 × 18 = 324 integer elements.

Threads cooperatively load the tile and its halo into shared memory, synchronize using `__syncthreads()`, and then perform the blur using shared-memory accesses rather than repeatedly reading neighboring pixels from global memory.

**Important:** Shared memory is used only by the blur kernel. Texture memory and constant memory are used by the other relevant kernels.

---

## CUDA Kernel Execution Time

All timings below are GPU kernel execution times measured using CUDA events, in milliseconds.

### Version 1 — Baseline

#### 1K × 1K

| Run | Kernel time (ms) |
|---|---:|
| 1 | 16.4634 |
| 2 | 0.2913 |
| 3 | 0.2693 |
| 4 | 0.2313 |
| 5 | 0.2714 |
| **Average** | **3.5073** |
| **Median** | **0.2704** |

The first run is a significant outlier. The median is more representative of the repeated warm runs.

#### 10K × 10K

| Run | Kernel time (ms) |
|---|---:|
| 1 | 16.2839 |
| 2 | 16.4428 |
| 3 | 16.2419 |
| 4 | 16.2475 |
| 5 | 16.2555 |
| **Average** | **16.2943** |
| **Median** | **16.2555** |

#### 15K × 15K

| Run | Kernel time (ms) |
|---|---:|
| 1 | 36.4082 |
| 2 | 36.5227 |
| 3 | 36.5431 |
| 4 | 36.7385 |
| 5 | 36.4049 |
| **Average** | **36.5235** |
| **Median** | **36.5227** |

#### 17K × 17K

| Run | Kernel time (ms) |
|---|---:|
| 1 | 46.7346 |
| 2 | 46.7457 |
| 3 | 46.9194 |
| 4 | 46.7432 |
| 5 | 46.8061 |
| **Average** | **46.7898** |
| **Median** | **46.7457** |

#### 20K × 20K

The reported kernel execution time was `0.0000 ms` across completed runs, despite application runtimes of approximately 67–77 seconds.

These kernel measurements are invalid and must not be interpreted as zero execution time.

The application runtime records are included in the CUDA application timing section below.

---

### Version 2 — Texture, Constant, and Shared Memory

#### 1K × 1K

| Run | Kernel time (ms) |
|---|---:|
| 1 | 0.2160 |
| 2 | 0.2173 |
| 3 | 0.2123 |
| 4 | 0.2117 |
| 5 | 0.2193 |
| **Average** | **0.2153** |
| **Median** | **0.2160** |

#### 10K × 10K

| Run | Kernel time (ms) |
|---|---:|
| 1 | 18.4984 |
| 2 | 18.4823 |
| 3 | 18.5004 |
| 4 | 18.5005 |
| 5 | 18.5009 |
| **Average** | **18.4965** |
| **Median** | **18.4984** |

#### 15K × 15K

| Run | Kernel time (ms) |
|---|---:|
| 1 | 41.5697 |
| 2 | 41.5699 |
| 3 | 41.5319 |
| 4 | 41.5324 |
| 5 | 41.5114 |
| **Average** | **41.5431** |
| **Median** | **41.5324** |

#### 17K × 17K

| Run | Kernel time (ms) |
|---|---:|
| 1 | 31.5277 |
| 2 | 31.1714 |
| 3 | 31.5426 |
| 4 | 31.5389 |
| 5 | 31.5327 |
| **Average** | **31.4627** |
| **Median** | **31.5327** |

#### 20K × 20K

| Run | Kernel time (ms) |
|---|---:|
| 1 | 43.1734 |
| 2 | 43.2069 |
| 3 | 43.1732 |
| 4 | 43.1754 |
| 5 | 43.4661 |
| **Average** | **43.2390** |
| **Median** | **43.1754** |

---

## Version 1 vs. Version 2 — Kernel Performance Comparison

The speedup ratio is:

`Speedup = Version 1 median / Version 2 median`

The percentage difference is:

`Percentage difference = ((Version 1 time - Version 2 time) / Version 1 time) × 100`

Interpretation:

- A speedup greater than 1 means Version 2 is faster.
- A speedup below 1 means Version 2 is slower.
- A positive percentage means Version 2 is faster.
- A negative percentage means Version 2 is slower.

| Image size | Version 1 median (ms) | Version 2 median (ms) | Speedup (V1 / V2) | Difference |
|---|---:|---:|---:|---:|
| 1K × 1K | 0.2704 | 0.2160 | 1.252× | **20.1% faster** |
| 10K × 10K | 16.2555 | 18.4984 | 0.879× | **13.8% slower** |
| 15K × 15K | 36.5227 | 41.5324 | 0.879× | **13.7% slower** |
| 17K × 17K | 46.7457 | 31.5327 | 1.482× | **32.5% faster** |
| 20K × 20K | Invalid timing | 43.1754 | — | Cannot compare |

### Performance observations

- At 1K × 1K, Version 2 is approximately 20.1% faster.
- At 10K × 10K, Version 2 is approximately 13.8% slower.
- At 15K × 15K, Version 2 is approximately 13.7% slower.
- At 17K × 17K, Version 2 is approximately 32.5% faster.
- At 20K × 20K, Version 1's event timing is invalid, so no reliable speedup can be calculated.

These results show that Version 2 does not consistently outperform Version 1. The effect of the memory optimizations depends on image size and workload.

Shared memory is only used in the blur kernel, while texture memory is used for read-only input access in the other relevant kernels. Therefore, the overall results reflect the combined behavior of multiple kernels rather than the performance of one memory mechanism alone.

---

## CUDA Application Runtime and System CPU Time

The following tables contain the external Linux `time` measurements for each CUDA run.

All values are in seconds.

- `real`: complete application wall-clock runtime.
- `user`: accumulated user-space CPU time.
- `sys`: accumulated system CPU time.

### Version 1 — Baseline

#### 1K × 1K

| Run | real (s) | user (s) | sys (s) |
|---|---:|---:|---:|
| 1 | 2.858 | 0.099 | 2.417 |
| 2 | 0.489 | 0.112 | 0.262 |
| 3 | 0.494 | 0.095 | 0.254 |
| 4 | 0.465 | 0.106 | 0.250 |
| 5 | 0.475 | 0.090 | 0.261 |

#### 10K × 10K

| Run | real (s) | user (s) | sys (s) |
|---|---:|---:|---:|
| 1 | 15.775 | 8.458 | 6.875 |
| 2 | 14.490 | 8.854 | 5.409 |
| 3 | 14.624 | 8.933 | 5.449 |
| 4 | 15.811 | 9.574 | 5.930 |
| 5 | 15.356 | 9.249 | 5.835 |

#### 15K × 15K

| Run | real (s) | user (s) | sys (s) |
|---|---:|---:|---:|
| 1 | 32.053 | 18.587 | 12.848 |
| 2 | 34.066 | 18.733 | 13.506 |
| 3 | 31.327 | 18.940 | 11.985 |
| 4 | 32.900 | 19.859 | 12.445 |
| 5 | 34.915 | 19.161 | 13.874 |

#### 17K × 17K

| Run | real (s) | user (s) | sys (s) |
|---|---:|---:|---:|
| 1 | 47.424 | 26.840 | 18.254 |
| 2 | 47.789 | 26.732 | 18.770 |
| 3 | 45.988 | 27.111 | 17.104 |
| 4 | 51.117 | 28.969 | 19.648 |
| 5 | 49.348 | 29.301 | 18.233 |

#### 20K × 20K

| Run | real (s) | user (s) | sys (s) |
|---|---:|---:|---:|
| 1 | 67.341 | 41.256 | 22.601 |
| 2 | 70.616 | 42.502 | 24.946 |
| 3 | 71.704 | 43.657 | 25.422 |
| 4 | 77.311 | 46.769 | 26.977 |
| 5 | 76.807 | 46.044 | 27.107 |

The 20K application runs completed, but the corresponding CUDA event measurements were reported as `0.0000 ms`. These event timings are invalid and are not used in the kernel comparison.

### Version 2 — Texture, Constant, and Shared Memory

#### 1K × 1K

| Run | real (s) | user (s) | sys (s) |
|---|---:|---:|---:|
| 1 | 3.428 | 0.095 | 2.922 |
| 2 | 0.467 | 0.088 | 0.247 |
| 3 | 0.436 | 0.089 | 0.248 |
| 4 | 0.456 | 0.095 | 0.249 |
| 5 | 0.443 | 0.090 | 0.256 |

#### 10K × 10K

| Run | real (s) | user (s) | sys (s) |
|---|---:|---:|---:|
| 1 | 14.073 | 7.740 | 6.185 |
| 2 | 12.236 | 7.392 | 4.557 |
| 3 | 12.534 | 7.644 | 4.648 |
| 4 | 12.442 | 7.720 | 4.561 |
| 5 | 12.465 | 7.741 | 4.605 |

#### 15K × 15K

| Run | real (s) | user (s) | sys (s) |
|---|---:|---:|---:|
| 1 | 28.837 | 16.822 | 11.411 |
| 2 | 27.237 | 16.555 | 10.157 |
| 3 | 27.067 | 16.655 | 10.029 |
| 4 | 27.137 | 16.783 | 10.020 |
| 5 | 27.168 | 16.777 | 10.094 |

#### 17K × 17K

| Run | real (s) | user (s) | sys (s) |
|---|---:|---:|---:|
| 1 | 35.270 | 20.764 | 14.071 |
| 2 | 33.756 | 20.866 | 12.475 |
| 3 | 34.529 | 21.255 | 12.817 |
| 4 | 33.914 | 21.107 | 12.549 |
| 5 | 33.964 | 21.201 | 12.521 |

#### 20K × 20K

| Run | real (s) | user (s) | sys (s) |
|---|---:|---:|---:|
| 1 | 48.004 | 28.690 | 18.847 |
| 2 | 48.191 | 28.873 | 18.999 |
| 3 | 46.788 | 28.904 | 17.544 |
| 4 | 46.805 | 29.047 | 17.407 |
| 5 | 46.703 | 29.180 | 17.346 |

### Application runtime observations

The application runtime includes more than kernel execution. It also includes host-side work, memory allocation, and memory transfers.

The `sys` values show that a substantial portion of CPU time is spent in system calls and kernel-side operations during these runs. However, `sys` time is not GPU execution time and should not be interpreted as such.

The first 1K run in each version is substantially slower than subsequent runs. This is consistent with initialization and first-run overhead, so warm runs should be considered separately when evaluating application runtime.

---

## CPU, MPI, and CUDA Comparison

The CPU/MPI and CUDA measurements use different timing mechanisms and should be compared carefully.

- Sequential CPU time measures the elapsed time of the computation.
- MPI + OpenMP time measures the maximum elapsed time across MPI ranks.
- CUDA event time measures GPU kernel execution.
- Linux `real` time measures the entire application runtime.
- Linux `user` and `sys` measure CPU time, not GPU execution time.

For a fair end-to-end comparison, use application wall-clock runtime for all implementations, with the same input data and equivalent processing operations.

CUDA event measurements are useful for studying GPU kernel performance independently of host-side overhead.

### All implementation types

| Implementation | Source file | Parallel model | Loop order | Memory/features | Benchmark status |
|---|---|---|---|---|---|
| Sequential | `image.c` | Single CPU thread | Row-major / original | Host memory | 1K, 10K, 15K, 17K, 20K benchmarked |
| Sequential reversed loop | `image2.c` | Single CPU thread | Column outer / reversed | Host memory | 20K benchmarked |
| MPI + OpenMP | `image_parallel.c` | 8 MPI processes × 2–10 OpenMP threads | Row-major / original | MPI row distribution; OpenMP in processing loops | 1K, 10K, 15K, 17K, 20K benchmarked |
| MPI + OpenMP reversed loop | `image_parallel2.c` | 8 MPI processes × 2–10 OpenMP threads | Column outer / reversed | MPI row distribution; OpenMP in processing loops | 20K benchmarked |
| CUDA baseline (Version 1) | `image_parallel_cuda.cu` | CUDA threads/blocks | 1D or 2D device indexing | Global memory; `cudaMalloc`; `cudaMemcpy` | 1K, 10K, 15K, 17K benchmarked; 20K kernel timing invalid |
| CUDA optimized (Version 2) | `image_parallel_cuda2.cu` | CUDA threads/blocks | 2D `16 × 16` tile | Texture, constant, and shared memory | 1K, 10K, 15K, 17K, 20K benchmarked |

### Timing comparison across implementations

The tables below compare the recorded median values rather than first-run outliers. Timing is reported using its original unit and measurement type:

- **Sequential and MPI:** computation elapsed time
- **CUDA kernel:** GPU kernel execution time
- **CUDA application:** complete Linux `real` wall-clock time

| Image size | Sequential median (ms) | MPI + OpenMP median (ms) | CUDA V1 kernel median (ms) | CUDA V2 kernel median (ms) |
|---|---:|---:|---:|---:|
| 1K × 1K | 13.674 | 2.432 (8 processes × 4 threads) | 0.2704 | 0.2160 |
| 10K × 10K | 475.168 | 202.526 (8 processes × 4 threads) | 16.2555 | 18.4984 |
| 15K × 15K | 1445.371 | 784.956 (8 processes × 2 threads) | 36.5227 | 41.5324 |
| 17K × 17K | 2241.016 | 686.538 (8 processes × 2 threads) | 46.7457 | 31.5327 |
| 20K × 20K | 1742.417 | 767.660 (8 processes × 2 threads) | Invalid | 43.1754 |

### CPU speedup comparison

Speedup is calculated against the slowest implementation in each measured CPU group:

`Speedup = reference median / implementation median`

| Image size | Sequential original median (ms) | MPI + OpenMP original median (ms) | Fastest CPU implementation | Speedup over sequential original |
|---|---:|---:|---|---:|
| 1K × 1K | 13.674 | 2.432 (8 × 4) | MPI + OpenMP original | **5.62×** |
| 10K × 10K | 475.168 | 202.526 (8 × 4) | MPI + OpenMP original | **2.35×** |
| 15K × 15K | 1445.371 | 784.956 (8 × 2) | MPI + OpenMP original | **1.84×** |
| 17K × 17K | 2241.016 | 686.538 (8 × 2) | MPI + OpenMP original | **3.26×** |
| 20K × 20K | 1742.417 | 767.660 (8 × 2) | MPI + OpenMP original | **2.27×** |

The speedups above compare CPU computation times only. At 15K, MPI + OpenMP is **1.84× faster** than sequential; at 17K, it is **3.26× faster**. The reversed 20K MPI result is **2.04× faster than sequential reversed** (`3983.262 / 1956.354`), while the reversed loop is slower than the original loop for both sequential and MPI + OpenMP execution.

### CUDA versus sequential and MPI + OpenMP

These ratios compare CUDA **kernel execution medians** with CPU **computation medians**. They are useful for comparing the measured computation intervals, but they are not complete end-to-end application speedups. CUDA event timing covers GPU kernel execution, whereas CPU/MPI timing covers the computation interval measured by those implementations. Use the separate Linux `real` comparison below for complete application runtime.

| Image size | Sequential original median (ms) | MPI + OpenMP original median (ms) | CUDA V1 kernel median (ms) | CUDA V1 speedup vs sequential / MPI | CUDA V2 kernel median (ms) | CUDA V2 speedup vs sequential / MPI |
|---|---:|---:|---:|---:|---:|---:|
| 1K × 1K | 13.674 | 2.432 (8 × 4) | 0.2704 | **50.57× / 8.99×** | 0.2160 | **63.31× / 11.26×** |
| 10K × 10K | 475.168 | 202.526 (8 × 4) | 16.2555 | **29.23× / 12.46×** | 18.4984 | **25.69× / 10.95×** |
| 15K × 15K | 1445.371 | 784.956 (8 × 2) | 36.5227 | **39.57× / 21.49×** | 41.5324 | **34.80× / 18.90×** |
| 17K × 17K | 2241.016 | 686.538 (8 × 2) | 46.7457 | **47.94× / 14.69×** | 31.5327 | **71.07× / 21.77×** |
| 20K × 20K | 1742.417 | 767.660 (8 × 2) | Invalid | - | 43.1754 | **40.35× / 17.78×** |

For the reversed-loop CPU implementations at 20K × 20K, CUDA V2 kernel speedup is **92.26×** against sequential reversed (`3983.262 / 43.1754`) and **45.31×** against MPI + OpenMP reversed (`1956.354 / 43.1754`).

For application wall-clock comparison, Linux `real` values are useful because they include the complete CUDA program. The warm-run median excludes the first 1K initialization run.

| Image size | CUDA V1 application median (`real`) | CUDA V2 application median (`real`) | Relative application runtime |
|---|---:|---:|---|
| 1K × 1K | 0.482 s (warm runs) | 0.4495 s (warm runs) | V2 is approximately 6.7% faster |
| 10K × 10K | 15.356 s | 12.465 s | V2 is approximately 18.8% faster |
| 15K × 15K | 32.900 s | 27.168 s | V2 is approximately 17.4% faster |
| 17K × 17K | 47.789 s | 33.964 s | V2 is approximately 28.9% faster |
| 20K × 20K | 71.704 s | 46.805 s | V2 is approximately 34.7% faster |

The sequential and MPI + OpenMP `real` medians from the new 15K/17K benchmark runs are included below. These are full process wall-clock measurements and include MPI startup/teardown for MPI runs.

| Image size | Sequential `real` median | MPI + OpenMP `real` median (8 × 2) | CUDA V1 `real` median | CUDA V2 `real` median |
|---|---:|---:|---:|---:|
| 15K × 15K | 24.532 s | 36.883 s | 32.900 s | 27.168 s |
| 17K × 17K | 31.252 s | 35.690 s | 47.789 s | 33.964 s |

For 15K, CUDA V1 and V2 application runtimes are approximately **1.34×** and **1.11×** the sequential runtime, respectively; both are faster than the MPI application runtime (approximately **1.08×** and **1.36×** speedups over MPI). For 17K, CUDA V1 is slower than both CPU implementations, while CUDA V2 is approximately **1.05× faster** than MPI but remains slightly slower than sequential. This is why kernel-only speedup ratios must not be presented as end-to-end application speedups.

The cross-timing comparison shows that the fastest measured CPU configuration varies with image size. CUDA kernel timings are much shorter than the CPU computation intervals, but application-level comparisons are more nuanced because GPU setup and transfers add substantial overhead. CUDA kernel events should not be directly compared with complete application runtime.

### 20K × 20K benchmark summary

This table summarizes representative 20K × 20K medians already reported in this README. CUDA kernel time and application wall-clock time are different measurements and must not be merged into one speedup calculation.

| Implementation | Computation/kernel median | Application runtime median | Notes |
|---|---:|---:|---|
| Sequential, original loop | 1742.417 ms | Not reported | Monotonic-clock elapsed computation |
| Sequential, reversed loop | 3983.262 ms | Not reported | Reversed traversal reduces spatial locality |
| MPI + OpenMP, original loop | 767.660 ms (8 × 2) | Not reported | Fastest original-loop configuration reported |
| MPI + OpenMP, reversed loop | 1960.781 ms (8 × 10) | Not reported | Fastest reversed-loop configuration reported |
| CUDA Version 1 | Invalid (`0.0000 ms`) | 71.704 s (`real`) | Application completed, but kernel-event timing is invalid |
| CUDA Version 2 | 43.1754 ms | 46.805 s (`real`) | Texture, constant, and shared-memory version |

The 20K results show the strongest sequential CPU improvement for the original MPI + OpenMP loop layout: the representative MPI median of 767.660 ms is approximately 2.27× faster than the 1742.417 ms sequential median. CUDA Version 2 completed with a 46.805 s median application runtime, while the CUDA Version 1 20K kernel-event result remains unusable.

---

## System Specifications

| Component | Specification |
|---|---|
| CPU | AMD Ryzen 9 5900HX |
| CPU cores / threads | 8 cores / 16 threads |
| System RAM | 62 GiB |
| Swap | 8 GiB zram |
| GPU | NVIDIA GeForce RTX 3080 Laptop GPU |
| GPU memory | 16 GiB |
| Operating system | Fedora Linux 44 |
| Compiler | GCC 16.2.1 |
| MPI | Open MPI 5.0.9 |

## CPU Performance — Sysbench

The CPU was also evaluated using Sysbench to get a general indication of CPU performance.

| Configuration | Events per second |
|---|---:|
| 1 thread | 4,811.27 |
| 16 threads | 39,069.51 |

The multi-threaded result demonstrates the additional throughput available when using the CPU's hardware threads. Sysbench is a general CPU benchmark and does not directly predict image-processing performance.

---

## Benchmark Commands

### Sequential

```bash
for i in {1..5}; do
    echo "Sequential Run $i"
    time ./image
done
```

### MPI + OpenMP

```bash
for threads in 2 4 6 8 10; do
    echo "OMP_NUM_THREADS=$threads"

    for i in {1..5}; do
        time env OMP_NUM_THREADS=$threads \
            mpirun -np 8 ./image_parallel
    done
done
```

### CUDA

Version 1:

```bash
for i in {1..5}; do
    echo "CUDA Version 1 Run $i"
    time ./image_parallel_cuda
done
```

Version 2:

```bash
for i in {1..5}; do
    echo "CUDA Version 2 Run $i"
    time ./image_parallel_cuda2
done
```

## Hardware Inspection and CPU Affinity

Useful commands for inspecting the system:

```bash
lscpu
free -h
nvidia-smi
nvidia-smi -q
```

To inspect CPU affinity:

```bash
taskset -cp $$
```

To run a process with a selected CPU affinity:

```bash
taskset -c 0-7 ./image
```

For MPI + OpenMP, CPU affinity and process binding can influence performance. Ensure the binding configuration is consistent when comparing runs.

## Important CUDA Measurement Considerations

The GPU has 16 GiB of VRAM. Large image sizes require substantial memory.

For a 20K × 20K image:

- Pixel count: 400,000,000.
- An integer array using 4 bytes per pixel requires approximately 1.6 GB.
- A floating-point array using 4 bytes per pixel also requires approximately 1.6 GB.
- An RGB structure containing three 32-bit integers requires 4.8 GB.

Multiple input, output, and intermediate arrays can therefore consume substantial GPU memory. CUDA arrays backing texture objects also consume device memory.

For reliable large-image measurements, CUDA API calls and kernel launches should be checked for errors. In particular:

- Check every `cudaMalloc` and `cudaMallocArray`.
- Check every memory transfer.
- Check kernel launch errors using `cudaGetLastError()`.
- Check execution errors using `cudaDeviceSynchronize()`.
- Check available memory using `cudaMemGetInfo()`.

A successful application message alone does not guarantee that every CUDA allocation, transfer, and kernel completed successfully if errors are not explicitly checked.

The `0.0000 ms` Version 1 results at 20K must not be interpreted as actual zero-time execution.

## Future Experiments

Potential extensions include:

- Testing different CUDA block dimensions.
- Comparing different shared-memory tile sizes.
- Measuring each CUDA kernel independently.
- Separating memory-transfer time from kernel execution time.
- Comparing texture reads against ordinary global-memory reads.
- Evaluating the effect of cache behavior and memory coalescing.
- Testing pinned host memory and asynchronous transfers.
- Using CUDA profiling tools to inspect memory throughput and occupancy.
- Repeating large-image benchmarks after validating all CUDA API calls and allocations.
- Comparing end-to-end runtime across sequential, MPI + OpenMP, and CUDA implementations.

## Conclusion

This project demonstrates how parallelism and memory-access patterns affect image-processing performance across CPU and GPU architectures.

MPI + OpenMP provides a substantial improvement over sequential CPU execution for larger images. CUDA offers another approach by offloading computation to the GPU, but its performance depends on memory access patterns, data transfers, and kernel design.

The two CUDA implementations demonstrate that adding texture, constant, and shared memory does not automatically improve every workload. Version 2 is faster for some image sizes and slower for others, making repeated measurements and workload-specific analysis important.

The most useful distinction throughout the project is between **computation time**, **GPU kernel execution time**, **complete application wall-clock time (`real`)**, and **CPU time (`user` and `sys`)**. Keeping these measurements separate makes the performance comparisons more meaningful.