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
├── image_parallel_cuda3.cu # CUDA Version 3, fused global-memory pipeline
├── image_utils.c            # Image processing utilities
├── image_utils.h
└── image_types.h            # RGB pixel structure
```

Generated images are saved under `images/`; the directory is created as needed and ignored by Git. Input images remain in the working directory.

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

nvcc -O3 image_parallel_cuda3.cu image_utils.o \
    -o image_parallel_cuda3
```

CUDA Version 3 uses global-memory buffers for intermediate images and keeps each processing stage in a separate kernel, without rebuilding texture arrays. It reuses one host grayscale scratch buffer when saving results.

## Benchmarking Methodology

The benchmark tables combine all records in the two latest non-empty result files: `benchmark/results/20261213_225248/benchmark_runs.csv` and `benchmark/results/20261214_154216/benchmark_runs.csv`. Matching records are pooled by application, image size, and configuration. Unless noted otherwise, values are medians of successful measured runs; zero CUDA event times are excluded as invalid.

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

## Direct Comparison: Mine vs. AI-made

A fair direct CPU benchmark was run against the separate `AI_made/` implementation. Neither implementation was changed for the benchmark. All buffers were allocated before timing, and both implementations used the same pipeline order:

1. RGB brightness increase
2. RGB-to-grayscale conversion
3. Grayscale brightness increase
4. Blend the grayscale source with the converted image
5. Blended grayscale brightness increase
6. 3x3 box blur

The timer was started immediately before stage 1 and stopped immediately after stage 6 for both implementations. Internal allocation and copy operations were excluded from both measurements. The OpenMP comparison used 16 threads. Each size ran one warm-up call followed by seven measured calls; the table reports the median measured pipeline time. Platform: AMD Ryzen 9 5900HX (16 logical CPUs), Linux, GCC with `-O3`.

| Image size | Mine sequential | AI-made sequential | Mine vs. AI sequential | Mine OpenMP (16 threads) | AI-made OpenMP (16 threads) | Mine vs. AI OpenMP |
|---|---:|---:|---:|---:|---:|---:|
| 1K x 1K | 8.679 ms | 7.739 ms | AI 1.12x faster | 1.662 ms | 2.613 ms | Mine 1.57x faster |
| 5K x 5K | 213.861 ms | 194.999 ms | AI 1.10x faster | 42.048 ms | 45.199 ms | Mine 1.07x faster |
| 10K x 10K | 840.001 ms | 782.092 ms | AI 1.07x faster | 152.347 ms | 173.516 ms | Mine 1.14x faster |
| 20K x 20K | 3382.859 ms | 3158.032 ms | AI 1.07x faster | 616.798 ms | 672.543 ms | Mine 1.09x faster |

This is a computation-and-pipeline benchmark, not an application-file-I/O benchmark.

### Why mine is the project implementation

Mine is the original/reference implementation for this project. Its pipeline is the implementation that is validated against the project’s existing RGB layout and data types, and it preserves the original equations used in the repository: floating-point BT.601-style grayscale coefficients (`0.299`, `0.587`, `0.114`) and floating-point alpha blending followed by rounding. The AI-made implementation is an equivalent design variant, but it replaces those equations with integer BT.601 coefficients (`77/256`, `150/256`, `29/256`) and integer blending/rounding. Those variants can produce different pixels at rounding boundaries, so they are semantically related implementations rather than guaranteed byte-for-byte identical implementations.

The benchmark therefore measures **performance only**; it does not redefine which implementation is correct. The reference mine implementation is correct for this repository because it follows the original pipeline and data representation. The AI-made integer implementation is valid if integer BT.601 coefficients and integer rounding are intended, but that is a changed numerical specification rather than a change to mine.

In the sequential results, AI-made is 7–12% faster because integer arithmetic avoids floating-point conversion and blending operations. In the OpenMP results, mine is faster at every tested size because its established parallel loops scale well for this workload; mine also has the largest margin at 1K (1.57x). OpenMP behavior remains workload- and overhead-dependent, and an isolated 1K timing should not be interpreted as a general guarantee.

---

## CPU and MPI + OpenMP Results

### Original loop order

The MPI configuration shown for each size is the fastest tested configuration by median internal computation time. MPI process/thread counts are written as `processes × threads`. All values are milliseconds.

| Image size | Sequential median | Fastest MPI + OpenMP configuration | MPI median | Speedup over sequential |
|---|---:|---|---:|---:|
| 1K × 1K | 11.622 | 8 × 2 | 2.111 | **5.51×** |
| 5K × 5K | 296.400 | 1 × 16 | 63.091 | **4.70×** |
| 10K × 10K | 1172.865 | 2 × 6 | 262.620 | **4.47×** |
| 15K × 15K | 2613.998 | 8 × 2 | 566.749 | **4.61×** |
| 17K × 17K | 3370.898 | 4 × 4 | 720.954 | **4.68×** |
| 20K × 20K | 4642.523 | 4 × 4 | 998.007 | **4.65×** |

Speedup is `sequential median / MPI median`. The best MPI configuration varies with image size; the fastest result is selected from the tested process/thread combinations rather than assuming one configuration is best for every workload.

### Reversed loop order

| Image size | Sequential median | Fastest MPI + OpenMP configuration | MPI median | Speedup over sequential |
|---|---:|---|---:|---:|
| 1K × 1K | 17.052 | 8 × 2 | 2.974 | **5.73×** |
| 5K × 5K | 699.706 | 8 × 2 | 106.673 | **6.56×** |
| 10K × 10K | 3005.327 | 8 × 1 | 422.026 | **7.12×** |
| 15K × 15K | 7814.324 | 8 × 2 | 1171.568 | **6.67×** |
| 17K × 17K | 10316.098 | 8 × 1 | 1559.557 | **6.61×** |
| 20K × 20K | 15113.904 | 8 × 1 | 2254.910 | **6.70×** |

### Loop-order observations

The reversed sequential loop was slower than the original-order loop at every tested size. Its median took **1.47×**, **2.36×**, **2.56×**, **2.99×**, **3.06×**, and **3.26×** as long for 1K, 5K, 10K, 15K, 17K, and 20K respectively. This is consistent with the effect of memory traversal order on row-major data locality.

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

__shared__ uint8_t tile[TILE_SIZE + 2][TILE_SIZE + 2];
```

Each block processes a 16 × 16 tile. The additional two rows and columns provide the halo required for the 3 × 3 blur neighborhood.

The tile therefore contains 18 × 18 = 324 one-byte grayscale pixels.

Threads cooperatively load the tile and its halo into shared memory, synchronize using `__syncthreads()`, and then perform the blur using shared-memory accesses rather than repeatedly reading neighboring pixels from global memory.

**Important:** Shared memory is used only by the blur kernel. Texture memory and constant memory are used by the other relevant kernels.

---

## CUDA Kernel Execution Time

CUDA event timings in milliseconds, summarized as the median of valid measurements:

| Image size | Version 1 — Baseline | Version 2 — Texture, Constant, Shared |
|---|---:|---:|
| 1K × 1K | 0.281 | 24.561 |
| 5K × 5K | 4.696 | 601.151 |
| 10K × 10K | 18.209 | 2393.156 |
| 15K × 15K | 40.908 | 10588.108 |
| 17K × 17K | 52.530 | 13539.329 |
| 20K × 20K | 72.559 | 18729.152 |

Version 1 has twenty valid measurements through 17K and ten at 20K. Version 2 has twenty valid measurements through 10K, ten at 15K–20K, and zero CUDA event results in the earlier records at 15K and 17K; those zeros are excluded from the medians.

---

## Version 1 vs. Version 2 — Kernel Performance Comparison

The ratio is `Version 1 median / Version 2 median`. A value above 1 means Version 2 is faster; below 1 means it is slower.

| Image size | Version 1 median (ms) | Version 2 median (ms) | V1 / V2 ratio | Result |
|---|---:|---:|---:|---:|
| 1K × 1K | 0.281 | 24.561 | 0.0114× | Version 2 is 87.53× slower |
| 5K × 5K | 4.696 | 601.151 | 0.0078× | Version 2 is 128.01× slower |
| 10K × 10K | 18.209 | 2393.156 | 0.0076× | Version 2 is 131.42× slower |
| 15K × 15K | 40.908 | 10588.108 | 0.0039× | Version 2 is 258.83× slower |
| 17K × 17K | 52.530 | 13539.329 | 0.0039× | Version 2 is 257.75× slower |
| 20K × 20K | 72.559 | 18729.152 | 0.0039× | Version 2 is 258.12× slower |

### Performance observations

- Version 1 is faster at every size where both CUDA versions have valid timings.
- Zero CUDA event values in the earlier records are excluded; the later 15K and 17K measurements provide valid comparisons.

These results reflect the combined workload, not an isolated comparison of texture, constant, or shared memory. Shared memory is only used in the blur kernel.

---

## Application Wall-Clock Runtime

The external Linux `time` command measures complete process runtime, including startup, allocation, transfers, and computation. The table reports median `real` wall-clock seconds; these are end-to-end times, not GPU kernel timings.

| Image size | Sequential | Best internal-time MPI configuration | CUDA Version 1 | CUDA Version 2 |
|---|---:|---:|---:|---:|
| 1K × 1K | 0.070 | 1.840 (8 × 2) | 0.330 | 0.340 |
| 5K × 5K | 1.790 | 3.630 (1 × 16) | 2.120 | 2.465 |
| 10K × 10K | 7.145 | 9.455 (2 × 6) | 7.785 | 8.985 |
| 15K × 15K | 15.635 | 23.430 (8 × 2) | 16.835 | 20.715 |
| 17K × 17K | 19.995 | 26.470 (4 × 4) | 21.485 | 26.515 |
| 20K × 20K | 27.865 | 35.380 (4 × 4) | 29.830 | 36.535 |

For these end-to-end measurements, the CUDA speedup relative to sequential is `sequential real / CUDA real`. The resulting ratios for Version 1 are **0.21×, 0.84×, 0.92×, 0.93×, 0.93×, and 0.93×** across the listed sizes; for Version 2 they are **0.21×, 0.73×, 0.80×, 0.75×, 0.75×, and 0.76×**. A ratio below 1 means the CUDA application took longer than the sequential application. These whole-program results differ from the kernel-only comparison because of host-side setup and data-transfer overhead.

---

## CPU, MPI, and CUDA Comparison

Internal timing and wall-clock timing answer different questions. CPU sequential and MPI values below are measured computation times; CUDA values are event timings. The CUDA-to-CPU ratios therefore compare measured computation intervals, not complete application speedups.

### Computation-time speedups

| Image size | Sequential (ms) | Fastest MPI + OpenMP (ms/configuration) | MPI speedup vs sequential | CUDA V1 (ms) | V1 speedup vs sequential / MPI | CUDA V2 (ms) | V2 speedup vs sequential / MPI |
|---|---:|---|---:|---:|---:|---:|---:|
| 1K × 1K | 11.622 | 2.111 (8 × 2) | **5.51×** | 0.281 | **41.42× / 7.52×** | 24.561 | **0.47× / 0.09×** |
| 5K × 5K | 296.400 | 63.091 (1 × 16) | **4.70×** | 4.696 | **63.11× / 13.43×** | 601.151 | **0.49× / 0.10×** |
| 10K × 10K | 1172.865 | 262.620 (2 × 6) | **4.47×** | 18.209 | **64.41× / 14.42×** | 2393.156 | **0.49× / 0.11×** |
| 15K × 15K | 2613.998 | 566.749 (8 × 2) | **4.61×** | 40.908 | **63.90× / 13.85×** | 10588.108 | **0.25× / 0.05×** |
| 17K × 17K | 3370.898 | 720.954 (4 × 4) | **4.68×** | 52.530 | **64.17× / 13.72×** | 13539.329 | **0.25× / 0.05×** |
| 20K × 20K | 4642.523 | 998.007 (4 × 4) | **4.65×** | 72.559 | **63.98× / 13.75×** | 18729.152 | **0.25× / 0.05×** |

Speedup is `reference computation median / implementation computation median`; values greater than 1 indicate a shorter measured interval. The CUDA speedups are kernel-only ratios and must not be presented as end-to-end application speedups.

### End-to-end application runtime

Linux `real` includes the full process runtime, including startup and data transfers. The CUDA speedup columns use `sequential real / CUDA real`; a value below 1 means CUDA took longer end to end.

| Image size | Sequential real (s) | MPI real (s) | CUDA V1 real (s) | V1 speedup vs sequential | CUDA V2 real (s) | V2 speedup vs sequential |
|---|---:|---:|---:|---:|---:|---:|
| 1K × 1K | 0.070 | 1.840 | 0.330 | 0.21× | 0.340 | 0.21× |
| 5K × 5K | 1.790 | 3.630 | 2.120 | 0.84× | 2.465 | 0.73× |
| 10K × 10K | 7.145 | 9.455 | 7.785 | 0.92× | 8.985 | 0.80× |
| 15K × 15K | 15.635 | 23.430 | 16.835 | 0.93× | 20.715 | 0.75× |
| 17K × 17K | 19.995 | 26.470 | 21.485 | 0.93× | 26.515 | 0.75× |
| 20K × 20K | 27.865 | 35.380 | 29.830 | 0.93× | 36.535 | 0.76× |

The MPI wall-clock column uses the configuration with the fastest internal median for each image size and includes MPI process startup/teardown. On these end-to-end measurements, sequential completes first at each size; the shorter CUDA kernel intervals do not translate into a faster complete application.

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

Run one unrecorded warm-up before collecting the ten measured repetitions shown below.

### Sequential

```bash
for i in {1..10}; do
    echo "Sequential Run $i"
    time ./image
done
```

### MPI + OpenMP

```bash
for processes in 1 2 4 8; do
    thread_counts="1 2 4 6 8 10"
    if [ "$processes" -eq 1 ]; then
        thread_counts="$thread_counts 16"
    fi

    for threads in $thread_counts; do
        echo "MPI processes=$processes, OMP_NUM_THREADS=$threads"

        for i in {1..10}; do
            time env OMP_NUM_THREADS=$threads \
                mpirun -np "$processes" ./image_parallel
        done
    done
done
```

### CUDA

Version 1:

```bash
for i in {1..10}; do
    echo "CUDA Version 1 Run $i"
    time ./image_parallel_cuda
done
```

Version 2:

```bash
for i in {1..10}; do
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
- A grayscale array using 1 byte per pixel requires approximately 400 MB.
- A floating-point array using 4 bytes per pixel also requires approximately 1.6 GB.
- An RGB structure containing three 1-byte channels requires approximately 1.2 GB.

Multiple input, output, and intermediate arrays can therefore consume substantial GPU memory. CUDA arrays backing texture objects also consume device memory.

For reliable large-image measurements, CUDA API calls and kernel launches should be checked for errors. In particular:

- Check every `cudaMalloc` and `cudaMallocArray`.
- Check every memory transfer.
- Check kernel launch errors using `cudaGetLastError()`.
- Check execution errors using `cudaDeviceSynchronize()`.
- Check available memory using `cudaMemGetInfo()`.

A successful application message alone does not guarantee that every CUDA allocation, transfer, and kernel completed successfully if errors are not explicitly checked.

Some Version 2 runs in the earlier result file reported `0.000 ms` at 15K and 17K. Those individual zero readings are excluded; valid nonzero timings from the combined dataset are included in the tables.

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

The benchmark shows that adding texture, constant, and shared memory did not improve this workload: Version 1 had shorter kernel and end-to-end times at every tested size. At 15K and 17K, zero readings from the earlier result file were excluded while valid nonzero timings from the combined data were retained.

The most useful distinction throughout the project is between **computation time**, **GPU kernel execution time**, **complete application wall-clock time (`real`)**, and **CPU time (`user` and `sys`)**. Keeping these measurements separate makes the performance comparisons more meaningful.