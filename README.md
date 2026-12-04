# Image Processing: Sequential vs. MPI + OpenMP

## Overview

This project explores parallel image processing using **MPI** and **OpenMP**, comparing execution performance against a sequential implementation.

It also investigates how **loop traversal order** affects performance and memory access patterns.

The project evaluates both the actual image-processing computation and the system CPU time consumed during complete program execution.

## Project Structure

```text
Image-Parallel-Processing/
├── image.c                 # Sequential implementation
├── image_parallel.c       # MPI + OpenMP implementation
├── image2.c                # Sequential, reversed loop order
├── image_parallel2.c      # MPI + OpenMP, reversed loop order
├── image_utils.c           # Image processing utilities
├── image_utils.h
└── image_types.h           # RGB pixel structure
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

## Benchmarking Methodology

Each configuration was executed five times. Two different timing measurements were collected to evaluate computational performance and system resource consumption.

### 1. Internal elapsed/execution time

These measurements evaluate the actual image-processing computation.

**Sequential implementation**

The sequential program uses `clock_gettime(CLOCK_MONOTONIC)` to measure the elapsed time of the image-processing computation.

**MPI + OpenMP implementation**

The parallel program uses `MPI_Wtime()` to measure the computation time on each MPI rank. The individual elapsed times are combined using `MPI_Reduce()` with `MPI_MAX`, selecting the maximum elapsed time across all ranks.

This represents the completion time of the slowest rank and accounts for differences in how long individual ranks take to finish their assigned work.

All benchmark execution-time tables, averages, medians, and speedup calculations use these internal measurements.

### 2. System CPU time (`sys`)

The external Linux `time` command was also used to collect system CPU time.

The `sys` metric represents the accumulated CPU time spent executing kernel code during program execution.

For example:

```bash
time ./image
```

And for MPI + OpenMP:

```bash
time env OMP_NUM_THREADS=4 mpirun -np 8 ./image_parallel
```

Only the `sys` metric is included in the system timing results below.

Unlike internal elapsed/execution time, `sys` measures system CPU time rather than the wall-clock duration of the image-processing computation. For MPI executions, it can accumulate across processes.

**Important:** System CPU time is presented separately and is not used to calculate the image-processing speedup.

### Repeated measurements

Each configuration was executed five times.

For internal execution time, both average and median values are reported, with the median used as the primary comparison metric because it is less sensitive to occasional outliers.

For system CPU time, all five individual measurements are reported.

### MPI and OpenMP configuration

The parallel implementation uses 8 MPI processes with different OpenMP thread counts.

- **MPI rank:** An independent process participating in the MPI computation.
- **OpenMP thread:** A thread created within an MPI process to execute work concurrently.
- **Total OpenMP threads:** MPI ranks multiplied by OpenMP threads per rank.

| MPI ranks | OpenMP threads per rank | Total OpenMP threads |
|---:|---:|---:|
| 8 | 2 | 16 |
| 8 | 4 | 32 |
| 8 | 6 | 48 |
| 8 | 8 | 64 |
| 8 | 10 | 80 |

For example, `8 MPI ranks × 4 OpenMP threads` means 8 independent MPI processes, each using 4 OpenMP threads, for 32 OpenMP threads in total.

These values represent requested execution threads, not physical CPU cores. Actual CPU placement depends on process and thread affinity and runtime configuration.

## Results

### 1. Original loop order

#### 1K × 1K

| Configuration | Average (ms) | Median (ms) |
|---|---:|---:|
| Sequential | 13.620 | 13.674 |
| MPI 8 × 2 | 3.408 | 3.152 |
| MPI 8 × 4 | 2.427 | 2.432 |
| MPI 8 × 6 | 3.459 | 2.789 |
| MPI 8 × 8 | 3.384 | 3.225 |
| MPI 8 × 10 | 4.929 | 4.835 |

#### 10K × 10K

| Configuration | Average (ms) | Median (ms) |
|---|---:|---:|
| Sequential | 619.632 | 475.168 |
| MPI 8 × 2 | 226.864 | 223.029 |
| MPI 8 × 4 | 204.698 | 202.526 |
| MPI 8 × 6 | 214.686 | 215.680 |
| MPI 8 × 8 | 216.079 | 217.939 |
| MPI 8 × 10 | 217.883 | 214.743 |

The first sequential run was a significant outlier, so the median is more representative here.

#### 20K × 20K

| Configuration | Average (ms) | Median (ms) |
|---|---:|---:|
| Sequential | 1743.667 | 1742.417 |
| MPI 8 × 2 | 767.800 | 767.660 |
| MPI 8 × 4 | 770.819 | 769.175 |
| MPI 8 × 6 | 799.872 | 768.599 |
| MPI 8 × 8 | 769.780 | 770.003 |
| MPI 8 × 10 | 810.874 | 771.144 |

### 2. Reversed loop order

The following results were collected for the 20K × 20K image.

| Configuration | Average (ms) | Median (ms) |
|---|---:|---:|
| Sequential | 3976.190 | 3983.262 |
| MPI 8 × 2 | 2178.742 | 2193.993 |
| MPI 8 × 4 | 2123.408 | 2136.186 |
| MPI 8 × 6 | 2022.512 | 2019.599 |
| MPI 8 × 8 | 2045.043 | 1995.982 |
| MPI 8 × 10 | 1956.354 | 1960.781 |

## System CPU Time Results (`sys`)

The following measurements were collected using the Linux `time` command.

Values are in **seconds** and represent system CPU time (`sys`) only. Each configuration was executed five times.

### 1. Original loop order

#### 1K × 1K

| Configuration | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 |
|---|---:|---:|---:|---:|---:|
| Sequential | 0.071 | 0.072 | 0.066 | 0.073 | 0.068 |
| MPI 8 × 2 | 11.853 | 9.480 | 9.757 | 9.571 | 9.798 |
| MPI 8 × 4 | 9.576 | 9.345 | 11.414 | 9.371 | 9.480 |
| MPI 8 × 6 | 9.668 | 9.845 | 9.351 | 9.526 | 9.835 |
| MPI 8 × 8 | 11.546 | 9.554 | 9.457 | 9.622 | 9.668 |
| MPI 8 × 10 | 9.686 | 9.674 | 9.771 | 11.865 | 9.077 |

#### 10K × 10K

| Configuration | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 |
|---|---:|---:|---:|---:|---:|
| Sequential | 4.881 | 2.196 | 2.162 | 2.234 | 2.328 |
| MPI 8 × 2 | 23.234 | 22.438 | 22.876 | 23.793 | 22.179 |
| MPI 8 × 4 | 22.901 | 22.926 | 23.467 | 14.875 | 23.980 |
| MPI 8 × 6 | 23.249 | 24.484 | 24.321 | 24.147 | 23.343 |
| MPI 8 × 8 | 23.685 | 22.396 | 24.311 | 21.906 | 24.025 |
| MPI 8 × 10 | 24.571 | 24.536 | 21.956 | 22.290 | 21.976 |

#### 20K × 20K

| Configuration | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 |
|---|---:|---:|---:|---:|---:|
| Sequential | 12.824 | 7.963 | 8.084 | 8.274 | 8.314 |
| MPI 8 × 2 | 55.493 | 53.509 | 52.935 | 53.206 | 52.782 |
| MPI 8 × 4 | 52.972 | 53.000 | 53.217 | 52.535 | 51.095 |
| MPI 8 × 6 | 52.865 | 52.596 | 51.311 | 52.376 | 52.419 |
| MPI 8 × 8 | 52.823 | 52.045 | 52.096 | 52.755 | 52.309 |
| MPI 8 × 10 | 49.690 | 51.144 | 52.765 | 51.633 | 53.323 |

### 2. Reversed loop order

The following system CPU time measurements were collected for the 20K × 20K image.

| Configuration | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 |
|---|---:|---:|---:|---:|---:|
| Sequential | 12.805 | 7.923 | 8.184 | 8.086 | 7.929 |
| MPI 8 × 2 | 38.379 | 38.276 | 37.904 | 38.106 | 38.293 |
| MPI 8 × 4 | 38.138 | 38.225 | 38.373 | 38.388 | 38.297 |
| MPI 8 × 6 | 38.334 | 38.034 | 38.577 | 38.098 | 38.605 |
| MPI 8 × 8 | 38.324 | 37.948 | 38.209 | 37.607 | 38.029 |
| MPI 8 × 10 | 38.216 | 38.158 | 37.997 | 37.812 | 38.041 |

## Comparison View

All comparisons in this section use **median image-processing execution times**, measured internally using `clock_gettime()` for sequential execution and `MPI_Wtime()` with `MPI_MAX` reduction for parallel execution.

### Sequential vs. parallel

This comparison identifies the best-performing parallel configuration for each image size.

| Image size | Sequential (ms) | Best parallel (ms) | Configuration | Speedup |
|---|---:|---:|---|---:|
| 1K × 1K | 13.674 | 2.432 | 8 MPI × 4 OpenMP | 5.62× |
| 10K × 10K | 475.168 | 202.526 | 8 MPI × 4 OpenMP | 2.35× |
| 20K × 20K | 1742.417 | 767.660 | 8 MPI × 2 OpenMP | 2.27× |

Speedup is calculated as:

\[
\text{Speedup} =
\frac{\text{Sequential processing time}}
{\text{Parallel processing time}}
\]

### Original vs. reversed loop order

Comparison using median execution times for the 20K × 20K image:

| Configuration | Original (ms) | Reversed (ms) | Reversed slowdown |
|---|---:|---:|---:|
| Sequential | 1742.417 | 3983.262 | 2.29× |
| MPI 8 × 2 | 767.660 | 2193.993 | 2.86× |
| MPI 8 × 4 | 769.175 | 2136.186 | 2.78× |
| MPI 8 × 6 | 768.599 | 2019.599 | 2.63× |
| MPI 8 × 8 | 770.003 | 1995.982 | 2.59× |
| MPI 8 × 10 | 771.144 | 1960.781 | 2.54× |

The reversed traversal is considerably slower in both implementations. This is consistent with poorer memory locality: traversing a row-major matrix in an unfavorable order can result in less efficient cache utilization.

## Key Observations

1. **Parallelization improves execution time:** All tested parallel configurations outperform the sequential implementation in these experiments.
2. **The best thread count depends on the workload:** Four OpenMP threads per MPI rank performed best for the 1K and 10K original-loop tests, while two threads per rank performed best for the 20K original-loop test.
3. **More threads do not guarantee better performance:** Increasing the number of OpenMP threads beyond two or four provides little benefit in the larger original-loop experiment.
4. **Loop order has a substantial impact:** At 20K × 20K, reversed traversal is approximately 2.29× slower sequentially and 2.54–2.86× slower in the tested parallel configurations.
5. **Memory locality matters:** The results demonstrate that the order in which matrix elements are accessed can have a significant effect on performance.
6. **Thread oversubscription affects scaling:** Configurations requesting 32–80 OpenMP threads exceed the machine's 16 logical CPUs. Scheduling overhead and resource contention may contribute to diminishing returns.
7. **System CPU time differs from computation time:** The `sys` measurements include accumulated kernel CPU time and should not be interpreted as wall-clock execution time or used directly to calculate image-processing speedup.

## System Specifications

### Hardware

| Component | Specification |
|---|---|
| CPU | AMD Ryzen 9 5900HX with Radeon Graphics |
| CPU architecture | x86_64 |
| Physical cores | 8 |
| Logical CPUs | 16 |
| Maximum reported CPU frequency | 4.89 GHz |
| CPU frequency boost | Enabled |
| L1 data cache | 256 KiB total |
| L1 instruction cache | 256 KiB total |
| L2 cache | 4 MiB total |
| L3 cache | 16 MiB |
| NUMA nodes | 1 |
| System memory visible to Linux | 62 GiB |
| Swap | 8 GiB zram |
| Discrete GPU | NVIDIA GeForce RTX 3080 Laptop GPU |
| GPU memory | 16 GiB |
| Integrated GPU | AMD Radeon Vega Graphics |
| Storage | Intel 1 TB NVMe SSD + Crucial 1 TB NVMe SSD |

### Software

| Component | Specification |
|---|---|
| Operating system | Fedora Linux 44 |
| Kernel | Linux 7.2.11-200.fc44.x86_64 |
| GCC | 16.2.1 |
| MPI implementation | Open MPI 5.0.9 |
| NVIDIA driver | 615.78.08 |
| CUDA user-mode driver | 13.4 |
| Parallelization | MPI + OpenMP |
| Compiler optimization | `-O3 -march=native` |

## CPU Performance Benchmark

To establish a general CPU performance reference, `sysbench` was used with one thread and all 16 logical CPUs.

### Sysbench CPU results

| Configuration | Events per second |
|---|---:|
| 1 thread | 4,811.27 |
| 16 threads | 39,069.51 |

The 16-thread configuration achieved approximately **8.12×** the throughput of the single-thread configuration.

Parallel efficiency relative to ideal 16× scaling:

\[
\text{Efficiency} =
\frac{8.12}{16}\times 100
\approx 50.8\%
\]

These measurements are a general CPU benchmark using prime-number calculations. They are not a direct measurement of image-processing performance or memory bandwidth.

## Hardware Inspection Commands

The following commands can be used to reproduce the hardware and software inventory.

```bash
# Operating system
cat /etc/fedora-release
uname -a

# CPU model, topology, cache, and frequency
lscpu
lscpu -e=CPU,CORE,SOCKET,NODE,ONLINE,MAXMHZ,MINMHZ

# Memory and swap
free -h
swapon --show

# Storage devices
lsblk -o NAME,MODEL,SIZE,TYPE,ROTA

# GPU information
lspci | grep -Ei 'VGA|3D|Display'
nvidia-smi

# Compiler information
gcc --version
mpicc --version

# MPI implementation
mpirun --version
ompi_info --version
```

## CPU Performance Benchmark Commands

Install Sysbench:

```bash
sudo dnf install sysbench
```

Single-thread benchmark:

```bash
sysbench cpu --threads=1 --time=30 run
```

All-logical-CPU benchmark:

```bash
sysbench cpu --threads="$(nproc)" --time=30 run
```

Compare the reported events per second to assess general CPU throughput.

## MPI and OpenMP Affinity Inspection

To inspect MPI process binding:

```bash
OMP_NUM_THREADS=4 \
mpirun --report-bindings -np 8 ./image_parallel
```

To display OpenMP runtime settings and thread affinity information:

```bash
OMP_NUM_THREADS=4 \
OMP_DISPLAY_ENV=TRUE \
OMP_DISPLAY_AFFINITY=TRUE \
mpirun -np 8 ./image_parallel
```

These commands help investigate how MPI processes and OpenMP threads are placed on available CPU resources.

## Future Experiments

- Benchmark additional MPI rank and OpenMP thread combinations.
- Test different image dimensions and workloads.
- Profile cache misses and memory bandwidth to investigate the loop-order performance difference.
- Compare different MPI data distribution strategies.
- Investigate MPI process and OpenMP thread affinity.
- Measure sustained memory bandwidth using the STREAM benchmark.
- Explore hybrid MPI + OpenMP configurations that avoid CPU oversubscription.
- Compare performance against measured CPU and memory bandwidth capabilities.
