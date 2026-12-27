import time
import numpy as np
import parallel_image_processing as pip

ROWS = 1000
COLS = 1000
REPEATS = 20

print(f"Image size: {ROWS} x {COLS}")
print(f"Repeats: {REPEATS}")

# Generate identical input images
original = np.random.default_rng(42).integers(
    0, 256, size=(ROWS, COLS), dtype=np.uint8
)

def benchmark(name, function):
    times = []

    for _ in range(REPEATS):
        image = original.copy()

        start = time.perf_counter()
        function(image)
        end = time.perf_counter()

        times.append(end - start)

    return np.median(times)

# Warm-up
pip.sequential.increase_brightness(original.copy(), 20)
pip.openmp.increase_brightness(original.copy(), 20)

# Benchmark
seq_time = benchmark(
    "Sequential",
    lambda image: pip.sequential.increase_brightness(image, 20)
)

omp_time = benchmark(
    "OpenMP",
    lambda image: pip.openmp.increase_brightness(image, 20)
)

print("\nBrightness benchmark")
print(f"Sequential: {seq_time * 1000:.3f} ms")
print(f"OpenMP:     {omp_time * 1000:.3f} ms")
print(f"Speedup:    {seq_time / omp_time:.2f}x")
