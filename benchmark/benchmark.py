
#!/usr/bin/env python3

import csv
import json
import os
import re
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# ============================================================
# Configuration
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
BENCHMARK_DIR = Path(__file__).resolve().parent
RESULTS_ROOT = BENCHMARK_DIR / "results"

IMAGE_SIZES = [1000, 5000, 10000, 15000, 17000, 20000]

REPETITIONS = 10
WARMUP_RUNS = 1

MPI_RANKS = [1, 2, 4, 8]
OMP_THREADS = [1, 2, 4, 6, 8, 10]

CC = "gcc"
MPICC = "mpicc"
NVCC = "nvcc"
MPIEXEC = "mpirun"

OPT_FLAGS = [
    "-O3",
    "-march=native",
    "-Wall",
    "-Wextra",
]

# This assumes your source code uses IMAGE_SIZE for its dimensions.
# BENCHMARK only disables saving if your code has corresponding
# #ifndef BENCHMARK guards around output/file-saving operations.
DEFINES = ["-DBENCHMARK"]

# ============================================================
# Applications
# ============================================================

CPU_SEQUENTIAL = {
    "image": "image.c",
    "image2": "image2.c",
}

CPU_MPI = {
    "image_parallel": "image_parallel.c",
    "image_parallel2": "image_parallel2.c",
}

CUDA = {
    "image_parallel_cuda": "image_parallel_cuda.cu",
    "image_parallel_cuda2": "image_parallel_cuda2.cu",
}

# ============================================================
# Timing parser
# ============================================================

TIME_PATTERN = re.compile(
    r"(?i)"
    r"(execution\s*time|elapsed\s*time|elapsed|kernel\s*time|"
    r"computation\s*time|processing\s*time)"
    r"\s*[:=]\s*"
    r"([0-9]+(?:\.[0-9]+)?)\s*"
    r"(ms|msec|milliseconds|s|sec|seconds|us|µs)?"
)


def extract_internal_timings(output):
    timings = []
    matched_lines = []

    for line in output.splitlines():
        match = TIME_PATTERN.search(line)

        if not match:
            continue

        label = match.group(1)
        value = float(match.group(2))
        unit = (match.group(3) or "ms").lower()

        if unit in ("s", "sec", "seconds"):
            value *= 1000
        elif unit in ("us", "µs"):
            value /= 1000

        timings.append({
            "label": label,
            "value_ms": value,
            "original_line": line.strip(),
        })

        matched_lines.append(line.strip())

    return timings, matched_lines


# ============================================================
# System preparation
# ============================================================

def prepare_system():
    print("\n" + "=" * 65)
    print("SYSTEM PREPARATION")
    print("=" * 65)

    # Stop FDM for this session only.
    # This does not disable its autostart entry.
    print("\nStopping FDM for this session...")

    result = subprocess.run(
        ["systemctl", "--user", "stop", "app-FDM@autostart.service"],
        capture_output=True,
        text=True,
    )

    if result.returncode == 0:
        print("FDM stop requested.")
    else:
        print("FDM service was not stopped through systemd.")
        if result.stderr.strip():
            print(result.stderr.strip())

    # Stop every currently running Docker container.
    # Containers, images, volumes, and restart policies are preserved.
    print("\nStopping running Docker containers...")

    try:
        result = subprocess.run(
            ["docker", "ps", "-q"],
            capture_output=True,
            text=True,
            check=True,
        )

        container_ids = result.stdout.split()

        if container_ids:
            subprocess.run(
                ["docker", "stop", *container_ids],
                check=True,
            )
            print(f"Stopped {len(container_ids)} running container(s).")
        else:
            print("No running Docker containers.")

    except FileNotFoundError:
        print("Docker command not found; skipping Docker cleanup.")
    except subprocess.CalledProcessError as error:
        print("Docker cleanup failed.")
        print(error)
        print("Check Docker permissions before benchmarking.")

    # Verify llama-server is no longer running.
    print("\nChecking llama-server...")

    result = subprocess.run(
        ["pgrep", "-af", "[l]lama-server"],
        capture_output=True,
        text=True,
    )

    if result.stdout.strip():
        print("WARNING: llama-server is still running:")
        print(result.stdout.strip())
    else:
        print("No llama-server process found.")

    print("\nSystem preparation finished.")
    print("FDM autostart and Docker configuration were not changed.")


# ============================================================
# Compilation
# ============================================================

def run_command(command, description):
    print(f"\n{description}")
    print(" ".join(map(str, command)))

    subprocess.run(
        command,
        cwd=PROJECT_DIR,
        check=True,
    )


def compile_applications(size, build_dir):
    print("\n" + "=" * 65)
    print(f"COMPILING APPLICATIONS: {size} x {size}")
    print("=" * 65)

    binaries = {}

    common = [
        f"-DIMAGE_SIZE={size}",
        *DEFINES,
        *OPT_FLAGS,
    ]

    # Sequential CPU implementations.
    for name, source in CPU_SEQUENTIAL.items():
        binary = build_dir / name

        command = [
            CC,
            *common,
            source,
            "image_utils.c",
            "-lm",
            "-o",
            str(binary),
        ]

        run_command(command, f"Compiling {name}")
        binaries[name] = binary

    # MPI + OpenMP implementations.
    for name, source in CPU_MPI.items():
        binary = build_dir / name

        command = [
            MPICC,
            *common,
            "-fopenmp",
            source,
            "image_utils.c",
            "-lm",
            "-o",
            str(binary),
        ]

        run_command(command, f"Compiling {name}")
        binaries[name] = binary

    # Compile shared C utilities once for CUDA applications.
    utils_object = build_dir / "image_utils.o"

    run_command(
        [
            CC,
            *common,
            "-c",
            "image_utils.c",
            "-o",
            str(utils_object),
        ],
        "Compiling shared CUDA utility object",
    )

    # CUDA implementations.
    for name, source in CUDA.items():
        binary = build_dir / name

        command = [
            NVCC,
            "-O3",
            f"-DIMAGE_SIZE={size}",
            *DEFINES,
            source,
            str(utils_object),
            "-o",
            str(binary),
        ]

        run_command(command, f"Compiling {name}")
        binaries[name] = binary

    return binaries


# ============================================================
# Running and recording benchmarks
# ============================================================

def execute_once(
    binary,
    app,
    size,
    run_number,
    config_name,
    command_prefix,
    env,
    log_dir,
    csv_writer,
    measured,
):
    run_label = "measured" if measured else "warmup"

    log_file = (
        log_dir
        / f"{app}_{size}_{config_name}_{run_label}_{run_number}.log"
    )

    time_file = log_file.with_suffix(".time")

    command = [
        "/usr/bin/time",
        "-f",
        "%e,%U,%S,%M,%P",
        "-o",
        str(time_file),
        *command_prefix,
        str(binary),
    ]

    with open(log_file, "w") as log:
        result = subprocess.run(
            command,
            cwd=PROJECT_DIR,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )

    output = log_file.read_text(errors="replace")

    external = {
        "real_s": "",
        "user_s": "",
        "sys_s": "",
        "max_rss_kb": "",
        "cpu_percent": "",
    }

    if time_file.exists():
        fields = time_file.read_text().strip().split(",")

        if len(fields) == 5:
            external = {
                "real_s": fields[0],
                "user_s": fields[1],
                "sys_s": fields[2],
                "max_rss_kb": fields[3],
                "cpu_percent": fields[4],
            }

    timings, timing_lines = extract_internal_timings(output)

    if not measured:
        print(f"Warm-up completed: {app} / {config_name}")
        return

    if result.returncode != 0:
        print(f"FAILED: {app}, size={size}, config={config_name}")
        print(f"See log: {log_file}")

    internal_values = [
        item["value_ms"] for item in timings
    ]

    csv_writer.writerow({
        "application": app,
        "image_size": size,
        "configuration": config_name,
        "run": run_number,
        "return_code": result.returncode,
        "internal_timings_ms": json.dumps(internal_values),
        "internal_timing_labels": json.dumps(timing_lines),
        "external_real_s": external["real_s"],
        "external_user_s": external["user_s"],
        "external_sys_s": external["sys_s"],
        "max_rss_kb": external["max_rss_kb"],
        "cpu_percent": external["cpu_percent"],
        "log_file": str(log_file.relative_to(PROJECT_DIR)),
    })

    if internal_values:
        print(
            f"{app:25} "
            f"{size:6} "
            f"{config_name:15} "
            f"run {run_number:02} "
            f"internal: {internal_values}"
        )
    else:
        print(
            f"{app:25} "
            f"{size:6} "
            f"{config_name:15} "
            f"run {run_number:02} "
            "No recognized internal timing found."
        )


def benchmark_configuration(
    binary,
    app,
    size,
    config_name,
    command_prefix,
    extra_env,
    log_dir,
    csv_writer,
):
    env = os.environ.copy()
    env.update(extra_env)

    # One warm-up run, excluded from CSV measurements.
    for warmup in range(1, WARMUP_RUNS + 1):
        execute_once(
            binary,
            app,
            size,
            warmup,
            config_name,
            command_prefix,
            env,
            log_dir,
            csv_writer,
            measured=False,
        )

    # Actual measured runs.
    for run_number in range(1, REPETITIONS + 1):
        execute_once(
            binary,
            app,
            size,
            run_number,
            config_name,
            command_prefix,
            env,
            log_dir,
            csv_writer,
            measured=True,
        )


# ============================================================
# Summary generation
# ============================================================

def create_summary(run_csv, summary_csv):
    grouped = {}

    with open(run_csv, newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            if int(row["return_code"]) != 0:
                continue

            try:
                timings = json.loads(row["internal_timings_ms"])
            except (ValueError, TypeError):
                continue

            if not timings:
                continue

            # Preserve all internal timings in the raw CSV.
            # The first recognized timing is used for the summary.
            key = (
                row["application"],
                row["image_size"],
                row["configuration"],
            )

            grouped.setdefault(key, []).append(float(timings[0]))

    with open(summary_csv, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "application",
            "image_size",
            "configuration",
            "successful_runs",
            "mean_internal_ms",
            "median_internal_ms",
            "min_internal_ms",
            "max_internal_ms",
        ])

        for key, values in sorted(grouped.items()):
            writer.writerow([
                *key,
                len(values),
                f"{statistics.mean(values):.3f}",
                f"{statistics.median(values):.3f}",
                f"{min(values):.3f}",
                f"{max(values):.3f}",
            ])


# ============================================================
# Main benchmark
# ============================================================

def main():
    if not PROJECT_DIR.exists():
        print("Project directory does not exist.")
        return 1

    required_sources = [
        "image_utils.c",
        *CPU_SEQUENTIAL.values(),
        *CPU_MPI.values(),
        *CUDA.values(),
    ]

    missing = [
        source
        for source in required_sources
        if not (PROJECT_DIR / source).exists()
    ]

    if missing:
        print("Missing source files:")
        for source in missing:
            print(f"  {source}")
        return 1

    for tool in [CC, MPICC, NVCC, MPIEXEC, "/usr/bin/time"]:
        if "/" in tool:
            exists = Path(tool).exists()
        else:
            from shutil import which
            exists = which(tool) is not None

        if not exists:
            print(f"Required tool not found: {tool}")
            return 1

    # Cleanup happens ONCE, before any compilation or benchmark.
    prepare_system()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = RESULTS_ROOT / timestamp
    build_root = results_dir / "build"
    logs_dir = results_dir / "logs"

    build_root.mkdir(parents=True)
    logs_dir.mkdir(parents=True)

    run_csv = results_dir / "benchmark_runs.csv"
    summary_csv = results_dir / "benchmark_summary.csv"

    print("\nResults directory:")
    print(results_dir)

    with open(run_csv, "w", newline="") as csv_file:
        fieldnames = [
            "application",
            "image_size",
            "configuration",
            "run",
            "return_code",
            "internal_timings_ms",
            "internal_timing_labels",
            "external_real_s",
            "external_user_s",
            "external_sys_s",
            "max_rss_kb",
            "cpu_percent",
            "log_file",
        ]

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )
        writer.writeheader()

        for size in IMAGE_SIZES:
            print("\n" + "#" * 65)
            print(f"IMAGE SIZE: {size} x {size}")
            print("#" * 65)

            build_dir = build_root / str(size)
            build_dir.mkdir(parents=True)

            binaries = compile_applications(size, build_dir)

            size_log_dir = logs_dir / str(size)
            size_log_dir.mkdir(parents=True)

            # ------------------------------------------------
            # Sequential CPU implementations
            # ------------------------------------------------

            for app in CPU_SEQUENTIAL:
                benchmark_configuration(
                    binaries[app],
                    app,
                    size,
                    "sequential",
                    [],
                    {},
                    size_log_dir,
                    writer,
                )

            # ------------------------------------------------
            # MPI + OpenMP implementations
            # ------------------------------------------------

            for app in CPU_MPI:
                for ranks in MPI_RANKS:
                    for threads in OMP_THREADS:
                        config_name = f"mpi{ranks}_omp{threads}"

                        benchmark_configuration(
                            binaries[app],
                            app,
                            size,
                            config_name,
                            [
                                MPIEXEC,
                                "--oversubscribe",
                                "-np",
                                str(ranks),
                            ],
                            {
                                "OMP_NUM_THREADS": str(threads),
                                "OMP_DYNAMIC": "FALSE",
                            },
                            size_log_dir,
                            writer,
                        )

            # ------------------------------------------------
            # CUDA implementations
            # ------------------------------------------------

            for app in CUDA:
                benchmark_configuration(
                    binaries[app],
                    app,
                    size,
                    "cuda",
                    [],
                    {},
                    size_log_dir,
                    writer,
                )

            csv_file.flush()

    create_summary(run_csv, summary_csv)

    print("\n" + "=" * 65)
    print("=" * 65)

    print(f"\nRaw measurements: {run_csv}")
    print(f"Summary:          {summary_csv}")
    print(f"Raw logs:         {logs_dir}")

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nBenchmark interrupted by user.")
        sys.exit(130)
    except subprocess.CalledProcessError as error:
        print(f"\nCommand failed: {error}")
        sys.exit(1)
