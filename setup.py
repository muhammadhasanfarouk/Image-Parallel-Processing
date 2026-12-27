import os
import subprocess

from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext


CUDA_HOME = "/usr/local/cuda-13.4"
NVCC = os.path.join(CUDA_HOME, "bin", "nvcc")
CUDA_LIB = os.path.join(CUDA_HOME, "lib64")
CUDA_INCLUDE = os.path.join(CUDA_HOME, "include")


class CudaBuildExt(build_ext):
    def build_extensions(self):
        cuda_extension = None

        for extension in self.extensions:
            if extension.name == "parallel_image_processing._cuda":
                cuda_extension = extension
                break

        if cuda_extension is not None:
            if not os.path.isfile(NVCC):
                raise RuntimeError(f"NVCC not found: {NVCC}")

            cuda_sources = [
                "bindings/cuda_v1_api.cu",
                "bindings/cuda_v2_api.cu",
            ]

            cuda_objects = []
            cuda_build_dir = os.path.join(self.build_temp, "cuda")
            os.makedirs(cuda_build_dir, exist_ok=True)

            for source in cuda_sources:
                object_name = os.path.basename(source) + ".o"
                object_path = os.path.join(cuda_build_dir, object_name)

                command = [
                    NVCC,
                    "-c",
                    source,
                    "-o",
                    object_path,
                    "-O3",
                    "--fmad=false",
                    "-std=c++17",
                    "-arch=sm_86",
                    "-Xcompiler",
                    "-fPIC",
                    f"-I{CUDA_INCLUDE}",
                    "-I.",
                ]

                print("Compiling CUDA:", source)
                subprocess.check_call(command)
                cuda_objects.append(object_path)

            cuda_extension.extra_objects = (
                list(cuda_extension.extra_objects or [])
                + cuda_objects
            )

        super().build_extensions()


extensions = [
    Pybind11Extension(
        "parallel_image_processing._cpu",
        [
            "bindings/cpu_bindings.cpp",
            "bindings/cpu_api.c",
            "bindings/image_library.c",
        ],
        include_dirs=["."],
        define_macros=[("PARALLEL_IMAGE_PROCESSING_LIBRARY", "1")],
        cxx_std=17,
        extra_compile_args=["-O3"],
    ),
    Pybind11Extension(
        "parallel_image_processing._openmp",
        [
            "bindings/openmp_bindings.cpp",
            "bindings/openmp_api.c",
            "bindings/openmp_library.c",
        ],
        include_dirs=["."],
        cxx_std=17,
        extra_compile_args=["-O3", "-fopenmp"],
        extra_link_args=["-fopenmp"],
    ),
    Pybind11Extension(
        "parallel_image_processing._cuda",
        ["bindings/cuda_bindings.cpp"],
        include_dirs=[".", CUDA_INCLUDE],
        library_dirs=[CUDA_LIB],
        libraries=["cudart"],
        runtime_library_dirs=[CUDA_LIB],
        cxx_std=17,
        extra_compile_args=["-O3"],
    ),
]


setup(
    name="parallel-image-processing",
    version="0.1.0",
    description="Sequential, OpenMP, and CUDA image processing library",
    packages=["parallel_image_processing"],
    ext_modules=extensions,
    cmdclass={"build_ext": CudaBuildExt},
    zip_safe=False,
)
