#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace py = pybind11;

using BrightnessFunction = int (*)(
    int, int, uint8_t *, int, char *, size_t
);

using BlendFunction = int (*)(
    int, int, uint8_t *, const uint8_t *, float, char *, size_t
);

using ConvertFunction = int (*)(
    int, int, const uint8_t *, uint8_t *, char *, size_t
);

using BlurFunction = int (*)(
    int, int, const uint8_t *, uint8_t *, char *, size_t
);

extern "C" {
    int pip_cuda_v1_increase_brightness(
        int, int, uint8_t *, int, char *, size_t
    );
    int pip_cuda_v1_increase_brightness_rgb(
        int, int, uint8_t *, int, char *, size_t
    );
    int pip_cuda_v1_blend(
        int, int, uint8_t *, const uint8_t *, float, char *, size_t
    );
    int pip_cuda_v1_rgb_to_gray(
        int, int, const uint8_t *, uint8_t *, char *, size_t
    );
    int pip_cuda_v1_blur(
        int, int, const uint8_t *, uint8_t *, char *, size_t
    );

    int pip_cuda_v2_increase_brightness(
        int, int, uint8_t *, int, char *, size_t
    );
    int pip_cuda_v2_increase_brightness_rgb(
        int, int, uint8_t *, int, char *, size_t
    );
    int pip_cuda_v2_blend(
        int, int, uint8_t *, const uint8_t *, float, char *, size_t
    );
    int pip_cuda_v2_rgb_to_gray(
        int, int, const uint8_t *, uint8_t *, char *, size_t
    );
    int pip_cuda_v2_blur(
        int, int, const uint8_t *, uint8_t *, char *, size_t
    );
}

static void validate_array(
    const py::array &array,
    int dimensions,
    const char *name
) {
    if (!array.dtype().is(py::dtype::of<uint8_t>())) {
        throw py::type_error(
            std::string(name) + " must have dtype uint8"
        );
    }

    if (array.ndim() != dimensions) {
        throw py::value_error(
            std::string(name) + " has an invalid number of dimensions"
        );
    }

    if (!(array.flags() & py::array::c_style)) {
        throw py::value_error(
            std::string(name) + " must be C-contiguous"
        );
    }
}

static std::pair<int, int> validate_gray(
    const py::array &image,
    const char *name
) {
    validate_array(image, 2, name);

    if (image.shape(0) <= 0 || image.shape(1) <= 0) {
        throw py::value_error(
            std::string(name) + " must not be empty"
        );
    }

    if (image.shape(0) > std::numeric_limits<int>::max() ||
        image.shape(1) > std::numeric_limits<int>::max()) {
        throw py::value_error("Image dimensions exceed the supported range");
    }

    return {
        static_cast<int>(image.shape(0)),
        static_cast<int>(image.shape(1))
    };
}

static std::pair<int, int> validate_rgb(
    const py::array &image
) {
    validate_array(image, 3, "rgb_image");

    if (image.shape(0) <= 0 ||
        image.shape(1) <= 0 ||
        image.shape(2) != 3) {
        throw py::value_error(
            "rgb_image must have shape (rows, cols, 3)"
        );
    }

    if (image.shape(0) > std::numeric_limits<int>::max() ||
        image.shape(1) > std::numeric_limits<int>::max()) {
        throw py::value_error("Image dimensions exceed the supported range");
    }

    return {
        static_cast<int>(image.shape(0)),
        static_cast<int>(image.shape(1))
    };
}

static void validate_same_shape(
    const py::array &first,
    const py::array &second,
    int rows,
    int cols,
    const char *second_name
) {
    auto [rows2, cols2] = validate_gray(second, second_name);

    if (rows2 != rows || cols2 != cols) {
        throw py::value_error(
            std::string(second_name) + " dimensions must match"
        );
    }
}

static void check_result(
    int status,
    const char *version,
    const char *operation,
    const char *error
) {
    if (status != 0) {
        std::string message = error[0]
            ? error
            : "Unknown CUDA error";

        throw std::runtime_error(
            std::string(version) + " " + operation + ": " + message
        );
    }
}

static void bind_backend(
    py::module_ &module,
    const char *version,
    BrightnessFunction brightness,
    BrightnessFunction brightness_rgb,
    BlendFunction blend,
    ConvertFunction rgb_to_gray,
    BlurFunction blur
) {
    module.def(
        "increase_brightness",
        [=](py::array image, int amount) {
            auto [rows, cols] = validate_gray(
                image, "image"
            );

            auto *data = static_cast<uint8_t *>(image.mutable_data());

            char error[1024] = {};
            int status;

            {
                py::gil_scoped_release release;
                status = brightness(
                    rows, cols, data, amount, error, sizeof(error)
                );
            }

            check_result(
                status, version, "increase_brightness", error
            );

            return image;
        },
        py::arg("image"),
        py::arg("amount")
    );

    module.def(
        "increase_brightness_rgb",
        [=](py::array image, int amount) {
            auto [rows, cols] = validate_rgb(image);

            auto *data = static_cast<uint8_t *>(image.mutable_data());

            char error[1024] = {};
            int status;

            {
                py::gil_scoped_release release;
                status = brightness_rgb(
                    rows, cols, data, amount, error, sizeof(error)
                );
            }

            check_result(
                status, version, "increase_brightness_rgb", error
            );

            return image;
        },
        py::arg("image"),
        py::arg("amount")
    );

    module.def(
        "blend",
        [=](py::array image1, const py::array &image2, float alpha) {
            auto [rows, cols] = validate_gray(image1, "image1");

            validate_same_shape(
                image1, image2, rows, cols, "image2"
            );

            auto *first = static_cast<uint8_t *>(image1.mutable_data());
            const auto *second =
                static_cast<const uint8_t *>(image2.data());

            char error[1024] = {};
            int status;

            {
                py::gil_scoped_release release;
                status = blend(
                    rows, cols, first, second,
                    alpha, error, sizeof(error)
                );
            }

            check_result(status, version, "blend", error);
            return image1;
        },
        py::arg("image1"),
        py::arg("image2"),
        py::arg("alpha")
    );

    module.def(
        "rgb_to_gray",
        [=](const py::array &rgb) {
            auto [rows, cols] = validate_rgb(rgb);

            py::array_t<uint8_t> output({rows, cols});

            const auto *input =
                static_cast<const uint8_t *>(rgb.data());

            auto *result = output.mutable_data();

            char error[1024] = {};
            int status;

            {
                py::gil_scoped_release release;
                status = rgb_to_gray(
                    rows, cols, input, result, error, sizeof(error)
                );
            }

            check_result(status, version, "rgb_to_gray", error);
            return output;
        },
        py::arg("rgb_image")
    );

    module.def(
        "blur",
        [=](const py::array &image) {
            auto [rows, cols] = validate_gray(image, "image");

            py::array_t<uint8_t> output({rows, cols});

            const auto *input =
                static_cast<const uint8_t *>(image.data());

            auto *result = output.mutable_data();

            char error[1024] = {};
            int status;

            {
                py::gil_scoped_release release;
                status = blur(
                    rows, cols, input, result, error, sizeof(error)
                );
            }

            check_result(status, version, "blur", error);
            return output;
        },
        py::arg("image")
    );
}

PYBIND11_MODULE(_cuda, m)
{
    m.doc() = "CUDA image processing algorithms";

    py::module_ v1 = m.def_submodule("v1", "CUDA V1 global-memory backend");

    bind_backend(
        v1,
        "CUDA V1",
        pip_cuda_v1_increase_brightness,
        pip_cuda_v1_increase_brightness_rgb,
        pip_cuda_v1_blend,
        pip_cuda_v1_rgb_to_gray,
        pip_cuda_v1_blur
    );

    py::module_ v2 = m.def_submodule("v2", "CUDA V2 optimized backend");

    bind_backend(
        v2,
        "CUDA V2",
        pip_cuda_v2_increase_brightness,
        pip_cuda_v2_increase_brightness_rgb,
        pip_cuda_v2_blend,
        pip_cuda_v2_rgb_to_gray,
        pip_cuda_v2_blur
    );
}
