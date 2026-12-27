#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace py = pybind11;

extern "C" {
    void pip_brightness_u8(int, int, uint8_t *, int);
    void pip_brightness_rgb(int, int, uint8_t *, int);
    void pip_blend(int, int, uint8_t *, uint8_t *, float);
    void pip_rgb_to_gray(int, int, uint8_t *, uint8_t *);
    void pip_blur(int, int, const uint8_t *, uint8_t *);
}

static void validate_image(
    const py::array &array,
    int dimensions,
    const char *name
) {
    if (!array.dtype().is(py::dtype::of<uint8_t>())) {
        throw py::type_error(std::string(name) + " must have dtype uint8");
    }

    if (array.ndim() != dimensions) {
        throw py::value_error(
            std::string(name) + " has an invalid number of dimensions"
        );
    }

    if (!(array.flags() & py::array::c_style)) {
        throw py::value_error(std::string(name) + " must be C-contiguous");
    }

    if (!(array.writeable())) {
        throw py::value_error(std::string(name) + " must be writable");
    }
}

static std::pair<int, int> validate_gray(
    const py::array &array,
    const char *name
) {
    validate_image(array, 2, name);

    if (array.shape(0) <= 0 || array.shape(1) <= 0) {
        throw py::value_error("Image dimensions must be positive");
    }

    return {
        static_cast<int>(array.shape(0)),
        static_cast<int>(array.shape(1))
    };
}

static std::pair<int, int> validate_rgb(
    const py::array &array,
    const char *name
) {
    validate_image(array, 3, name);

    if (array.shape(0) <= 0 ||
        array.shape(1) <= 0 ||
        array.shape(2) != 3) {
        throw py::value_error("RGB image must have shape (rows, cols, 3)");
    }

    return {
        static_cast<int>(array.shape(0)),
        static_cast<int>(array.shape(1))
    };
}

PYBIND11_MODULE(_openmp, m)
{
    m.doc() = "OpenMP image processing algorithms";

    m.def("increase_brightness", [](py::array image, int amount) {
        auto [rows, cols] = validate_gray(image, "image");
        auto *data = static_cast<uint8_t *>(image.mutable_data());

        {
            py::gil_scoped_release release;
            pip_brightness_u8(rows, cols, data, amount);
        }

        return image;
    }, py::arg("image"), py::arg("amount"));

    m.def("increase_brightness_rgb", [](py::array image, int amount) {
        auto [rows, cols] = validate_rgb(image, "image");
        auto *data = static_cast<uint8_t *>(image.mutable_data());

        {
            py::gil_scoped_release release;
            pip_brightness_rgb(rows, cols, data, amount);
        }

        return image;
    }, py::arg("image"), py::arg("amount"));

    m.def("blend", [](py::array image1, py::array image2, float alpha) {
        auto [rows, cols] = validate_gray(image1, "image1");
        auto [rows2, cols2] = validate_gray(image2, "image2");

        if (rows != rows2 || cols != cols2) {
            throw py::value_error(
                "Both images must have the same dimensions"
            );
        }

        if (alpha < 0.0f || alpha > 1.0f) {
            throw py::value_error("alpha must be between 0 and 1");
        }

        auto *data1 = static_cast<uint8_t *>(image1.mutable_data());
        auto *data2 = static_cast<uint8_t *>(image2.mutable_data());

        {
            py::gil_scoped_release release;
            pip_blend(rows, cols, data1, data2, alpha);
        }

        return image1;
    }, py::arg("image1"), py::arg("image2"), py::arg("alpha"));

    m.def("rgb_to_gray", [](py::array rgb) {
        auto [rows, cols] = validate_rgb(rgb, "rgb");

        py::array_t<uint8_t> gray({rows, cols});

        auto *rgb_data = static_cast<uint8_t *>(rgb.mutable_data());
        auto *gray_data = gray.mutable_data();

        {
            py::gil_scoped_release release;
            pip_rgb_to_gray(rows, cols, rgb_data, gray_data);
        }

        return gray;
    }, py::arg("rgb"));

    m.def("blur", [](py::array input) {
        auto [rows, cols] = validate_gray(input, "input");

        py::array_t<uint8_t> output({rows, cols});

        auto *input_data = static_cast<const uint8_t *>(input.data());
        auto *output_data = output.mutable_data();

        {
            py::gil_scoped_release release;
            pip_blur(rows, cols, input_data, output_data);
        }

        return output;
    }, py::arg("input"));
}
