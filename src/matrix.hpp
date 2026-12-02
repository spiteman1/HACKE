#pragma once
#include "kernels.hpp"
#include <vector>
#include <cstdlib>
class Matrix {
private:
    std::size_t n;
    std::vector<double> data;

public:
    // Initialize an N x N matrix filled with a default value (e.g. 0)
    Matrix(std::size_t size, double init_val = 0)
        : n(size), data(size * size, init_val) {}

    // Overload operator() for non-const access: mat(r, c) = 5;
    double& operator()(std::size_t row, std::size_t col) {
        return data[row * n + col];
    }

    // Overload operator() for const access: int x = mat(r, c);
    const double& operator()(std::size_t row, std::size_t col) const {
        return data[row * n + col];
    }

    std::size_t size() const { return n; }

    // Direct access to the raw underlying contiguous buffer
    double* raw_data() { return data.data(); }
    const double* raw_data() const { return data.data(); }
};