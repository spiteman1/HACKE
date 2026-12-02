#pragma once
#include <cstddef>
#include "matrix.hpp"
// Objective 1 placeholder declaration
void sanity_check();
void naiveGemm(const Matrix& A, const Matrix& B, Matrix& C);
void tiledGemm();

double getRandomValue(double min, double max);
void printMatrix(const Matrix& A);

