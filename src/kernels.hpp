#pragma once
#include <cstddef>
#include "matrix.hpp"
// Objective 1 placeholder declaration
void sanity_check();
void naiveGemm(const Matrix& A, const Matrix& B, Matrix& C);
void tiledGemm( Matrix& A, Matrix& B, Matrix& C);

double getRandomValue(double min, double max);
void printMatrix(const Matrix& A);
bool matrixVerifier(const Matrix& A, const Matrix& B);
