#include "kernels.hpp"
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>

void sanity_check() {}

void naiveGemm( const Matrix& A,
                const Matrix& B,
                 Matrix& C                            
){  
    double SINGLE_THEORETICAL_PEAK=81.6;//single core theoretical peak on my CPU -AMD Ryzen 7 PRO 8840HS / need function to change this depending on host
    std::size_t size= A.size();
    double inputNum=0.0;
    auto start =std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < size; ++i) {
        for (std::size_t j = 0; j < size; ++j) {
            for (std::size_t k = 0; k < size; ++k) {
                C(i, j) += A(i, k) * B(k, j);
            }
        }
    }
    auto end= std::chrono::steady_clock::now();
    double N = static_cast<double>(size);
    double totalFlops= 2*(N*N*N);

    std::chrono::duration<double> elapsed_seconds = end - start;
    double seconds = elapsed_seconds.count();
    double base= 10.0;
    double exponent=9.0;
    double giga=std::pow(base, exponent);

    double GFLOPS= totalFlops/ (seconds*giga);
    double pct_peak = (GFLOPS / SINGLE_THEORETICAL_PEAK) * 100.0;
    //std::cout << size << "," << seconds << "," << GFLOPS << "," << pct_peak << "," << " naive" << "\n";
}
double getRandomValue(double min, double max){
        static std::random_device rd;
        static std::mt19937 gen(42);

        std::uniform_real_distribution<double> dist(min,max);
        return dist(gen);

}
void printMatrix(Matrix A){
    // Print matrix
    
    std::size_t N=A.size();
    if (N<4){
    for (std::size_t r = 0; r < N; ++r) {
        for (std::size_t c = 0; c < N; ++c) {
            std::cout << A(r, c) << "\t ";
        }
        std::cout << "\n";
    }}
}
bool matrixVerifier(const Matrix& A, const Matrix& B ){
    //verifies results of matrice calculations are the same(up to 1e-6 difference)
    if (A.size() != B.size()){
        return false;
    }
    double tol= tol=1e-6;
    std::size_t n = A.size();
    for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t c = 0; c < n; ++c) {
            if (std::abs(A(r, c) - B(r, c)) > tol) {
                return false;
            }
        }
    }

    return true;
}
