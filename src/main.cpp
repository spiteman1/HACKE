#include <cstddef>
#include <string>
#include "kernels.hpp"
#include "matrix.hpp"



int main(int argc, char* argv[]) {
    std::size_t N = 256; 
    if (argc > 1) {
        N = std::stoull(argv[1]);
    }
    Matrix matB(N);
    Matrix matA(N);
    Matrix matC(N, 0.0);

    // Populate matrices with random values from 0.0 to 1000.0
    
    for (std::size_t r = 0; r < N; ++r) {
        for (std::size_t c = 0; c < N; ++c) {
            matB(r, c) = getRandomValue(0.0,1000.0);
        }
    }
    for (std::size_t r = 0; r < N; ++r) {
        for (std::size_t c = 0; c < N; ++c) {
            matA(r, c) = getRandomValue(0.0,10000.0);
        }
    }
    
    tiledGemm(matA,matB,matC);
    
    return 0;
}



