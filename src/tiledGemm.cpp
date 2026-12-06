#include "kernels.hpp"
#include <chrono>
#include <cmath>
#include "matrix.hpp"
#include <iostream>
#include <algorithm>
#include <string>

void tiledGemm(Matrix& A,
                Matrix& B,
                Matrix& C                            
){  
    std::size_t size= A.size();
    Matrix expectedC(size,0.0);
    naiveGemm(A,B,expectedC);
    double SINGLE_THEORETICAL_PEAK=81.6;//single core theoretical peak on my CPU -AMD Ryzen 7 PRO 8840HS / need function to change this depending on host
   
    double inputNum=0.0;
    std::size_t blockSize=64;
    auto start =std::chrono::steady_clock::now();
    for (std::size_t row = 0; row< size; row+=blockSize) {
        std::size_t rowLimit = std::min(row + blockSize, size);
        for (std::size_t col = 0; col< size; col+=blockSize) {
            std::size_t colLimit = std::min(col + blockSize, size);
            
            for (std::size_t kTile = 0; kTile < size; kTile +=blockSize) {
                std::size_t kLimit = std::min(kTile + blockSize, size);
                for(std::size_t blockRow=row; blockRow<rowLimit ;blockRow++){
                    for (std::size_t k = kTile; k < kLimit; ++k) {
                        double aVal = A(blockRow, k);
                        for (std::size_t blockCol=col ; blockCol<colLimit ; blockCol++ ){
            

                    
                        C(blockRow, blockCol) += aVal * B(k, blockCol);
                    }
                }
            }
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
    bool correct= matrixVerifier(C,expectedC);
    std::string match="";
    if(correct){match= "Correct Result" ;}
    else{match="Incorrect Result";}
    std::cout << size << "," << seconds << "," << GFLOPS << "," << pct_peak << "," << match << "\n";
}