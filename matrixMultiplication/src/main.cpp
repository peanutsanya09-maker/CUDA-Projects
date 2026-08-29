#include <iostream>
#include <vector>

#include "matrix_mul.cuh"

using namespace std;

int main() {
    int M = 2;
    int K = 3;
    int N = 2;

    // A: 2 x 3
    vector<float> A = {
        1, 2, 3,
        4, 5, 6
    };

    // B: 3 x 2
    vector<float> B = {
        7,  8,
        9,  10,
        11, 12
    };

    // C: 2 x 2
    vector<float> C(M * N);

    matrixMultiply(
        A.data(),
        B.data(),
        C.data(),
        M,
        K,
        N
    );

    cout << "Matrix C:" << endl;

    for (int row = 0; row < M; row++) {
        for (int col = 0; col < N; col++) {
            cout << C[row * N + col] << " ";
        }
        cout << endl;
    }

    return 0;
}