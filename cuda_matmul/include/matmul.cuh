#pragma  once

void launchMatMulNaive(
    const float*A,
    const float*B,
    float* C,
    int N);

void launchMatMulTiled(
    const float*A,
    const float*B,
    float* C,
    int N);