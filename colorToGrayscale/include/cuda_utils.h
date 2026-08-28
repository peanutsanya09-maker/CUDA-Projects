#pragma once

#include <cuda_runtime.h>
#include <iostream>
#include <cstdlib>

#define CUDA_CHECK(call)\
    do{\
        cudaError err = (call);\
        if(err != cudaSuccess){\
            std::cerr<<"CUDA error at" \
                << __FILE__ << ":" << __LINE__ << "\n" \
                << " code: " << static_cast<int>(err) << "\n" \
                << " name: " << cudaGetErrorName(err) << "\n" \
                << " message: " << cudaGetErrorString(err) \
                << std::endl; \
            std::exit(EXIT_FAILURE);\
        }\
}while(0) \

