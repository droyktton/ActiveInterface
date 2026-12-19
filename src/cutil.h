// Minimal error-checking helper for cuFFT calls used in ew.cu.
// Replaces the cutil.h header from the old CUDA SDK samples.
#ifndef CUTIL_H
#define CUTIL_H

#include <cstdio>
#include <cstdlib>
#include <cufft.h>

#define CUFFT_SAFE_CALL(call)                                              \
    do {                                                                   \
        cufftResult err_ = (call);                                         \
        if (err_ != CUFFT_SUCCESS) {                                       \
            std::fprintf(stderr, "cuFFT error %d at %s:%d\n",              \
                         static_cast<int>(err_), __FILE__, __LINE__);      \
            std::exit(EXIT_FAILURE);                                       \
        }                                                                  \
    } while (0)

#endif // CUTIL_H
