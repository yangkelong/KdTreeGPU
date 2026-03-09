#ifndef INCLUDE_GUARD_CUPY_CUDA_THRUST_H
#define INCLUDE_GUARD_CUPY_CUDA_THRUST_H

#include "KdNode.h"
// #include <cstdint>
// typedef int int32_t;
// typedef int32_t KdCoord;
// //typedef  float KdCoord;
// typedef int32_t refIdx_t;
// typedef int32_t sint;
// #include<iostream>

void thrust_lexsort(int, size_t *, void *, size_t, size_t);
void my_sort(sint num, refIdx_t** d_references, KdCoord** d_values);
void my_lexsort(sint num, refIdx_t** d_references, KdCoord** d_values);
void my_lexsort2(sint num, refIdx_t** d_references, KdCoord** d_values);

// void thrust_lexsort(int, size_t *, void *, size_t, size_t){}
// void my_sort(sint num, refIdx_t** d_references, KdCoord** d_values){}
// void my_lexsort(sint num, refIdx_t** d_references, KdCoord** d_values){}
// void my_lexsort2(sint num, refIdx_t** d_references, KdCoord** d_values){}

#endif // INCLUDE_GUARD_CUPY_CUDA_THRUST_H