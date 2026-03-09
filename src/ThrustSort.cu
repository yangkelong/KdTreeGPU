#include "ThrustSort.h"
#include <thrust/device_ptr.h>
//#include <thrust/device_vector.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
//#include <thrust/execution_policy.h>
#include <thrust/gather.h>
/*
 * lexsort
 */

template <typename T>
class elem_less {
public:
    elem_less(const T *data):_data(data) {}
    __device__ __forceinline__ bool operator()(size_t i, size_t j) const {
        return thrust::less<T>()(_data[i], _data[j]);
    }
private:
    const T *_data;
};

struct _lexsort {
    template <typename T>
    __forceinline__ void operator()(size_t *idx_start, void *keys_start, size_t k,
                                    size_t n) {
        /* idx_start is the beginning of the output array where the indexes that
           would sort the data will be placed. The original contents of idx_start
           will be destroyed. */
        thrust::device_ptr<size_t> dp_first = thrust::device_pointer_cast(idx_start);
        thrust::device_ptr<size_t> dp_last  = thrust::device_pointer_cast(idx_start + n);
        //cudaStream_t stream_ = (cudaStream_t)stream;
        //cupy_allocator alloc(memory);
        //sequence(cuda::par(alloc).on(stream_), dp_first, dp_last);
        sequence(thrust::device, dp_first, dp_last);
        for (size_t i = 0; i < k; ++i) {
            T *key_start = static_cast<T*>(keys_start) + i * n;
            stable_sort(
                dp_first,
                dp_last,
                elem_less<T>(key_start)
            );
        }
    }
};


#define CUPY_TYPE_INT8        0
#define CUPY_TYPE_UINT8       1
#define CUPY_TYPE_INT16       2
#define CUPY_TYPE_UINT16      3
#define CUPY_TYPE_INT32       4
#define CUPY_TYPE_UINT32      5
#define CUPY_TYPE_INT64       6
#define CUPY_TYPE_UINT64      7
#define CUPY_TYPE_FLOAT16     8
#define CUPY_TYPE_FLOAT32     9
#define CUPY_TYPE_FLOAT64    10
#define CUPY_TYPE_COMPLEX64  11
#define CUPY_TYPE_COMPLEX128 12
#define CUPY_TYPE_BOOL       13

template <class functor_t, typename... Ts>
void dtype_dispatcher(int dtype_id, functor_t f, Ts&&... args)
{
    switch (dtype_id) {
    case CUPY_TYPE_INT8:       return f.template operator()<char>(std::forward<Ts>(args)...);
    case CUPY_TYPE_INT16:      return f.template operator()<short>(std::forward<Ts>(args)...);
    case CUPY_TYPE_INT32:      return f.template operator()<int>(std::forward<Ts>(args)...);
    case CUPY_TYPE_INT64:      return f.template operator()<int64_t>(std::forward<Ts>(args)...);
    case CUPY_TYPE_UINT8:      return f.template operator()<unsigned char>(std::forward<Ts>(args)...);
    case CUPY_TYPE_UINT16:     return f.template operator()<unsigned short>(std::forward<Ts>(args)...);
    case CUPY_TYPE_UINT32:     return f.template operator()<unsigned int>(std::forward<Ts>(args)...);
    case CUPY_TYPE_UINT64:     return f.template operator()<uint64_t>(std::forward<Ts>(args)...);
#if ((__CUDACC_VER_MAJOR__ > 9 || (__CUDACC_VER_MAJOR__ == 9 && __CUDACC_VER_MINOR__ == 2)) \
     && (__CUDA_ARCH__ >= 530 || !defined(__CUDA_ARCH__))) || (defined(__HIPCC__) || defined(CUPY_USE_HIP))
    case CUPY_TYPE_FLOAT16:    return f.template operator()<__half>(std::forward<Ts>(args)...);
#endif
    case CUPY_TYPE_FLOAT32:    return f.template operator()<float>(std::forward<Ts>(args)...);
    case CUPY_TYPE_FLOAT64:    return f.template operator()<double>(std::forward<Ts>(args)...);
    //case CUPY_TYPE_COMPLEX64:  return f.template operator()<complex<float>>(std::forward<Ts>(args)...);
    //case CUPY_TYPE_COMPLEX128: return f.template operator()<complex<double>>(std::forward<Ts>(args)...);
    case CUPY_TYPE_BOOL:       return f.template operator()<bool>(std::forward<Ts>(args)...);
    default:
	    throw std::runtime_error("Unsupported dtype ID");
    }
}


/* -------- lexsort -------- */
void thrust_lexsort(int dtype_id, size_t *idx_start, void *keys_start, size_t k,
    size_t n) {

    _lexsort op;
    return dtype_dispatcher(dtype_id, op, idx_start, keys_start, k, n);
}


template <typename T>
class my_elem_less {
public:
    my_elem_less(const T *data):_data(data) {}
    __device__ __forceinline__ bool operator()(refIdx_t i, refIdx_t j) const {
        return thrust::less<T>()(_data[i], _data[j]);
    }
private:
    const T *_data;
};

struct _mylexsort {
    // 函数模板
    template <typename T>
    __forceinline__ void operator()(refIdx_t** d_references, KdCoord** d_values,
                                    sint n) {
        thrust::device_ptr<refIdx_t> reference_x = thrust::device_pointer_cast(d_references[0]);
        thrust::device_ptr<refIdx_t> reference_y = thrust::device_pointer_cast(d_references[1]);
        thrust::device_ptr<refIdx_t> reference_z = thrust::device_pointer_cast(d_references[2]);    
        // 非test 时注释下方代码
        // thrust::sequence(reference_x, reference_x+n);
        // thrust::sequence(reference_y, reference_y+n);
        // thrust::sequence(reference_z, reference_z+n);
        T *value_x = static_cast<T*>(d_values[0]);
        T *value_y = static_cast<T*>(d_values[1]);
        T *value_z = static_cast<T*>(d_values[2]);
        my_elem_less<T> op_z(value_z);
        my_elem_less<T> op_y(value_y);
        my_elem_less<T> op_x(value_x);
        // x-y-z 超级键
        stable_sort(reference_x, reference_x+n, op_z);
        stable_sort(reference_x, reference_x+n, op_y);
        stable_sort(reference_x, reference_x+n, op_x);
        // stable_sort(reference_x, reference_x+n, my_elem_less<T>(value_z));
        // stable_sort(reference_x, reference_x+n, my_elem_less<T>(value_y));
        // stable_sort(reference_x, reference_x+n, my_elem_less<T>(value_x));
        // y-z-x 超级键
        stable_sort(reference_y, reference_y+n, op_x);
        stable_sort(reference_y, reference_y+n, op_z);
        stable_sort(reference_y, reference_y+n, op_y);
        // stable_sort(reference_y, reference_y+n, my_elem_less<T>(value_x));
        // stable_sort(reference_y, reference_y+n, my_elem_less<T>(value_z));
        // stable_sort(reference_y, reference_y+n, my_elem_less<T>(value_y));
        // z-x-y 超级键
        stable_sort(reference_z, reference_z+n, op_y);
        stable_sort(reference_z, reference_z+n, op_x);
        stable_sort(reference_z, reference_z+n, op_z);
        // stable_sort(reference_z, reference_z+n, my_elem_less<T>(value_y));
        // stable_sort(reference_z, reference_z+n, my_elem_less<T>(value_x));
        // stable_sort(reference_z, reference_z+n, my_elem_less<T>(value_z));
    }
};

//
void my_lexsort2(sint num, refIdx_t** d_references, KdCoord** d_values) {

    _mylexsort op;
    op.template operator()<KdCoord>(d_references, d_values, num);
}



void my_sort(sint num, refIdx_t** d_references, KdCoord** d_values) {
    thrust::device_ptr<refIdx_t> reference_x = thrust::device_pointer_cast(d_references[0]);
    thrust::device_ptr<refIdx_t> reference_y = thrust::device_pointer_cast(d_references[1]);
    thrust::device_ptr<refIdx_t> reference_z = thrust::device_pointer_cast(d_references[2]);
    thrust::device_ptr<KdCoord> value_x  = thrust::device_pointer_cast(d_values[0]);
    thrust::device_ptr<KdCoord> value_y  = thrust::device_pointer_cast(d_values[1]);
    thrust::device_ptr<KdCoord> value_z  = thrust::device_pointer_cast(d_values[2]);
    //thrust::device_ptr<KdCoord> value_tmp  = thrust::device_pointer_cast(d_values[3]);
    thrust::stable_sort_by_key(reference_x, reference_x+num, value_x);
    thrust::stable_sort_by_key(reference_y, reference_y+num, value_y);
    thrust::stable_sort_by_key(reference_z, reference_z+num, value_z);
    // 只使用三次排序不可行，例如对于x-y-z，z排序后会改变原先 y轴上相同值的相对顺序导致不能使用 y轴排序结果
}



void my_lexsort(sint num, refIdx_t** d_references, KdCoord** d_values) {
    thrust::device_ptr<refIdx_t> reference_x = thrust::device_pointer_cast(d_references[0]);
    thrust::device_ptr<refIdx_t> reference_y = thrust::device_pointer_cast(d_references[1]);
    thrust::device_ptr<refIdx_t> reference_z = thrust::device_pointer_cast(d_references[2]);    
    thrust::device_ptr<KdCoord> value_x  = thrust::device_pointer_cast(d_values[0]);
    thrust::device_ptr<KdCoord> value_y  = thrust::device_pointer_cast(d_values[1]);
    thrust::device_ptr<KdCoord> value_z  = thrust::device_pointer_cast(d_values[2]);
    thrust::device_ptr<KdCoord> value_tmp  = thrust::device_pointer_cast(d_values[3]);
    // 非test 时注释下方代码
    //thrust::sequence(reference_x, reference_x+num);
    //thrust::sequence(reference_y, reference_y+num);
    //thrust::sequence(reference_z, reference_z+num);
    // x-y-z 超级键
    // 复制 value_z --> value_tmp; 后续排序全在value_tmp上实施，不更改原有value_x
    thrust::copy(value_z, value_z+num, value_tmp);
    thrust::stable_sort_by_key(value_tmp, value_tmp+num, reference_x);
    thrust::gather(reference_x, reference_x+num, value_y, value_tmp);
    // const sint n = 32;
    // refIdx_t reference_x_h[n];
    // cudaMemcpy(reference_x_h, d_references[0], n*sizeof(refIdx_t), cudaMemcpyDeviceToHost);
    // std::cout<<"reference:\n";
    // for(int i =0; i<n;i++) std::cout<<reference_x[i]<<std::endl;
    // KdCoord value_h[n];
    // cudaMemcpy(value_h, d_values[3], n*sizeof(KdCoord), cudaMemcpyDeviceToHost);
    // std::cout<<"tmp_value:\n";
    // for(int i =0; i<n;i++) std::cout<<value_h[i]<<std::endl;
    thrust::stable_sort_by_key(value_tmp, value_tmp+num, reference_x);
    thrust::gather(reference_x, reference_x+num, value_x, value_tmp);
    thrust::stable_sort_by_key(value_tmp, value_tmp+num, reference_x);
    // y-z-x 超级键
    thrust::copy(value_x, value_x+num, value_tmp);
    thrust::stable_sort_by_key(value_tmp, value_tmp+num, reference_y);
    thrust::gather(reference_y, reference_y+num, value_z, value_tmp);
    thrust::stable_sort_by_key(value_tmp, value_tmp+num, reference_y);
    thrust::gather(reference_y, reference_y+num, value_y, value_tmp);
    thrust::stable_sort_by_key(value_tmp, value_tmp+num, reference_y);
    // z-x-y 超级键
    thrust::copy(value_y, value_y+num, value_tmp);
    thrust::stable_sort_by_key(value_tmp, value_tmp+num, reference_z);
    thrust::gather(reference_z, reference_z+num, value_x, value_tmp);
    thrust::stable_sort_by_key(value_tmp, value_tmp+num, reference_z);
    thrust::gather(reference_z, reference_z+num, value_z, value_tmp);
    thrust::stable_sort_by_key(value_tmp, value_tmp+num, reference_z);
}

// int main(){
//     size_t k = 3;
//     const size_t n = 32;
//     size_t num = k*n;
//     int dtype_id = CUPY_TYPE_INT32; //4
// //x_tuple = (2, 5, 9, 4, 8, 7, 9, 8, 9, 6, 3, 1, 9, 2, 8, 5, 6, 8, 9, 2, 7, 4, 1, 3, 9, 7, 4, 1, 3, 9, 7, 4)
// //y_tuple = (3, 4, 6, 7, 1, 2, 4, 4, 7, 3, 4, 6, 5, 1, 7, 4, 3, 7, 6, 1, 2, 7, 6, 4, 4, 2, 7, 6, 4, 4, 5, 8)
// //z_tuple = (3, 2, 7, 9, 5, 6, 1, 2, 8, 1, 5, 8, 3, 3, 6, 2, 1, 6, 7, 3, 6, 9, 8, 5, 1, 5, 6, 4, 6, 1, 6, 9)

//     int arr_h[96] = {3, 2, 7, 9, 5, 6, 1, 2, 8, 1, 5, 8, 3, 3, 6, 2, 1, 6, 7, 3, 6, 9, 8, 5, 1, 5, 6, 4, 6, 1, 6, 9, 
//                      3, 4, 6, 7, 1, 2, 4, 4, 7, 3, 4, 6, 5, 1, 7, 4, 3, 7, 6, 1, 2, 7, 6, 4, 4, 2, 7, 6, 4, 4, 5, 8,
//                      2, 5, 9, 4, 8, 7, 9, 8, 9, 6, 3, 1, 9, 2, 8, 5, 6, 8, 9, 2, 7, 4, 1, 3, 9, 7, 4, 1, 3, 9, 7, 4 };
//     size_t* indies = new size_t[n];
//     size_t* indies_d;
//     cudaMalloc(&indies_d, n*sizeof(size_t));
//     int *arr_d;
//     unsigned int size = num * sizeof(int);
//     cudaMalloc(&arr_d, size); 
//     cudaMemcpy(arr_d, arr_h, size, cudaMemcpyHostToDevice);
//     thrust_lexsort(dtype_id, indies_d, arr_d, k, n);
//     cudaMemcpy(indies, indies_d, n*sizeof(size_t), cudaMemcpyDeviceToHost);
//     for(int i =0; i<n;i++)
//         std::cout<<indies[i]<<std::endl;
//     delete[] indies;
//     // 测试 my_lexsort
//     sint dim = 3;
//     refIdx_t** 	d_references;	// Pointer to array of pointers to reference arrays
// 	KdCoord**  	d_values;
//     d_references = new refIdx_t*[dim];
//     //for (sint i = 0;  i < dim; i++) d_references[i] = NULL;
//     d_values = new KdCoord*[dim+1];
//     //for (sint i = 0;  i < dim + 1; i++) d_values[i] = NULL;
//     for(sint i = 0;  i < dim; i++) cudaMalloc((void **) &d_references[i], n*sizeof(refIdx_t));
// 	for(sint p=0;p< dim+1;p++) cudaMalloc((void **) &d_values[p], n*sizeof(KdCoord));
//     KdCoord value_x[n] = {2, 5, 9, 4, 8, 7, 9, 8, 9, 6, 3, 1, 9, 2, 8, 5, 6, 8, 9, 2, 7, 4, 1, 3, 9, 7, 4, 1, 3, 9, 7, 4};
//     KdCoord value_y[n] = {3, 4, 6, 7, 1, 2, 4, 4, 7, 3, 4, 6, 5, 1, 7, 4, 3, 7, 6, 1, 2, 7, 6, 4, 4, 2, 7, 6, 4, 4, 5, 8};
//     KdCoord value_z[n] = {3, 2, 7, 9, 5, 6, 1, 2, 8, 1, 5, 8, 3, 3, 6, 2, 1, 6, 7, 3, 6, 9, 8, 5, 1, 5, 6, 4, 6, 1, 6, 9};
//     cudaMemcpy(d_values[0], value_x, n*sizeof(KdCoord), cudaMemcpyHostToDevice);
//     cudaMemcpy(d_values[1], value_y, n*sizeof(KdCoord), cudaMemcpyHostToDevice);
//     cudaMemcpy(d_values[2], value_z, n*sizeof(KdCoord), cudaMemcpyHostToDevice);
//     my_lexsort2(n, d_references, d_values);
//     refIdx_t reference_x[n];
//     cudaMemcpy(reference_x, d_references[0], n*sizeof(refIdx_t), cudaMemcpyDeviceToHost);
//     std::cout<<"my_lexsort:\n";
//     for(int i =0; i<n;i++) std::cout<<reference_x[i]<<std::endl;
//     return 0;
// }
