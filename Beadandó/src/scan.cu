#include <cuda_runtime.h>

constexpr int scanThreads = 256;

__global__ void scanBlocksKernel(const int* counts, int* offsets, int* blockSums, int count)
{
    __shared__ int values[scanThreads];
    int tid = threadIdx.x;
    int id = blockIdx.x * blockDim.x + tid;
    values[tid] = id < count ? counts[id] : 0;
    __syncthreads();

    for (int stride = 1; stride < scanThreads; stride *= 2) {
        int index = (tid + 1) * 2 * stride - 1;
        if (index < scanThreads) values[index] += values[index - stride];
        __syncthreads();
    }

    if (tid == 0) {
        if (blockSums != nullptr) blockSums[blockIdx.x] = values[scanThreads - 1];
        values[scanThreads - 1] = 0;
    }
    __syncthreads();

    for (int stride = scanThreads / 2; stride > 0; stride /= 2) {
        int index = (tid + 1) * 2 * stride - 1;
        if (index < scanThreads) {
            int left = values[index - stride];
            values[index - stride] = values[index];
            values[index] += left;
        }
        __syncthreads();
    }

    if (id < count) offsets[id] = values[tid];
}

__global__ void addBlockOffsetsKernel(int* offsets, const int* blockOffsets, int count)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < count) offsets[id] += blockOffsets[blockIdx.x];
}

void scanCounts(const int* counts, int* offsets, int count)
{
    int blocks = (count - 1) / scanThreads + 1;
    int* blockSums = nullptr;
    int* blockOffsets = nullptr;

    if (blocks > 1) {
        cudaMalloc(&blockSums, blocks * sizeof(int));
        cudaMalloc(&blockOffsets, blocks * sizeof(int));
    }

    scanBlocksKernel<<<blocks, scanThreads>>>(counts, offsets, blockSums, count);
    if (blocks > 1) {
        scanCounts(blockSums, blockOffsets, blocks);
        addBlockOffsetsKernel<<<blocks, scanThreads>>>(offsets, blockOffsets, count);
        cudaFree(blockOffsets);
        cudaFree(blockSums);
    }
}
