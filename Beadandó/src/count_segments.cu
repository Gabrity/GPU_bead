#include <cuda_runtime.h>

__global__ void countSegmentsKernel(const float* heights, int width, int height,
                            int firstLevel, int lastLevel, int* counts)
{
    int cellId = blockIdx.x * blockDim.x + threadIdx.x;
    int cellsX = width - 1;
    if (cellId >= cellsX * (height - 1)) return;

    int x = cellId % cellsX;
    int y = cellId / cellsX;

    float tl = heights[y * width + x];
    float tr = heights[y * width + x + 1];
    float bl = heights[(y + 1) * width + x];
    float br = heights[(y + 1) * width + x + 1];

    int segmentCount = 0;
    for (int level = firstLevel; level <= lastLevel; level += 50) {
        int type = (tl >= level) * 8 + (tr >= level) * 4 + (br >= level) * 2 + (bl >= level);
        if (type == 5 || type == 10) segmentCount += 2;
        else if (type != 0 && type != 15) segmentCount += 1;
    }
    counts[cellId] = segmentCount;
}

void countSegmentsPerCell(const float* heights, int width, int height,
                   int firstLevel, int lastLevel, int* counts)
{
    int cellCount = (width - 1) * (height - 1);
    int threads = 256;
    int blocks = ((cellCount -1) / threads) + 1;
    countSegmentsKernel<<<blocks, threads>>>(heights, width, height, firstLevel, lastLevel, counts);
}
