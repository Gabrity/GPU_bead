#include <cmath>
#include <cstdio>
#include <vector>
#include <cuda_runtime.h>

#include "heightmap.h"

void countSegmentsPerCell(const float* heights, int width, int height,
                   int firstLevel, int lastLevel, int* counts);
void scanCounts(const int* counts, int* offsets, int count);

int main()
{
    //read
    Heightmap map = makeSampleHeightmap();
    std::printf("sample: %d x %d, min %.3f m, max %.3f m\n", map.width, map.height,
                map.minValue, map.maxValue);

    //levels
    int firstLevel = static_cast<int>(std::floor(map.minValue / 50.0f)) * 50;
    int lastLevel = static_cast<int>(std::ceil(map.maxValue / 50.0f)) * 50;

    //copy heights
    float* gpuHeights = nullptr;
    size_t bytes = map.h.size() * sizeof(float);
    cudaMalloc(&gpuHeights, bytes);
    cudaMemcpy(gpuHeights, map.h.data(), bytes, cudaMemcpyHostToDevice);
    
    //count segments per cell
    int* gpuCountsPerCell = nullptr;
    int cellCount = (map.width - 1) * (map.height - 1);
    cudaMalloc(&gpuCountsPerCell, cellCount * sizeof(int));
    countSegmentsPerCell(gpuHeights, map.width, map.height, firstLevel, lastLevel, gpuCountsPerCell);

    std::vector<int> countsPerCell(cellCount);
    cudaMemcpy(countsPerCell.data(), gpuCountsPerCell, cellCount * sizeof(int), cudaMemcpyDeviceToHost);

    std::printf("Segments per cell:\n");
    for (int y = 0; y < map.height - 1; ++y) {
        for (int x = 0; x < map.width - 1; ++x) {
            std::printf("%d ", countsPerCell[y * (map.width - 1) + x]);
        }
        std::printf("\n");
    }

    //scan
    int* gpuOffsets = nullptr;
    cudaMalloc(&gpuOffsets, cellCount * sizeof(int));

    scanCounts(gpuCountsPerCell, gpuOffsets, cellCount);
    
    std::vector<int> offsets(cellCount);
    cudaMemcpy(offsets.data(), gpuOffsets, cellCount * sizeof(int),
                               cudaMemcpyDeviceToHost);
    
    std::printf("Starting offsets per cell:\n");
    for (int y = 0; y < map.height - 1; ++y) {
        for (int x = 0; x < map.width - 1; ++x) {
            std::printf("%d ", offsets[y * (map.width - 1) + x]);
        }
        std::printf("\n");
    }

    cudaFree(gpuOffsets);
    cudaFree(gpuCountsPerCell);
    cudaFree(gpuHeights);
}
