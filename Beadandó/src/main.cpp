#include <cmath>
#include <cstdio>
#include <vector>
#include <cuda_runtime.h>

#include "heightmap.h"

int runGpuTest();

int main()
{
    //read
    Heightmap map = makeSampleHeightmap();
    std::printf("sample: %d x %d, min %.3f m, max %.3f m\n", map.width, map.height,
                map.minValue, map.maxValue);

    //levels
    int firstLevel = static_cast<int>(std::floor(map.minValue / 50.0f)) * 50;
    int lastLevel = static_cast<int>(std::ceil(map.maxValue / 50.0f)) * 50;
    std::vector<int> levels;
    for (int level = firstLevel; level <= lastLevel; level += 50) {
        levels.push_back(level);
    }

    //
    float* gpuHeights = nullptr;
    size_t bytes = map.h.size() * sizeof(float);
    cudaMalloc(&gpuHeights, bytes);
    cudaMemcpy(gpuHeights, map.h.data(), bytes, cudaMemcpyHostToDevice);
    
    for (int y = 0; y < map.height - 1; ++y) {
        for (int x = 0; x < map.width - 1; ++x) {
            // Cell processing goes here.
        }
    }
    
    cudaFree(gpuHeights);
}
