#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

struct Heightmap {
    int width = 0;
    int height = 0;
    std::vector<float> h;
    float minValue = 0.0f;
    float maxValue = 0.0f;
};

namespace {

Heightmap makeSampleHeightmap()
{
    Heightmap map;
    map.width = 10;
    map.height = 10;
    map.h = {
        100, 100, 100, 100, 100, 100, 100, 100, 100, 100,
        100, 110, 120, 130, 140, 140, 130, 120, 110, 100,
        100, 120, 140, 160, 180, 180, 160, 140, 120, 100,
        100, 130, 160, 190, 220, 220, 190, 160, 130, 100,
        100, 140, 180, 220, 300, 300, 220, 180, 140, 100,
        100, 140, 180, 220, 300, 300, 220, 180, 140, 100,
        100, 130, 160, 190, 220, 220, 190, 160, 130, 100,
        100, 120, 140, 160, 180, 180, 160, 140, 120, 100,
        100, 110, 120, 130, 140, 140, 130, 120, 110, 100,
        100, 100, 100, 100, 100, 100, 100, 100, 100, 100,
    };
    auto mm = std::minmax_element(map.h.begin(), map.h.end());
    map.minValue = *mm.first;
    map.maxValue = *mm.second;
    return map;
}

bool loadHeightmap(const std::string& path, Heightmap& out, std::string& error)
{
    std::ifstream file(path);
    if (!file) {
        error = "cannot open file: " + path;
        return false;
    }

    out = Heightmap();
    std::string line;
    int rows = 0;
    int cols = 0;

    while (std::getline(file, line)) {
        std::istringstream row(line);
        int count = 0;
        while (row >> std::ws && !row.eof()) {
            float v;
            if (!(row >> v)) {
                error = "invalid number in row " + std::to_string(rows + 1);
                return false;
            }
            out.h.push_back(v);
            ++count;
        }

        if (count > 0) {
            if (rows == 0) {
                cols = count;
            } else if (count != cols) {
                error = "row " + std::to_string(rows + 1) + " has " + std::to_string(count) +
                        " values, expected " + std::to_string(cols);
                return false;
            }
            ++rows;
        }
    }

    if (file.bad()) {
        error = "read error: " + path;
        return false;
    }

    if (rows == 0) {
        error = "file contains no data: " + path;
        return false;
    }

    out.width = cols;
    out.height = rows;
    auto mm = std::minmax_element(out.h.begin(), out.h.end());
    out.minValue = *mm.first;
    out.maxValue = *mm.second;
    return true;
}

__global__ void hello_kernel()
{
    printf("Hello from GPU thread %d (block %d)\n", threadIdx.x, blockIdx.x);
}

bool check(cudaError_t err, const char* what)
{
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s failed: %s\n", what, cudaGetErrorString(err));
        return false;
    }
    return true;
}

int runGpuTest()
{
    int device = 0;
    if (!check(cudaGetDevice(&device), "cudaGetDevice")) return 1;

    cudaDeviceProp prop;
    if (!check(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties")) return 1;
    std::printf("Device %d: %s, compute capability %d.%d, %d SMs, %.1f GiB\n", device, prop.name,
                prop.major, prop.minor, prop.multiProcessorCount,
                prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    hello_kernel<<<2, 4>>>();
    if (!check(cudaGetLastError(), "kernel launch")) return 1;
    if (!check(cudaDeviceSynchronize(), "cudaDeviceSynchronize")) return 1;
    return 0;
}

}  // namespace

int main()
{
    Heightmap map = makeSampleHeightmap();
    std::printf("sample: %d x %d, min %.3f m, max %.3f m\n", map.width, map.height,
                map.minValue, map.maxValue);

    int firstLevel = static_cast<int>(std::floor(map.minValue / 50.0f)) * 50;
    int lastLevel = static_cast<int>(std::ceil(map.maxValue / 50.0f)) * 50;
    std::vector<int> levels;
    for (int level = firstLevel; level <= lastLevel; level += 50) {
        levels.push_back(level);
    }
    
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
