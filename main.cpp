#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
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
        110, 130, 160, 190, 210, 190, 160, 140, 120, 110,
        120, 155, 205, 240, 230, 185, 145, 130, 115, 110,
        130, 180, 260, 290, 250, 175, 135, 125, 120, 115,
        120, 160, 210, 230, 190, 145, 125, 135, 145, 130,
        110, 130, 155, 165, 145, 130, 135, 175, 195, 165,
        105, 115, 125, 135, 130, 140, 170, 225, 265, 210,
        105, 110, 120, 135, 150, 175, 215, 260, 295, 230,
        110, 120, 135, 165, 190, 210, 235, 255, 240, 190,
        120, 135, 160, 185, 215, 225, 215, 195, 170, 140,
        130, 155, 180, 205, 220, 210, 185, 160, 135, 120,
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

struct Segment {
    float x1, y1;
    float x2, y2;
    int level;
    int edgeA;
    int edgeB;
};

struct Point {
    float x, y;
};

struct Chain {
    int level;
    bool closed;
    std::vector<Point> points;
};

__device__ void interpolateEdge(int edge, int x, int y,
                                float tl, float tr, float br, float bl,
                                int level, float& px, float& py)
{
    if (edge == 0) {
        float t = (level - tl) / (tr - tl);
        px = x + t;
        py = y;
    } else if (edge == 1) {
        float t = (level - tr) / (br - tr);
        px = x + 1;
        py = y + t;
    } else if (edge == 2) {
        float t = (level - bl) / (br - bl);
        px = x + t;
        py = y + 1;
    } else {
        float t = (level - tl) / (bl - tl);
        px = x;
        py = y + t;
    }
}

__device__ int globalEdgeId(int edge, int x, int y, int width)
{
    if (edge == 0) return (y * width + x) * 2;
    if (edge == 1) return (y * width + (x + 1)) * 2 + 1;
    if (edge == 2) return ((y + 1) * width + x) * 2;
    return (y * width + x) * 2 + 1;
}

__device__ void emitSegment(Segment* segments, int& out, int edgeA, int edgeB,
                            int x, int y, int width,
                            float tl, float tr, float br, float bl, int level)
{
    Segment s;
    interpolateEdge(edgeA, x, y, tl, tr, br, bl, level, s.x1, s.y1);
    interpolateEdge(edgeB, x, y, tl, tr, br, bl, level, s.x2, s.y2);
    s.level = level;
    s.edgeA = globalEdgeId(edgeA, x, y, width);
    s.edgeB = globalEdgeId(edgeB, x, y, width);
    segments[out++] = s;
}

__global__ void writeSegmentsKernel(const float* heights, int width, int height,
                                    int firstLevel, int lastLevel,
                                    const int* offsets, Segment* segments)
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

    int out = offsets[cellId];
    for (int level = firstLevel; level <= lastLevel; level += 50) {
        int type = (tl >= level) * 8 + (tr >= level) * 4 + (br >= level) * 2 + (bl >= level);

        if (type == 1 || type == 14) emitSegment(segments, out, 3, 2, x, y, width, tl, tr, br, bl, level);
        else if (type == 2 || type == 13) emitSegment(segments, out, 2, 1, x, y, width, tl, tr, br, bl, level);
        else if (type == 3 || type == 12) emitSegment(segments, out, 3, 1, x, y, width, tl, tr, br, bl, level);
        else if (type == 4 || type == 11) emitSegment(segments, out, 0, 1, x, y, width, tl, tr, br, bl, level);
        else if (type == 6 || type == 9) emitSegment(segments, out, 0, 2, x, y, width, tl, tr, br, bl, level);
        else if (type == 7 || type == 8) emitSegment(segments, out, 0, 3, x, y, width, tl, tr, br, bl, level);
        else if (type == 5) {
            emitSegment(segments, out, 0, 1, x, y, width, tl, tr, br, bl, level);
            emitSegment(segments, out, 2, 3, x, y, width, tl, tr, br, bl, level);
        } else if (type == 10) {
            emitSegment(segments, out, 0, 3, x, y, width, tl, tr, br, bl, level);
            emitSegment(segments, out, 2, 1, x, y, width, tl, tr, br, bl, level);
        }
    }
}

void writeSegments(const float* heights, int width, int height,
                   int firstLevel, int lastLevel,
                   const int* offsets, Segment* segments)
{
    int cellCount = (width - 1) * (height - 1);
    int threads = 256;
    int blocks = ((cellCount - 1) / threads) + 1;
    writeSegmentsKernel<<<blocks, threads>>>(heights, width, height, firstLevel, lastLevel,
                                             offsets, segments);
}

using EdgeKey = std::pair<int, int>;

static int findNextSegment(const std::map<EdgeKey, std::vector<int>>& byEdge,
                           const std::vector<bool>& used,
                           int level, int edge)
{
    auto it = byEdge.find({level, edge});
    if (it == byEdge.end()) return -1;
    for (int idx : it->second) {
        if (!used[idx]) return idx;
    }
    return -1;
}

static std::vector<Chain> buildChains(const std::vector<Segment>& segments)
{
    std::map<EdgeKey, std::vector<int>> byEdge;
    for (int i = 0; i < static_cast<int>(segments.size()); ++i) {
        byEdge[{segments[i].level, segments[i].edgeA}].push_back(i);
        byEdge[{segments[i].level, segments[i].edgeB}].push_back(i);
    }

    std::vector<bool> used(segments.size(), false);
    std::vector<Chain> chains;

    for (int start = 0; start < static_cast<int>(segments.size()); ++start) {
        if (used[start]) continue;

        const Segment& s0 = segments[start];
        used[start] = true;

        Chain chain;
        chain.level = s0.level;
        chain.closed = false;
        chain.points.push_back({s0.x1, s0.y1});
        chain.points.push_back({s0.x2, s0.y2});

        int startEdge = s0.edgeA;
        int curEdge = s0.edgeB;

        while (true) {
            int next = findNextSegment(byEdge, used, chain.level, curEdge);
            if (next == -1) break;

            used[next] = true;
            const Segment& s = segments[next];
            if (s.edgeA == curEdge) {
                chain.points.push_back({s.x2, s.y2});
                curEdge = s.edgeB;
            } else {
                chain.points.push_back({s.x1, s.y1});
                curEdge = s.edgeA;
            }

            if (curEdge == startEdge) {
                chain.closed = true;
                chain.points.pop_back();
                break;
            }
        }

        if (!chain.closed) {
            std::reverse(chain.points.begin(), chain.points.end());
            curEdge = startEdge;
            while (true) {
                int next = findNextSegment(byEdge, used, chain.level, curEdge);
                if (next == -1) break;

                used[next] = true;
                const Segment& s = segments[next];
                if (s.edgeA == curEdge) {
                    chain.points.push_back({s.x2, s.y2});
                    curEdge = s.edgeB;
                } else {
                    chain.points.push_back({s.x1, s.y1});
                    curEdge = s.edgeA;
                }
            }
        }

        chains.push_back(std::move(chain));
    }

    return chains;
}

static float sampleHeight(const Heightmap& map, float gx, float gy)
{
    int x0 = static_cast<int>(gx);
    int y0 = static_cast<int>(gy);
    if (x0 >= map.width - 1) x0 = map.width - 2;
    if (y0 >= map.height - 1) y0 = map.height - 2;
    float fx = gx - x0;
    float fy = gy - y0;

    float tl = map.h[y0 * map.width + x0];
    float tr = map.h[y0 * map.width + x0 + 1];
    float bl = map.h[(y0 + 1) * map.width + x0];
    float br = map.h[(y0 + 1) * map.width + x0 + 1];

    float top = tl + (tr - tl) * fx;
    float bottom = bl + (br - bl) * fx;
    return top + (bottom - top) * fy;
}

static void heightToColor(float t, unsigned char& r, unsigned char& g, unsigned char& b)
{
    if (t < 0.5f) {
        float k = t * 2.0f;
        r = static_cast<unsigned char>(40 + 180 * k);
        g = static_cast<unsigned char>(130 + 90 * k);
        b = static_cast<unsigned char>(60 + 20 * k);
    } else {
        float k = (t - 0.5f) * 2.0f;
        r = static_cast<unsigned char>(220 - 80 * k);
        g = static_cast<unsigned char>(220 - 150 * k);
        b = static_cast<unsigned char>(80 - 40 * k);
    }
}

static void drawLine(std::vector<unsigned char>& rgb, int imgW, int imgH,
                     int x0, int y0, int x1, int y1)
{
    int dx = std::abs(x1 - x0);
    int dy = -std::abs(y1 - y0);
    int sx = x0 < x1 ? 1 : -1;
    int sy = y0 < y1 ? 1 : -1;
    int err = dx + dy;

    while (true) {
        if (x0 >= 0 && x0 < imgW && y0 >= 0 && y0 < imgH) {
            int idx = (y0 * imgW + x0) * 3;
            rgb[idx] = 20;
            rgb[idx + 1] = 20;
            rgb[idx + 2] = 20;
        }
        if (x0 == x1 && y0 == y1) break;
        int e2 = 2 * err;
        if (e2 >= dy) { err += dy; x0 += sx; }
        if (e2 <= dx) { err += dx; y0 += sy; }
    }
}

static void printContoursAscii(const Heightmap& map, const std::vector<Segment>& segments)
{
    int cols = map.width <= 100 ? (map.width - 1) * 4 + 1 : 73;
    int rows = map.width <= 100 ? (map.height - 1) * 2 + 1 : 37;
    float scaleX = static_cast<float>(cols - 1) / (map.width - 1);
    float scaleY = static_cast<float>(rows - 1) / (map.height - 1);

    const char* palette = " .:-=+";
    int paletteSize = 6;
    float range = map.maxValue - map.minValue;

    std::vector<char> canvas(rows * cols, ' ');
    for (int r = 0; r < rows; ++r) {
        float gy = r / scaleY;
        for (int c = 0; c < cols; ++c) {
            float gx = c / scaleX;
            float h = sampleHeight(map, gx, gy);
            float t = range > 0.0f ? (h - map.minValue) / range : 0.0f;
            int idx = static_cast<int>(t * (paletteSize - 1) + 0.5f);
            if (idx < 0) idx = 0;
            if (idx >= paletteSize) idx = paletteSize - 1;
            canvas[r * cols + c] = palette[idx];
        }
    }

    for (const Segment& s : segments) {
        int x0 = static_cast<int>(std::lround(s.x1 * scaleX));
        int y0 = static_cast<int>(std::lround(s.y1 * scaleY));
        int x1 = static_cast<int>(std::lround(s.x2 * scaleX));
        int y1 = static_cast<int>(std::lround(s.y2 * scaleY));
        int dx = std::abs(x1 - x0);
        int dy = -std::abs(y1 - y0);
        int sx = x0 < x1 ? 1 : -1;
        int sy = y0 < y1 ? 1 : -1;
        int err = dx + dy;

        while (true) {
            if (x0 >= 0 && x0 < cols && y0 >= 0 && y0 < rows) {
                canvas[y0 * cols + x0] = '#';
            }
            if (x0 == x1 && y0 == y1) break;
            int e2 = 2 * err;
            if (e2 >= dy) { err += dy; x0 += sx; }
            if (e2 <= dx) { err += dx; y0 += sy; }
        }
    }

    for (int r = 0; r < rows; ++r) {
        std::fwrite(&canvas[r * cols], 1, cols, stdout);
        std::putchar('\n');
    }
}

}  // namespace

int main()
{
    Heightmap map = makeSampleHeightmap();
    std::printf("sample: %d x %d, min %.3f m, max %.3f m\n", map.width, map.height,
                map.minValue, map.maxValue);

    int firstLevel = static_cast<int>(std::floor(map.minValue / 50.0f)) * 50;
    int lastLevel = static_cast<int>(std::ceil(map.maxValue / 50.0f)) * 50;
    
    float* gpuHeights = nullptr;
    size_t bytes = map.h.size() * sizeof(float);
    
    cudaMalloc(&gpuHeights, bytes);
    cudaMemcpy(gpuHeights, map.h.data(), bytes, cudaMemcpyHostToDevice);
    
    //count segments per cell
    int* gpuCountsPerCell = nullptr;
    int cellCount = (map.width - 1) * (map.height - 1);
    cudaMalloc(&gpuCountsPerCell, cellCount * sizeof(int));
    countSegmentsPerCell(gpuHeights, map.width, map.height, firstLevel, lastLevel, gpuCountsPerCell);

    //copy back result
    std::vector<int> countsPerCell(cellCount);
    cudaMemcpy(countsPerCell.data(), gpuCountsPerCell, cellCount * sizeof(int), cudaMemcpyDeviceToHost);

/*
    std::printf("Segments per cell:\n");
    for (int y = 0; y < map.height - 1; ++y) {
        for (int x = 0; x < map.width - 1; ++x) {
            std::printf("%d ", countsPerCell[y * (map.width - 1) + x]);
        }
        std::printf("\n");
    }
*/

    int* gpuOffsets = nullptr;
    cudaMalloc(&gpuOffsets, cellCount * sizeof(int));

    scanCounts(gpuCountsPerCell, gpuOffsets, cellCount);
    
    std::vector<int> offsets(cellCount);
    cudaMemcpy(offsets.data(), gpuOffsets, cellCount * sizeof(int),
                               cudaMemcpyDeviceToHost);

/*
    std::printf("Starting offsets per cell:\n");
    for (int y = 0; y < map.height - 1; ++y) {
        for (int x = 0; x < map.width - 1; ++x) {
            std::printf("%d ", offsets[y * (map.width - 1) + x]);
        }
        std::printf("\n");
    }
*/

    //write segments
    int totalSegments = offsets[cellCount - 1] + countsPerCell[cellCount - 1];
    Segment* gpuSegments = nullptr;
    cudaMalloc(&gpuSegments, totalSegments * sizeof(Segment));
    writeSegments(gpuHeights, map.width, map.height, firstLevel, lastLevel,
                  gpuOffsets, gpuSegments);

    std::vector<Segment> segments(totalSegments);
    cudaMemcpy(segments.data(), gpuSegments, totalSegments * sizeof(Segment),
               cudaMemcpyDeviceToHost);

    std::printf("Total segments: %d\n", totalSegments);
    int preview = totalSegments < 10 ? totalSegments : 10;
    for (int i = 0; i < preview; ++i) {
        const Segment& s = segments[i];
        std::printf("[%d] level %d: (%.2f, %.2f) -> (%.2f, %.2f)\n",
                    i, s.level, s.x1, s.y1, s.x2, s.y2);
    }

    //chain segments
    std::vector<Chain> chains = buildChains(segments);
    std::printf("Total chains: %zu\n", chains.size());
    for (size_t i = 0; i < chains.size(); ++i) {
        std::printf("[%zu] level %d, %s, %zu points\n",
                    i, chains[i].level, chains[i].closed ? "closed" : "open",
                    chains[i].points.size());
    }

    //draw image
    printContoursAscii(map, segments);
    int scale = map.width <= 100 ? 60 : 1;
    int imgW = (map.width - 1) * scale;
    int imgH = (map.height - 1) * scale;
    std::vector<unsigned char> rgb(imgW * imgH * 3);

    float range = map.maxValue - map.minValue;
    for (int py = 0; py < imgH; ++py) {
        float gy = static_cast<float>(py) / scale;
        for (int px = 0; px < imgW; ++px) {
            float gx = static_cast<float>(px) / scale;
            float h = sampleHeight(map, gx, gy);
            float t = range > 0.0f ? (h - map.minValue) / range : 0.0f;
            int idx = (py * imgW + px) * 3;
            heightToColor(t, rgb[idx], rgb[idx + 1], rgb[idx + 2]);
        }
    }

    for (const Segment& s : segments) {
        drawLine(rgb, imgW, imgH,
                 static_cast<int>(std::lround(s.x1 * scale)),
                 static_cast<int>(std::lround(s.y1 * scale)),
                 static_cast<int>(std::lround(s.x2 * scale)),
                 static_cast<int>(std::lround(s.y2 * scale)));
    }

    std::ofstream ppm("contours.ppm", std::ios::binary);
    ppm << "P6\n" << imgW << " " << imgH << "\n255\n";
    ppm.write(reinterpret_cast<const char*>(rgb.data()), rgb.size());
    std::printf("Saved contours.ppm (%d x %d)\n", imgW, imgH);

    cudaFree(gpuSegments);
    cudaFree(gpuOffsets);
    cudaFree(gpuCountsPerCell);
    cudaFree(gpuHeights);
}
