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

struct CubicBezier {
    Point p0, c1, c2, p3;
    int level;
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

constexpr int pcrSharedThreads = 256;

__global__ void pcrSharedKernel(const float* aIn, const float* bIn, const float* cIn, const float* dIn,
                                float* xOut, int n)
{
    __shared__ float sa0[pcrSharedThreads], sb0[pcrSharedThreads], sc0[pcrSharedThreads], sd0[pcrSharedThreads];
    __shared__ float sa1[pcrSharedThreads], sb1[pcrSharedThreads], sc1[pcrSharedThreads], sd1[pcrSharedThreads];

    int i = threadIdx.x;
    if (i < n) {
        sa0[i] = aIn[i];
        sb0[i] = bIn[i];
        sc0[i] = cIn[i];
        sd0[i] = dIn[i];
    }
    __syncthreads();

    float *a = sa0, *b = sb0, *c = sc0, *d = sd0;
    float *aOut = sa1, *bOut = sb1, *cOut = sc1, *dOut = sd1;

    for (int stride = 1; stride < n; stride *= 2) {
        if (i < n) {
            float newA = 0.0f;
            float newB = b[i];
            float newC = 0.0f;
            float newD = d[i];

            int left = i - stride;
            if (left >= 0) {
                float alpha = a[i] / b[left];
                newA = -alpha * a[left];
                newB -= alpha * c[left];
                newD -= alpha * d[left];
            }

            int right = i + stride;
            if (right < n) {
                float beta = c[i] / b[right];
                newC = -beta * c[right];
                newB -= beta * a[right];
                newD -= beta * d[right];
            }

            aOut[i] = newA;
            bOut[i] = newB;
            cOut[i] = newC;
            dOut[i] = newD;
        }
        __syncthreads();

        float* tmp;
        tmp = a; a = aOut; aOut = tmp;
        tmp = b; b = bOut; bOut = tmp;
        tmp = c; c = cOut; cOut = tmp;
        tmp = d; d = dOut; dOut = tmp;
    }

    if (i < n) xOut[i] = d[i] / b[i];
}

__global__ void pcrStepKernel(const float* aIn, const float* bIn, const float* cIn, const float* dIn,
                              float* aOut, float* bOut, float* cOut, float* dOut,
                              int n, int stride)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float a = aIn[i];
    float b = bIn[i];
    float c = cIn[i];
    float d = dIn[i];

    float newA = 0.0f;
    float newB = b;
    float newC = 0.0f;
    float newD = d;

    int left = i - stride;
    if (left >= 0) {
        float alpha = a / bIn[left];
        newA = -alpha * aIn[left];
        newB -= alpha * cIn[left];
        newD -= alpha * dIn[left];
    }

    int right = i + stride;
    if (right < n) {
        float beta = c / bIn[right];
        newC = -beta * cIn[right];
        newB -= beta * aIn[right];
        newD -= beta * dIn[right];
    }

    aOut[i] = newA;
    bOut[i] = newB;
    cOut[i] = newC;
    dOut[i] = newD;
}

__global__ void divideKernel(const float* d, const float* b, float* x, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = d[i] / b[i];
}

static std::vector<float> solveTridiagonalGpu(const std::vector<float>& a,
                                              const std::vector<float>& b,
                                              const std::vector<float>& c,
                                              const std::vector<float>& rhs)
{
    int n = static_cast<int>(b.size());
    size_t bytes = n * sizeof(float);

    float *da0, *db0, *dc0, *dd0;
    cudaMalloc(&da0, bytes); cudaMalloc(&db0, bytes); cudaMalloc(&dc0, bytes); cudaMalloc(&dd0, bytes);

    cudaMemcpy(da0, a.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(db0, b.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dc0, c.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dd0, rhs.data(), bytes, cudaMemcpyHostToDevice);

    std::vector<float> result(n);
    if (n <= pcrSharedThreads) {
        pcrSharedKernel<<<1, pcrSharedThreads>>>(da0, db0, dc0, dd0, dd0, n);
        cudaMemcpy(result.data(), dd0, bytes, cudaMemcpyDeviceToHost);
    } else {
        float *da1, *db1, *dc1, *dd1;
        cudaMalloc(&da1, bytes); cudaMalloc(&db1, bytes); cudaMalloc(&dc1, bytes); cudaMalloc(&dd1, bytes);

        int threads = 256;
        int blocks = ((n - 1) / threads) + 1;

        for (int stride = 1; stride < n; stride *= 2) {
            pcrStepKernel<<<blocks, threads>>>(da0, db0, dc0, dd0, da1, db1, dc1, dd1, n, stride);
            float* tmp;
            tmp = da0; da0 = da1; da1 = tmp;
            tmp = db0; db0 = db1; db1 = tmp;
            tmp = dc0; dc0 = dc1; dc1 = tmp;
            tmp = dd0; dd0 = dd1; dd1 = tmp;
        }

        divideKernel<<<blocks, threads>>>(dd0, db0, dd1, n);
        cudaMemcpy(result.data(), dd1, bytes, cudaMemcpyDeviceToHost);

        cudaFree(da1); cudaFree(db1); cudaFree(dc1); cudaFree(dd1);
    }

    cudaFree(da0); cudaFree(db0); cudaFree(dc0); cudaFree(dd0);
    return result;
}

static std::vector<float> solveCyclicGpu(const std::vector<float>& rhs)
{
    int n = static_cast<int>(rhs.size());
    std::vector<float> a(n, 1.0f), b(n, 4.0f), c(n, 1.0f), u(n, 0.0f);

    float gamma = -4.0f;
    a[0] = 0.0f;
    c[n - 1] = 0.0f;
    b[0] -= gamma;
    b[n - 1] -= 1.0f / gamma;
    u[0] = gamma;
    u[n - 1] = 1.0f;

    std::vector<float> y = solveTridiagonalGpu(a, b, c, rhs);
    std::vector<float> z = solveTridiagonalGpu(a, b, c, u);

    float vy = y[0] + y[n - 1] / gamma;
    float vz = z[0] + z[n - 1] / gamma;
    float factor = vy / (1.0f + vz);

    std::vector<float> x(n);
    for (int i = 0; i < n; ++i) {
        x[i] = y[i] - factor * z[i];
    }
    return x;
}

static void appendOpenChain(const Chain& chain, std::vector<CubicBezier>& out)
{
    int m = static_cast<int>(chain.points.size());
    if (m < 2) return;

    int n = m - 1;
    if (n == 1) {
        Point p0 = chain.points[0];
        Point p1 = chain.points[1];
        Point c1 = {(2.0f * p0.x + p1.x) / 3.0f, (2.0f * p0.y + p1.y) / 3.0f};
        Point c2 = {(p0.x + 2.0f * p1.x) / 3.0f, (p0.y + 2.0f * p1.y) / 3.0f};
        out.push_back({p0, c1, c2, p1, chain.level});
        return;
    }

    std::vector<float> a(n, 1.0f), b(n, 4.0f), c(n, 1.0f);
    std::vector<float> rx(n), ry(n);

    a[0] = 0.0f;
    b[0] = 2.0f;
    c[0] = 1.0f;
    rx[0] = chain.points[0].x + 2.0f * chain.points[1].x;
    ry[0] = chain.points[0].y + 2.0f * chain.points[1].y;

    for (int i = 1; i < n - 1; ++i) {
        rx[i] = 4.0f * chain.points[i].x + 2.0f * chain.points[i + 1].x;
        ry[i] = 4.0f * chain.points[i].y + 2.0f * chain.points[i + 1].y;
    }

    a[n - 1] = 2.0f;
    b[n - 1] = 7.0f;
    c[n - 1] = 0.0f;
    rx[n - 1] = 8.0f * chain.points[n - 1].x + chain.points[n].x;
    ry[n - 1] = 8.0f * chain.points[n - 1].y + chain.points[n].y;

    std::vector<float> c1x = solveTridiagonalGpu(a, b, c, rx);
    std::vector<float> c1y = solveTridiagonalGpu(a, b, c, ry);

    for (int i = 0; i < n; ++i) {
        Point p0 = chain.points[i];
        Point p3 = chain.points[i + 1];
        Point c1 = {c1x[i], c1y[i]};
        Point c2;
        if (i < n - 1) {
            c2 = {2.0f * p3.x - c1x[i + 1], 2.0f * p3.y - c1y[i + 1]};
        } else {
            c2 = {0.5f * (p3.x + c1x[n - 1]), 0.5f * (p3.y + c1y[n - 1])};
        }
        out.push_back({p0, c1, c2, p3, chain.level});
    }
}

static void appendClosedChain(const Chain& chain, std::vector<CubicBezier>& out)
{
    int n = static_cast<int>(chain.points.size());
    if (n < 3) {
        appendOpenChain(chain, out);
        return;
    }

    std::vector<float> rx(n), ry(n);
    for (int i = 0; i < n; ++i) {
        int next = (i + 1) % n;
        rx[i] = 4.0f * chain.points[i].x + 2.0f * chain.points[next].x;
        ry[i] = 4.0f * chain.points[i].y + 2.0f * chain.points[next].y;
    }

    std::vector<float> c1x = solveCyclicGpu(rx);
    std::vector<float> c1y = solveCyclicGpu(ry);

    for (int i = 0; i < n; ++i) {
        int next = (i + 1) % n;
        Point p0 = chain.points[i];
        Point p3 = chain.points[next];
        Point c1 = {c1x[i], c1y[i]};
        Point c2 = {2.0f * p3.x - c1x[next], 2.0f * p3.y - c1y[next]};
        out.push_back({p0, c1, c2, p3, chain.level});
    }
}

static std::vector<CubicBezier> buildBezierCurves(const std::vector<Chain>& chains)
{
    std::vector<CubicBezier> curves;
    for (const Chain& chain : chains) {
        if (chain.closed) appendClosedChain(chain, curves);
        else appendOpenChain(chain, curves);
    }
    return curves;
}

template <typename Plot>
static void plotCubicBezier(float x0, float y0, float x1, float y1,
                            float x2, float y2, float x3, float y3,
                            Plot plot, int depth = 0)
{
    float dx = x3 - x0;
    float dy = y3 - y0;
    float d1 = std::fabs((x1 - x3) * dy - (y1 - y3) * dx);
    float d2 = std::fabs((x2 - x3) * dy - (y2 - y3) * dx);
    float len = std::sqrt(dx * dx + dy * dy);

    if (depth >= 12 || len < 0.75f || (d1 + d2) <= 0.5f * len) {
        int ix0 = static_cast<int>(std::lround(x0));
        int iy0 = static_cast<int>(std::lround(y0));
        int ix1 = static_cast<int>(std::lround(x3));
        int iy1 = static_cast<int>(std::lround(y3));
        if (std::abs(ix1 - ix0) <= 1 && std::abs(iy1 - iy0) <= 1) {
            plot(ix0, iy0);
            plot(ix1, iy1);
            return;
        }
    }

    float x01 = 0.5f * (x0 + x1), y01 = 0.5f * (y0 + y1);
    float x12 = 0.5f * (x1 + x2), y12 = 0.5f * (y1 + y2);
    float x23 = 0.5f * (x2 + x3), y23 = 0.5f * (y2 + y3);
    float x012 = 0.5f * (x01 + x12), y012 = 0.5f * (y01 + y12);
    float x123 = 0.5f * (x12 + x23), y123 = 0.5f * (y12 + y23);
    float xm = 0.5f * (x012 + x123), ym = 0.5f * (y012 + y123);

    plotCubicBezier(x0, y0, x01, y01, x012, y012, xm, ym, plot, depth + 1);
    plotCubicBezier(xm, ym, x123, y123, x23, y23, x3, y3, plot, depth + 1);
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

    //fit bezier curves
    std::vector<CubicBezier> curves = buildBezierCurves(chains);
    std::printf("Total Bezier curves: %zu\n", curves.size());

    //draw image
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

    auto plot = [&](int x, int y) {
        if (x >= 0 && x < imgW && y >= 0 && y < imgH) {
            int idx = (y * imgW + x) * 3;
            rgb[idx] = 20;
            rgb[idx + 1] = 20;
            rgb[idx + 2] = 20;
        }
    };

    for (const CubicBezier& b : curves) {
        plotCubicBezier(b.p0.x * scale, b.p0.y * scale,
                        b.c1.x * scale, b.c1.y * scale,
                        b.c2.x * scale, b.c2.y * scale,
                        b.p3.x * scale, b.p3.y * scale, plot);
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
