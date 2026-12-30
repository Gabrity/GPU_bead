#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include "heightmap.h"
#include "segment.h"

void countSegmentsPerCell(const float* heights, int width, int height,
                   int firstLevel, int lastLevel, int* counts);
void scanCounts(const int* counts, int* offsets, int count);
void writeSegments(const float* heights, int width, int height,
                   int firstLevel, int lastLevel,
                   const int* offsets, Segment* segments);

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

    for (const Segment& s : segments) {
        drawLine(rgb, imgW, imgH,
                 static_cast<int>(std::lround(s.x1 * scale)),
                 static_cast<int>(std::lround(s.y1 * scale)),
                 static_cast<int>(std::lround(s.x2 * scale)),
                 static_cast<int>(std::lround(s.y2 * scale)));
    }

    stbi_write_png("contours.png", imgW, imgH, 3, rgb.data(), imgW * 3);
    std::printf("Saved contours.png (%d x %d)\n", imgW, imgH);

    cudaFree(gpuSegments);
    cudaFree(gpuOffsets);
    cudaFree(gpuCountsPerCell);
    cudaFree(gpuHeights);
}
