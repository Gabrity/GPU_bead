#include <cuda_runtime.h>

#include "segment.h"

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
