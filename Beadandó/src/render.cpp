#include "render.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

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

void saveContoursPng(const Heightmap& map, const std::vector<Segment>& segments,
                     const char* path)
{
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

    stbi_write_png(path, imgW, imgH, 3, rgb.data(), imgW * 3);
    std::printf("Saved %s (%d x %d)\n", path, imgW, imgH);
}

void printContoursAscii(const Heightmap& map, const std::vector<Segment>& segments)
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
