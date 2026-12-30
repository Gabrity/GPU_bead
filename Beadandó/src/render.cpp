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

template <typename Plot>
static void plotCubicBezier(float x0, float y0, float x1, float y1,
                            float x2, float y2, float x3, float y3,
                            Plot plot, int depth = 0)
{
    // Subdivide with De Casteljau until control points lie within half a pixel of the chord.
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

void saveContoursPng(const Heightmap& map, const std::vector<CubicBezier>& curves,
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

    stbi_write_png(path, imgW, imgH, 3, rgb.data(), imgW * 3);
    std::printf("Saved %s (%d x %d)\n", path, imgW, imgH);
}
