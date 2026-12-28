#include <cstdio>

#include "heightmap.h"

int runGpuTest();

int main()
{
    Heightmap map = makeSampleHeightmap();
    std::printf("sample: %d x %d, min %.3f m, max %.3f m\n", map.width, map.height,
                map.minValue, map.maxValue);
    return runGpuTest();
}
