#pragma once

#include <vector>

#include "heightmap.h"
#include "segment.h"

void saveContoursPng(const Heightmap& map, const std::vector<CubicBezier>& curves,
                     const char* path);
