#pragma once

#include <vector>

#include "heightmap.h"
#include "segment.h"

void saveContoursPng(const Heightmap& map, const std::vector<Segment>& segments,
                     const char* path);
