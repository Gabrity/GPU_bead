#pragma once

#include <string>
#include <vector>

struct Heightmap {
    std::vector<float> h;
    int width = 0;
    int height = 0;
    float minValue = 0.0f;
    float maxValue = 0.0f;
};

Heightmap makeSampleHeightmap();

// Text format: values separated by whitespace, rows separated by line breaks.
// Empty lines are skipped, so both single and double line breaks between rows work.
// Returns false and fills `error` on I/O or format problems (e.g. ragged rows).
bool loadHeightmap(const std::string& path, Heightmap& out, std::string& error);
