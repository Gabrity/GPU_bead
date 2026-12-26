#include "heightmap.h"

#include <algorithm>
#include <fstream>
#include <sstream>

Heightmap makeSampleHeightmap()
{
    Heightmap map;
    map.width = 10;
    map.height = 10;
    map.h = {
        100, 100, 100, 100, 100, 100, 100, 100, 100, 100,
        100, 110, 120, 130, 140, 140, 130, 120, 110, 100,
        100, 120, 140, 160, 180, 180, 160, 140, 120, 100,
        100, 130, 160, 190, 220, 220, 190, 160, 130, 100,
        100, 140, 180, 220, 300, 300, 220, 180, 140, 100,
        100, 140, 180, 220, 300, 300, 220, 180, 140, 100,
        100, 130, 160, 190, 220, 220, 190, 160, 130, 100,
        100, 120, 140, 160, 180, 180, 160, 140, 120, 100,
        100, 110, 120, 130, 140, 140, 130, 120, 110, 100,
        100, 100, 100, 100, 100, 100, 100, 100, 100, 100,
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
