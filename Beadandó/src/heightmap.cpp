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
