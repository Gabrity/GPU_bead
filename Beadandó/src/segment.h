#pragma once

#include <vector>

struct Segment {
    float x1, y1;
    float x2, y2;
    int level;
    int edgeA;
    int edgeB;
};

struct Point {
    float x, y;
};

struct Chain {
    int level;
    bool closed;
    std::vector<Point> points;
};

struct CubicBezier {
    Point p0, c1, c2, p3;
    int level;
};
