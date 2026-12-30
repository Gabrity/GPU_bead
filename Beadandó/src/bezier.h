#pragma once

#include <vector>

#include "segment.h"

std::vector<CubicBezier> buildBezierCurves(const std::vector<Chain>& chains);
