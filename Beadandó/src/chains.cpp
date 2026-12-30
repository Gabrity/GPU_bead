#include "chains.h"

#include <algorithm>
#include <map>
#include <utility>

using EdgeKey = std::pair<int, int>;

static int findNextSegment(const std::map<EdgeKey, std::vector<int>>& byEdge,
                           const std::vector<bool>& used,
                           int level, int edge)
{
    auto it = byEdge.find({level, edge});
    if (it == byEdge.end()) return -1;
    for (int idx : it->second) {
        if (!used[idx]) return idx;
    }
    return -1;
}

std::vector<Chain> buildChains(const std::vector<Segment>& segments)
{
    std::map<EdgeKey, std::vector<int>> byEdge;
    for (int i = 0; i < static_cast<int>(segments.size()); ++i) {
        byEdge[{segments[i].level, segments[i].edgeA}].push_back(i);
        byEdge[{segments[i].level, segments[i].edgeB}].push_back(i);
    }

    std::vector<bool> used(segments.size(), false);
    std::vector<Chain> chains;

    for (int start = 0; start < static_cast<int>(segments.size()); ++start) {
        if (used[start]) continue;

        const Segment& s0 = segments[start];
        used[start] = true;

        Chain chain;
        chain.level = s0.level;
        chain.closed = false;
        chain.points.push_back({s0.x1, s0.y1});
        chain.points.push_back({s0.x2, s0.y2});

        int startEdge = s0.edgeA;
        int curEdge = s0.edgeB;

        while (true) {
            int next = findNextSegment(byEdge, used, chain.level, curEdge);
            if (next == -1) break;

            used[next] = true;
            const Segment& s = segments[next];
            if (s.edgeA == curEdge) {
                chain.points.push_back({s.x2, s.y2});
                curEdge = s.edgeB;
            } else {
                chain.points.push_back({s.x1, s.y1});
                curEdge = s.edgeA;
            }

            if (curEdge == startEdge) {
                chain.closed = true;
                chain.points.pop_back();
                break;
            }
        }

        if (!chain.closed) {
            std::reverse(chain.points.begin(), chain.points.end());
            curEdge = startEdge;
            while (true) {
                int next = findNextSegment(byEdge, used, chain.level, curEdge);
                if (next == -1) break;

                used[next] = true;
                const Segment& s = segments[next];
                if (s.edgeA == curEdge) {
                    chain.points.push_back({s.x2, s.y2});
                    curEdge = s.edgeB;
                } else {
                    chain.points.push_back({s.x1, s.y1});
                    curEdge = s.edgeA;
                }
            }
        }

        chains.push_back(std::move(chain));
    }

    return chains;
}
