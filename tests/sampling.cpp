#include "sampling.h"
#include <limits>

int main() {
    using acemusic::Sampling;
    std::mt19937 a(37), b(37);
    Sampling greedy{0, 1, 2, 3, 2};
    if (greedy.draw({2, 2, 1}, {}, a) != 0) return 1;
    if (greedy.draw({4, 1.5f}, {0, 0}, a) != 1) return 2;
    if (greedy.draw({-1, -1.5f}, {0}, a) != 1) return 3;
    if (greedy.draw({2, 1}, {0, 1, 1}, a) != 0) return 4;
    Sampling random{1, .95f, 1, 2, 0};
    int seen = 0;
    for (int i = 0; i < 100; ++i) {
        int id = random.draw({3, 3, 3}, {}, a);
        if (id > 1 || id != random.draw({3, 3, 3}, {}, b)) return 5;
        seen |= 1 << id;
    }
    if (seen != 3) return 6;
    random.top_p = .4f;
    for (int i = 0; i < 100; ++i)
        if (random.draw({1, 2, 2}, {}, a) != 1) return 7;
    try {
        random.draw({std::numeric_limits<float>::quiet_NaN()}, {}, a);
        return 8;
    } catch (const std::runtime_error &) {}
    return 0;
}
