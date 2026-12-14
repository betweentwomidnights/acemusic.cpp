#pragma once
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace acemusic {
struct Sampling {
    float temperature, top_p, penalty;
    int top_k, window;
    int draw(std::vector<float> scores, const std::vector<int> &history, std::mt19937 &rng) const {
        for (float s : scores)
            if (!std::isfinite(s))
                throw std::runtime_error("nonfinite LM logits");
        for (int i = std::max(0, int(history.size()) - window); i < int(history.size()); ++i) {
            float &s = scores.at(history[i]);
            s = s < 0 ? s * penalty : s / penalty;
        }
        std::vector<int> order(scores.size());
        std::iota(order.begin(), order.end(), 0);
        int k = std::min(top_k, int(order.size()));
        std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) {
            return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
        });
        if (temperature == 0)
            return order.front();
        std::vector<double> mass(k);
        for (int i = 0; i < k; i++)
            mass[i] = std::exp(double(scores[order[i]] - scores[order[0]]) / temperature);
        std::partial_sum(mass.begin(), mass.end(), mass.begin());
        auto end = std::lower_bound(mass.begin(), mass.end(), top_p * mass.back());
        double r = std::generate_canonical<double, 32>(rng) * (*end);
        return order[std::upper_bound(mass.begin(), end, r) - mass.begin()];
    }
};
} // namespace acemusic
