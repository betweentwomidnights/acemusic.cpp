#include "score_transform.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

int main(int argc, char** argv) try {
    if (argc != 5)
        throw std::runtime_error("usage: acemusic-score input.abc output.abc tempo-factor semitones");
    std::ifstream input(std::filesystem::u8path(argv[1]), std::ios::binary);
    if (!input) throw std::runtime_error("cannot open input score");
    std::string score{std::istreambuf_iterator<char>(input), {}};
    const auto shift = std::stoi(argv[4]);
    const auto factor = std::stod(argv[3]);
    if (shift) score = acemusic::transpose_abc(score, shift);
    if (factor != 1.) score = acemusic::scale_abc_tempo(score, factor);
    std::ofstream output(std::filesystem::u8path(argv[2]), std::ios::binary);
    output << score;
    output.close();
    if (!output) throw std::runtime_error("cannot write edited score");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
