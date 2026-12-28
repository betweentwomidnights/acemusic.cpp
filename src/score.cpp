#include "score_transform.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string_view>

int main(int argc, char** argv) try {
    const bool rephrase = argc == 4 && std::string_view(argv[3]) == "--rephrase-6-8";
    if (argc != 5 && !rephrase)
        throw std::runtime_error("usage: acemusic-score input.abc output.abc {tempo-factor semitones | --rephrase-6-8}");
    std::ifstream input(std::filesystem::u8path(argv[1]), std::ios::binary);
    if (!input) throw std::runtime_error("cannot open input score");
    std::string score{std::istreambuf_iterator<char>(input), {}};
    if (rephrase) {
        score = acemusic::rephrase_abc_6_8(score);
    } else {
        const auto shift = std::stoi(argv[4]);
        const auto factor = std::stod(argv[3]);
        if (shift) score = acemusic::transpose_abc(score, shift);
        if (factor != 1.) score = acemusic::scale_abc_tempo(score, factor);
    }
    std::ofstream output(std::filesystem::u8path(argv[2]), std::ios::binary);
    output << score;
    output.close();
    if (!output) throw std::runtime_error("cannot write edited score");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
