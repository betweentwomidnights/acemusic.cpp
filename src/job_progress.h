#pragma once
#include "render.h"
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string_view>

namespace acemusic {
struct JobProgress {
    std::string stage;
    uint32_t step = 0, total = 0, percent = 0;
};

inline std::filesystem::path job_progress_path(const std::filesystem::path& dir) {
    return dir / "progress.tsv";
}

// Overall phase weights are independent of the per-phase counters. Like SA3,
// reserve the last tenth for waveform decode and report 100 only with a result.
inline StageProgress job_progress_writer(const std::filesystem::path& dir) {
    const auto path = job_progress_path(dir);
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) return {};
    return [path](const char* stage, uint32_t step, uint32_t total) {
        struct Phase { std::string_view name; uint32_t begin, end; };
        constexpr Phase phases[] = {{"transcribe", 1, 8}, {"plan", 8, 13}, {"abc", 13, 30},
            {"encode", 30, 38}, {"music", 38, 65}, {"condition", 65, 70},
            {"flow", 70, 90}, {"decode", 90, 99}};
        for (const auto& phase : phases) {
            if (stage != phase.name) continue;
            const auto percent = phase.begin + (total ? (phase.end - phase.begin) * uint64_t(step) / total : 0);
            std::ofstream out(path, std::ios::app);
            out << stage << '\t' << step << '\t' << total << '\t' << percent << '\n';
            break;
        }
    };
}

// Workers append complete lines. A poll may see a partially written last line.
inline void read_job_progress(const std::filesystem::path& path, JobProgress& latest) {
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line) && !in.eof()) {
        JobProgress value;
        std::istringstream row(line);
        if (row >> value.stage >> value.step >> value.total >> value.percent &&
                value.step <= value.total && value.percent < 100 && value.percent >= latest.percent) {
            latest = std::move(value);
        }
    }
}
}
