#include "flash_tokenizer.h"
#include "sample.h"
#include "stage_process.h"
#include "job_progress.h"
#include "yyjson.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <iomanip>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <sstream>

namespace fs = std::filesystem;
namespace {

constexpr const char* instruction = "Generate audio semantic tokens based on the given conditions:";
constexpr size_t latent_frame_bytes = 128 * sizeof(float);
const std::array<std::string, 6> plan_fields{"bpm", "caption", "duration", "keyscale", "language", "timesignature"};

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

std::string trim(const std::string& text) {
    const auto start = text.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) return {};
    return text.substr(start, text.find_last_not_of(" \t\r\n") - start + 1);
}

std::string text(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path.u8string());
    return {std::istreambuf_iterator<char>(in), {}};
}

void write(const fs::path& path, const char* data, size_t size) {
    std::ofstream out(path, std::ios::binary);
    out.write(data, size);
    out.close();
    if (!out) throw std::runtime_error("cannot write " + path.u8string());
}

void write(const fs::path& path, const std::string& data) {
    write(path, data.data(), data.size());
}

void write_ids(const fs::path& path, const std::vector<uint32_t>& ids) {
    write(path, reinterpret_cast<const char*>(ids.data()), ids.size() * sizeof(uint32_t));
}

std::map<std::string, std::string> read_plan(const std::string& yaml) {
    std::map<std::string, std::string> fields;
    std::istringstream input(yaml);
    std::string active;
    for (std::string line; std::getline(input, line);) {
        if (line.empty() || line.front() == ' ' || line.front() == '\t') {
            const auto continuation = trim(line);
            if (!active.empty() && !continuation.empty()) {
                auto& value = fields.at(active);
                if (!value.empty()) value += ' ';
                value += continuation;
            }
            continue;
        }
        active.clear();
        const auto separator = line.find(':');
        if (separator == std::string::npos) continue;
        const auto key = trim(line.substr(0, separator));
        if (std::find(plan_fields.begin(), plan_fields.end(), key) == plan_fields.end()) continue;
        active = key;
        fields[key] = trim(line.substr(separator + 1));
        if (fields[key] == ">" || fields[key] == ">-") fields[key].clear();
    }
    for (auto& item : fields) {
        auto& scalar = item.second;
        if (scalar.size() > 1 && scalar.front() == '\'' && scalar.back() == '\'') {
            scalar = scalar.substr(1, scalar.size() - 2);
            for (size_t i = 0; (i = scalar.find("''", i)) != std::string::npos; ++i) scalar.erase(i, 1);
        } else if (scalar.size() > 1 && scalar.front() == '"' && scalar.back() == '"') {
            std::istringstream quoted(scalar);
            quoted >> std::quoted(scalar);
        }
    }
    return fields;
}

std::string abc_header(const std::string& score, const std::string& tag) {
    std::istringstream lines(score);
    for (std::string line; std::getline(lines, line);)
        if (line.rfind(tag, 0) == 0) return trim(line.substr(tag.size()));
    return {};
}

double abc_bpm(const std::string& score) {
    const auto tempo = abc_header(score, "Q:");
    const auto slash = tempo.find('/');
    const auto equal = tempo.find('=');
    if (slash == std::string::npos || equal == std::string::npos || slash > equal) return 0;
    const double bpm = std::stod(tempo.substr(equal + 1)) * 4 * std::stod(tempo.substr(0, slash)) /
                       std::stod(tempo.substr(slash + 1, equal - slash - 1));
    return std::isfinite(bpm) && bpm > 0 ? bpm : 0;
}

std::pair<int, bool> abc_pitch(std::string key) {
    key = trim(key);
    require(!key.empty(), "missing key");
    const auto root = std::string("CDEFGAB").find(static_cast<char>(std::toupper(static_cast<unsigned char>(key[0]))));
    require(root != std::string::npos, "invalid score key");
    constexpr int pitches[] = {0, 2, 4, 5, 7, 9, 11};
    int pitch = pitches[root];
    auto mode = trim(key.substr(1));
    if (mode.rfind("#", 0) == 0 || mode.rfind("b", 0) == 0) {
        pitch += mode.front() == '#' ? 1 : -1;
        mode = trim(mode.substr(1));
    }
    const bool minor = mode == "m" || mode == "min" || mode == "minor";
    require(minor || mode.empty() || mode == "maj" || mode == "major", "invalid key mode");
    return {(pitch + 12) % 12, minor};
}

std::string number(double value) {
    std::ostringstream out;
    out << value;
    return out.str();
}

std::string abc_key_name(int pitch, bool minor) {
    constexpr const char* major_names[] = {"C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"};
    constexpr const char* minor_names[] = {"Cm", "C#m", "Dm", "Ebm", "Em", "Fm", "F#m", "Gm", "G#m", "Am", "Bbm", "Bm"};
    return minor ? minor_names[pitch] : major_names[pitch];
}

std::string score_header(double bpm, const std::string& key, int meter, int denominator) {
    std::string header = "X:1\nT:\nM:" + std::to_string(meter) + "/" + std::to_string(denominator) +
        "\nL:1/32\nQ:1/4=" + number(bpm) +
        "\nV: Vocal clef=treble name=\"Vocal Melody\" snm=\"Vocal\""
        "\nV: Ins clef=treble name=\"Ins Melody\" snm=\"Inst.\"\n";
    if (!key.empty()) {
        const auto [pitch, minor] = abc_pitch(key);
        header += "K:" + abc_key_name(pitch, minor) + "\n";
    }
    return header;
}

std::string plan_yaml(const std::map<std::string, std::string>& fields) {
    std::string plan;
    for (const auto& key : plan_fields) {
        const auto found = fields.find(key);
        if (found == fields.end()) continue;
        auto value = found->second;
        if (value.empty() || value.find(": ") != std::string::npos || value.find(" #") != std::string::npos ||
            std::string("#[{!&*'\"><|%@`").find(value[0]) != std::string::npos || value.back() == ':') {
            for (size_t i = 0; (i = value.find('\'', i)) != std::string::npos; i += 2) value.insert(i, "'");
            value = "'" + value + "'";
        }
        plan += key + ": " + value + "\n";
    }
    return plan;
}

std::string tool(const fs::path& bin, std::string name) {
#ifdef _WIN32
    name += ".exe";
#endif
    return (bin / name).u8string();
}

struct Options {
    std::map<std::string, std::string> flags;
    std::set<std::string> switches;
    std::string caption;

    std::string get(const std::string& flag, const std::string& fallback = {}) const {
        const auto it = flags.find(flag);
        return it == flags.end() ? fallback : it->second;
    }

    bool yes(const std::string& flag) const { return switches.count(flag) != 0; }
};

Options parse(int argc, char** argv) {
    const std::set<std::string> values{
        "models", "bin", "out", "plan", "seconds", "max-seconds", "bpm", "key", "meter", "meter-denominator", "language", "lyrics",
        "seed", "steps", "solver", "max-tokens", "audio-from", "semantic-model", "vae-encoder",
        "vae-device", "vae-threads", "vae", "translator", "crossfade-ms",
        "audio-prefix-tokens", "audio-prefix-latents", "restore-source",
        "score", "score-prefix", "max-score-tokens", "cover", "arrange-from", "transcriber", "transcription-model"
    };
    const std::set<std::string> switches{"greedy", "plan-only", "keep-reconstructed-opening", "no-gain-match", "generate-score", "transcribe-only", "edit-score", "report-progress"};
    Options opts;
    bool positional = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (!positional && arg == "--") { positional = true; continue; }
        if (!positional && arg.rfind("--", 0) == 0) {
            const auto flag = arg.substr(2);
            if (switches.count(flag)) opts.switches.insert(flag);
            else if (values.count(flag) && i + 1 < argc) opts.flags[flag] = argv[++i];
            else throw std::runtime_error("unknown option or missing argument: " + arg);
        } else {
            require(opts.caption.empty(), "expected one caption");
            opts.caption = arg;
        }
    }
    require(!opts.get("out").empty() && !opts.caption.empty(), "supply --out and a caption");
    return opts;
}

constexpr const char* disable_cuda_graphs = "GGML_CUDA_DISABLE_GRAPHS";

bool set_direct_cuda(bool direct) {
#ifdef _WIN32
    return _putenv_s(disable_cuda_graphs, direct ? "1" : "") == 0;
#else
    return (direct ? setenv(disable_cuda_graphs, "1", 1) : unsetenv(disable_cuda_graphs)) == 0;
#endif
}

void run_render_worker(std::vector<std::string> args) {
    // The driver is single-threaded. Set the child's CUDA policy around the spawn
    // and restore it before the LM runs again, including after the raw encoders.
    if (std::getenv(disable_cuda_graphs)) {
        acemusic::run_process(std::move(args));
        return;
    }
    require(set_direct_cuda(true), "could not disable CUDA graphs for the render worker");
    try {
        acemusic::run_process(std::move(args));
    } catch (...) {
        set_direct_cuda(false);
        throw;
    }
    require(set_direct_cuda(false), "could not restore the LM CUDA graph setting");
}

std::vector<uint32_t> sample_subprocess(const fs::path& bin, const fs::path& out, const fs::path& model,
                                        const std::string& stage, const std::vector<int32_t>& ids,
                                        const std::vector<float>& noise, size_t limit, uint32_t seed, bool greedy,
                                        bool* ended_on_eos) {
    const auto request = out / "lm-request.bin";
    const auto output = out / "lm-result.i32";
    {
        std::ofstream stream(request, std::ios::binary);
        const auto count = static_cast<uint32_t>(ids.size());
        stream.write(reinterpret_cast<const char*>(&count), sizeof(count));
        stream.write(reinterpret_cast<const char*>(ids.data()), ids.size() * sizeof(int32_t));
        stream.write(reinterpret_cast<const char*>(noise.data()), (ids.size() + limit) * 2048 * sizeof(float));
        stream.close();
        require(static_cast<bool>(stream), "cannot write LM request");
    }
    std::vector<std::string> args{tool(bin, "acemusic-lm"), model.u8string(), request.u8string(),
                                  output.u8string(), stage, std::to_string(limit), std::to_string(seed), "128",
                                  greedy ? "0" : stage == "abc" ? "0.7" : "1"};
    const auto stop_file = out / "music-stop.txt";
    if (ended_on_eos) args.push_back(stop_file.u8string());
    acemusic::run_process(std::move(args));
    if (ended_on_eos) {
        const auto stop = text(stop_file);
        require(stop == "eos" || stop == "limit", "invalid music stopping result");
        *ended_on_eos = stop == "eos";
    }
    fs::remove(request);
    const auto raw = text(output);
    fs::remove(output);
    require(raw.size() % 4 == 0, "invalid LM response");
    std::vector<uint32_t> result(raw.size() / 4);
    if (!raw.empty()) std::memcpy(result.data(), raw.data(), raw.size());
    return result;
}

void generate(const Options& opts, const fs::path& executable) {
    const bool separate_duration = opts.flags.count("max-seconds") != 0;
    double explicit_target = 0.0, explicit_ceiling = 0.0;
    if (separate_duration) {
        require(opts.flags.count("seconds") != 0, "--max-seconds requires --seconds");
        const auto seconds = [](const std::string& value) {
            size_t used = 0;
            const double result = std::stod(value, &used);
            require(used == value.size() && result >= .08 && result <= 600,
                    "target and maximum duration must be 0.08-600 seconds");
            return result;
        };
        explicit_target = seconds(opts.get("seconds"));
        explicit_ceiling = seconds(opts.get("max-seconds"));
        require(explicit_target <= explicit_ceiling, "target duration must not exceed maximum duration");
    }
    const auto models = fs::u8path(opts.get("models", "models"));
    const auto bin = fs::u8path(opts.get("bin", fs::absolute(executable).parent_path().u8string()));
    const auto out = fs::u8path(opts.get("out"));
    fs::create_directories(out);
    if (opts.yes("report-progress")) {
        std::ofstream file(acemusic::job_progress_path(out));
    }
    const auto progress = opts.yes("report-progress") ? acemusic::job_progress_writer(out) : acemusic::StageProgress{};
    const auto cover = opts.get("cover");
    const auto arrange = opts.get("arrange-from");
    const auto score_path = opts.get("score", opts.get("score-prefix"));
    std::string score = score_path.empty() ? "" : trim(text(fs::u8path(score_path)));
    double source_duration = 0;
    if (!cover.empty() || !arrange.empty()) {
        const auto audio = cover.empty() ? arrange : cover;
        const auto transcriber = opts.get("transcriber");
        const auto model = opts.get("transcription-model");
        require(!transcriber.empty() && !model.empty(), "native transcriber and model are required");
        const auto output = out / "transcription.abc";
        const auto events = out / "events.json";
        if (progress) progress("transcribe", 0, 0);
        acemusic::run_process({transcriber, "--model", model, "--audio", audio, "--output",
             output.u8string(), "--full", "--events", events.u8string(),
             "--midi", (out / "transcription.mid").u8string()});
        if (opts.yes("transcribe-only")) return;
        score = trim(text(output));
        const auto event_text = text(events);
        const std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)> doc(
            yyjson_read(event_text.data(), event_text.size(), 0), yyjson_doc_free);
        require(static_cast<bool>(doc), "invalid transcription events");
        source_duration = yyjson_get_num(yyjson_obj_get(yyjson_doc_get_root(doc.get()), "duration_seconds"));
    }
    if (opts.yes("edit-score")) {
        const auto bpm = opts.get("bpm");
        const auto key = opts.get("key");
        require(!score.empty() && (!bpm.empty() || !key.empty()), "--edit-score requires an ABC score and BPM or key");
        const auto original_bpm = bpm.empty() ? 0 : abc_bpm(score);
        require(bpm.empty() || original_bpm > 0, "score has no usable Q: tempo");
        const auto factor = bpm.empty() ? 1.0 : std::stod(bpm) / original_bpm;
        int shift = 0;
        if (!key.empty()) {
            const auto [from, from_minor] = abc_pitch(abc_header(score, "K:"));
            const auto [to, to_minor] = abc_pitch(key);
            require(from_minor == to_minor, "transposition preserves major/minor mode");
            shift = (to - from + 18) % 12 - 6;
        }
        const auto before = out / "score-original.abc";
        const auto after = out / "score-edited.abc";
        write(before, score);
        acemusic::run_process({tool(bin, "acemusic-score"), before.u8string(), after.u8string(),
                               number(factor), std::to_string(shift)});
        score = trim(text(after));
        if (!bpm.empty()) require(std::abs(abc_bpm(score) - std::stod(bpm)) <= .05,
                                  "score beat unit cannot express the requested BPM exactly");
        if (!cover.empty()) source_duration /= factor;
    }
    const bool use_score = !score.empty() || opts.yes("generate-score");
    const auto lm = models / "lm-int8.gguf";
    acemusic::FlashTokenizer tokenizer(models / "lm-int8" / "tokenizer.json");
    const auto seed = static_cast<uint32_t>(std::stoul(opts.get("seed", "42")));
    const bool greedy = opts.yes("greedy");
    const bool separate_lm = std::getenv("ACEMUSIC_LM_SUBPROCESS") != nullptr;
    acemusic::SamplingSession sampler(lm.u8string());
    std::mt19937 noise_engine(42);
    std::normal_distribution<float> noise_sample(0, 1 / std::sqrt(2048.0f));
    std::vector<float> noise;
    const auto sample = [&](const std::string& stage, const std::string& text,
                            const std::vector<uint32_t>& codes, size_t limit,
                            bool* ended_on_eos = nullptr) -> std::vector<uint32_t> {
        const auto prompt = tokenizer.encode(text);
        std::vector<int32_t> ids(prompt.begin(), prompt.end());
        for (const auto code : codes) ids.push_back(static_cast<int32_t>(248077 + code));
        require(!ids.empty() && ids.size() + limit <= 32768, "LM request exceeds its context");
        // Each pass uses the same deterministic noise prefix as a standalone LM call.
        const auto used = (ids.size() + limit) * 2048;
        if (used > noise.size()) {
            const auto previous = noise.size();
            noise.resize(used);
            std::generate(noise.begin() + previous, noise.end(), [&] { return noise_sample(noise_engine); });
        }
        if (separate_lm)
            return sample_subprocess(bin, out, lm, stage, ids, noise, limit, seed, greedy, ended_on_eos);
        acemusic::StageProgress report;
        if (progress) {
            progress(stage.c_str(), 0, 0);
            report = [&](const char*, uint32_t step, uint32_t total) { progress(stage.c_str(), step, total); };
        }
        const float temperature = greedy ? 0.f : stage == "abc" ? .7f : 1.f;
        const auto result = sampler.sample(stage, ids.data(), noise.data(), static_cast<int>(ids.size()),
                                           static_cast<int>(limit), seed, 128, temperature, report);
        if (ended_on_eos) *ended_on_eos = result.ended_on_eos;
        return {result.ids.begin(), result.ids.end()};
    };
    const auto lyrics_path = opts.get("lyrics");
    const auto lyrics = lyrics_path.empty() ? std::string{} : text(fs::u8path(lyrics_path));
    const auto lyric_chat = trim(lyrics).empty() ? "[Instrumental]" : trim(lyrics);
    const std::string chat = std::string("<|im_start|>system\n# Instruction\n") + instruction +
        "<|im_end|>\n<|im_start|>user\n# Caption\n" + trim(opts.caption) +
        "\n\n# Lyric\n" + lyric_chat + "\n\n\n# Reference\nnone\nuse_abc: " + (use_score ? "true" : "false") +
        "<|im_end|>\n<|im_start|>assistant\n";

    std::map<std::string, std::string> fields;
    const auto plan_path = opts.get("plan");
    if (plan_path.empty()) {
        const auto tempo = abc_bpm(score);
        const auto bpm = opts.get("bpm", tempo > 0 ? number(tempo) : "");
        const auto opening = bpm.empty() ? "" : "<think>\nbpm: " + bpm + "\n";
        const auto reply = opening + tokenizer.decode(sample("plan", chat + opening, {}, 1024));
        write(out / "planner.txt", reply);
        const auto end = reply.find("</think>");
        require(end != std::string::npos, "incomplete model plan; see planner.txt");
        fields = read_plan(reply.substr(0, end));
    } else {
        fields = read_plan(text(fs::u8path(plan_path)));
    }
    if (const double bpm = abc_bpm(score); bpm > 0) fields["bpm"] = number(bpm);
    if (auto key = abc_header(score, "K:"); !key.empty()) {
        const bool minor = key.back() == 'm';
        if (minor) key.pop_back();
        fields["keyscale"] = key + (minor ? " minor" : " major");
    }
    if (const auto meter = abc_header(score, "M:"); meter.find('/') != std::string::npos)
        fields["timesignature"] = meter.substr(0, meter.find('/'));
    for (const auto& [flag, key] : {std::pair{"bpm", "bpm"}, {"key", "keyscale"}, {"meter", "timesignature"}, {"language", "language"}})
        if (!opts.get(flag).empty()) fields[key] = opts.get(flag);
    const auto duration = separate_duration ? explicit_target
        : std::stod(opts.get("seconds", !cover.empty() && source_duration > 0 ? number(source_duration) : fields["duration"]));
    require(duration >= .08 && duration <= 600, "duration must be 0.08-600 seconds");
    const auto ceiling = separate_duration ? explicit_ceiling : duration;
    fields["duration"] = number(duration);
    auto plan = plan_yaml(fields);
    require(arrange.empty() || duration > source_duration, "arrangement duration must exceed the opening WAV");
    auto prefix = chat + "<think>\n" + plan + "</think>";
    if (use_score) {
        prefix += "\n<abc>\n";
        if (opts.yes("generate-score") || !arrange.empty() || !opts.get("score-prefix").empty()) {
            const auto requested_bpm = opts.get("bpm");
            const auto requested_key = opts.get("key");
            const bool fresh_score = score.empty() && opts.yes("generate-score");
            const bool guided = fresh_score && (!requested_bpm.empty() || !requested_key.empty());
            auto opening = score.empty() ? "" : score + "\n";
            if (guided) {
                const double bpm = requested_bpm.empty() ? std::stod(fields.at("bpm")) : std::stod(requested_bpm);
                const int meter = std::stoi(opts.get("meter", "4"));
                const int denominator = std::stoi(opts.get("meter-denominator", "4"));
                require(std::isfinite(bpm) && bpm > 0 && bpm <= 400, "score BPM must be in (0, 400]");
                require(meter > 0 && meter <= 32 &&
                    (denominator == 2 || denominator == 4 || denominator == 8 || denominator == 16),
                    "invalid score time signature");
                opening = score_header(bpm, requested_key, meter, denominator);
            }
            const auto limit = std::stoul(opts.get("max-score-tokens", "8192"));
            require(limit > 0 && limit <= 8192, "invalid ABC token budget");
            const auto generated = tokenizer.decode(sample("abc", prefix + opening, {}, limit));
            const auto end = generated.find("</abc>");
            auto suffix = trim(generated.substr(0, end));
            if ((!guided && !opening.empty()) || end == std::string::npos) {
                const auto bar = suffix.find_last_of('|');
                require(bar != std::string::npos, "no complete generated ABC bar");
                suffix = suffix.substr(0, bar + 1);
            }
            require(!suffix.empty(), "no generated ABC score");
            score = opening + suffix;
            if (fresh_score) {
                require(suffix.find('|') != std::string::npos, "no complete generated ABC bar");
                const auto actual_bpm = abc_bpm(score);
                require(actual_bpm > 0.0, "planned score is missing a valid tempo");
                require(requested_bpm.empty() || std::abs(actual_bpm - std::stod(requested_bpm)) <= .01,
                    "planned score does not match the requested BPM");
                const auto actual_key = abc_pitch(abc_header(score, "K:"));
                require(requested_key.empty() || actual_key == abc_pitch(requested_key),
                    "planned score does not match the requested key");
                if (guided) {
                    // A guided score must use the supplied header, with an optional key completed by Flash.
                    require(abc_header(suffix, "X:").empty(), "Flash restarted the score; try another seed");
                    require(abc_header(suffix, "Q:").empty() && suffix.find("[Q:") == std::string::npos,
                        "Flash changed the planned score tempo; try another seed");
                    require(requested_key.empty() || abc_header(suffix, "K:").empty(),
                        "Flash changed the planned score key; try another seed");
                }
                if (requested_bpm.empty()) fields["bpm"] = number(actual_bpm);
                if (requested_key.empty()) {
                    auto key = abc_key_name(actual_key.first, actual_key.second);
                    if (actual_key.second) key.pop_back();
                    fields["keyscale"] = key + (actual_key.second ? " minor" : " major");
                }
                const auto meter = abc_header(score, "M:");
                if (const auto slash = meter.find('/'); slash != std::string::npos)
                    fields["timesignature"] = meter.substr(0, slash);
                plan = plan_yaml(fields);
                prefix = chat + "<think>\n" + plan + "</think>\n<abc>\n";
            }
        }
        write(out / "score.abc", score + "\n");
        prefix += score + "\n</abc>";
    }
    write(out / "plan.yaml", plan);
    std::cout << plan;
    prefix += "\n\n";
    write(out / "prefix.txt", prefix);
    if (opts.yes("plan-only")) return;

    const auto source = opts.get("audio-from");
    auto token_path = fs::u8path(opts.get("audio-prefix-tokens"));
    auto latent_path = fs::u8path(opts.get("audio-prefix-latents"));
    auto restore = opts.get("restore-source", source);
    if (!source.empty()) {
        require(token_path.empty() && latent_path.empty(), "choose raw WAV or pre-encoded prefixes");
        for (const auto* flag : {"semantic-model", "vae-encoder", "vae", "translator"})
            require(!opts.get(flag).empty(), "raw audio requires semantic model, VAE encoder, VAE and translator");
        // The external VAE can use the same GPU as the LM.
        sampler.release();
        token_path = out / "source-tokens.i32";
        const auto dir = out / "source-latents";
        if (progress) progress("encode", 0, 0);
        run_render_worker({tool(bin, "acemusic-encode-tokens"), opts.get("semantic-model"), source, token_path.u8string()});
        run_render_worker({tool(bin, "acemusic-encode-latents"), source, "--out", dir.u8string(),
            "--vae-encoder", opts.get("vae-encoder"), "--vae", opts.get("vae"), "--translator", opts.get("translator"),
            "--vae-device", opts.get("vae-device", "cpu"), "--vae-threads", opts.get("vae-threads", "4"), "--bin", bin.u8string()});
        latent_path = dir / "audio-prefix.f32";
    }

    require(token_path.empty() == latent_path.empty(), "provide both prefix arrays");
    std::vector<uint32_t> music;
    size_t flow_frames = 0;
    if (!token_path.empty()) {
        const auto raw_ids = text(token_path);
        require(raw_ids.size() % 4 == 0, "invalid i32 prefix");
        music.resize(raw_ids.size() / 4);
        std::memcpy(music.data(), raw_ids.data(), raw_ids.size());
        const auto raw_latents = text(latent_path);
        const size_t frames = raw_latents.size() / latent_frame_bytes;
        require(raw_latents.size() % latent_frame_bytes == 0 &&
                (source.empty() ? frames == music.size() : (frames <= music.size() + 1 && music.size() <= frames + 1)),
                "token and latent prefix lengths disagree");
        music.resize(std::min(music.size(), frames));
        require(!music.empty() && std::all_of(music.begin(), music.end(), [](uint32_t id) { return id < 32768; }),
                "invalid music prefix");
        flow_frames = music.size();
        if (!source.empty() && flow_frames > 2) flow_frames -= std::min<size_t>(5, flow_frames - 2);
        if (flow_frames != frames) {
            latent_path = out / "flow-prefix.f32";
            write(latent_path, raw_latents.data(), flow_frames * latent_frame_bytes);
        }
    }
    require(restore.empty() || flow_frames > 0, "restoration requires an encoded prefix");
    const size_t prefix_frames = music.size();
    if (separate_duration && prefix_frames)
        require(duration > prefix_frames / 25.0, "target duration must exceed the encoded prefix");
    const auto maximum = std::stoul(opts.get("max-tokens", "15000"));
    require(maximum > 0 && maximum <= 15000, "invalid music token budget");
    auto duration_frames = static_cast<size_t>(ceiling * 25);
    if (separate_duration) {
        // Compare in seconds to account for rounding at exact frame boundaries.
        if ((duration_frames + 1) / 25.0 <= ceiling) ++duration_frames;
        if (duration_frames / 25.0 > ceiling) --duration_frames;
    }
    const size_t limit = std::min<size_t>(duration_frames, maximum);
    require(limit > prefix_frames, "maximum duration or token budget must exceed the encoded prefix");
    const auto budget = limit - prefix_frames;
    bool ended_on_eos = false;
    const auto codes = sample("music", prefix, music, budget, &ended_on_eos);
    sampler.release();
    std::vector<float>().swap(noise);
    require(ended_on_eos ? codes.size() < budget : codes.size() == budget, "invalid music stopping result");
    require(!codes.empty(), "model immediately ended music generation");
    const auto* finish_reason = ended_on_eos ? "eos" : maximum < duration_frames ? "token_limit" : "duration_limit";
    music.insert(music.end(), codes.begin(), codes.end());
    write_ids(out / "music.i32", music);
    std::ostringstream metadata;
    metadata << std::setprecision(std::numeric_limits<double>::max_digits10)
             << "{\"seed\":" << seed << ",\"music_frames\":" << music.size()
             << ",\"audio_prefix_frames\":" << prefix_frames << ",\"flow_prefix_frames\":" << flow_frames
             << ",\"width\":2048,\"target_duration\":" << duration << ",\"max_duration\":" << ceiling
             << ",\"finish_reason\":\"" << finish_reason << "\"}\n";
    write(out / "condition.json", metadata.str());

    const auto field = [&](const std::string& key, const std::string& fallback) {
        const auto it = fields.find(key);
        return it == fields.end() ? fallback : it->second;
    };
    auto language = trim(lyrics).empty() ? "zxx" : field("language", "und");
    require(language != "und" && language != "unknown", "supply --language for lyrics with no planned language");
    language = trim(language.substr(0, language.find(',')));
    auto meter = field("timesignature", "N/A");
    if (const auto pos = meter.find("time signature"); pos != std::string::npos) meter.erase(pos, 14);
    const std::string prompt = std::string("# Instruction\n") + instruction + "\n\n# Caption\n" +
        field("caption", opts.caption) + "\n\n# Metas\n- bpm: " + field("bpm", "N/A") +
        "\n- timesignature: " + trim(meter) + "\n- keyscale: " + field("keyscale", "N/A") +
        "\n- duration: " + number(std::ceil(duration)) + " seconds\n<|endoftext|>\n";
    const auto lyric = "# Languages\n" + language + "\n\n# Lyric\n" + lyrics + "<|endoftext|>\n";
    acemusic::FlashTokenizer dit(models / "dit" / "tokenizer" / "tokenizer.json");
    const auto condition_text = [&](const std::string& name, const std::string& value, size_t max) {
        auto ids = dit.encode(value);
        ids.resize(std::min(ids.size(), max));
        write(out / (name + ".txt"), value);
        write_ids(out / (name + ".i32"), ids);
    };
    condition_text("prompt", prompt, 512);
    condition_text("lyric", lyric, 2048);
    const auto dit_path = (models / "dit.gguf").u8string();
    std::vector<std::string> condition{tool(bin, "acemusic-condition"), dit_path};
    for (const auto* name : {"prompt.i32", "lyric.i32", "prompt.f32", "lyric.f32", "music.i32", "music.f32"})
        condition.push_back((out / name).u8string());
    if (progress) progress("condition", 0, 0);
    run_render_worker(std::move(condition));

    const auto latent = (out / "latent.f32").u8string();
    std::vector<std::string> flow{tool(bin, "acemusic-flow"), dit_path, out.u8string(), latent,
                                 std::to_string(seed), opts.get("steps", "15"), opts.get("solver", "ab3")};
    if (flow_frames) flow.push_back(latent_path.u8string());
    if (progress) progress("flow", 0, 0);
    run_render_worker(std::move(flow));
    const auto output = (out / "output.wav").u8string();
    std::vector<std::string> decode{tool(bin, "acemusic-decode"), (models / "decoder.gguf").u8string(), latent, output};
    if (!restore.empty() && !opts.yes("keep-reconstructed-opening")) {
        const auto fade = std::stod(opts.get("crossfade-ms", "30"));
        require(fade >= 0 && fade <= 1000, "--crossfade-ms must be between 0 and 1000");
        decode.insert(decode.end(), {"--restore", restore, std::to_string(flow_frames * 40), "--crossfade-ms",
                                      number(fade), "--reconstructed", (out / "reconstructed.wav").u8string()});
        if (opts.yes("no-gain-match")) decode.push_back("--no-gain-match");
    }
    if (progress) progress("decode", 0, 0);
    run_render_worker(std::move(decode));
    std::cout << output << '\n';
}

} // namespace

int main(int argc, char** argv) {
    fs::path out;
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") {
            std::cout << "usage: acemusic-generate CAPTION --out DIR [--seconds N] [--models DIR] [--bin DIR]\n"
                         "       [--max-seconds MAX for a separate hard ceiling]\n"
                         "       [--audio-from WAV --semantic-model MODEL --vae-encoder EXE --vae MODEL --translator MODEL]\n";
            return 0;
        }
        const auto options = parse(argc, argv);
        out = fs::u8path(options.get("out"));
        const auto *replay = std::getenv("ACEMUSIC_LM_CUDA_REPLAY");
        if ((!replay || std::string_view(replay) != "1") && !std::getenv(disable_cuda_graphs))
            require(set_direct_cuda(true), "could not set the default CUDA graph mode");
        generate(options, fs::u8path(argv[0]));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        if (!out.empty()) {
            // The job runner can surface the driver failure through polling.
            std::ofstream detail(out / "driver-error.txt");
            detail << error.what();
        }
        return 1;
    }
}
