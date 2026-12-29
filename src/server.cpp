#include "stage_process.h"
#include "audio_limits.h"
#include "job_progress.h"
#include "score_midi.h"
#include "score_transform.h"
#include "ggml-backend.h"
#include "httplib.h"
#include "yyjson.h"
#include "wav.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string_view>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <mutex>
#include <random>
#include <sstream>
#include <thread>

namespace fs = std::filesystem;
namespace {

using Json = std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)>;
using MutJson = std::unique_ptr<yyjson_mut_doc, decltype(&yyjson_mut_doc_free)>;
constexpr char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
constexpr size_t max_body = 64 * 1024 * 1024;
constexpr int max_render_seconds = 600;
constexpr int default_natural_seconds = 120;
constexpr size_t max_transform_bytes = 1024 * 1024;

// Listed by /health and /props, so an editor offers only what this server applies.
constexpr const char* score_transforms[] = {"half_time", "double_time", "transpose",
                                            "melody_to_instrument", "swap_lanes", "drop_chords", "rephrase_6_8",
                                            "rephrase_4_4", "rephrase_7_8", "backing_6_8"};

Json parse(const std::string& text) {
    return Json(yyjson_read(text.data(), text.size(), 0), yyjson_doc_free);
}

std::string str(yyjson_val* obj, const char* key) {
    auto* v = yyjson_obj_get(obj, key);
    return yyjson_is_str(v) ? std::string(yyjson_get_str(v), yyjson_get_len(v)) : std::string{};
}

std::string encode64(const std::string& input) {
    std::string out;
    out.reserve((input.size() + 2) / 3 * 4);
    for (size_t i = 0; i < input.size(); i += 3) {
        const auto a = static_cast<unsigned char>(input[i]);
        const auto b = i + 1 < input.size() ? static_cast<unsigned char>(input[i + 1]) : 0;
        const auto c = i + 2 < input.size() ? static_cast<unsigned char>(input[i + 2]) : 0;
        out += alphabet[a >> 2];
        out += alphabet[((a & 3) << 4) | (b >> 4)];
        out += i + 1 < input.size() ? alphabet[((b & 15) << 2) | (c >> 6)] : '=';
        out += i + 2 < input.size() ? alphabet[c & 63] : '=';
    }
    return out;
}

std::string decode64(const std::string& encoded, bool wav = true) {
    std::string out;
    if (encoded.empty() || encoded.size() % 4) throw std::runtime_error("audio_data must be base64 WAV");
    for (size_t i = 0; i < encoded.size(); i += 4) {
        unsigned bits = 0;
        size_t padding = 0;
        for (size_t j = 0; j < 4; ++j) {
            const char c = encoded[i + j];
            bits <<= 6;
            if (c == '=' && j >= 2 && i + 4 == encoded.size()) {
                ++padding;
            } else {
                const auto at = std::string_view(alphabet).find(c);
                if (at == std::string_view::npos || padding) throw std::runtime_error("audio_data must be base64 WAV");
                bits |= static_cast<unsigned>(at);
            }
        }
        out += static_cast<char>(bits >> 16);
        if (padding < 2) out += static_cast<char>(bits >> 8);
        if (padding == 0) out += static_cast<char>(bits);
    }
    if (wav && (out.size() < 44 || out.compare(0, 4, "RIFF") || out.compare(8, 4, "WAVE")))
        throw std::runtime_error("audio_data must be RIFF PCM WAV");
    return out;
}

void write_prefix(const fs::path& path, const std::string& base64, size_t frame_bytes) {
    const auto bytes = decode64(base64, false);
    size_t offset = 0;
    if (bytes.compare(0, 6, "\x93NUMPY") == 0) {
        if (bytes.size() < 10) throw std::runtime_error("short NumPy header");
        const auto byte = [&](size_t i) { return static_cast<unsigned char>(bytes[i]); };
        const auto version = byte(6);
        const size_t start = version == 1 ? 10 : 12;
        if (version < 1 || version > 3 || bytes.size() < start) throw std::runtime_error("unsupported NumPy header");
        size_t size = byte(8) | size_t(byte(9)) << 8;
        if (start == 12) size |= size_t(byte(10)) << 16 | size_t(byte(11)) << 24;
        if (size > bytes.size() - start) throw std::runtime_error("short NumPy header");
        const auto header = bytes.substr(start, size);
        if (header.find(frame_bytes == 4 ? "'<i4'" : "'<f4'") == std::string::npos ||
            header.find("'fortran_order': False") == std::string::npos)
            throw std::runtime_error("expected a little-endian contiguous NumPy array");
        offset = start + size;
    }
    if (bytes.size() == offset || (bytes.size() - offset) % frame_bytes)
        throw std::runtime_error("invalid prefix byte count");
    std::ofstream file(path, std::ios::binary);
    file.write(bytes.data() + offset, bytes.size() - offset);
    file.close();
    if (!file) throw std::runtime_error("cannot write prefix");
}

std::string read(const fs::path& file) {
    std::ifstream in(file, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + file.u8string());
    return {std::istreambuf_iterator<char>(in), {}};
}

std::string random_id() {
    std::random_device random;
    constexpr char hex[] = "0123456789abcdef";
    std::string out;
    for (int i = 0; i < 32; ++i) out += hex[random() & 15];
    return out;
}

void send(httplib::Response& response, yyjson_mut_doc* doc, int status = 200) {
    size_t size;
    std::unique_ptr<char, decltype(&std::free)> json(yyjson_mut_write(doc, 0, &size), std::free);
    if (!json) throw std::runtime_error("cannot serialize HTTP response");
    response.status = status;
    response.set_content(std::string(json.get(), size), "application/json");
}

void add_score_transforms(yyjson_mut_doc* doc, yyjson_mut_val* root) {
    auto* list = yyjson_mut_obj_add_arr(doc, root, "score_transforms");
    for (const auto* op : score_transforms) yyjson_mut_arr_add_str(doc, list, op);
}

// Shared by HTTP discovery and the installer's model-free one-shot probe.
std::string service_props() {
    constexpr char capabilities[] = R"({"service":"acemusic","success":true,"model":"ACE Music V1 Flash","audio_formats":["wav"],"sample_rate":48000,"channels":2,"validated_score_planning":true,"separate_duration_limits":true,"continuation_methods":["score","audio","audio_prefix"],"routes":["/generate","/plan","/continue","/cover","/transcribe","/score/transform"]})";
    const auto props = parse(capabilities);
    MutJson doc(yyjson_doc_mut_copy(props.get(), nullptr), yyjson_mut_doc_free);
    if (!doc) throw std::runtime_error("cannot allocate device properties");
    auto* root = yyjson_mut_doc_get_root(doc.get());
    yyjson_mut_obj_add_str(doc.get(), root, "version", ACEMUSIC_VERSION_STRING);
    add_score_transforms(doc.get(), root);
    int natural_seconds = default_natural_seconds;
    if (const char* value = std::getenv("ACEMUSIC_NATURAL_MAX_SECONDS")) {
        const std::string_view text(value);
        int seconds = 0;
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), seconds);
        if (error == std::errc{} && end == text.data() + text.size() &&
            seconds >= default_natural_seconds && seconds <= max_render_seconds) {
            natural_seconds = seconds;
        }
    }
    yyjson_mut_obj_add_int(doc.get(), root, "natural_max_seconds", natural_seconds);
    yyjson_mut_obj_add_int(doc.get(), root, "audio_source_max_seconds", acemusic::max_source_seconds);
    auto* devices = yyjson_mut_obj_add_arr(doc.get(), root, "devices");
    static std::once_flag backends;
    std::call_once(backends, ggml_backend_load_all);
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto* device = ggml_backend_dev_get(i);
        struct ggml_backend_dev_props info{};
        ggml_backend_dev_get_props(device, &info);
        const char* type;
        switch (info.type) {
            case GGML_BACKEND_DEVICE_TYPE_CPU: type = "cpu"; break;
            case GGML_BACKEND_DEVICE_TYPE_GPU: type = "gpu"; break;
            case GGML_BACKEND_DEVICE_TYPE_IGPU: type = "integrated_gpu"; break;
            default: continue;
        }
        const auto registry = ggml_backend_dev_backend_reg(device);
        auto* item = yyjson_mut_obj(doc.get());
        yyjson_mut_obj_add_strcpy(doc.get(), item, "name", info.name);
        yyjson_mut_obj_add_strcpy(doc.get(), item, "description", info.description);
        yyjson_mut_obj_add_strcpy(doc.get(), item, "backend", registry ? ggml_backend_reg_name(registry) : "");
        yyjson_mut_obj_add_str(doc.get(), item, "type", type);
        yyjson_mut_obj_add_uint(doc.get(), item, "memory_total_bytes", info.memory_total);
        yyjson_mut_obj_add_uint(doc.get(), item, "memory_free_bytes", info.memory_free);
        yyjson_mut_arr_append(devices, item);
    }
    size_t size;
    std::unique_ptr<char, decltype(&std::free)> json(yyjson_mut_write(doc.get(), 0, &size), std::free);
    if (!json) throw std::runtime_error("cannot serialize device properties");
    return {json.get(), size};
}

void fail(httplib::Response& response, int status, const std::string& error) {
    MutJson doc(yyjson_mut_doc_new(nullptr), yyjson_mut_doc_free);
    auto* root = yyjson_mut_obj(doc.get());
    yyjson_mut_doc_set_root(doc.get(), root);
    yyjson_mut_obj_add_bool(doc.get(), root, "success", false);
    yyjson_mut_obj_add_strcpy(doc.get(), root, "error", error.c_str());
    send(response, doc.get(), status);
}

void health(httplib::Response& response) {
    MutJson doc(yyjson_mut_doc_new(nullptr), yyjson_mut_doc_free);
    auto* root = yyjson_mut_obj(doc.get());
    yyjson_mut_doc_set_root(doc.get(), root);
    yyjson_mut_obj_add_bool(doc.get(), root, "success", true);
    yyjson_mut_obj_add_str(doc.get(), root, "status", "ok");
    add_score_transforms(doc.get(), root);
    send(response, doc.get());
}

// A score editor's buttons. No job and no model, so it answers during a render.
void transform_score(const httplib::Request& request, httplib::Response& response) {
    const auto body = parse(request.body);
    auto* fields = body ? yyjson_doc_get_root(body.get()) : nullptr;
    if (!yyjson_is_obj(fields)) { fail(response, 400, "expected JSON object"); return; }
    const auto abc = str(fields, "abc"), op = str(fields, "op");
    if (abc.empty()) { fail(response, 400, "abc is required"); return; }
    if (abc.size() > max_transform_bytes) { fail(response, 400, "abc is larger than the 1 MB a quick edit takes"); return; }
    std::string result;
    acemusic::ScoreSummary summary;
    try {
        if (op == "half_time") result = acemusic::scale_abc_tempo(abc, .5);
        else if (op == "double_time") result = acemusic::scale_abc_tempo(abc, 2.);
        else if (op == "transpose") {
            auto* value = yyjson_obj_get(fields, "semitones");
            const double semitones = yyjson_get_num(value);
            if (!yyjson_is_num(value) || semitones != std::floor(semitones) || std::abs(semitones) > 24)
                throw std::invalid_argument("transpose needs semitones, a whole number from -24 to 24");
            result = acemusic::transpose_abc(abc, static_cast<int>(semitones));
        }
        else if (op == "melody_to_instrument") result = acemusic::move_abc_melody_to_instrument(abc);
        else if (op == "swap_lanes") result = acemusic::swap_abc_lanes(abc);
        else if (op == "drop_chords") result = acemusic::drop_abc_chords(abc);
        else if (op == "rephrase_6_8") result = acemusic::rephrase_abc_6_8(abc);
        else if (op == "rephrase_4_4") result = acemusic::rephrase_abc_4_4(abc);
        else if (op == "rephrase_7_8") result = acemusic::rephrase_abc_7_8(abc);
        else if (op == "backing_6_8") result = acemusic::backing_abc_6_8(abc);
        else throw std::invalid_argument("unsupported score transform; see score_transforms on /health");
        summary = acemusic::summarize_abc(result);
    } catch (const std::exception& error) {
        fail(response, 400, error.what());
        return;
    }
    MutJson doc(yyjson_mut_doc_new(nullptr), yyjson_mut_doc_free);
    auto* root = yyjson_mut_obj(doc.get());
    yyjson_mut_doc_set_root(doc.get(), root);
    yyjson_mut_obj_add_bool(doc.get(), root, "success", true);
    yyjson_mut_obj_add_strcpy(doc.get(), root, "op", op.c_str());
    yyjson_mut_obj_add_bool(doc.get(), root, "changed", result != abc);
    yyjson_mut_obj_add_uint(doc.get(), root, "bars", summary.bars);
    yyjson_mut_obj_add_real(doc.get(), root, "bpm", summary.bpm);
    yyjson_mut_obj_add_strncpy(doc.get(), root, "abc", result.data(), result.size());
    send(response, doc.get());
}

struct Job {
    std::string status = "queued";
    std::shared_ptr<std::atomic<bool>> cancel = std::make_shared<std::atomic<bool>>(false);
    std::string error, wav, plan, abc, rendered_abc, midi, events, finish_reason;
    std::map<std::string, std::string> midi_files;  // name to base64
    fs::path progress_path;
    acemusic::JobProgress progress;
    uint64_t seed = 0, prefix = 0, flow_prefix = 0, frames = 0;
    double target_duration = 0.0, max_duration = 0.0;
};

// Adds the score's MIDI, cut to the bars the audio covers. Flash can write a
// score outside the two-voice dialect. It renders without MIDI.
void add_midi(Job& job) {
    if (job.abc.empty()) return;
    try {
        const auto score = job.frames ? acemusic::trim_abc(job.abc, job.frames / 25.0) : job.abc;
        const auto midi = acemusic::score_midi(score);
        if (job.frames) job.rendered_abc = score;
        if (job.midi.empty()) job.midi = encode64(midi.transcription);
        job.midi_files = {{"transcription.mid", job.midi},
                          {"melody.mid", encode64(midi.melody)},
                          {"melody_vocal.mid", encode64(midi.vocal)},
                          {"melody_instrumental.mid", encode64(midi.instrumental)}};
        if (!midi.chords.empty()) job.midi_files["chords.mid"] = encode64(midi.chords);
    } catch (const std::exception& error) {
        std::cerr << "no MIDI for this score: " << error.what() << '\n';
    }
}

void state(httplib::Response& response, const std::string& id, const Job& job) {
    MutJson doc(yyjson_mut_doc_new(nullptr), yyjson_mut_doc_free);
    auto* root = yyjson_mut_obj(doc.get());
    yyjson_mut_doc_set_root(doc.get(), root);
    const auto put = [&](const char* key, const std::string& value) {
        yyjson_mut_obj_add_strncpy(doc.get(), root, key, value.data(), value.size());
    };
    const bool running = job.status == "queued" || job.status == "running";
    const bool complete = job.status == "completed";
    yyjson_mut_obj_add_bool(doc.get(), root, "success", running || complete);
    put("session_id", id);
    put("status", job.status);
    put("stage", job.status == "running" && !job.progress.stage.empty() ? job.progress.stage : job.status);
    yyjson_mut_obj_add_uint(doc.get(), root, "progress", complete ? 100 : job.progress.percent);
    yyjson_mut_obj_add_bool(doc.get(), root, "generation_in_progress", running);
    yyjson_mut_obj_add_bool(doc.get(), root, "transform_in_progress", false);
    yyjson_mut_obj_add_uint(doc.get(), root, "step", job.progress.step);
    yyjson_mut_obj_add_uint(doc.get(), root, "total_steps", job.progress.total);
    if (running) {
        auto* queue = yyjson_mut_obj_add_obj(doc.get(), root, "queue_status");
        yyjson_mut_obj_add_strncpy(doc.get(), queue, "status", job.status.data(), job.status.size());
    }
    if (!job.error.empty()) put("error", job.error);
    if (complete) {
        if (!job.events.empty()) {
            const auto events = parse(job.events);
            auto* original = yyjson_doc_get_root(events.get());
            yyjson_mut_obj_add_val(doc.get(), root, "events", yyjson_val_mut_copy(doc.get(), original));
            yyjson_mut_obj_add_real(doc.get(), root, "duration", yyjson_get_num(yyjson_obj_get(original, "duration_seconds")));
        } else {
            put("plan_yaml", job.plan);
        }
        put("abc", job.abc);
        if (!job.rendered_abc.empty()) put("rendered_abc", job.rendered_abc);
        if (!job.midi.empty()) put("midi_data", job.midi);
        if (!job.midi_files.empty()) {
            auto* files = yyjson_mut_obj_add_obj(doc.get(), root, "midi_files");
            for (const auto& [name, data] : job.midi_files)
                yyjson_mut_obj_add_strncpy(doc.get(), files, name.c_str(), data.data(), data.size());
        }
        if (!job.wav.empty()) {
            put("audio_format", "wav");
            put("audio_data", job.wav);
            auto* meta = yyjson_mut_obj_add_obj(doc.get(), root, "meta");
            yyjson_mut_obj_add_real(doc.get(), meta, "duration", job.frames / 25.0);
            yyjson_mut_obj_add_real(doc.get(), meta, "target_duration", job.target_duration);
            yyjson_mut_obj_add_real(doc.get(), meta, "max_duration", job.max_duration);
            yyjson_mut_obj_add_strcpy(doc.get(), meta, "finish_reason", job.finish_reason.c_str());
            yyjson_mut_obj_add_uint(doc.get(), meta, "sample_rate", 48000);
            yyjson_mut_obj_add_uint(doc.get(), meta, "channels", 2);
            yyjson_mut_obj_add_uint(doc.get(), meta, "seed", job.seed);
            yyjson_mut_obj_add_uint(doc.get(), meta, "audio_prefix_frames", job.prefix);
            yyjson_mut_obj_add_uint(doc.get(), meta, "flow_prefix_frames", job.flow_prefix);
        }
    }
    send(response, doc.get());
}

struct Task {
    std::string id, route, body;
    bool has_duration_pair = false;
};

class Jobs {
public:
    Jobs(std::string program, std::vector<std::string> driver_options)
        : executable(std::move(program)), common(std::move(driver_options)), worker([this] { work(); }) {}
    ~Jobs() {
        { std::lock_guard<std::mutex> lock(mutex); stop = true; }
        ready.notify_one();
        worker.join();
    }

    void submit(const httplib::Request& request, httplib::Response& response) {
        const auto doc = parse(request.body);
        auto* body = doc ? yyjson_doc_get_root(doc.get()) : nullptr;
        if (!yyjson_is_obj(body)) {
            fail(response, 400, "expected JSON object");
            return;
        }
        const auto* target_duration = yyjson_obj_get(body, "target_duration");
        const auto* max_duration = yyjson_obj_get(body, "max_duration");
        const bool has_duration_pair = target_duration || max_duration;
        if (yyjson_obj_get(body, "duration")) {
            fail(response, 400, "use target_duration and max_duration instead of duration");
            return;
        }
        if (has_duration_pair && request.path == "/transcribe") {
            fail(response, 400, "transcription does not take duration limits");
            return;
        }
        if (has_duration_pair || request.path == "/generate" || request.path == "/continue") {
            const double target = yyjson_get_num(target_duration), maximum = yyjson_get_num(max_duration);
            if (!yyjson_is_num(target_duration) || !yyjson_is_num(max_duration) ||
                    !(target >= .08 && target <= maximum && maximum <= max_render_seconds)) {
                fail(response, 400, "supply numeric target_duration and max_duration with 0.08 <= target_duration <= max_duration <= 600");
                return;
            }
        }
        std::lock_guard<std::mutex> lock(mutex);
        if (jobs.size() >= 8) {
            const auto old = std::find_if(jobs.begin(), jobs.end(), [](const auto& kv) {
                return kv.second.status != "queued" && kv.second.status != "running";
            });
            if (old != jobs.end()) jobs.erase(old);
        }
        if (jobs.size() >= 8) {
            fail(response, 429, "job queue is full");
            return;
        }
        const auto id = random_id();
        auto& job = jobs[id];
        queue.push_back({id, request.path, request.body, has_duration_pair});
        ready.notify_one();
        state(response, id, job);
    }

    void poll(const httplib::Request& request, httplib::Response& response) {
        std::lock_guard<std::mutex> lock(mutex);
        const auto id = request.matches[1].str();
        const auto it = jobs.find(id);
        if (it == jobs.end()) { fail(response, 404, "unknown session"); return; }
        if (it->second.status == "running" && !it->second.progress_path.empty())
            acemusic::read_job_progress(it->second.progress_path, it->second.progress);
        state(response, id, it->second);
        if (request.get_param_value("consume") == "1" && it->second.status != "queued" &&
            it->second.status != "running") jobs.erase(it);
    }

    void cancel(const httplib::Request& request, httplib::Response& response) {
        std::lock_guard<std::mutex> lock(mutex);
        const auto it = jobs.find(request.matches[1].str());
        if (it == jobs.end()) { fail(response, 404, "unknown session"); return; }
        if (it->second.status == "queued" || it->second.status == "running") {
            it->second.cancel->store(true);
            it->second.status = "cancelled";
            it->second.error = "cancelled";
        }
        response.set_content("{\"success\":true}", "application/json");
    }

private:
    void work() {
        while (true) {
            Task task;
            std::shared_ptr<std::atomic<bool>> cancel;
            {
                std::unique_lock<std::mutex> lock(mutex);
                ready.wait(lock, [&] { return stop || !queue.empty(); });
                if (stop) return;
                task = std::move(queue.front());
                queue.pop_front();
                auto job = jobs.find(task.id);
                if (job == jobs.end() || job->second.status != "queued") continue;
                job->second.status = "running";
                cancel = job->second.cancel;
            }
            Job result;
            const auto dir = fs::temp_directory_path() / ("acemusic-" + task.id);
            try {
                if (!fs::create_directory(dir)) throw std::runtime_error("cannot create job directory");
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    auto job = jobs.find(task.id);
                    if (job != jobs.end() && job->second.status == "running")
                        job->second.progress_path = acemusic::job_progress_path(dir / "render");
                }
                result = render(task, dir, cancel.get());
                result.status = "completed";
            } catch (const std::exception& error) {
                result.status = "failed";
                result.error = error.what();
                std::ifstream detail(dir / "render" / "driver-error.txt", std::ios::binary);
                if (detail)
                    result.error.assign(std::istreambuf_iterator<char>(detail), {});
            }
            {
                std::lock_guard<std::mutex> lock(mutex);
                const auto job = jobs.find(task.id);
                if (job != jobs.end() && job->second.status == "running") {
                    acemusic::read_job_progress(job->second.progress_path, job->second.progress);
                    result.progress = std::move(job->second.progress);
                    job->second = std::move(result);
                }
            }
            std::error_code ignored;
            fs::remove_all(dir, ignored);
        }
    }

    Job render(const Task& task, const fs::path& dir, const std::atomic<bool>* cancel) {
        const auto doc = parse(task.body);
        auto* body = yyjson_doc_get_root(doc.get());
        std::string caption;
        for (const auto* key : {"style", "caption", "prompt", "tags"}) {
            caption = str(body, key);
            if (!caption.empty()) break;
        }
        if (task.route == "/transcribe") caption = "Transcribe audio";
        if (caption.empty()) throw std::runtime_error("prompt is required");
        const auto out = dir / "render";
        std::vector<std::string> args{executable};
        args.insert(args.end(), common.begin(), common.end());
        args.insert(args.end(), {"--out", out.u8string(), "--report-progress"});
        if (task.route == "/continue" || task.route == "/cover" || task.route == "/transcribe") {
            auto method = str(body, "continuation_method");
            if (method.empty()) method = yyjson_get_bool(yyjson_obj_get(body, "use_continuation_adapter")) ? "audio" : "score";
            const auto encoded_audio = str(body, "audio_data");
            const bool audio_mode = task.route == "/continue" && (method == "audio" || method == "audio_prefix");
            if (audio_mode && encoded_audio.empty()) {
                const auto tokens = dir / "tokens.i32";
                const auto latents = dir / "latents.f32";
                write_prefix(tokens, str(body, "audio_prefix_tokens"), 4);
                write_prefix(latents, str(body, "audio_prefix_latents"), 512);
                args.insert(args.end(), {"--audio-prefix-tokens", tokens.u8string(),
                                         "--audio-prefix-latents", latents.u8string()});
            } else {
                if (audio_mode && (yyjson_obj_get(body, "audio_prefix_tokens") || yyjson_obj_get(body, "audio_prefix_latents")))
                    throw std::runtime_error("choose raw WAV or pre-encoded audio arrays");
                const auto source = dir / "source.wav";
                const auto audio = decode64(str(body, "audio_data"));
                if (task.route == "/continue") {
                    int frames, channels, rate;
                    acemusic::read_wav_planar_bytes(reinterpret_cast<const uint8_t*>(audio.data()), audio.size(),
                                                   "source WAV", frames, channels, rate);
                    if (yyjson_get_num(yyjson_obj_get(body, "target_duration")) <= double(frames) / rate)
                        throw std::runtime_error("target_duration must exceed the source audio duration");
                }
                std::ofstream in(source, std::ios::binary);
                in.write(audio.data(), audio.size());
                in.close();
                if (!in) throw std::runtime_error("cannot write source WAV");
                if (task.route == "/cover" || task.route == "/transcribe") {
                    args.insert(args.end(), {"--cover", source.u8string()});
                    if (task.route == "/transcribe") args.push_back("--transcribe-only");
                } else if (method == "score") {
                    args.insert(args.end(), {"--arrange-from", source.u8string()});
                } else if (method == "audio" || method == "audio_prefix") {
                    args.insert(args.end(), {"--audio-from", source.u8string()});
                    if (yyjson_get_bool(yyjson_obj_get(body, "keep_reconstructed_opening"))) args.push_back("--keep-reconstructed-opening");
                    if (auto* match = yyjson_obj_get(body, "gain_match"); yyjson_is_false(match)) args.push_back("--no-gain-match");
                } else {
                    throw std::runtime_error("unsupported continuation method");
                }
            }
        } else if (task.route == "/plan") args.push_back("--plan-only");
        const auto abc = str(body, "abc");
        const auto opening = str(body, "abc_prefix");
        if (!abc.empty() || !opening.empty()) {
            if (!abc.empty() && !opening.empty()) throw std::runtime_error("choose abc or abc_prefix");
            const auto score = dir / "input.abc";
            std::ofstream file(score, std::ios::binary);
            file << (abc.empty() ? opening : abc);
            file.close();
            if (!file) throw std::runtime_error("cannot write input ABC");
            args.insert(args.end(), {abc.empty() ? "--score-prefix" : "--score", score.u8string()});
        } else if (task.route == "/plan" || yyjson_get_bool(yyjson_obj_get(body, "generate_score"))) {
            args.push_back("--generate-score");
        }

        if (task.has_duration_pair) {
            for (const auto& [key, flag] : {std::pair{"target_duration", "--seconds"}, {"max_duration", "--max-seconds"}}) {
                std::ostringstream value;
                value << std::setprecision(std::numeric_limits<double>::max_digits10) << yyjson_get_num(yyjson_obj_get(body, key));
                args.insert(args.end(), {flag, value.str()});
            }
        }

        for (const auto& [key, flag] : {std::pair{"bpm", "--bpm"},
               {"meter", "--meter"}, {"meter_denominator", "--meter-denominator"},
               {"seed", "--seed"}, {"steps", "--steps"}, {"crossfade_ms", "--crossfade-ms"}}) {
            auto* value = yyjson_obj_get(body, key);
            if (!value) continue;
            if (!yyjson_is_num(value)) throw std::runtime_error(std::string(key) + " must be numeric");
            const auto v = key == std::string("seed") && yyjson_get_sint(value) == -1 ?
                           std::to_string(std::random_device{}()) : std::to_string(yyjson_get_num(value));
            args.insert(args.end(), {flag, v});
        }
        for (const auto* key : {"key", "language", "solver"}) {
            const auto value = str(body, key);
            if (!value.empty()) args.insert(args.end(), {"--" + std::string(key), value});
        }
        if (yyjson_get_bool(yyjson_obj_get(body, "greedy"))) args.push_back("--greedy");
        if (yyjson_get_bool(yyjson_obj_get(body, "edit_score"))) args.push_back("--edit-score");
        const auto lyrics = str(body, "lyrics");
        if (!lyrics.empty() && !yyjson_get_bool(yyjson_obj_get(body, "instrumental"))) {
            const auto lyric = dir / "lyrics.txt";
            std::ofstream stream(lyric, std::ios::binary);
            stream << lyrics;
            stream.close();
            if (!stream) throw std::runtime_error("cannot write lyrics");
            args.insert(args.end(), {"--lyrics", lyric.u8string()});
        }
        args.insert(args.end(), {"--", caption});
        acemusic::run_process(std::move(args), cancel);
        Job result;
        if (task.route == "/transcribe") {
            result.abc = read(out / "transcription.abc");
            result.events = read(out / "events.json");
            result.midi = encode64(read(out / "transcription.mid"));
            add_midi(result);
            return result;
        }
        result.plan = read(out / "plan.yaml");
        if (fs::exists(out / "score.abc")) result.abc = read(out / "score.abc");
        if (task.route != "/plan") {
            result.wav = encode64(read(out / "output.wav"));
            const auto conditions = parse(read(out / "condition.json"));
            auto* data = yyjson_doc_get_root(conditions.get());
            result.finish_reason = str(data, "finish_reason");
            if (result.finish_reason != "eos" && result.finish_reason != "duration_limit" && result.finish_reason != "token_limit")
                throw std::runtime_error("invalid render finish reason");
            result.seed = yyjson_get_uint(yyjson_obj_get(data, "seed"));
            result.frames = yyjson_get_uint(yyjson_obj_get(data, "music_frames"));
            result.prefix = yyjson_get_uint(yyjson_obj_get(data, "audio_prefix_frames"));
            result.flow_prefix = yyjson_get_uint(yyjson_obj_get(data, "flow_prefix_frames"));
            result.target_duration = yyjson_get_num(yyjson_obj_get(data, "target_duration"));
            result.max_duration = yyjson_get_num(yyjson_obj_get(data, "max_duration"));
        }
        add_midi(result);
        return result;
    }

    std::string executable;
    std::vector<std::string> common;
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<Task> queue;
    std::map<std::string, Job> jobs;
    bool stop = false;
    std::thread worker;
};

} // namespace

int main(int argc, char** argv) {
    try {
        int port = 8087;
        std::vector<std::string> common;
        for (int i = 1; i < argc; ++i) {
            const std::string name = argv[i];
            if (name == "--props") {
                std::cout << service_props() << '\n';
                return 0;
            }
            if (name == "--help") {
                std::cout << "usage: acemusic-server [--port N] [--models DIR] [--bin DIR] [raw WAV encoder options]\n       acemusic-server --props\n";
                return 0;
            }
            if (++i == argc) throw std::runtime_error("missing value for " + name);
            if (name == "--port") port = std::stoi(argv[i]);
            else common.insert(common.end(), {name, argv[i]});
        }
        std::string driver = "acemusic-generate";
#ifdef _WIN32
        driver += ".exe";
#endif
        Jobs jobs((fs::absolute(fs::u8path(argv[0])).parent_path() / driver).u8string(), std::move(common));
        httplib::Server server;
        server.set_payload_max_length(max_body);
        server.Get("/health", [](const auto&, auto& response) { health(response); });
        server.Post("/score/transform", transform_score);
        server.Get("/props", [](const auto&, auto& response) {
            response.set_content(service_props(), "application/json");
        });
        for (const auto* route : {"/generate", "/plan", "/continue", "/cover", "/transcribe"})
            server.Post(route, [&](const auto& request, auto& response) { jobs.submit(request, response); });
        server.Get(R"(/poll_status/([0-9a-f]+))", [&](const auto& request, auto& response) { jobs.poll(request, response); });
        server.Post(R"(/cancel/([0-9a-f]+))", [&](const auto& request, auto& response) { jobs.cancel(request, response); });
        if (!server.listen("127.0.0.1", port)) throw std::runtime_error("cannot listen on loopback");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
