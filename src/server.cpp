#include "stage_process.h"
#include "job_progress.h"
#include "ggml-backend.h"
#include "httplib.h"
#include "yyjson.h"
#include "wav.h"

#include <algorithm>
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

// Shared by HTTP discovery and the installer's model-free one-shot probe.
std::string service_props() {
    constexpr char capabilities[] = R"({"service":"acemusic","success":true,"model":"ACE Music V1 Flash","audio_formats":["wav"],"sample_rate":48000,"channels":2,"validated_score_planning":true,"separate_duration_limits":true,"continuation_methods":["score","audio","audio_prefix"],"routes":["/generate","/plan","/continue","/cover","/transcribe"]})";
    const auto props = parse(capabilities);
    MutJson doc(yyjson_doc_mut_copy(props.get(), nullptr), yyjson_mut_doc_free);
    if (!doc) throw std::runtime_error("cannot allocate device properties");
    auto* root = yyjson_mut_doc_get_root(doc.get());
    yyjson_mut_obj_add_str(doc.get(), root, "version", ACEMUSIC_VERSION_STRING);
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

struct Job {
    std::string status = "queued";
    std::shared_ptr<std::atomic<bool>> cancel = std::make_shared<std::atomic<bool>>(false);
    std::string error, wav, plan, abc, midi, events, finish_reason;
    fs::path progress_path;
    acemusic::JobProgress progress;
    uint64_t seed = 0, prefix = 0, flow_prefix = 0, frames = 0;
    double target_duration = 0.0, max_duration = 0.0;
};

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
            put("midi_data", job.midi);
        } else {
            put("plan_yaml", job.plan);
        }
        put("abc", job.abc);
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
    bool separate_duration = false;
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
        const bool separate_duration = target_duration || max_duration;
        if (separate_duration) {
            if (request.path == "/transcribe" || yyjson_obj_get(body, "duration")) {
                fail(response, 400, request.path == "/transcribe" ? "transcription does not take duration limits"
                    : "use duration or the target_duration and max_duration pair");
                return;
            }
            const double target = yyjson_get_num(target_duration), maximum = yyjson_get_num(max_duration);
            if (!yyjson_is_num(target_duration) || !yyjson_is_num(max_duration) ||
                    !(target >= .08 && target <= maximum && maximum <= 600)) {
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
        queue.push_back({id, request.path, request.body, separate_duration});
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
        double source_seconds = 0;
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
                if (task.route == "/continue" && (task.separate_duration || !yyjson_obj_get(body, "duration"))) {
                    int frames, channels, rate;
                    acemusic::read_wav_planar_bytes(reinterpret_cast<const uint8_t*>(audio.data()), audio.size(),
                                                   "source WAV", frames, channels, rate);
                    source_seconds = double(frames) / rate;
                    if (task.separate_duration && yyjson_get_num(yyjson_obj_get(body, "target_duration")) <= source_seconds)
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

        if (task.separate_duration) {
            for (const auto& [key, flag] : {std::pair{"target_duration", "--seconds"}, {"max_duration", "--max-seconds"}}) {
                std::ostringstream value;
                value << std::setprecision(std::numeric_limits<double>::max_digits10) << yyjson_get_num(yyjson_obj_get(body, key));
                args.insert(args.end(), {flag, value.str()});
            }
        } else if (!yyjson_obj_get(body, "duration") && (task.route == "/generate" || task.route == "/continue" || !opening.empty())) {
            const auto* tempo = yyjson_obj_get(body, "bpm");
            const auto* signature = yyjson_obj_get(body, "meter");
            const auto* beat_unit = yyjson_obj_get(body, "meter_denominator");
            const double bpm = tempo ? yyjson_get_num(tempo) : 120;
            const double meter = signature ? yyjson_get_num(signature) : 4;
            const double denominator = beat_unit ? yyjson_get_num(beat_unit) : 4;
            if (!(bpm > 0 && meter > 0 && denominator > 0)) throw std::runtime_error("BPM and meter must be positive");
            const double bar = 240 * meter / (bpm * denominator);
            const auto target = std::min<uint64_t>(256, yyjson_get_uint(yyjson_obj_get(body, "target_bars")));
            const auto extra = std::min<uint64_t>(256, yyjson_get_uint(yyjson_obj_get(body, "continuation_bars")));
            double seconds = 30;
            if (target) seconds = target * bar;
            else if (task.route == "/continue") {
                if (source_seconds <= 0) throw std::runtime_error("encoded continuation requires duration");
                seconds = source_seconds + (extra ? extra * bar : 8);
            }
            args.insert(args.end(), {"--seconds", std::to_string(std::min(600.0, seconds))});
        }

        for (const auto& [key, flag] : {std::pair{"duration", "--seconds"}, {"bpm", "--bpm"},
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
        server.Get("/health", [](const auto&, auto& response) {
            response.set_content("{\"success\":true,\"status\":\"ok\"}", "application/json");
        });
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
