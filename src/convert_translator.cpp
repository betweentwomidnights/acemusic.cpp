// Convert the HoppouAI F32 Flash checkpoints from Safetensors to GGUF: the music tokenizer
// (--semantic-tokenizer) or the latent translator. Tensors keep their F32 payloads unchanged.
#include "ggml.h"
#include "gguf.h"
#include "yyjson.h"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

std::vector<char> read_file(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    require(bool(file), "cannot read " + path.u8string());
    file.seekg(0, std::ios::end);
    const auto size = file.tellg();
    require(size >= 0, "cannot read " + path.u8string());
    std::vector<char> bytes(static_cast<size_t>(size));
    file.seekg(0);
    require(bool(file.read(bytes.data(), size)), "cannot read " + path.u8string());
    return bytes;
}

std::string text(yyjson_val* value) {
    return yyjson_is_str(value) ? std::string(yyjson_get_str(value), yyjson_get_len(value)) : std::string();
}

void replace_prefix(std::string& name, const std::string& from, const std::string& to) {
    for (size_t at = name.find(from); at != std::string::npos; at = name.find(from, at + to.size()))
        name.replace(at, from.size(), to);
}

using Document = std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)>;

Document parse(const char* data, size_t size, const std::string& what) {
    Document doc(yyjson_read(data, size, 0), yyjson_doc_free);
    require(doc && yyjson_is_obj(yyjson_doc_get_root(doc.get())), "invalid " + what);
    return doc;
}

// The tokenizer port implements one head profile and the 14-layer causal encoder.
void check_tokenizer(yyjson_val* header) {
    auto* metadata = yyjson_obj_get(header, "__metadata__");
    require(yyjson_is_obj(metadata), "missing tokenizer metadata");
    require(text(yyjson_obj_get(metadata, "head.kind")) == "cvq" &&
            text(yyjson_obj_get(metadata, "head.offset")) == "0" &&
            text(yyjson_obj_get(metadata, "head.instnorm")) == "0",
            "unsupported Flash tokenizer profile");
    const auto json = text(yyjson_obj_get(metadata, "encoder.config"));
    require(!json.empty(), "missing encoder config");
    const auto config = parse(json.data(), json.size(), "encoder config");
    auto* root = yyjson_doc_get_root(config.get());
    auto* layers = yyjson_obj_get(root, "num_hidden_layers");
    require(yyjson_is_uint(layers) && yyjson_get_uint(layers) == 14 &&
            yyjson_is_true(yyjson_obj_get(root, "causal_attention")),
            "expected the 14-layer causal Flash encoder");
}

int convert(const fs::path& checkpoint, const fs::path& output, bool tokenizer) {
    require(!fs::exists(output), output.u8string() + " already exists");
    const auto source = read_file(checkpoint);
    require(source.size() >= 8, "short Safetensors file");
    uint64_t size = 0;
    for (int i = 7; i >= 0; --i) size = size << 8 | static_cast<unsigned char>(source[i]);
    require(size <= 1000000 && size <= source.size() - 8, "unexpected Safetensors header size");
    const auto header_doc = parse(source.data() + 8, size, "Safetensors header");
    auto* header = yyjson_doc_get_root(header_doc.get());
    const char* data = source.data() + 8 + size;
    const size_t data_size = source.size() - 8 - size;
    if (tokenizer) check_tokenizer(header);

    const size_t count = yyjson_obj_size(header);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({(count + 1) * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    require(bool(ctx), "tensor context failed");
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_empty(), gguf_free);
    gguf_set_val_str(gguf.get(), "general.architecture", "acemusic");
    gguf_set_val_str(gguf.get(), "acemusic.stage", tokenizer ? "semantic-tokenizer" : "latent-translator");
    gguf_set_val_str(gguf.get(), "general.description",
                     "HoppouAI ACE Music V1 Flash latent translator. Original license applies.");

    size_t tensors = 0;
    yyjson_val *key, *info;
    yyjson_obj_iter iter = yyjson_obj_iter_with(header);
    while ((key = yyjson_obj_iter_next(&iter))) {
        info = yyjson_obj_iter_get_val(key);
        const std::string original = yyjson_get_str(key);
        if (original == "__metadata__") continue;
        require(text(yyjson_obj_get(info, "dtype")) == "F32", "expected F32 tensor " + original);
        auto* shape = yyjson_obj_get(info, "shape");
        auto* span = yyjson_obj_get(info, "data_offsets");
        require(yyjson_is_arr(shape) && yyjson_arr_size(shape) >= 1 && yyjson_arr_size(shape) <= 4 &&
                yyjson_is_arr(span) && yyjson_arr_size(span) == 2, "invalid tensor " + original);
        auto* first = yyjson_arr_get(span, 0);
        auto* last = yyjson_arr_get(span, 1);
        require(yyjson_is_uint(first) && yyjson_is_uint(last), "invalid data offsets for " + original);
        const uint64_t begin = yyjson_get_uint(first), end = yyjson_get_uint(last);
        require(begin <= end && end <= data_size, "tensor outside checkpoint: " + original);

        std::string name = original;
        if (tokenizer) {
            replace_prefix(name, "encoder.subsampling_module.", "mert2.sub.");
            replace_prefix(name, "encoder.", "mert2.");
        }
        require(name.size() < GGML_MAX_NAME, "GGML tensor name too long: " + name);
        require(gguf_find_tensor(gguf.get(), name.c_str()) < 0, "duplicate tensor " + name);

        // Safetensors lists the slowest dimension first; GGML lists the fastest first.
        const size_t dims = yyjson_arr_size(shape);
        int64_t ne[4] = {1, 1, 1, 1};
        uint64_t elements = 1;
        for (size_t d = 0; d < dims; ++d) {
            auto* extent = yyjson_arr_get(shape, dims - 1 - d);
            require(yyjson_is_uint(extent) && yyjson_get_uint(extent) > 0 &&
                    yyjson_get_uint(extent) <= uint64_t(INT64_MAX), "invalid extent for " + name);
            ne[d] = static_cast<int64_t>(yyjson_get_uint(extent));
            require(elements <= UINT64_MAX / 4 / uint64_t(ne[d]), "tensor extent overflow: " + name);
            elements *= uint64_t(ne[d]);
        }
        require(elements * 4 == end - begin, "invalid tensor byte count: " + name);
        auto* tensor = ggml_new_tensor(ctx.get(), GGML_TYPE_F32, int(dims), ne);
        ggml_set_name(tensor, name.c_str());
        tensor->data = const_cast<char*>(data + begin);
        gguf_add_tensor(gguf.get(), tensor);
        ++tensors;
    }

    auto has = [&](const char* name) { return yyjson_obj_get(header, name) != nullptr; };
    if (tokenizer) {
        require(has("head.codebook") && has("encoder.layers.13.final_layer_norm.weight"),
                "incomplete Flash tokenizer");
    } else {
        require(tensors == 82 && has("norm.yue_mean") && has("out.1.weight"),
                "expected the released latent translator layout");
    }
    // Write beside the target and rename, so a failed write leaves no partial GGUF.
    auto partial = output;
    partial += ".part";
    if (!gguf_write_to_file(gguf.get(), partial.u8string().c_str(), false)) {
        std::error_code ignored;
        fs::remove(partial, ignored);
        throw std::runtime_error("cannot write " + output.u8string());
    }
    fs::rename(partial, output);
    std::cout << "Wrote " << tensors << " tensors to " << output.u8string() << "\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const char* usage =
        "usage: acemusic-convert-translator [--semantic-tokenizer] CHECKPOINT.safetensors OUTPUT.gguf\n"
        "Convert the HoppouAI F32 latent translator, or with --semantic-tokenizer the Flash music\n"
        "tokenizer, from Safetensors to GGUF. OUTPUT must not exist.\n";
    try {
        bool tokenizer = false;
        std::vector<std::string> paths;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") { std::cout << usage; return 0; }
            if (arg == "--semantic-tokenizer") tokenizer = true;
            else if (arg.rfind("--", 0) == 0) throw std::runtime_error("unknown option " + arg);
            else paths.push_back(arg);
        }
        if (paths.size() != 2) { std::cerr << usage; return 1; }
        return convert(fs::u8path(paths[0]), fs::u8path(paths[1]), tokenizer);
    } catch (const std::exception& error) {
        std::cerr << "acemusic-convert-translator: " << error.what() << "\n";
        return 1;
    }
}
