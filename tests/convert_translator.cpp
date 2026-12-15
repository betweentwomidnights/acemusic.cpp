// Convert a synthetic Flash tokenizer checkpoint and check the GGUF: renamed tensors, reversed
// shapes, unchanged F32 payloads, stage metadata, and refusal to overwrite.
#include "ggml.h"
#include "gguf.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

#define CHECK(x) do { if (!(x)) { std::cerr << "check failed: " #x " (line " << __LINE__ << ")\n"; return 1; } } while (0)

static int run(const std::string& command) {
    std::cout << command << "\n";
#ifdef _WIN32
    // cmd /c drops the first and last quote of a line that holds several quoted paths.
    return std::system(("\"" + command + "\"").c_str());
#else
    return std::system(command.c_str());
#endif
}

static std::string quote(const fs::path& path) { return "\"" + path.u8string() + "\""; }

int main(int argc, char** argv) {
    if (argc != 2) { std::cerr << "usage: convert-translator-test CONVERTER\n"; return 2; }
    const fs::path dir = fs::temp_directory_path() / "acemusic-convert-translator-test";
    fs::remove_all(dir);
    fs::create_directories(dir);
    const auto checkpoint = dir / "tokenizer.safetensors", output = dir / "tokenizer.gguf";

    // Two tensors: [2, 3] then [4]. Values are their flat indices.
    std::vector<float> codebook(6), norm(4);
    for (size_t i = 0; i < codebook.size(); ++i) codebook[i] = float(i);
    for (size_t i = 0; i < norm.size(); ++i) norm[i] = 100.0f + float(i);
    const std::string config = R"({\"num_hidden_layers\":14,\"causal_attention\":true})";
    const std::string header =
        R"({"__metadata__":{"head.kind":"cvq","head.offset":"0","head.instnorm":"0","encoder.config":")" + config +
        R"("},"head.codebook":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},)"
        R"("encoder.layers.13.final_layer_norm.weight":{"dtype":"F32","shape":[4],"data_offsets":[24,40]}})";
    {
        std::ofstream file(checkpoint, std::ios::binary);
        const uint64_t size = header.size();
        for (int i = 0; i < 8; ++i) file.put(char(size >> (8 * i) & 0xff));
        file << header;
        file.write(reinterpret_cast<const char*>(codebook.data()), 24);
        file.write(reinterpret_cast<const char*>(norm.data()), 16);
    }
    const auto command = quote(argv[1]) + " --semantic-tokenizer " + quote(checkpoint) + " " + quote(output);
    CHECK(run(command) == 0);

    ggml_context* data = nullptr;
    gguf_context* gguf = gguf_init_from_file(output.u8string().c_str(), {false, &data});
    CHECK(gguf && data);
    const auto stage = gguf_find_key(gguf, "acemusic.stage");
    CHECK(stage >= 0 && std::string(gguf_get_val_str(gguf, stage)) == "semantic-tokenizer");
    CHECK(gguf_get_n_tensors(gguf) == 2);
    auto* head = ggml_get_tensor(data, "head.codebook");
    auto* layer = ggml_get_tensor(data, "mert2.layers.13.final_layer_norm.weight");
    CHECK(head && layer && head->type == GGML_TYPE_F32);
    CHECK(head->ne[0] == 3 && head->ne[1] == 2 && ggml_n_dims(head) == 2);
    CHECK(layer->ne[0] == 4 && ggml_n_dims(layer) == 1);
    CHECK(std::memcmp(head->data, codebook.data(), 24) == 0);
    CHECK(std::memcmp(layer->data, norm.data(), 16) == 0);
    gguf_free(gguf);
    ggml_free(data);

    // The converter keeps an existing output and leaves no partial file.
    CHECK(run(command) != 0);
    CHECK(!fs::exists(dir / "tokenizer.gguf.part"));
    fs::remove_all(dir);
    std::cout << "convert-translator: ok\n";
    return 0;
}
