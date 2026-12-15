#include "flash_tokenizer.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 4) throw std::runtime_error("usage: tokenizer-parity TOKENIZER TEXT EXPECTED_I32");
        acemusic::FlashTokenizer tokenizer(argv[1]);
        std::ifstream text_file(argv[2], std::ios::binary);
        std::ifstream ids_file(argv[3], std::ios::binary);
        if (!text_file || !ids_file) throw std::runtime_error("cannot open parity fixture");
        const std::string text{std::istreambuf_iterator<char>(text_file), {}};
        auto tokens = tokenizer.encode(text);
        for (size_t i = 0; i < tokens.size(); ++i) {
            uint32_t expected;
            if (!ids_file.read(reinterpret_cast<char*>(&expected), sizeof(expected)) || tokens[i] != expected)
                throw std::runtime_error("token mismatch at index " + std::to_string(i));
        }
        if (ids_file.peek() != EOF) throw std::runtime_error("too few tokens");
        std::cout << tokens.size() << " matching token IDs\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
