#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace acemusic {

class FlashTokenizer {
public:
    explicit FlashTokenizer(const std::filesystem::path& path);
    ~FlashTokenizer();
    std::vector<uint32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<uint32_t>& ids) const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace acemusic
