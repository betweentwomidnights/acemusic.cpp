// Adapted from yue2.cpp (MIT, betweentwomidnights).
#include "score_midi.h"

#include <algorithm>
#undef NDEBUG
#include <cassert>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct MidiNote {
    std::uint32_t tick = 0;
    std::uint8_t channel = 0;
    std::uint8_t pitch = 0;
    std::uint8_t velocity = 0;
};

struct MidiMeta {
    std::uint32_t tick = 0;
    std::uint8_t type = 0;
    std::vector<std::uint8_t> payload;
};

struct MidiTrack {
    std::string name;
    std::vector<MidiNote> notes;
    std::vector<MidiMeta> meta;
    std::uint32_t end_tick = 0;
};

struct MidiFile {
    std::uint16_t format = 0;
    std::uint16_t ppq = 0;
    std::vector<MidiTrack> tracks;
};

std::uint16_t u16(const std::vector<std::uint8_t> & data, std::size_t offset) {
    if (offset + 2 > data.size()) throw std::runtime_error("short MIDI u16");
    return static_cast<std::uint16_t>((data[offset] << 8U) | data[offset + 1]);
}

std::uint32_t u32(const std::vector<std::uint8_t> & data, std::size_t offset) {
    if (offset + 4 > data.size()) throw std::runtime_error("short MIDI u32");
    return (static_cast<std::uint32_t>(data[offset]) << 24U) |
        (static_cast<std::uint32_t>(data[offset + 1]) << 16U) |
        (static_cast<std::uint32_t>(data[offset + 2]) << 8U) |
        data[offset + 3];
}

std::uint32_t vlq(
    const std::vector<std::uint8_t> & data,
    std::size_t & offset,
    std::size_t end) {
    std::uint32_t value = 0;
    for (int count = 0; count < 4; ++count) {
        if (offset >= end) throw std::runtime_error("short MIDI VLQ");
        const auto byte = data[offset++];
        value = (value << 7U) | (byte & 0x7fU);
        if ((byte & 0x80U) == 0) return value;
    }
    throw std::runtime_error("oversized MIDI VLQ");
}

MidiFile parse_midi(const std::vector<std::uint8_t> & data) {
    if (data.size() < 14 || std::string(data.begin(), data.begin() + 4) != "MThd" ||
        u32(data, 4) != 6) {
        throw std::runtime_error("invalid MIDI header");
    }
    MidiFile result;
    result.format = u16(data, 8);
    const auto track_count = u16(data, 10);
    result.ppq = u16(data, 12);
    std::size_t offset = 14;
    for (std::uint16_t track_index = 0; track_index < track_count; ++track_index) {
        if (offset + 8 > data.size() ||
            std::string(data.begin() + offset, data.begin() + offset + 4) != "MTrk") {
            throw std::runtime_error("invalid MIDI track header");
        }
        const auto length = u32(data, offset + 4);
        offset += 8;
        const auto end = offset + length;
        if (end > data.size()) throw std::runtime_error("short MIDI track");
        MidiTrack track;
        std::uint32_t tick = 0;
        std::uint8_t running = 0;
        while (offset < end) {
            tick += vlq(data, offset, end);
            if (offset >= end) throw std::runtime_error("missing MIDI event");
            auto status = data[offset];
            if (status < 0x80) {
                if (running == 0) throw std::runtime_error("invalid MIDI running status");
                status = running;
            } else {
                ++offset;
                if (status < 0xf0) running = status;
            }
            if (status == 0xff) {
                if (offset >= end) throw std::runtime_error("short MIDI meta event");
                const auto type = data[offset++];
                const auto size = vlq(data, offset, end);
                if (offset + size > end) throw std::runtime_error("short MIDI meta payload");
                MidiMeta meta{tick, type, {data.begin() + offset, data.begin() + offset + size}};
                if (type == 0x03) track.name.assign(meta.payload.begin(), meta.payload.end());
                track.meta.push_back(std::move(meta));
                offset += size;
                continue;
            }
            if (status == 0xf0 || status == 0xf7) {
                const auto size = vlq(data, offset, end);
                if (offset + size > end) throw std::runtime_error("short MIDI sysex payload");
                offset += size;
                continue;
            }
            const auto kind = status & 0xf0U;
            const auto size = kind == 0xc0 || kind == 0xd0 ? 1U : 2U;
            if (offset + size > end) throw std::runtime_error("short MIDI channel event");
            if (kind == 0x90 && data[offset + 1] != 0) {
                track.notes.push_back({
                    tick,
                    static_cast<std::uint8_t>(status & 0x0fU),
                    data[offset],
                    data[offset + 1],
                });
            }
            offset += size;
        }
        track.end_tick = tick;
        result.tracks.push_back(std::move(track));
    }
    if (offset != data.size()) throw std::runtime_error("trailing MIDI bytes");
    return result;
}

const MidiTrack & track_named(const MidiFile & midi, const std::string & name) {
    const auto found = std::find_if(midi.tracks.begin(), midi.tracks.end(), [&](const auto & track) {
        return track.name == name;
    });
    if (found == midi.tracks.end()) throw std::runtime_error("missing MIDI track " + name);
    return *found;
}

const MidiMeta & meta_of_type(const MidiTrack & track, std::uint8_t type) {
    const auto found = std::find_if(track.meta.begin(), track.meta.end(), [&](const auto & meta) {
        return meta.type == type;
    });
    if (found == track.meta.end()) throw std::runtime_error("missing MIDI meta event");
    return *found;
}

template <typename Call>
bool rejects(Call call) {
    try {
        (void)call();
    } catch (const std::invalid_argument &) {
        return true;
    }
    return false;
}

MidiFile parse_midi(const std::string & data) {
    return parse_midi(std::vector<std::uint8_t>(data.begin(), data.end()));
}

} // namespace

int main() {
    const std::string native_abc =
        "X:1\nT:\nM:4/4\nL:1/32\nQ:1/4=95\n"
        "V: Vocal clef=treble\nV: Ins clef=treble\nK:C#m\n% verse\n"
        "V: Vocal\n\"C#m\"^F8-^F8G16|Z|\n"
        "V: Ins\nZ|C,32|\n% bridge\n"
        "V: Vocal\nZ2|\n"
        "V: Ins\nD,32|E,32|\n";
    const auto native_exports = acemusic::score_midi(native_abc);
    const auto native_midi = parse_midi(native_exports.transcription);
    assert(native_midi.format == 1 && native_midi.ppq == 960);
    assert(native_midi.tracks.size() == 4);
    const auto & native_conductor = track_named(native_midi, "Conductor");
    assert(meta_of_type(native_conductor, 0x51).payload ==
        std::vector<std::uint8_t>({0x09, 0xa3, 0x1b}));
    assert(meta_of_type(native_conductor, 0x59).payload ==
        std::vector<std::uint8_t>({4, 1}));
    const auto & native_vocal = track_named(native_midi, "Vocal Melody");
    assert(native_vocal.notes.size() == 2);
    assert(native_vocal.notes[0].pitch == 66 && native_vocal.notes[0].tick == 0);
    assert(native_vocal.notes[1].pitch == 68 && native_vocal.notes[1].tick == 1920);
    assert(track_named(native_midi, "Instrument Melody").notes.size() == 3);
    assert(!native_exports.melody.empty() && !native_exports.vocal.empty() &&
           !native_exports.instrumental.empty() && !native_exports.chords.empty());

    const auto header = [](const std::string & tempo) {
        return "X:1\nM:4/4\nL:1/32\nQ:" + tempo + "\nK:C\n";
    };
    // A bar short of its meter, a missing barline, and a tie to another note.
    assert(rejects([&] { return acemusic::score_midi(header("1/4=95") + "V: Vocal\nC8|\nV: Ins\nZ|\n"); }));
    assert(rejects([&] { return acemusic::score_midi(header("1/4=95") + "V: Vocal\nC32D32|\nV: Ins\nZ2|\n"); }));
    assert(rejects([&] { return acemusic::score_midi(header("1/4=95") + "V: Vocal\nC16-D16|\nV: Ins\nZ|\n"); }));

    // Fractional tempos, as Flash writes them, and a dotted-quarter beat.
    const auto tempo = [&](const std::string & text) {
        const auto midi = parse_midi(acemusic::score_midi(header(text) + "V: Vocal\nz32|\nV: Ins\nC32|\n").melody);
        const auto bytes = meta_of_type(track_named(midi, "Conductor"), 0x51).payload;
        return (bytes[0] << 16) | (bytes[1] << 8) | bytes[2];
    };
    assert(tempo("1/4=120.5") == 497925);
    assert(tempo("3/8=80") == 500000);
    assert(rejects([&] { return acemusic::score_midi(header("1/4=fast") + "V: Vocal\nz32|\nV: Ins\nC32|\n"); }));

    // No chord symbols, no chords file. Key and meter changes land on their
    // ticks, and an inversion takes its bass from the slash.
    const auto changing = acemusic::score_midi(header("1/4=120") +
        "V: Vocal\nz32|\nM:3/4\nK:Ebm\nz24|\nV: Ins\nC32|\nM:3/4\nK:Ebm\nE24|\n");
    assert(changing.chords.empty() && changing.transcription == changing.melody);
    const auto changed = parse_midi(changing.melody);
    const auto & conductor = track_named(changed, "Conductor");
    assert(std::any_of(conductor.meta.begin(), conductor.meta.end(), [](const auto & meta) {
        return meta.type == 0x58 && meta.tick == 3840 && meta.payload[0] == 3;
    }));
    assert(std::any_of(conductor.meta.begin(), conductor.meta.end(), [](const auto & meta) {
        return meta.type == 0x59 && meta.tick == 3840 && meta.payload == std::vector<std::uint8_t>({0xfa, 1});
    }));
    assert(track_named(changed, "Instrument Melody").notes.at(1).pitch == 63);
    const auto inversion = parse_midi(acemusic::score_midi(
        header("1/4=120") + "V: Vocal\n\"C/E\"z16\"N.C.\"z16|\nV: Ins\nZ|\n").chords);
    const auto & notes = track_named(inversion, "Chords").notes;
    assert(notes.size() == 4 && notes[0].pitch == 40);
    return 0;
}
