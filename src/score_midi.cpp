// Adapted from yue2.cpp (MIT, betweentwomidnights).
#include "score_midi.h"

#include "abc_score.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace acemusic {
namespace {

using Bytes = std::vector<std::uint8_t>;
constexpr std::uint16_t kPpq = abc::kWholeTicks / 4;

struct Event {
    std::uint32_t tick = 0;
    int order = 0;  // among events on one tick: setup, note-offs, note-ons
    Bytes bytes;
};

void append_be(Bytes & out, std::uint32_t value, int size) {
    while (size-- > 0) out.push_back(static_cast<std::uint8_t>(value >> (8 * size)));
}

void append_vlq(Bytes & out, std::uint32_t value) {
    std::uint8_t bytes[5];
    int count = 0;
    bytes[count++] = static_cast<std::uint8_t>(value & 0x7fU);
    while ((value >>= 7U) != 0) bytes[count++] = static_cast<std::uint8_t>((value & 0x7fU) | 0x80U);
    while (count-- > 0) out.push_back(bytes[count]);
}

template <typename Payload>
Event meta(std::uint32_t tick, int order, std::uint8_t type, const Payload & payload) {
    Event event{tick, order, {0xff, type}};
    append_vlq(event.bytes, static_cast<std::uint32_t>(payload.size()));
    event.bytes.insert(event.bytes.end(), payload.begin(), payload.end());
    return event;
}

Bytes track(const std::string & name, std::vector<Event> events) {
    events.push_back(meta(0, -100, 0x03, name));
    std::stable_sort(events.begin(), events.end(), [](const Event & a, const Event & b) {
        return std::tie(a.tick, a.order) < std::tie(b.tick, b.order);
    });
    Bytes body;
    std::uint32_t previous = 0;
    for (const auto & event : events) {
        append_vlq(body, event.tick - previous);
        previous = event.tick;
        body.insert(body.end(), event.bytes.begin(), event.bytes.end());
    }
    body.insert(body.end(), {0x00, 0xff, 0x2f, 0x00});
    Bytes out = {'M', 'T', 'r', 'k'};
    append_be(out, static_cast<std::uint32_t>(body.size()), 4);
    out.insert(out.end(), body.begin(), body.end());
    return out;
}

std::string file(const std::vector<const Bytes *> & tracks) {
    Bytes out = {'M', 'T', 'h', 'd'};
    append_be(out, 6, 4);
    append_be(out, 1, 2);
    append_be(out, static_cast<std::uint32_t>(tracks.size()), 2);
    append_be(out, kPpq, 2);
    for (const auto * one : tracks) out.insert(out.end(), one->begin(), one->end());
    return {out.begin(), out.end()};
}

// Sharps in the key signature, negative for flats, and whether it is minor. An
// unknown key reads as C major, as it does everywhere else in the dialect.
std::vector<std::uint8_t> key_signature(const std::string & key) {
    const auto accidentals = abc::key_accidentals(key);
    int sharps = 0;
    for (const int value : accidentals) sharps += value;
    const bool minor = !key.empty() && key.back() == 'm';
    return {static_cast<std::uint8_t>(static_cast<std::int8_t>(sharps)), std::uint8_t{minor}};
}

int root_pitch_class(const std::string & root) {
    static const std::string naturals = "C D EF G A B";
    if (root.empty() || root[0] < 'A' || root[0] > 'G' || root.size() > 2) return -1;
    int pitch_class = static_cast<int>(naturals.find(root[0]));
    if (root.size() == 2) {
        if (root[1] != '#' && root[1] != 'b') return -1;
        pitch_class += root[1] == '#' ? 1 : -1;
    }
    return (pitch_class + 12) % 12;
}

// A close voicing around C3 over a bass note; empty for a label that is not a
// chord, such as "N.C.".
std::vector<int> chord_pitches(const std::string & label) {
    static const std::map<std::string, std::vector<int>> qualities = {
        {"", {0, 4, 7}},        {"maj", {0, 4, 7}},      {"m", {0, 3, 7}},
        {"min", {0, 3, 7}},     {"dim", {0, 3, 6}},      {"aug", {0, 4, 8}},
        {"7", {0, 4, 7, 10}},   {"maj7", {0, 4, 7, 11}}, {"m7", {0, 3, 7, 10}},
        {"dim7", {0, 3, 6, 9}}, {"m7b5", {0, 3, 6, 10}}, {"sus2", {0, 2, 7}},
        {"sus4", {0, 5, 7}},    {"7sus4", {0, 5, 7, 10}}, {"6", {0, 4, 7, 9}},
        {"m6", {0, 3, 7, 9}},   {"m(maj7)", {0, 3, 7, 11}},
    };
    const auto slash = label.find('/');
    const auto body = label.substr(0, slash);
    const std::size_t root_end = body.size() > 1 && (body[1] == '#' || body[1] == 'b') ? 2 : 1;
    const int root = root_pitch_class(body.substr(0, root_end));
    if (root < 0) return {};
    const auto quality = qualities.find(body.substr(root_end));
    if (quality == qualities.end()) return {};
    std::vector<int> out = {36 + root};
    if (slash != std::string::npos) {
        const int bass = root_pitch_class(label.substr(slash + 1));
        if (bass >= 0) out.front() = 36 + bass;
    }
    for (const int interval : quality->second) out.push_back(48 + root + interval);
    return out;
}

} // namespace

ScoreMidi score_midi(const std::string & text) {
    const auto score = abc::parse(text);
    const auto end = score.voices[0].segments.back().end;
    if (end > std::numeric_limits<std::uint32_t>::max() / 2) {
        throw std::invalid_argument("ABC score is too long for Standard MIDI");
    }
    const auto at = [](std::uint64_t tick) { return static_cast<std::uint32_t>(tick); };

    std::vector<Event> conductor;
    const auto micros = static_cast<std::uint32_t>(std::llround(60000000.0 / score.quarter_bpm));
    conductor.push_back(meta(0, -90, 0x51, Bytes{static_cast<std::uint8_t>(micros >> 16),
                                                static_cast<std::uint8_t>(micros >> 8),
                                                static_cast<std::uint8_t>(micros)}));
    for (const auto & meter : score.meters) {
        if ((meter.denominator & (meter.denominator - 1)) != 0 || meter.denominator > 128 ||
            meter.numerator > 255) {
            throw std::invalid_argument("ABC meter denominator must be a supported power of two");
        }
        std::uint8_t power = 0;
        for (auto value = meter.denominator; value > 1; value >>= 1) ++power;
        conductor.push_back(meta(at(meter.tick), -80, 0x58,
                                 Bytes{static_cast<std::uint8_t>(meter.numerator), power, 24, 8}));
    }
    for (const auto & key : score.keys) {
        conductor.push_back(meta(at(key.tick), -70, 0x59, key_signature(key.text)));
    }
    for (const auto & section : score.sections) {
        conductor.push_back(meta(at(section.tick), -60, 0x06, section.text));
    }

    std::vector<Event> lanes[2];
    for (std::uint8_t lane = 0; lane < 2; ++lane) {
        const auto on = static_cast<std::uint8_t>(0x90 | lane), off = static_cast<std::uint8_t>(0x80 | lane);
        lanes[lane].push_back({0, -90, {static_cast<std::uint8_t>(0xc0 | lane), 0}});
        for (const auto & note : score.voices[lane].notes) {
            const auto pitch = static_cast<std::uint8_t>(note.pitch);
            lanes[lane].push_back({at(note.begin), 10, {on, pitch, 100}});
            lanes[lane].push_back({at(note.end), 0, {off, pitch, 0}});
        }
    }

    // A chord sounds until the next symbol. Two on one tick: the later wins.
    std::map<std::uint32_t, std::string> marks;
    for (const auto & segment : score.voices[0].segments) {
        for (const auto & mark : segment.marks) {
            if (mark.text.front() == '"') marks[at(mark.tick)] = mark.text.substr(1, mark.text.size() - 2);
        }
    }
    std::vector<Event> chords;
    for (auto mark = marks.begin(); mark != marks.end(); ++mark) {
        const auto next = std::next(mark);
        const auto until = next == marks.end() ? at(end) : next->first;
        chords.push_back(meta(mark->first, -20, 0x01, mark->second));
        for (const int value : chord_pitches(mark->second)) {
            const auto pitch = static_cast<std::uint8_t>(value);
            chords.push_back({mark->first, 10, {0x92, pitch, 48}});
            chords.push_back({until, 0, {0x82, pitch, 0}});
        }
    }
    if (!chords.empty()) chords.push_back({0, -90, {0xc2, 0}});

    const auto tempo = track("Conductor", std::move(conductor));
    const auto vocal = track("Vocal Melody", std::move(lanes[0]));
    const auto instrumental = track("Instrument Melody", std::move(lanes[1]));
    ScoreMidi out;
    out.melody = file({&tempo, &vocal, &instrumental});
    out.vocal = file({&tempo, &vocal});
    out.instrumental = file({&tempo, &instrumental});
    if (chords.empty()) {
        out.transcription = out.melody;
    } else {
        const auto harmony = track("Chords", std::move(chords));
        out.transcription = file({&tempo, &vocal, &instrumental, &harmony});
        out.chords = file({&tempo, &harmony});
    }
    return out;
}

} // namespace acemusic
