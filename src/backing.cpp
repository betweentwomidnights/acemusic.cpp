// Edits for bars of seven, and the ones that write a backing part. ACE Music tends to play an unusual meter in
// 4/4 unless something in the score marks its beats, so these put a bass line
// in the Ins voice: the chord's low root where a group of eighths starts, and
// the octave above on the rest.
#include "abc_score.h"
#include "score_transform.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace acemusic {
namespace {

using Tick = std::uint64_t;
constexpr Tick whole = abc::kWholeTicks;
constexpr Tick sixteenth = whole / 16, seven = whole * 7 / 8;
constexpr std::size_t max_bars = 4096;

struct Bar {
    Tick begin = 0, end = 0;
    std::string meter;
    std::string keys[2];  // at its start, for Vocal and Ins
};

// A score as bars and timed events, to be written out again.
struct Piece {
    std::vector<std::string> header;  // the lines above the voices
    std::vector<Bar> bars;
    std::vector<abc::Span> notes[2];
    std::vector<abc::Mark> marks[2];
    std::vector<abc::Mark> sections;  // the ones below the header
    std::string key;
};

Piece read_piece(const std::string& score, std::size_t limit) {
    Piece piece;
    bool in_body = false;
    int fields = 0;
    std::size_t header_sections = 0;
    for (const auto& raw : abc::split_lines(score)) {
        const auto line = abc::trim(raw);
        in_body = in_body || line == "V: Vocal" || line == "V: Ins";
        const bool tempo_or_unit = line.rfind("Q:", 0) == 0 || line.rfind("L:", 0) == 0;
        if (in_body) {
            if (tempo_or_unit || line.rfind("w:", 0) == 0)
                throw std::invalid_argument("this edit needs one tempo, one ABC unit length and no w: lyric lines");
            continue;
        }
        fields += tempo_or_unit || line.rfind("M:", 0) == 0;
        header_sections += line.size() > 1 && line[0] == '%' && !abc::trim(line.substr(1)).empty();
        piece.header.push_back(raw);
    }
    if (fields != 3) throw std::invalid_argument("the score needs one each of the M:, L: and Q: headers");

    const auto parsed = abc::parse(score, limit);
    piece.key = parsed.keys.front().text;
    piece.sections.assign(parsed.sections.begin() + static_cast<std::ptrdiff_t>(header_sections), parsed.sections.end());
    for (int lane = 0; lane < 2; ++lane) {
        const auto& voice = parsed.voices[static_cast<std::size_t>(lane)];
        piece.notes[lane] = voice.notes;
        std::size_t bar = 0;
        for (const auto& segment : voice.segments) {
            piece.marks[lane].insert(piece.marks[lane].end(), segment.marks.begin(), segment.marks.end());
            for (const auto end : segment.bar_ends) {
                if (lane == 0) piece.bars.push_back({bar ? piece.bars[bar - 1].end : 0, end, "", {}});
                if (bar >= piece.bars.size() || piece.bars[bar].end != end)
                    throw std::invalid_argument("align the Vocal and Ins barlines first");
                piece.bars[bar++].keys[lane] = segment.key;
            }
        }
        for (const auto& mark : piece.marks[lane])
            if (mark.text.rfind("[Q:", 0) == 0 || mark.text.rfind("[L:", 0) == 0)
                throw std::invalid_argument("this edit needs one tempo and one ABC unit length");
    }
    auto meter = parsed.meters.begin();
    for (auto& bar : piece.bars) {
        while (std::next(meter) != parsed.meters.end() && std::next(meter)->tick <= bar.begin) ++meter;
        bar.meter = std::to_string(meter->numerator) + "/" + std::to_string(meter->denominator);
    }
    return piece;
}

std::string write_piece(const Piece& piece) {
    // The coarsest unit every event sits on, a sixteenth at most.
    Tick unit = whole / 16;
    for (int lane = 0; lane < 2; ++lane) {
        for (const auto& note : piece.notes[lane]) unit = std::gcd(std::gcd(unit, note.begin), note.end);
        for (const auto& mark : piece.marks[lane]) unit = std::gcd(unit, mark.tick);
    }
    std::string out;
    for (const auto& line : piece.header) {
        const auto field = abc::trim(line).substr(0, 2);
        if (field == "M:") out += "M:" + piece.bars.front().meter;
        else if (field == "L:") out += "L:1/" + std::to_string(whole / unit);
        else out += line;
        out += '\n';
    }
    std::string meter = piece.bars.front().meter;
    std::string keys[2] = {piece.key, piece.key};
    auto section = piece.sections.begin();
    for (std::size_t first = 0; first < piece.bars.size();) {
        const auto& opening = piece.bars[first];
        for (; section != piece.sections.end() && section->tick <= opening.begin; ++section)
            out += "% " + section->text + '\n';
        // Up to four bars to a line, broken where a line has to come between.
        std::size_t last = first + 1;
        while (last < piece.bars.size() && last < first + 4) {
            const auto& bar = piece.bars[last];
            if (bar.meter != opening.meter || bar.keys[0] != opening.keys[0] || bar.keys[1] != opening.keys[1] ||
                (section != piece.sections.end() && section->tick <= bar.begin)) break;
            ++last;
        }
        for (int lane = 0; lane < 2; ++lane) {
            out += lane == 0 ? "V: Vocal\n" : "V: Ins\n";
            if (opening.meter != meter) out += "M:" + opening.meter + '\n';
            if (opening.keys[lane] != keys[lane]) out += "K:" + opening.keys[lane] + '\n';
            keys[lane] = opening.keys[lane];
            for (std::size_t i = first; i < last; ++i) {
                const auto& bar = piece.bars[i];
                abc::Segment segment;
                segment.begin = bar.begin;
                segment.end = bar.end;
                segment.bar_ends = {bar.end};
                for (const auto& mark : piece.marks[lane]) {
                    if (mark.tick < bar.begin || mark.tick >= bar.end) continue;
                    segment.marks.push_back(mark);
                    if (mark.text.rfind("[K:", 0) == 0)
                        keys[lane] = abc::trim(mark.text.substr(3, mark.text.size() - 4));
                }
                const auto note = abc::first_reaching(piece.notes[lane], bar.begin);
                const bool empty = segment.marks.empty() &&
                    (note == piece.notes[lane].size() || piece.notes[lane][note].begin >= bar.end);
                out += empty ? "Z" : abc::write_bars(segment, piece.notes[lane], unit, bar.keys[lane],
                                                     bar.meter == "6/8" ? whole * 3 / 8 : 0);
                out += '|';
            }
            out += '\n';
        }
        meter = opening.meter;
        first = last;
    }
    (void)abc::parse(out, max_bars);
    return out;
}

// The pitch class a bass player would take from a chord symbol or a key, or -1.
int bass_pitch_class(const std::string& text) {
    std::size_t length = 0;
    const int root = abc::root_pitch_class(text, length);
    const auto slash = text.find('/');
    if (root < 0 || slash == std::string::npos) return root;
    const int bass = abc::root_pitch_class(text.substr(slash + 1), length);
    return bass < 0 ? root : bass;
}

// Whether a bar already holds a backing part, perhaps for chords since changed.
bool is_backing(const std::vector<abc::Span>& notes, const Bar& bar, Tick eighth, int count,
                const std::vector<int>& groups) {
    auto note = abc::first_reaching(notes, bar.begin);
    for (int i = 0; i < count; ++i, ++note) {
        const Tick at = bar.begin + eighth * static_cast<Tick>(i);
        const int low = std::find(groups.begin(), groups.end(), i) != groups.end() ? 57 : 69;
        if (note >= notes.size() || notes[note].begin != at || notes[note].end != at + eighth ||
            notes[note].pitch < low || notes[note].pitch >= low + 12) return false;
    }
    return true;
}

// Replaces Ins with the backing, in every bar of `count` eighths. In a bar
// where Vocal rests, the Ins melody moves there so it is still heard; where
// both play, Vocal is the melody and the Ins line goes.
void add_backing(Piece& piece, Tick eighth, int count, const std::vector<int>& groups) {
    std::vector<std::pair<Tick, int>> roots;
    for (const auto& marks : piece.marks)
        for (const auto& mark : marks)
            if (mark.text.size() > 2 && mark.text.front() == '"')
                if (const int root = bass_pitch_class(mark.text.substr(1, mark.text.size() - 2)); root >= 0)
                    roots.emplace_back(mark.tick, root);
    std::stable_sort(roots.begin(), roots.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

    const auto vocal = piece.notes[0];
    const auto ins = std::move(piece.notes[1]);
    piece.notes[1].clear();
    for (const auto& bar : piece.bars) {
        const bool full = bar.end - bar.begin == eighth * static_cast<Tick>(count);
        const auto sung = abc::first_reaching(vocal, bar.begin);
        const bool rests = sung == vocal.size() || vocal[sung].begin >= bar.end;
        if (!full || (rests && !is_backing(ins, bar, eighth, count, groups))) {
            auto& lane = piece.notes[full ? 0 : 1];
            for (auto i = abc::first_reaching(ins, bar.begin); i < ins.size() && ins[i].begin < bar.end; ++i) {
                const abc::Span part{std::max(ins[i].begin, bar.begin), std::min(ins[i].end, bar.end), ins[i].pitch};
                // A note held over the barline stays one note.
                const auto held = std::find_if(lane.begin(), lane.end(), [&](const abc::Span& note) {
                    return ins[i].begin < bar.begin && note.end == bar.begin && note.pitch == part.pitch;
                });
                if (held != lane.end()) held->end = part.end;
                else lane.push_back(part);
            }
        }
        if (!full) continue;
        for (int i = 0; i < count; ++i) {
            const Tick at = bar.begin + eighth * static_cast<Tick>(i);
            int root = roots.empty() ? bass_pitch_class(bar.keys[0]) : roots.front().second;
            for (const auto& [tick, pitch_class] : roots) {
                if (tick > at) break;
                root = pitch_class;
            }
            // From A3 up to G#4.
            const int low = 57 + (std::max(root, 0) + 3) % 12;
            const bool strong = std::find(groups.begin(), groups.end(), i) != groups.end();
            piece.notes[1].push_back({at, at + eighth, strong ? low : low + 12});
        }
    }
    const auto earlier = [](const abc::Span& a, const abc::Span& b) { return a.begin < b.begin; };
    std::stable_sort(piece.notes[0].begin(), piece.notes[0].end(), earlier);
}

bool same_notes(const std::vector<abc::Span>& a, const std::vector<abc::Span>& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const abc::Span& x, const abc::Span& y) {
        return x.begin == y.begin && x.end == y.end && x.pitch == y.pitch;
    });
}

// Whether the bars alternate 4/4 and 3/4, which is how sevens are written for
// ACE Music. A render can stop halfway through the last one.
bool is_paired(const Piece& piece) {
    for (std::size_t i = 0; i < piece.bars.size(); ++i)
        if (piece.bars[i].meter != (i % 2 ? "3/4" : "4/4")) return false;
    return piece.bars.size() > 1;
}

// Those pairs as real 7/8 bars: everything half as long, at half the tempo.
void join_pairs(Piece& piece) {
    for (int lane = 0; lane < 2; ++lane) {
        for (auto& note : piece.notes[lane]) note = {note.begin / 2, note.end / 2, note.pitch};
        for (auto& mark : piece.marks[lane]) mark.tick /= 2;
    }
    for (auto& section : piece.sections) section.tick /= 2;
    std::vector<Bar> bars;
    for (std::size_t i = 0; i < piece.bars.size(); i += 2) {
        auto bar = piece.bars[i];
        bar.begin = seven * bars.size();
        bar.end = bar.begin + seven;
        bar.meter = "7/8";
        bars.push_back(std::move(bar));
    }
    piece.bars = std::move(bars);
}

// What sounds in one sixteenth: the pitch classes that start on it, and the
// chord's root.
using Step = std::array<float, 24>;

std::vector<Step> sixteenths(const Piece& piece, Tick from) {
    std::vector<Step> steps((piece.bars.back().end - from) / sixteenth, Step{});
    std::vector<std::pair<Tick, int>> roots;
    std::size_t length = 0;
    for (int lane = 0; lane < 2; ++lane) {
        for (const auto& note : piece.notes[lane])
            if (note.begin >= from) steps[(note.begin - from) / sixteenth][static_cast<std::size_t>(note.pitch % 12)] += 1;
        for (const auto& mark : piece.marks[lane])
            if (mark.text.size() > 2 && mark.text.front() == '"')
                if (const int root = abc::root_pitch_class(mark.text.substr(1, mark.text.size() - 2), length); root >= 0)
                    roots.emplace_back(mark.tick, root);
    }
    std::stable_sort(roots.begin(), roots.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    auto next = roots.begin();
    int root = -1;
    for (std::size_t i = 0; i < steps.size(); ++i) {
        for (; next != roots.end() && next->first < from + (i + 1) * sixteenth; ++next) root = next->second;
        if (root >= 0) steps[i][static_cast<std::size_t>(12 + root)] = 1;
    }
    return steps;
}

// How much of the music comes back after `lag` sixteenths, from 0 to 1. Notes
// and chords count equally.
double repeats(const std::vector<Step>& steps, std::size_t lag) {
    if (steps.size() < lag + 2 * 14) return 0;
    double sum = 0;
    int kinds = 0;
    for (std::size_t kind = 0; kind < 24; kind += 12) {
        double same = 0, before = 0, after = 0, all = 0;
        for (std::size_t i = 0; i < steps.size(); ++i)
            for (std::size_t k = kind; k < kind + 12; ++k) {
                all += steps[i][k];
                if (i + lag >= steps.size()) continue;
                same += steps[i][k] * steps[i + lag][k];
                before += steps[i][k] * steps[i][k];
                after += steps[i + lag][k] * steps[i + lag][k];
            }
        if (before > 0 && after > 0) sum += same / std::sqrt(before * after);
        kinds += all > 0;
    }
    return kinds ? sum / kinds : 0;
}

// SheetSage2 never writes 7/8. It hears the notes of a song in seven where they
// are, but bars them in 3/4 or 4/4. Such a song still repeats every four and
// eight bars of seven, and not every four or eight of the bars it was given.
bool repeats_in_seven(const std::vector<Step>& steps) {
    const double four = repeats(steps, 4 * 14), sevens = (four + repeats(steps, 8 * 14)) / 2;
    if (std::min(four, sevens) < 0.25) return false;
    for (const std::size_t bar : {12, 16}) {
        const double other = repeats(steps, 4 * bar);
        if (four < other || sevens < 1.5 * (other + repeats(steps, 8 * bar)) / 2) return false;
    }
    return true;
}

// The sixteenth each bar of seven starts on. The transcriber sometimes counts a
// beat too many or too few, so a bar may also be a quarter longer or shorter.
// Every bar is matched against the average of its place in a four-bar phrase,
// starting from evenly spaced bars and repeated until they settle.
std::vector<std::size_t> seven_starts(const std::vector<Step>& steps) {
    constexpr std::size_t bar_steps = 14, phrase = 4, features = 24;
    constexpr double slip_cost = 0.6, chord_gain = 0.4;
    constexpr double unreached = -std::numeric_limits<double>::infinity();
    const std::size_t places = steps.size() / 2;  // a bar starts on an eighth
    using Shape = std::array<float, bar_steps * features>;
    const auto unit_length = [](Shape& shape) {
        const double size = std::sqrt(std::inner_product(shape.begin(), shape.end(), shape.begin(), 0.0));
        if (size > 0) for (auto& value : shape) value = static_cast<float>(value / size);
    };
    std::vector<Shape> shapes(places);
    std::vector<double> chord(places);  // whether a new one starts there, or an eighth away
    const auto changes = [&](std::size_t step) {
        return step < steps.size() && (step == 0 || !std::equal(steps[step].begin() + 12, steps[step].end(), steps[step - 1].begin() + 12));
    };
    for (std::size_t i = 0; i < places; ++i) {
        for (std::size_t j = 0; j < bar_steps && 2 * i + j < steps.size(); ++j)
            for (std::size_t k = 0; k < features; ++k)
                shapes[i][j * features + k] = steps[2 * i + j][k] * (k < 12 ? 1.f : .5f);
        unit_length(shapes[i]);
        chord[i] = changes(2 * i) ? 1 : (i && changes(2 * i - 2)) || changes(2 * i + 2) ? 0.7 : 0;
    }
    std::vector<std::size_t> starts;
    for (std::size_t i = 0; 2 * i + bar_steps <= steps.size(); i += bar_steps / 2) starts.push_back(i);
    for (int pass = 0; pass < 5; ++pass) {
        std::vector<Shape> average(phrase, Shape{});
        for (std::size_t bar = 0; bar < starts.size(); ++bar)
            for (std::size_t k = 0; k < average[0].size(); ++k) average[bar % phrase][k] += shapes[starts[bar]][k];
        for (auto& shape : average) unit_length(shape);

        std::vector<std::array<double, phrase>> best(places);
        std::vector<std::array<std::size_t, phrase>> step(places);
        for (std::size_t i = 0; i < places; ++i)
            for (std::size_t bar = 0; bar < phrase; ++bar) {
                best[i][bar] = i == 0 && bar == 0 ? 0 : unreached;
                step[i][bar] = 0;
                for (const std::size_t length : {7, 5, 9}) {
                    if (i < length) continue;
                    const double from = best[i - length][(bar + phrase - 1) % phrase] - (length == 7 ? 0 : slip_cost);
                    if (from > best[i][bar]) {
                        best[i][bar] = from;
                        step[i][bar] = length;
                    }
                }
                if (std::isfinite(best[i][bar]))
                    best[i][bar] += chord_gain * chord[i] +
                        std::inner_product(shapes[i].begin(), shapes[i].end(), average[bar].begin(), 0.0);
            }
        std::size_t at = places - 1, bar = 0;
        for (std::size_t i = places - std::min<std::size_t>(places, 9); i < places; ++i)
            for (std::size_t b = 0; b < phrase; ++b)
                if (best[i][b] > best[at][bar]) at = i, bar = b;
        std::vector<std::size_t> found{at};
        while (step[at][bar]) {
            at -= step[at][bar];
            bar = (bar + phrase - 1) % phrase;
            found.push_back(at);
        }
        std::reverse(found.begin(), found.end());
        if (found == starts) break;
        starts = std::move(found);
    }
    for (auto& start : starts) start *= 2;
    return starts;
}

// The key a lane is in at `tick`.
std::string key_at(const Piece& piece, int lane, Tick tick) {
    const auto after = std::upper_bound(piece.bars.begin(), piece.bars.end(), tick,
                                        [](Tick at, const Bar& bar) { return at < bar.end; });
    const auto& bar = after == piece.bars.end() ? piece.bars.back() : *after;
    auto key = bar.keys[lane];
    for (const auto& mark : piece.marks[lane])
        if (mark.tick >= bar.begin && mark.tick < tick && mark.text.rfind("[K:", 0) == 0)
            key = abc::trim(mark.text.substr(3, mark.text.size() - 4));
    return key;
}

// Moves the barlines of a song in seven to where its bars are, and leaves the
// notes alone except in a bar the transcriber miscounted. Returns whether the
// piece was one.
bool bar_in_seven(Piece& piece) {
    const std::size_t pickup = piece.bars.size() > 1 && piece.bars[0].end < whole * 3 / 4;
    for (std::size_t i = pickup; i < piece.bars.size(); ++i)
        if (piece.bars[i].meter != "3/4" && piece.bars[i].meter != "4/4") return false;
    const Tick from = pickup ? piece.bars[0].end : 0;
    const auto steps = sixteenths(piece, from);
    if (!repeats_in_seven(steps)) return false;

    // Barlines on the old timeline, from the first bar to the last one with
    // anything in it.
    std::vector<Tick> lines;
    for (const auto start : seven_starts(steps)) lines.push_back(from + start * sixteenth);
    Tick last = from;
    for (int lane = 0; lane < 2; ++lane) {
        if (!piece.notes[lane].empty()) last = std::max(last, piece.notes[lane].back().end - 1);
        for (const auto& mark : piece.marks[lane]) last = std::max(last, mark.tick);
    }
    while (lines.size() > 1 && lines.back() > last) lines.pop_back();
    do lines.push_back(lines.back() + seven); while (lines.back() <= last);

    std::vector<Bar> bars;
    if (pickup) bars.push_back(piece.bars[0]);
    for (std::size_t i = 0; i + 1 < lines.size(); ++i) {
        const Tick begin = from + seven * i;
        bars.push_back({begin, begin + seven, "7/8", {key_at(piece, 0, lines[i]), key_at(piece, 1, lines[i])}});
    }
    const Tick end = bars.back().end;
    // A beat too many or too few comes out of the last half of its bar.
    const auto place = [&](Tick tick) {
        if (tick < from) return tick;
        const auto after = std::upper_bound(lines.begin(), lines.end(), tick);
        if (after == lines.end()) return end;
        const auto i = static_cast<std::size_t>(after - lines.begin()) - 1;
        const Tick length = lines[i + 1] - lines[i], at = tick - lines[i];
        const Tick kept = length > seven ? 10 * sixteenth : 6 * sixteenth;
        const Tick moved = length == seven || at <= kept ? at : length > seven ? kept + (at - kept) / 2 : kept + (at - kept) * 2;
        return from + seven * i + moved;
    };
    for (auto& section : piece.sections) section.tick = from + (place(section.tick) + seven / 2 - from) / seven * seven;
    for (int lane = 0; lane < 2; ++lane) {
        auto& notes = piece.notes[lane];
        for (auto& note : notes) note = {place(note.begin), place(note.end), note.pitch};
        auto& marks = piece.marks[lane];
        for (auto& mark : marks) mark.tick = place(mark.tick);
        marks.erase(std::remove_if(marks.begin(), marks.end(), [&](const auto& mark) { return mark.tick >= end; }), marks.end());
        // The transcriber puts chords on quarter notes, and every other bar of
        // seven starts between two of them.
        for (std::size_t bar = pickup; bar < bars.size(); ++bar) {
            abc::Mark* chord = nullptr;
            int near = 0;
            for (auto& mark : marks)
                if (mark.text.front() == '"' && mark.tick + 2 * sixteenth >= bars[bar].begin && mark.tick <= bars[bar].begin + 2 * sixteenth)
                    chord = &mark, ++near;
            if (near == 1) chord->tick = bars[bar].begin;
        }
        std::stable_sort(marks.begin(), marks.end(), [](const auto& a, const auto& b) { return a.tick < b.tick; });
    }
    piece.bars = std::move(bars);
    return true;
}

} // namespace

// ACE Music plays a score marked M:7/8 in 4/4. It does play sevens when each
// bar is written as 4/4 and then 3/4 at twice the tempo, an eighth as a
// quarter, over a 2+2+3 backing part.
std::string rephrase_abc_7_8(const std::string& score) {
    auto piece = read_piece(score, max_bars / 2);
    if (is_paired(piece)) return score;
    if (piece.bars.back().meter == "6/8") piece = read_piece(rephrase_abc_4_4(score), max_bars / 2);
    else bar_in_seven(piece);

    constexpr Tick two_beats = whole / 2, three_beats = whole * 3 / 4, out_bar = whole * 7 / 4;
    const auto length = [&](std::size_t i) { return piece.bars[i].end - piece.bars[i].begin; };
    // A short opening bar is a pickup: it lands at the end of a full one.
    const bool pickup = piece.bars.size() > 1 && length(0) < seven;
    for (std::size_t i = pickup; i < piece.bars.size(); ++i)
        if (length(i) != whole && length(i) != seven && length(i) != three_beats)
            throw std::invalid_argument("bar " + std::to_string(i + 1) + " is " + piece.bars[i].meter +
                                        "; use 4/4, 3/4, 6/8 or 7/8 bars, with an optional opening pickup");

    // The last beat of a bar gives way: the fourth is squeezed into an eighth, or
    // the third of a 3/4 bar held for three. Everything is then written twice as
    // long.
    const auto place = [&](Tick tick) {
        std::size_t i = 0;
        const auto after = std::upper_bound(piece.bars.begin(), piece.bars.end(), tick,
                                            [](Tick at, const Bar& bar) { return at < bar.end; });
        if (after == piece.bars.end()) return out_bar * piece.bars.size();
        i = static_cast<std::size_t>(after - piece.bars.begin());
        const Tick from = pickup && i == 0 ? length(1) : length(i);
        const Tick at = from - length(i) + tick - piece.bars[i].begin;
        if (from == three_beats && at > two_beats) return out_bar * i + 3 * at - two_beats;
        return out_bar * i + (from == seven || at <= three_beats ? 2 * at : three_beats + at);
    };
    for (int lane = 0; lane < 2; ++lane) {
        for (auto& note : piece.notes[lane]) note = {place(note.begin), place(note.end), note.pitch};
        for (auto& mark : piece.marks[lane]) mark.tick = place(mark.tick);
    }
    // The pickup's label belongs to the whole bar it now sits in.
    for (auto& section : piece.sections) section.tick = place(section.tick) / out_bar * out_bar;
    for (std::size_t i = 0; i < piece.bars.size(); ++i) {
        piece.bars[i].begin = out_bar * i;
        piece.bars[i].end = out_bar * (i + 1);
    }
    add_backing(piece, whole / 4, 7, {0, 2, 4});

    std::vector<Bar> halves;
    for (const auto& bar : piece.bars) {
        auto four = bar, three = bar;
        four.end = three.begin = bar.begin + whole;
        four.meter = "4/4";
        three.meter = "3/4";
        // A key changed inside the first half holds in the second.
        for (int lane = 0; lane < 2; ++lane)
            for (const auto& mark : piece.marks[lane])
                if (mark.tick >= four.begin && mark.tick < four.end && mark.text.rfind("[K:", 0) == 0)
                    three.keys[lane] = abc::trim(mark.text.substr(3, mark.text.size() - 4));
        halves.push_back(std::move(four));
        halves.push_back(std::move(three));
    }
    piece.bars = std::move(halves);
    // ACE Music drops back into 4/4 when the written tempo has a fraction.
    const auto written = write_piece(piece);
    const double bpm = summarize_abc(written).bpm;
    return scale_abc_tempo(written, std::round(2 * bpm) / bpm);
}

std::string sevens_to_4_4(const std::string& score) {
    Piece piece;
    try {
        piece = read_piece(score, max_bars);
    } catch (const std::invalid_argument&) {
        return score;  // the edit this is for says what is wrong
    }
    const bool paired = piece.bars.size() > 3 && is_paired(piece);
    if (paired) join_pairs(piece);
    else if (piece.bars.back().meter != "7/8" && !bar_in_seven(piece)) return score;

    const std::size_t pickup = piece.bars.size() > 1 && piece.bars[0].end < seven;
    for (std::size_t i = pickup; i < piece.bars.size(); ++i)
        if (piece.bars[i].end - piece.bars[i].begin != seven) return score;
    // The odd eighth at the end of the bar becomes a whole beat.
    const Tick lead = pickup ? seven - piece.bars[0].end : 0;
    const auto place = [&](Tick tick) {
        const Tick at = (tick + lead) % seven;
        return (tick + lead) / seven * whole + (at <= whole * 3 / 4 ? at : 2 * at - whole * 3 / 4);
    };
    for (int lane = 0; lane < 2; ++lane) {
        for (auto& note : piece.notes[lane]) note = {place(note.begin), place(note.end), note.pitch};
        for (auto& mark : piece.marks[lane]) mark.tick = place(mark.tick);
    }
    for (auto& section : piece.sections) section.tick = place(section.tick) / whole * whole;
    for (std::size_t i = 0; i < piece.bars.size(); ++i) {
        piece.bars[i].begin = whole * i;
        piece.bars[i].end = whole * (i + 1);
        piece.bars[i].meter = "4/4";
    }
    const auto straight = write_piece(piece);
    return paired ? scale_abc_tempo(straight, 0.5) : straight;
}

std::string backing_abc_6_8(const std::string& score) {
    auto piece = read_piece(score, max_bars);
    for (std::size_t i = 0; i < piece.bars.size(); ++i) {
        const bool pickup = i == 0 && piece.bars.size() > 1 && piece.bars[0].end < whole * 3 / 4;
        if (piece.bars[i].meter != "6/8" && !pickup)
            throw std::invalid_argument("bar " + std::to_string(i + 1) + " is " + piece.bars[i].meter +
                                        "; put the score in 6/8 first");
    }
    const auto before = piece.notes[1];
    auto backed = piece;
    add_backing(backed, whole / 8, 6, {0, 3});
    return same_notes(before, backed.notes[1]) ? score : write_piece(backed);
}

} // namespace acemusic
