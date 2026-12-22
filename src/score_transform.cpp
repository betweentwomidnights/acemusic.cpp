// Adapted from yue2.cpp (MIT, betweentwomidnights).
#include "score_transform.h"

#include "abc_score.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace acemusic {
namespace {

using abc::Segment;
using abc::Span;

constexpr double kMinBpm = 20;
constexpr double kMaxBpm = 400;

// Three decimals at most, and none on a whole tempo.
std::string bpm_text(double bpm) {
    char text[32];
    std::snprintf(text, sizeof text, "%.3f", bpm);
    std::string out = text;
    out.erase(out.find_last_not_of('0') + 1);
    if (out.back() == '.') out.pop_back();
    return out;
}

// SheetSage2's spellings: keys as its abc_key writes them, chord roots and
// basses in sharps. The planning header writes keys the same way.
const char * const kMajorKeys[] = {"C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"};
const char * const kMinorKeys[] = {"Cm", "C#m", "Dm", "Ebm", "Em", "Fm", "F#m", "Gm", "G#m", "Am", "Bbm", "Bm"};
const char * const kSharpRoots[] = {"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"};

int wrap(int pitch_class) { return ((pitch_class % 12) + 12) % 12; }

// Pitch class of a leading root ("C", "Eb", "F#"), or -1; `length` is how many
// characters it used.
int root_pitch_class(const std::string & text, std::size_t & length) {
    static const std::string naturals = "C D EF G A B";
    if (text.empty() || text[0] < 'A' || text[0] > 'G') return -1;
    int pitch_class = static_cast<int>(naturals.find(text[0]));
    length = 1;
    if (text.size() > 1 && (text[1] == '#' || text[1] == 'b')) {
        pitch_class += text[1] == '#' ? 1 : -1;
        length = 2;
    }
    return wrap(pitch_class);
}

std::string transpose_key(const std::string & key, int semitones) {
    std::size_t length = 0;
    const int root = root_pitch_class(key, length);
    const auto mode = key.substr(length);
    if (root < 0 || (!mode.empty() && mode != "m")) {
        throw std::invalid_argument("cannot transpose the key " + key +
                                    "; only major and minor keys are supported");
    }
    const int moved = wrap(root + semitones);
    return mode.empty() ? kMajorKeys[moved] : kMinorKeys[moved];
}

// A chord symbol: root, quality, optional /bass. Anything that does not start
// with a root (a no-chord mark) is left alone.
std::string transpose_chord(const std::string & label, int semitones) {
    std::size_t length = 0;
    const int root = root_pitch_class(label, length);
    if (root < 0) return label;
    const auto slash = label.find('/', length);
    std::string out = std::string(kSharpRoots[wrap(root + semitones)]) +
        label.substr(length, slash == std::string::npos ? std::string::npos : slash - length);
    if (slash != std::string::npos) {
        const auto bass_text = label.substr(slash + 1);
        std::size_t bass_length = 0;
        const int bass = root_pitch_class(bass_text, bass_length);
        out += '/';
        out += bass >= 0 && bass_length == bass_text.size()
            ? std::string(kSharpRoots[wrap(bass + semitones)]) : bass_text;
    }
    return out;
}

std::string transpose_mark(const std::string & mark, int semitones) {
    if (mark.size() >= 2 && mark.front() == '"') {
        return '"' + transpose_chord(mark.substr(1, mark.size() - 2), semitones) + '"';
    }
    if (mark.rfind("[K:", 0) == 0) {
        return "[K:" + transpose_key(abc::trim(mark.substr(3, mark.size() - 4)), semitones) + "]";
    }
    return mark;
}

// Rewrites every segment of a lane that holds a note or, when `with_marks`, a
// mark, from `notes`. `edit` adjusts the segment first (its marks and key).
template <typename Edit>
void rewrite_lane(const abc::Parsed & parsed, int lane, const std::vector<Span> & notes,
                  bool with_marks, Edit edit,
                  std::vector<std::vector<std::string>> & line_segments,
                  std::vector<bool> & line_changed) {
    const auto & voice = parsed.voices[static_cast<std::size_t>(lane)];
    for (const auto & segment : voice.segments) {
        bool reached = segment.has_notes || (with_marks && !segment.marks.empty());
        if (!reached) {
            const auto first = abc::first_reaching(notes, segment.begin);
            reached = first < notes.size() && notes[first].begin < segment.end;
        }
        if (!reached) continue;
        Segment copy = segment;
        edit(copy);
        line_segments[copy.line][copy.index] =
            abc::write_bars(copy, notes, parsed.unit_ticks(), copy.key);
        line_changed[copy.line] = true;
    }
}

// The segment holding `tick`; a lane's segments are contiguous from tick 0.
std::size_t segment_at(const std::vector<Segment> & segments, std::uint64_t tick) {
    const auto after = std::upper_bound(
        segments.begin(), segments.end(), tick,
        [](std::uint64_t value, const Segment & segment) { return value < segment.begin; });
    return static_cast<std::size_t>(after - segments.begin()) - 1;
}

} // namespace

std::string scale_abc_tempo(const std::string & abc_text, double factor) {
    if (!(factor > 0.0) || !std::isfinite(factor)) {
        throw std::invalid_argument("tempo factor must be a positive number");
    }
    const auto lines = abc::split_lines(abc_text);
    for (std::size_t index = 0; index < lines.size(); ++index) {
        const auto line = abc::trim(lines[index]);
        if (line == "V: Vocal") break;
        if (line.rfind("Q:", 0) != 0) continue;
        const auto equals = line.rfind('=');
        const auto value = equals == std::string::npos ? std::string() : abc::trim(line.substr(equals + 1));
        char * end = nullptr;
        const double bpm = std::strtod(value.c_str(), &end);
        if (value.empty() || *end != '\0' || !(bpm > 0.0) || !std::isfinite(bpm)) {
            throw std::invalid_argument("the score's Q: field has no tempo to scale");
        }
        const double scaled = bpm * factor;
        if (scaled < kMinBpm || scaled > kMaxBpm) {
            throw std::invalid_argument("that would put the tempo at " + bpm_text(scaled) +
                                        " bpm; the range is " + bpm_text(kMinBpm) + " to " +
                                        bpm_text(kMaxBpm));
        }
        if (bpm_text(scaled) == bpm_text(bpm)) return abc_text;
        (void)abc::parse(abc_text);  // only a score that renders is edited
        std::map<std::size_t, std::string> replaced = {
            {index, line.substr(0, equals + 1) + bpm_text(scaled)}};
        return abc::assemble(abc_text, {}, {}, replaced, "the tempo change");
    }
    throw std::invalid_argument("the score has no Q: tempo");
}

std::string transpose_abc(const std::string & abc_text, int semitones) {
    if (semitones < -24 || semitones > 24) {
        throw std::invalid_argument("transpose by at most two octaves either way");
    }
    if (semitones == 0) return abc_text;
    const auto parsed = abc::parse(abc_text);
    const bool keys_move = semitones % 12 != 0;

    auto line_segments = parsed.line_segments;
    std::vector<bool> line_changed(line_segments.size(), false);
    for (int lane = 0; lane < 2; ++lane) {
        auto notes = parsed.voices[static_cast<std::size_t>(lane)].notes;
        for (auto & note : notes) {
            note.pitch += semitones;
            if (note.pitch < 0 || note.pitch > 127) {
                throw std::invalid_argument("that would move a note out of the MIDI range");
            }
        }
        rewrite_lane(parsed, lane, notes, keys_move, [&](Segment & segment) {
            if (!keys_move) return;
            for (auto & mark : segment.marks) mark.text = transpose_mark(mark.text, semitones);
            segment.key = transpose_key(segment.key, semitones);
        }, line_segments, line_changed);
    }

    // K: lines, in the header and in the voice blocks.
    std::map<std::size_t, std::string> replaced;
    if (keys_move) {
        const auto lines = abc::split_lines(abc_text);
        for (std::size_t index = 0; index < lines.size(); ++index) {
            const auto line = abc::trim(lines[index]);
            if (line.rfind("K:", 0) == 0) {
                replaced[index] = "K:" + transpose_key(abc::trim(line.substr(2)), semitones);
            }
        }
    }
    return abc::assemble(abc_text, line_segments, line_changed, replaced, "the transposition");
}

// Overlaps follow upstream YuE2's vocal priority: every Vocal note is kept, and
// an Ins note it overlaps is trimmed around it. Only bars that change are
// rewritten; every other bar keeps its exact text.
std::string move_abc_melody_to_instrument(const std::string & abc_text) {
    const auto parsed = abc::parse(abc_text);
    const auto & vocal = parsed.voices[0];
    const auto & ins = parsed.voices[1];
    if (vocal.notes.empty()) return abc_text;  // nothing to move

    // Vocal priority: keep every Vocal note, and trim Ins notes around them.
    std::vector<Span> merged = vocal.notes;
    for (const auto & note : ins.notes) {
        std::vector<Span> pieces = {note};
        for (auto index = abc::first_reaching(vocal.notes, note.begin);
             index < vocal.notes.size() && vocal.notes[index].begin < note.end; ++index) {
            const auto & v = vocal.notes[index];
            std::vector<Span> next;
            for (const auto & p : pieces) {
                if (v.end <= p.begin || v.begin >= p.end) { next.push_back(p); continue; }
                if (p.begin < v.begin) next.push_back({p.begin, v.begin, p.pitch});
                if (v.end < p.end) next.push_back({v.end, p.end, p.pitch});
            }
            pieces.swap(next);
        }
        merged.insert(merged.end(), pieces.begin(), pieces.end());
    }
    std::sort(merged.begin(), merged.end(), [](const Span & a, const Span & b) { return a.begin < b.begin; });

    // Bars to rewrite: every Ins bar a Vocal note reaches, then any bar a note
    // is tied across into one of those, old or new, until nothing changes. The
    // old notes count too: a tie out of a kept bar must not land on a bar that
    // no longer continues it.
    std::vector<bool> ins_touched(ins.segments.size(), false);
    for (std::size_t i = 0; i < ins.segments.size(); ++i) {
        const auto & segment = ins.segments[i];
        const auto first = abc::first_reaching(vocal.notes, segment.begin);
        ins_touched[i] = first < vocal.notes.size() && vocal.notes[first].begin < segment.end;
    }
    // joined[i]: some note, old or new, runs across the barline into segment
    // i. Bars joined that way are rewritten together, so a run of them with
    // one touched bar is touched throughout.
    std::vector<bool> joined(ins.segments.size(), false);
    const auto join = [&](const Span & note) {
        const auto last = segment_at(ins.segments, note.end - 1);
        for (auto i = segment_at(ins.segments, note.begin) + 1; i <= last; ++i) joined[i] = true;
    };
    for (const auto & note : merged) join(note);
    for (const auto & note : ins.notes) join(note);
    for (std::size_t i = 1; i < ins.segments.size(); ++i) {
        if (joined[i] && ins_touched[i - 1]) ins_touched[i] = true;
    }
    for (std::size_t i = ins.segments.size(); i-- > 1;) {
        if (joined[i] && ins_touched[i]) ins_touched[i - 1] = true;
    }

    auto line_segments = parsed.line_segments;
    std::vector<bool> line_changed(line_segments.size(), false);
    const auto unit_ticks = parsed.unit_ticks();
    for (const auto & segment : vocal.segments) {
        if (!segment.has_notes) continue;
        line_segments[segment.line][segment.index] =
            abc::write_bars(segment, {}, unit_ticks, segment.key);
        line_changed[segment.line] = true;
    }
    for (std::size_t i = 0; i < ins.segments.size(); ++i) {
        if (!ins_touched[i]) continue;
        const auto & segment = ins.segments[i];
        line_segments[segment.line][segment.index] =
            abc::write_bars(segment, merged, unit_ticks, segment.key);
        line_changed[segment.line] = true;
    }
    return abc::assemble(abc_text, line_segments, line_changed, {}, "melody transfer");
}

std::string swap_abc_lanes(const std::string & abc_text) {
    // Lyric lines follow the notes above them, and a swap moves those notes
    // to the other lane. YuE2 carries lyrics in their own field, not in w:.
    for (const auto & line : abc::split_lines(abc_text)) {
        if (abc::trim(line).rfind("w:", 0) == 0) {
            throw std::invalid_argument("a score with w: lyric lines cannot swap lanes; "
                                        "the lyrics would sit under the wrong notes");
        }
    }
    const auto parsed = abc::parse(abc_text);
    const auto & vocal = parsed.voices[0].notes;
    const auto & ins = parsed.voices[1].notes;
    if (vocal.empty() && ins.empty()) return abc_text;

    auto line_segments = parsed.line_segments;
    std::vector<bool> line_changed(line_segments.size(), false);
    const auto keep = [](Segment &) {};
    rewrite_lane(parsed, 0, ins, false, keep, line_segments, line_changed);
    rewrite_lane(parsed, 1, vocal, false, keep, line_segments, line_changed);
    return abc::assemble(abc_text, line_segments, line_changed, {}, "the lane swap");
}

std::string drop_abc_chords(const std::string & abc_text) {
    const auto parsed = abc::parse(abc_text);
    auto line_segments = parsed.line_segments;
    std::vector<bool> line_changed(line_segments.size(), false);
    for (const auto & voice : parsed.voices) {
        for (const auto & segment : voice.segments) {
            if (segment.text.find('"') == std::string::npos) continue;
            // Chord symbols take no time, so cutting them out of the text
            // leaves every note and rest where it was.
            std::string text;
            for (std::size_t offset = 0; offset < segment.text.size();) {
                if (segment.text[offset] == '"') {
                    offset = segment.text.find('"', offset + 1) + 1;
                    continue;
                }
                text += segment.text[offset++];
            }
            line_segments[segment.line][segment.index] = text;
            line_changed[segment.line] = true;
        }
    }
    bool any = false;
    for (const bool changed : line_changed) any = any || changed;
    if (!any) return abc_text;
    return abc::assemble(abc_text, line_segments, line_changed, {}, "removing the chords");
}

std::string trim_abc(const std::string & abc_text, double seconds) {
    const auto parsed = abc::parse(abc_text);
    const auto length = seconds * parsed.quarter_bpm / 60.0 * (abc::kWholeTicks / 4);

    // The first barline the audio reaches, give or take a tenth of a bar: a
    // render's last frames rarely land exactly on one.
    std::uint64_t cut = 0, bar_begin = 0;
    for (const auto & segment : parsed.voices[0].segments) {
        for (const auto bar_end : segment.bar_ends) {
            cut = bar_end;
            if (static_cast<double>(bar_end) >= length - 0.1 * static_cast<double>(bar_end - bar_begin)) break;
            bar_begin = bar_end;
        }
        if (cut != bar_begin) break;
    }
    if (cut == parsed.voices[0].segments.back().end) return abc_text;

    // Both lanes stop at the cut. A line left with no bars goes, and with it the
    // V: and section lines that only introduced it.
    std::vector<std::string> kept(parsed.line_segments.size());
    for (const auto & voice : parsed.voices) {
        const Segment * last = nullptr;
        for (const auto & segment : voice.segments) {
            if (segment.begin >= cut) break;
            auto text = segment.text;
            if (segment.end > cut) {  // a multi-bar rest runs over it
                const auto bars = std::upper_bound(segment.bar_ends.begin(), segment.bar_ends.end(), cut) -
                    segment.bar_ends.begin();
                if (bars == 0 || segment.bar_ends[static_cast<std::size_t>(bars) - 1] != cut) {
                    throw std::invalid_argument("the lanes have no common barline to stop at");
                }
                text = text.substr(0, text.rfind('Z')) + "Z" + std::to_string(bars);
            }
            kept[segment.line] += text + '|';
            last = &segment;
        }
        // A note held past the cut ends there.
        auto & line = kept[last->line];
        const auto note_end = line.find_last_not_of(" \t|");
        if (line[note_end] == '-') line.erase(note_end, 1);
    }

    const auto lines = abc::split_lines(abc_text);
    std::string out, pending;
    for (std::size_t li = 0; li < lines.size(); ++li) {
        if (parsed.line_segments[li].empty()) {
            pending += lines[li] + '\n';
            continue;
        }
        if (!kept[li].empty()) out += pending + kept[li] + '\n';
        pending.clear();
    }
    (void)abc::parse(out);
    return out;
}

ScoreSummary summarize_abc(const std::string & abc_text) {
    const auto parsed = abc::parse(abc_text);
    ScoreSummary out;
    for (const auto & segment : parsed.voices[0].segments) out.bars += segment.bar_ends.size();
    out.bpm = parsed.quarter_bpm;
    return out;
}

} // namespace acemusic
