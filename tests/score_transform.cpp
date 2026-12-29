// Adapted from yue2.cpp (MIT, betweentwomidnights).
// The score editor's transforms, on one small score: E flat major, a Vocal note
// tied across the barline, chords on Vocal, and a multi-bar rest on Ins.
#include "score_transform.h"

#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string score(const std::string & key, const std::string & tempo,
                  const std::string & vocal, const std::string & ins) {
    return "X:1\nL:1/32\nM:4/4\nK:" + key + "\nQ:1/4=" + tempo + "\n"
        "V: Vocal clef=treble name=\"Vocal Melody\" snm=\"Vocal\"\n"
        "V: Ins clef=treble name=\"Ins Melody\" snm=\"Inst.\"\n"
        "% verse\n"
        "V: Vocal\n" + vocal + "\n"
        "V: Ins\n" + ins + "\n";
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

void check(const std::string & got, const std::string & expected) {
    if (got != expected) {
        std::printf("got:\n%s\nexpected:\n%s\n", got.c_str(), expected.c_str());
        std::fflush(stdout);
    }
    assert(got == expected);
}

} // namespace

int main() {
    // In E flat: e, f and g are Eb5, F5 and G5; E, is Eb3.
    const auto source = score("Eb", "100",
        "\"Eb\"e8 f8 g16-|\"Cm\"g16 z16|",
        "E,32|Z1|");

    // Tempo: only the Q: line moves.
    check(acemusic::scale_abc_tempo(source, 0.5), score("Eb", "50",
        "\"Eb\"e8 f8 g16-|\"Cm\"g16 z16|", "E,32|Z1|"));
    check(acemusic::scale_abc_tempo(source, 2.0), score("Eb", "200",
        "\"Eb\"e8 f8 g16-|\"Cm\"g16 z16|", "E,32|Z1|"));
    const auto quarter = acemusic::scale_abc_tempo(acemusic::scale_abc_tempo(source, 0.5), 0.5);
    assert(rejects([&] { return acemusic::scale_abc_tempo(quarter, 0.5); }));  // 13 bpm
    assert(rejects([&] { return acemusic::scale_abc_tempo(score("C", "300", "z32|", "z32|"), 2.0); }));

    // Flash writes fractional tempos, and they scale without rounding.
    check(acemusic::scale_abc_tempo(score("C", "120.5", "z32|", "z32|"), 0.5),
          score("C", "60.25", "z32|", "z32|"));
    check(acemusic::scale_abc_tempo(score("C", "118", "z32|", "z32|"), 112.0 / 118.0),
          score("C", "112", "z32|", "z32|"));

    // Keep the two voices and cross-bar tie, including a short chorus bar
    // in 3/4. The tempo compensates for the change in total score ticks.
    const auto mixed = score("Cm", "120",
        "\"Cm\"=g8=g8=f8^d4=g4-|\nM:3/4\n\"Fm7\"=g24|",
        "Z|\nM:3/4\nZ|");
    const auto compound = acemusic::rephrase_abc_6_8(mixed);
    assert(compound.find("M:6/8\n") != std::string::npos);
    assert(compound.find("Q:1/4=102.857143\n") != std::string::npos);
    assert(compound.find("\"Cm\"=g4=g2 =f2_e2=g2-|\n\"Fm7\"=g12|") != std::string::npos);
    assert(compound.find("M:3/4") == std::string::npos);
    assert(acemusic::rephrase_abc_6_8(compound) == compound);
    auto mislabelled = mixed;
    mislabelled.replace(mislabelled.find("M:4/4"), 5, "M:6/8");
    assert(acemusic::rephrase_abc_6_8(mislabelled) == compound);
    auto odd = score("C", "120", "z40|", "z40|");
    odd.replace(odd.find("M:4/4"), 5, "M:5/4");
    assert(rejects([&] { return acemusic::rephrase_abc_6_8(odd); }));
    assert(rejects([&] { return acemusic::rephrase_abc_6_8(score("C", "120", "Z4097|", "Z4097|")); }));

    // A pickup fills out to a bar with rests. The full bars set the tempo, so
    // they last as long as they did, however short the score is.
    const auto pickup = [](const std::string & meter, const std::string & vocal, const std::string & bars) {
        auto text = score("Am", "120", vocal + "\nM:" + meter + "\n" + bars, "z4|\nM:" + meter + "\nZ2|");
        return text.replace(text.find("M:4/4"), 5, "M:1/8");
    };
    const auto led = acemusic::rephrase_abc_6_8(pickup("4/4", "=e4-|", "=e16=c16|=A32|"));
    assert(led.find("Q:1/4=90\n") != std::string::npos && led.find("M:6/8\n") != std::string::npos);
    assert(led.find("M:1/8") == std::string::npos && led.find("M:4/4") == std::string::npos);
    assert(acemusic::rephrase_abc_6_8(led) == led);

    // 6/8 to 4/4 spreads each dotted quarter over two quarters. The usual
    // rhythms come back as they were, chords and ties included.
    const std::string rhythms[][2] = {
        {"\"Cm\"=c8=d8\"Fm\"=f8=g8|", "\"Cm\"=c4=d4\"Fm\"=f4=g4|"},
        {"=c16=d16|", "=c8=d8|"},
        {"=c4=d4=e4=f4=g4=a4=b4=c'4|", "=c2=d2=e2=f2=g2=a2=b2=c'2|"},
        {"=c4=d4=e8=f16|", "=c2=d2=e4=f8|"},
        {"=c8=d8=e16-|=e16=c16|", "=c4=d4=e8-|=e8=c8|"},
    };
    for (const auto & rhythm : rhythms) {
        const auto straight = score("Cm", "120", rhythm[0], rhythm[0].find("-|") == std::string::npos ? "Z1|" : "Z2|");
        const auto there = acemusic::rephrase_abc_6_8(straight);
        const auto back = acemusic::rephrase_abc_4_4(there);
        assert(there.find("Q:1/4=90\n") != std::string::npos);
        assert(back.find("M:4/4\n") != std::string::npos && back.find("Q:1/4=120\n") != std::string::npos);
        assert(back.find("L:1/16\n") != std::string::npos && back.find("\n" + rhythm[1] + "\n") != std::string::npos);
        assert(acemusic::rephrase_abc_6_8(back) == there);
        assert(acemusic::rephrase_abc_4_4(back) == back && acemusic::rephrase_abc_4_4(straight) == straight);
    }
    const auto jig = [](const std::string & bars) {
        auto text = score("C", "90", bars, "Z1|");
        return text.replace(text.find("M:4/4"), 5, "M:6/8");
    };
    assert(acemusic::rephrase_abc_4_4(jig("=c8=d4=e4=f8|")).find("=c4=d4=e2=f6|") != std::string::npos);
    assert(acemusic::rephrase_abc_4_4(jig("=c12=d12|")).find("=c8=d8|") != std::string::npos);
    const auto led_back = acemusic::rephrase_abc_4_4(pickup("6/8", "=e4|", "=e24|=A24|"));
    assert(led_back.find("Q:1/4=160\n") != std::string::npos && led_back.find("M:1/8") == std::string::npos);
    // 3/4 to 4/4 holds the last beat for two, at the same tempo. A pickup still
    // leads into the first full bar.
    const auto waltz = [&](const std::string & bars) {
        auto text = jig(bars);
        return text.replace(text.find("M:6/8"), 5, "M:3/4");
    };
    const auto held = acemusic::rephrase_abc_4_4(waltz("\"C\"=c8=d8\"G\"=e4=f4|"));
    assert(held.find("M:4/4\n") != std::string::npos && held.find("Q:1/4=90\n") != std::string::npos);
    assert(held.find("\"C\"=c4=d4\"G\"=e4=f4|") != std::string::npos);
    const auto led_waltz = acemusic::rephrase_abc_4_4(pickup("3/4", "=e4|", "=e24|=A24|"));
    assert(led_waltz.find("M:1/8") == std::string::npos && led_waltz.find("Q:1/4=120\n") != std::string::npos);
    assert(led_waltz.find("z12=e4|") != std::string::npos && led_waltz.find("=e16|=A16|") != std::string::npos);
    assert(rejects([&] { return acemusic::rephrase_abc_4_4(score("C", "90", "M:5/4\n=c32=d8|", "M:5/4\nZ1|")); }));

    // 4/4 to 7/8: each bar becomes 4/4 then 3/4 at twice the tempo. The first
    // three beats keep their length and the fourth is halved. Ins, where Vocal
    // plays, gives way to a 2+2+3 backing on the chord roots.
    const auto seven = acemusic::rephrase_abc_7_8(score("Cm", "100",
        "\"Cm\"=c8=d8_e8=f4=g4|\"Fm7/Eb\"=f16-\"Bb\"=f16-|\"Cm\"=f8z24|",
        "=c32|Z2|"));
    const auto body = [](const std::string & text) { return text.substr(text.find("% ")); };
    assert(seven.find("L:1/16\nM:4/4\nK:Cm\nQ:1/4=200\n") != std::string::npos);
    check(body(seven),
        "% verse\n"
        "V: Vocal\n\"Cm\"=c8=d8|\nV: Ins\n=C4=c4=C4=c4|\n"
        "V: Vocal\nM:3/4\n_e8=f2=g2|\nV: Ins\nM:3/4\n=C4=c4=c4|\n"
        "V: Vocal\nM:4/4\n\"Fm7/Eb\"=f16-|\nV: Ins\nM:4/4\n_E4_e4_E4_e4|\n"
        "V: Vocal\nM:3/4\n\"Bb\"=f12-|\nV: Ins\nM:3/4\n_B,4_B4_B4|\n"
        "V: Vocal\nM:4/4\n\"Cm\"=f8z8|\nV: Ins\nM:4/4\n=C4=c4=C4=c4|\n"
        "V: Vocal\nM:3/4\nZ|\nV: Ins\nM:3/4\n=C4=c4=c4|\n");
    assert(acemusic::rephrase_abc_7_8(seven) == seven);
    // Where Vocal rests, the Ins melody moves there, and a note held across
    // those bars stays one note. With no chords, the key names the root.
    const auto moved = acemusic::rephrase_abc_7_8(score("Am", "100", "Z2|=c32|", "=e32-|=e32-|=e32|"));
    check(body(moved),
        "% verse\n"
        "V: Vocal\n=e16-|\nV: Ins\n=A,4=A4=A,4=A4|\n"
        "V: Vocal\nM:3/4\n=e12-|\nV: Ins\nM:3/4\n=A,4=A4=A4|\n"
        "V: Vocal\nM:4/4\n=e16-|\nV: Ins\nM:4/4\n=A,4=A4=A,4=A4|\n"
        "V: Vocal\nM:3/4\n=e12|\nV: Ins\nM:3/4\n=A,4=A4=A4|\n"
        "V: Vocal\nM:4/4\n=c16-|\nV: Ins\nM:4/4\n=A,4=A4=A,4=A4|\n"
        "V: Vocal\nM:3/4\n=c12|\nV: Ins\nM:3/4\n=A,4=A4=A4|\n");
    // Bars already in 7/8 are only respelled, a pickup lands at the end of a
    // bar, and labels and key changes keep their places.
    auto sevens = score("C", "100", "=c8=d8=e12|", "Z1|");
    check(body(acemusic::rephrase_abc_7_8(sevens.replace(sevens.find("M:4/4"), 5, "M:7/8"))),
        "% verse\nV: Vocal\n=c8=d8|\nV: Ins\n=C4=c4=C4=c4|\nV: Vocal\nM:3/4\n=e12|\nV: Ins\nM:3/4\n=C4=c4=c4|\n");
    const auto upbeat = acemusic::rephrase_abc_7_8(pickup("4/4", "=e4|", "=c32|\n% chorus\nK:G\n[K:D]=d32|"));
    assert(upbeat.find("L:1/16\nM:4/4\n") != std::string::npos);
    assert(upbeat.find("V: Vocal\nM:3/4\nz8z2=e2|\n") != std::string::npos);
    assert(upbeat.find("% chorus\nV: Vocal\nM:4/4\nK:G\n[K:D]=d16-|\n") != std::string::npos);
    assert(upbeat.find("% chorus") == upbeat.rfind("% chorus") && upbeat.find("% verse") == upbeat.rfind("% verse"));
    // Fast edges in the squeezed beat all survive, on a finer grid.
    const auto rapid = acemusic::rephrase_abc_7_8(score("C", "100", "z24=c1=d1=e1=f1=g1=a1=b1=c'1|", "Z1|"));
    assert(rapid.find("L:1/32\n") != std::string::npos && rapid.find("z16=c=d=e=f=g=a=b=c'|") != std::string::npos);
    // 3/4 holds its last beat for three eighths, and 6/8 goes by way of 4/4.
    check(body(acemusic::rephrase_abc_7_8(waltz("=c8=d8=e4=f4|"))),
        "% verse\nV: Vocal\n=c8=d8|\nV: Ins\n=C4=c4=C4=c4|\nV: Vocal\nM:3/4\n=e6=f6|\nV: Ins\nM:3/4\n=C4=c4=c4|\n");
    assert(acemusic::rephrase_abc_7_8(jig("=c12=d12|")) ==
           acemusic::rephrase_abc_7_8(acemusic::rephrase_abc_4_4(jig("=c12=d12|"))));
    assert(rejects([&] { return acemusic::rephrase_abc_7_8(score("C", "100", "M:5/4\n=c32=d8|", "M:5/4\nZ1|")); }));
    // ACE Music only keeps to seven at a whole tempo.
    assert(acemusic::rephrase_abc_7_8(score("C", "119.7", "Z1|", "Z1|")).find("Q:1/4=239\n") != std::string::npos);
    assert(rejects([&] { return acemusic::rephrase_abc_7_8(score("C", "201", "Z1|", "Z1|")); }));  // past 400 written
    assert(rejects([&] { return acemusic::rephrase_abc_7_8(score("C", "100", "Z2049|", "Z2049|")); }));
    assert(rejects([&] { return acemusic::rephrase_abc_7_8(score("C", "100", "=c32|\nw:la", "Z1|")); }));

    // SheetSage2 bars a song in seven in 3/4 or 4/4, with the notes where they
    // were played. Rephrased in 7/8, only the barlines move, whichever meter it
    // was given. `extra` puts a beat too many in the twelfth bar.
    const auto transcribed = [](int meter, bool extra) {
        const std::string phrase[4][7] = {{"=c", "=c", "=c", "=c", "=e", "=g", "=e"}, {"=f", "=a", "=a", "=g", "=g", "=f", "=A"},
                                          {"=A", "=A", "=c", "=A", "=A", "=e", "=d"}, {"=G", "=B", "=B", "=B", "=B", "=d", "=g"}};
        const std::string chords[4] = {"C", "F", "Am", "G"};
        std::vector<std::string> notes, marks;  // one per eighth
        for (int bar = 0; bar < 24; ++bar)
            for (int i = 0; i < 7; ++i) {
                notes.push_back(phrase[bar % 4][i] + "2");
                marks.push_back(i ? "" : "\"" + chords[bar % 4] + "\"");
                if (extra && bar == 11 && i == 6) notes.insert(notes.end(), 2, "z2"), marks.insert(marks.end(), 2, "");
            }
        while (notes.size() % (2 * meter)) notes.push_back("z2"), marks.push_back("");
        std::string text = "X:1\nM:" + std::to_string(meter) + "/4\nL:1/16\nQ:1/4=120\nK:C\n% verse\nV: Vocal\n", rests;
        for (std::size_t i = 0; i < notes.size(); ++i) {
            text += marks[i] + notes[i];
            if ((i + 1) % (2 * meter) == 0) text += "|", rests += "Z|";
        }
        return text + "\nV: Ins\n" + rests + "\n";
    };
    const auto true_bars = acemusic::rephrase_abc_7_8(transcribed(3, false));
    assert(true_bars.find("Q:1/4=240\n") != std::string::npos);
    assert(true_bars.find("V: Vocal\n\"C\"=c4=c4=c4=c4|\n") != std::string::npos);
    assert(true_bars.find("V: Vocal\nM:3/4\n=B4=d4=g4|\n") != std::string::npos);
    assert(acemusic::summarize_abc(true_bars).bars == 48 && acemusic::rephrase_abc_7_8(true_bars) == true_bars);
    assert(acemusic::rephrase_abc_7_8(transcribed(4, false)) == true_bars);
    std::istringstream slipped(acemusic::rephrase_abc_7_8(transcribed(3, true))), steady(true_bars);
    std::string one, other;
    int differ = 0;
    while (std::getline(steady, other)) {
        assert(std::getline(slipped, one));
        differ += one != other;
    }
    assert(differ == 1 && !std::getline(slipped, one));  // the beat comes out of that bar alone
    // Its other meters start from the same bars, with the last eighth held.
    const auto squared = acemusic::rephrase_abc_4_4(transcribed(3, false));
    assert(squared.find("Q:1/4=120\n") != std::string::npos && acemusic::summarize_abc(squared).bars == 24);
    assert(squared.find("\"C\"=c2=c2=c2=c2=e2=g2=e4|\"F\"=f2=a2=a2=g2=g2=f2=A4|") != std::string::npos);
    assert(body(acemusic::rephrase_abc_4_4(true_bars)).find("\"C\"=c2=c2=c2=c2=e2=g2=e4|") != std::string::npos);
    assert(acemusic::summarize_abc(acemusic::rephrase_abc_4_4(true_bars)).bpm == 120);
    assert(acemusic::rephrase_abc_6_8(transcribed(3, false)) == acemusic::rephrase_abc_6_8(squared));
    assert(acemusic::rephrase_abc_4_4(transcribed(4, false)) == transcribed(4, false));

    // The 6/8 backing marks both beats and leaves meter and tempo alone.
    auto lilt = score("Am", "90", "\"Am\"=c12=d12|\"F\"z12\"G\"z12|\"Am\"=e24|", "Z1|=a24|=g24|");
    lilt.replace(lilt.find("M:4/4"), 5, "M:6/8");
    const auto backed = acemusic::backing_abc_6_8(lilt);
    assert(backed.find("L:1/16\nM:6/8\nK:Am\nQ:1/4=90\n") != std::string::npos);
    check(body(backed),
        "% verse\n"
        "V: Vocal\n\"Am\"=c6 =d6|\"F\"=a6- \"G\"=a6|\"Am\"=e12|\n"
        "V: Ins\n=A,2=A2=A2 =A,2=A2=A2|=F2=f2=f2 =G2=g2=g2|=A,2=A2=A2 =A,2=A2=A2|\n");
    assert(acemusic::backing_abc_6_8(backed) == backed);
    // New chords bring a new backing, and the old one is not taken for a melody.
    auto unsung = score("Am", "90", "\"Am\"z24|", "Z1|");
    unsung.replace(unsung.find("M:4/4"), 5, "M:6/8");
    auto rechorded = acemusic::backing_abc_6_8(unsung);
    rechorded.replace(rechorded.find("\"Am\""), 4, "\"Dm\"");
    assert(acemusic::backing_abc_6_8(rechorded).find("V: Vocal\n\"Dm\"z12|\nV: Ins\n=D2=d2=d2 =D2=d2=d2|\n") != std::string::npos);
    assert(rejects([&] { return acemusic::backing_abc_6_8(source); }));

    // Up a whole tone: E flat major becomes F major, and so do its chords.
    check(acemusic::transpose_abc(source, 2), score("F", "100",
        "\"F\"=f8=g8=a16-|\"Dm\"=a16z16|",
        "=F,32|Z1|"));
    // Up a semitone: the key is spelled E, the chord C#m, the notes in sharps.
    check(acemusic::transpose_abc(source, 1), score("E", "100",
        "\"E\"=e8^f8^g16-|\"C#m\"^g16z16|",
        "=E,32|Z1|"));
    // A whole octave leaves the key and chords alone and moves only notes.
    check(acemusic::transpose_abc(source, 12), score("Eb", "100",
        "\"Eb\"_e'8=f'8=g'16-|\"Cm\"=g'16z16|",
        "_E32|Z1|"));
    // Down again lands on the same notes, spelled explicitly, and on chord
    // symbols in sharps, as SheetSage2 writes them: Eb comes back as D#.
    check(acemusic::transpose_abc(acemusic::transpose_abc(source, 2), -2), score("Eb", "100",
        "\"D#\"_e8=f8=g16-|\"Cm\"=g16z16|",
        "_E,32|Z1|"));
    assert(acemusic::transpose_abc(source, 0) == source);
    assert(rejects([&] { return acemusic::transpose_abc(source, 25); }));
    assert(rejects([&] {
        return acemusic::transpose_abc(score("C", "100", "c''''32|", "z32|"), 12);
    }));

    // Swap: the bass is sung and the melody played; chords stay on Vocal, and
    // the melody's tie into the second bar opens the Ins multi-bar rest.
    check(acemusic::swap_abc_lanes(source), score("Eb", "100",
        "\"Eb\"_E,32|\"Cm\"z32|",
        "_e8=f8=g16-|=g16z16|"));
    const auto silent = score("C", "100", "\"C\"z32|", "Z1|");
    assert(acemusic::swap_abc_lanes(silent) == silent);

    // Melody to instrument: the sung bars move down, Ins is trimmed around
    // them, and the chords stay over rests. G, is held on both sides of the f.
    check(acemusic::move_abc_melody_to_instrument(score("Bb", "120",
        "\"Eb\"z16 f16-|f16 z16|z32|c32|", "G,32-|G,32|Z2|")), score("Bb", "120",
        "\"Eb\"z32|z32|z32|z32|", "=G,16=f16-|=f16=G,16|z32|=c32|"));
    assert(acemusic::move_abc_melody_to_instrument(silent) == silent);

    // Drop chords: nothing else in the bar moves, spacing included.
    check(acemusic::drop_abc_chords(source), score("Eb", "100",
        "e8 f8 g16-|g16 z16|",
        "E,32|Z1|"));
    const auto chordless = acemusic::drop_abc_chords(source);
    assert(acemusic::drop_abc_chords(chordless) == chordless);

    assert(rejects([&] { return acemusic::drop_abc_chords("X:1\nM:4/4\nK:C\nC4|\n"); }));

    // Read as upstream's ABC tools read the dialect. A tie's unmarked
    // continuation keeps the tied accidental across the barline: one F#.
    const auto tied = score("C", "100", "z16^F16-|F32|", "z32|z32|");
    check(acemusic::transpose_abc(tied, 2), score("D", "100", "z16^G16-|^G32|", "z32|z32|"));
    // A bar's accidental reaches its letter in every octave: both are F#.
    check(acemusic::swap_abc_lanes(score("C", "100", "^F8f8z16|", "z32|")),
          score("C", "100", "z32|", "^F8^f8z16|"));

    // What the dialect leaves out is refused by name.
    const auto message = [](auto call) -> std::string {
        try {
            (void)call();
        } catch (const std::invalid_argument & error) {
            return error.what();
        }
        return {};
    };
    const auto third = score("C", "100", "z32|", "z32|") + "V: Bass\nz32|\n";
    assert(message([&] { return acemusic::swap_abc_lanes(third); }).find("V: Bass") != std::string::npos);
    assert(message([&] { return acemusic::swap_abc_lanes(score("C", "100", "[ceg]32|", "z32|")); })
               .find("stacked notes like [ceg]") != std::string::npos);
    assert(message([&] { return acemusic::swap_abc_lanes(score("C", "100", "c32|]", "z32|]")); })
               .find("|]") != std::string::npos);
    const auto lyrics = score("C", "100", "c32|", "z32|") + "w: la\n";
    assert(message([&] { return acemusic::swap_abc_lanes(lyrics); }).find("w:") != std::string::npos);

    // Trim to the audio. At 120 bpm a 4/4 bar is two seconds.
    const auto song = score("C", "120", "\"C\"c32-|c32|\"G\"d32|", "Z3|") +
        "% chorus\nV: Vocal\ne32|f32|\nV: Ins\nC,32|D,32|\n";
    check(acemusic::trim_abc(song, 2.0), score("C", "120", "\"C\"c32|", "Z1|"));
    check(acemusic::trim_abc(song, 2.1), score("C", "120", "\"C\"c32|", "Z1|"));
    check(acemusic::trim_abc(song, 2.5), score("C", "120", "\"C\"c32-|c32|", "Z2|"));
    check(acemusic::trim_abc(song, 8.0), score("C", "120", "\"C\"c32-|c32|\"G\"d32|", "Z3|") +
        "% chorus\nV: Vocal\ne32|\nV: Ins\nC,32|\n");
    assert(acemusic::trim_abc(song, 10.0) == song && acemusic::trim_abc(song, 60.0) == song);
    assert(acemusic::summarize_abc(song).bars == 5 && acemusic::summarize_abc(song).bpm == 120.0);

    // One long section: every bar used to scan the whole lane.
    std::string vocal, ins;
    for (int bar = 0; bar < 20000; ++bar) {
        vocal += "\"C\"c8d8e8f8|";
        ins += "C,16-C,16|";
    }
    const auto long_score = score("C", "100", vocal, ins);
    (void)acemusic::transpose_abc(long_score, 1);
    (void)acemusic::swap_abc_lanes(long_score);
    (void)acemusic::trim_abc(long_score, 1000.0);
    return 0;
}
