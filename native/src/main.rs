use anyhow::{anyhow, bail, ensure, Context, Result};
use clap::Parser;
use rand::{rngs::StdRng, SeedableRng};
use rand_distr::{Distribution, StandardNormal};
use serde_yaml::{Mapping, Value};
use std::{
    collections::HashMap,
    ffi::{OsStr, OsString},
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    process::Command,
};
use tokenizers::Tokenizer;

#[derive(Parser)]
#[command(about = "Plan and render ACE Music Flash with the native GGML stages")]
struct Options {
    caption: String,
    #[arg(long, default_value = "models")]
    models: PathBuf,
    #[arg(long)]
    bin: Option<PathBuf>,
    #[arg(long)]
    out: PathBuf,
    #[arg(long)]
    plan: Option<PathBuf>,
    #[arg(long)]
    score: Option<PathBuf>,
    #[arg(long)]
    score_prefix: Option<PathBuf>,
    #[arg(long)]
    generate_score: bool,
    #[arg(long)]
    edit_score: bool,
    #[arg(long)]
    greedy: bool,
    #[arg(long, default_value = "ab3", value_parser = ["ab3", "euler"])]
    solver: String,
    #[arg(long, default_value_t = 15000)]
    max_tokens: usize,
    #[arg(long, requires_all = ["transcriber", "transcription_model"])]
    cover: Option<PathBuf>,
    #[arg(long, requires_all = ["transcriber", "transcription_model", "seconds"])]
    arrange_from: Option<PathBuf>,
    #[arg(long)]
    transcriber: Option<PathBuf>,
    #[arg(long)]
    transcription_model: Option<PathBuf>,
    #[arg(long)]
    lyrics: Option<PathBuf>,
    #[arg(long)]
    seconds: Option<f64>,
    #[arg(long)]
    bpm: Option<u32>,
    #[arg(long)]
    key: Option<String>,
    #[arg(long)]
    meter: Option<u32>,
    #[arg(long)]
    language: Option<String>,
    #[arg(long, default_value_t = 42)]
    seed: u32,
    #[arg(long, default_value_t = 15)]
    steps: u32,
    #[arg(long, default_value_t = 8192)]
    max_score_tokens: usize,
    #[arg(long)]
    plan_only: bool,
    #[arg(long, requires_all = ["semantic_model", "vae_encoder", "vae", "translator", "seconds"],
          conflicts_with_all = ["audio_prefix_tokens", "audio_prefix_latents", "plan_only", "transcribe_only"])]
    audio_from: Option<PathBuf>,
    #[arg(long)]
    semantic_model: Option<PathBuf>,
    #[arg(long)]
    vae_encoder: Option<PathBuf>,
    /// YuE2 VAE backend, independent of the Flash inference backend
    #[arg(long, default_value = "cpu")]
    vae_device: String,
    /// YuE2 VAE CPU thread count
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u32).range(1..=256))]
    vae_threads: u32,
    #[arg(long)]
    vae: Option<PathBuf>,
    #[arg(long)]
    translator: Option<PathBuf>,
    #[arg(long)]
    restore_source: Option<PathBuf>,
    #[arg(long, conflicts_with = "restore_source")]
    keep_reconstructed_opening: bool,
    /// Equal-power crossfade, in milliseconds, ending where the restored source stops
    #[arg(
        long,
        default_value_t = 30.0,
        conflicts_with = "keep_reconstructed_opening"
    )]
    crossfade_ms: f64,
    /// Restore the source at its own level instead of matching the decoded opening's RMS
    #[arg(long, conflicts_with = "keep_reconstructed_opening")]
    no_gain_match: bool,
    #[arg(long, requires_all = ["cover", "transcriber", "transcription_model"])]
    transcribe_only: bool,
    #[arg(long, requires = "audio_prefix_latents")]
    audio_prefix_tokens: Option<PathBuf>,
    #[arg(long, requires = "audio_prefix_tokens")]
    audio_prefix_latents: Option<PathBuf>,
}

const INSTRUCTION: &str = "Generate audio semantic tokens based on the given conditions:";

fn text(path: &Path) -> Result<String> {
    let value = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    Ok(value.trim_start_matches('\u{feff}').to_owned())
}

fn os(value: impl AsRef<OsStr>) -> OsString {
    value.as_ref().to_owned()
}

fn run(bin: &Path, name: &str, args: &[OsString]) -> Result<()> {
    let executable = bin.join(format!("acemusic-{name}{}", std::env::consts::EXE_SUFFIX));
    let status = Command::new(&executable)
        .args(args)
        .status()
        .with_context(|| format!("start {}", executable.display()))?;
    ensure!(
        status.success(),
        "{} exited with {status}",
        executable.display()
    );
    Ok(())
}

fn tokenizer(path: &Path) -> Result<Tokenizer> {
    Tokenizer::from_file(path).map_err(|error| anyhow!("load {}: {error}", path.display()))
}

fn ids(tok: &Tokenizer, input: &str) -> Result<Vec<u32>> {
    Ok(tok
        .encode(input, false)
        .map_err(|error| anyhow!("{error}"))?
        .get_ids()
        .to_vec())
}

fn read_ids(path: &Path) -> Result<Vec<u32>> {
    let bytes = fs::read(path)?;
    ensure!(
        bytes.len() % 4 == 0,
        "unaligned token file {}",
        path.display()
    );
    Ok(bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect())
}

fn write_ids(path: &Path, ids: &[u32]) -> Result<()> {
    let mut output = BufWriter::new(File::create(path)?);
    for id in ids {
        output.write_all(&id.to_le_bytes())?;
    }
    output.flush()?;
    Ok(())
}

fn sample(
    opts: &Options,
    bin: &Path,
    tok: &Tokenizer,
    stage: &str,
    prefix: &str,
    seed_codes: &[u32],
    limit: usize,
) -> Result<Vec<u32>> {
    let mut tokens = ids(tok, prefix)?;
    tokens.extend(seed_codes.iter().map(|&id| 248077 + id));
    let size = tokens.len() + limit;
    ensure!(
        !tokens.is_empty() && size <= 32768,
        "LM request exceeds its context"
    );
    let input = opts.out.join("lm-request.bin");
    let output = opts.out.join("lm-result.i32");
    {
        let mut file = BufWriter::new(File::create(&input)?);
        file.write_all(&(tokens.len() as u32).to_le_bytes())?;
        for id in tokens {
            file.write_all(&id.to_le_bytes())?;
        }
        let mut rng = StdRng::seed_from_u64(42);
        let scale = 1_f32 / 2048_f32.sqrt();
        for _ in 0..size * 2048 {
            let normal: f32 = StandardNormal.sample(&mut rng);
            file.write_all(&(normal * scale).to_le_bytes())?;
        }
        file.flush()?;
    }
    let status = run(
        bin,
        "lm",
        &[
            os(opts.models.join("lm-int8.gguf")),
            os(&input),
            os(&output),
            os(stage),
            os(limit.to_string()),
            os(opts.seed.to_string()),
            os("128"),
            os(if opts.greedy {
                "0"
            } else if stage == "abc" {
                "0.7"
            } else {
                "1"
            }),
        ],
    );
    fs::remove_file(&input)?;
    status?;
    let result = read_ids(&output)?;
    fs::remove_file(output)?;
    Ok(result)
}

fn decode(tok: &Tokenizer, tokens: &[u32]) -> Result<String> {
    tok.decode(tokens, false)
        .map_err(|error| anyhow!("{error}"))
}

fn header<'a>(score: &'a str, tag: &str) -> Option<&'a str> {
    score
        .lines()
        .find_map(|line| line.strip_prefix(tag).map(str::trim))
}

fn numeric(meta: &Mapping, key: &str) -> Option<f64> {
    meta.get(key)
        .and_then(|v| v.as_f64().or_else(|| v.as_str()?.parse().ok()))
}

fn field(meta: &Mapping, key: &str, fallback: &str) -> String {
    match meta.get(key) {
        Some(Value::String(value)) if !value.is_empty() => value.clone(),
        Some(Value::Number(value)) => value.to_string(),
        _ => fallback.to_owned(),
    }
}

fn key_pitch(key: &str) -> Option<(i32, bool)> {
    let mut letters = key.trim().char_indices();
    let (_, root) = letters.next()?;
    let mut pitch = match root.to_ascii_uppercase() {
        'A' => 9,
        'B' => 11,
        'C' => 0,
        'D' => 2,
        'E' => 4,
        'F' => 5,
        'G' => 7,
        _ => return None,
    };
    let mut mode = key.trim().get(root.len_utf8()..)?.trim();
    if let Some(c) = mode.chars().next() {
        if matches!(c, '#' | '♯' | 'b' | '♭') {
            pitch += if matches!(c, '#' | '♯') { 1 } else { -1 };
            mode = mode.get(c.len_utf8()..)?.trim();
        }
    }
    let minor = match mode {
        "m" | "min" | "minor" => true,
        "" | "maj" | "major" => false,
        _ => return None,
    };
    Some(((pitch + 12) % 12, minor))
}

fn score_bpm(score: &str) -> Option<f64> {
    let (unit, bpm) = header(score, "Q:")?.split_once('=')?;
    let (num, denom) = unit.split_once('/')?;
    let bpm = bpm.trim().parse::<f64>().ok()?;
    let value = bpm * 4.0 * num.trim().parse::<f64>().ok()? / denom.trim().parse::<f64>().ok()?;
    (value.is_finite() && value > 0.0).then_some(value)
}

fn prevailing_meter(score: &str) -> Option<u32> {
    let mut meter = None;
    let mut body = false;
    let mut voice = None;
    let mut meters = HashMap::new();
    let mut counts: Vec<(u32, usize)> = Vec::new();
    for line in score.lines() {
        let line = line.split('%').next().unwrap_or("").trim();
        if let Some(value) = line.strip_prefix("M:") {
            if let Some(value) = value
                .trim()
                .split_once('/')
                .and_then(|(n, _)| n.parse().ok())
            {
                if let Some(voice) = voice {
                    meters.insert(voice, value);
                } else {
                    meter = Some(value);
                }
            }
        } else if line.starts_with("K:") {
            body = true;
            voice = None;
        } else if let Some(value) = line.strip_prefix("V:") {
            voice = if body {
                value.split_whitespace().next()
            } else {
                None
            };
        } else if line.as_bytes().get(1) != Some(&b':') {
            if let Some(current) = meters.get(&voice.unwrap_or("")).copied().or(meter) {
                let mut previous = false;
                let mut enclosed = None;
                let mut bars = 0;
                for ch in line.chars() {
                    if enclosed == Some(ch) {
                        enclosed = None;
                    } else if enclosed.is_none() && matches!(ch, '"' | '!') {
                        enclosed = Some(ch);
                    } else if enclosed.is_none() {
                        if ch == '|' && !previous {
                            bars += 1;
                        }
                        previous = ch == '|';
                    }
                }
                if bars > 0 {
                    if let Some((_, count)) = counts.iter_mut().find(|(m, _)| *m == current) {
                        *count += bars;
                    } else {
                        counts.push((current, bars));
                    }
                }
            }
        }
    }
    counts
        .into_iter()
        .rev()
        .max_by_key(|&(_, count)| count)
        .map(|(m, _)| m)
        .or(meter)
}

fn complete_score(value: &str) -> &str {
    let mut end = 0;
    let mut offset = 0;
    for line in value.split_inclusive('\n') {
        if !line.starts_with('%') && line.as_bytes().get(1) != Some(&b':') {
            let mut quoted = false;
            for (i, c) in line.char_indices() {
                match c {
                    '"' => quoted = !quoted,
                    '%' if !quoted => break,
                    '|' if !quoted => {
                        end = offset + i + 1;
                        if matches!(line.as_bytes().get(i + 1), Some(b']' | b':')) {
                            end += 1;
                        }
                    }
                    _ => {}
                }
            }
        }
        offset += line.len();
    }
    &value[..end]
}

fn main() -> Result<()> {
    let opts = Options::parse();
    ensure!(!opts.caption.trim().is_empty(), "caption is required");
    ensure!(
        opts.bpm != Some(0) && opts.meter != Some(0),
        "BPM and meter must be positive"
    );
    ensure!((1..=1000).contains(&opts.steps), "steps must be 1–1000");
    ensure!(
        (1..=8192).contains(&opts.max_score_tokens),
        "invalid ABC token budget"
    );
    ensure!(
        [
            opts.score.is_some(),
            opts.score_prefix.is_some(),
            opts.generate_score
        ]
        .iter()
        .filter(|&&mode| mode)
        .count()
            <= 1,
        "choose one score mode"
    );
    let bin = match &opts.bin {
        Some(path) => path.clone(),
        None => std::env::current_exe()?
            .parent()
            .context("locate executable directory")?
            .to_owned(),
    };
    let lyrics = opts
        .lyrics
        .as_deref()
        .map(text)
        .transpose()?
        .unwrap_or_default();
    if let Some(parent) = opts.out.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(&opts.out)
        .with_context(|| format!("create fresh output directory {}", opts.out.display()))?;
    let mut score = opts
        .score
        .as_deref()
        .or(opts.score_prefix.as_deref())
        .map(text)
        .transpose()?
        .unwrap_or_default()
        .trim()
        .to_owned();
    let mut transcribed_duration = None;
    if let Some(audio) = opts.cover.as_ref().or(opts.arrange_from.as_ref()) {
        let target = opts.out.join("transcription.abc");
        let status = Command::new(
            opts.transcriber
                .as_ref()
                .context("missing native transcriber")?,
        )
        .arg("--model")
        .arg(
            opts.transcription_model
                .as_ref()
                .context("missing transcription model")?,
        )
        .arg("--audio")
        .arg(audio)
        .arg("--output")
        .arg(&target)
        .arg("--full")
        .arg("--events")
        .arg(opts.out.join("events.json"))
        .arg("--midi")
        .arg(opts.out.join("transcription.mid"))
        .status()
        .context("run native transcriber")?;
        ensure!(
            status.success(),
            "native transcription failed with {status}"
        );
        score = text(&target)?.trim().to_owned();
        let events: serde_json::Value =
            serde_json::from_str(&text(&opts.out.join("events.json"))?)?;
        transcribed_duration = events["duration_seconds"].as_f64();
        if opts.arrange_from.is_some() {
            let opening = transcribed_duration.context("transcriber did not report a duration")?;
            ensure!(
                opts.seconds.unwrap_or_default() > opening,
                "arrangement duration must exceed the opening WAV"
            );
        }
    }
    if opts.score.is_some() || opts.score_prefix.is_some() {
        ensure!(
            !score.is_empty() && !score.contains("<abc>") && !score.contains("</abc>"),
            "expected unwrapped ABC"
        );
    }
    if opts.transcribe_only {
        return Ok(());
    }
    let lm = tokenizer(&opts.models.join("lm-int8/tokenizer.json"))?;
    for (name, id) in [
        ("<|00000|>", 248077),
        ("<|32767|>", 280844),
        ("</think>", 248069),
    ] {
        ensure!(
            lm.token_to_id(name) == Some(id),
            "unexpected Flash vocabulary for {name}"
        );
    }
    if opts.edit_score {
        ensure!(
            !score.is_empty() && (opts.bpm.is_some() || opts.key.is_some()),
            "--edit-score requires a score and --bpm or --key"
        );
        let factor = if let Some(bpm) = opts.bpm {
            bpm as f64 / score_bpm(&score).context("score has no usable Q: tempo")?
        } else {
            1.0
        };
        let shift = if let Some(key) = &opts.key {
            let (original, old_minor) = header(&score, "K:")
                .and_then(key_pitch)
                .context("invalid score key")?;
            let (target, new_minor) = key_pitch(key).context("invalid target key")?;
            ensure!(
                old_minor == new_minor,
                "transposition preserves major/minor mode"
            );
            (target - original + 18) % 12 - 6
        } else {
            0
        };
        let before = opts.out.join("score-original.abc");
        let after = opts.out.join("score-edited.abc");
        fs::write(&before, &score)?;
        run(
            &bin,
            "score",
            &[
                os(before),
                os(&after),
                os(factor.to_string()),
                os(shift.to_string()),
            ],
        )?;
        score = text(&after)?.trim().to_owned();
        if let Some(bpm) = opts.bpm {
            ensure!(
                (score_bpm(&score).context("edited score has no tempo")? - bpm as f64).abs()
                    <= 0.05,
                "the score beat unit cannot express the requested BPM exactly"
            );
            if opts.cover.is_some() {
                transcribed_duration = transcribed_duration.map(|value| value / factor);
            }
        }
    }
    let extend_score = opts.score_prefix.is_some() || opts.arrange_from.is_some();
    let use_score = !score.is_empty() || opts.generate_score;
    let lyric_chat = if lyrics.trim().is_empty() {
        "[Instrumental]"
    } else {
        lyrics.trim()
    };
    let user = format!(
        "# Caption\n{}\n\n# Lyric\n{lyric_chat}\n",
        opts.caption.trim()
    );
    let user: String = user.chars().take(4096).collect();
    let chat = format!("<|im_start|>system\n# Instruction\n{INSTRUCTION}<|im_end|>\n<|im_start|>user\n                        {user}\n\n# Reference\nnone\nuse_abc: {use_score}<|im_end|>\n<|im_start|>assistant\n");

    let bpm = opts.bpm.map(f64::from).or_else(|| score_bpm(&score));
    let mut meta: Mapping = if let Some(path) = &opts.plan {
        serde_yaml::from_str(&text(path)?).context("read plan mapping")?
    } else {
        let opening = bpm
            .map(|v| format!("<think>\nbpm: {v}\n"))
            .unwrap_or_default();
        let reply = opening.clone()
            + &decode(
                &lm,
                &sample(
                    &opts,
                    &bin,
                    &lm,
                    "plan",
                    &format!("{chat}{opening}"),
                    &[],
                    1024,
                )?,
            )?;
        fs::write(opts.out.join("planner.txt"), &reply)?;
        let (body, _) = reply
            .split_once("</think>")
            .context("incomplete model plan; see planner.txt")?;
        serde_yaml::from_str(body.trim_start_matches("<think>")).context("parse model plan")?
    };
    if let Some(bpm) = bpm {
        let value = if bpm.fract() == 0.0 {
            serde_yaml::to_value(bpm as u32)?
        } else {
            serde_yaml::to_value(bpm)?
        };
        meta.insert("bpm".into(), value);
    }
    let key = opts.key.clone().or_else(|| {
        let abc = header(&score, "K:")?;
        let key = abc
            .strip_suffix('m')
            .map_or_else(|| format!("{abc} major"), |root| format!("{root} minor"));
        Some(key)
    });
    if let Some(key) = key {
        meta.insert("keyscale".into(), key.into());
    }
    let meter = opts.meter.or_else(|| prevailing_meter(&score));
    if let Some(meter) = meter {
        meta.insert("timesignature".into(), meter.into());
    }
    if let Some(lang) = &opts.language {
        meta.insert("language".into(), lang.clone().into());
    }
    let duration = opts
        .seconds
        .or_else(|| {
            if opts.cover.is_some() {
                transcribed_duration
            } else {
                None
            }
        })
        .or_else(|| numeric(&meta, "duration"))
        .unwrap_or(0.0);
    ensure!(
        (0.08..=600.0).contains(&duration),
        "duration must be 0.08–600 seconds"
    );
    meta.insert(
        "duration".into(),
        if duration.fract() == 0.0 {
            serde_yaml::to_value(duration as u32)?
        } else {
            serde_yaml::to_value(duration)?
        },
    );
    let mut ordered = Mapping::new();
    for key in [
        "bpm",
        "caption",
        "duration",
        "keyscale",
        "language",
        "timesignature",
    ] {
        if let Some(value) = meta.get(key) {
            ordered.insert(key.into(), value.clone());
        }
    }
    let plan = serde_yaml::to_string(&ordered)?;
    fs::write(opts.out.join("plan.yaml"), &plan)?;
    println!("{plan}");
    let mut prefix = format!("{chat}<think>\n{plan}</think>");
    if use_score {
        prefix.push_str("\n<abc>\n");
        if opts.generate_score || extend_score {
            let opening = if score.is_empty() {
                String::new()
            } else {
                format!("{score}\n")
            };
            if !opening.is_empty() {
                fs::write(opts.out.join("opening.abc"), &opening)?;
            }
            let generated = decode(
                &lm,
                &sample(
                    &opts,
                    &bin,
                    &lm,
                    "abc",
                    &format!("{prefix}{opening}"),
                    &[],
                    opts.max_score_tokens,
                )?,
            )?;
            let suffix = match generated.split_once("</abc>") {
                Some((value, _)) if opening.is_empty() => value.trim(),
                Some((value, _)) => complete_score(value.trim()),
                None => {
                    fs::write(opts.out.join("partial.abc"), &generated)?;
                    complete_score(generated.trim())
                }
            };
            ensure!(!suffix.is_empty(), "no complete generated ABC bar");
            score = opening + suffix;
        }
        fs::write(opts.out.join("score.abc"), format!("{score}\n"))?;
        prefix.push_str(&format!("{score}\n</abc>"));
    }
    if opts.plan_only {
        return Ok(());
    }
    prefix.push_str("\n\n");
    fs::write(opts.out.join("prefix.txt"), &prefix)?;
    ensure!(
        (1..=15000).contains(&opts.max_tokens),
        "invalid music token budget"
    );
    let limit = ((duration * 25.0).floor() as usize).min(opts.max_tokens);
    let mut token_path = opts.audio_prefix_tokens.clone();
    let mut latent_path = opts.audio_prefix_latents.clone();
    if let Some(source) = &opts.audio_from {
        let tokens = opts.out.join("source-tokens.i32");
        run(
            &bin,
            "encode-tokens",
            &[
                os(opts.semantic_model.as_ref().unwrap()),
                os(source),
                os(&tokens),
            ],
        )?;
        let encoder_bin = std::env::current_exe()?
            .parent()
            .context("locate latent encoder")?
            .to_owned();
        let target = opts.out.join("source-latents");
        run(
            &encoder_bin,
            "encode-latents",
            &[
                os(source),
                os("--out"),
                os(&target),
                os("--vae-encoder"),
                os(opts.vae_encoder.as_ref().unwrap()),
                os("--vae"),
                os(opts.vae.as_ref().unwrap()),
                os("--vae-device"),
                os(&opts.vae_device),
                os("--vae-threads"),
                os(opts.vae_threads.to_string()),
                os("--translator"),
                os(opts.translator.as_ref().unwrap()),
                os("--bin"),
                os(&bin),
            ],
        )?;
        token_path = Some(tokens);
        latent_path = Some(target.join("audio-prefix.f32"));
    }
    let mut music = token_path
        .as_deref()
        .map(read_ids)
        .transpose()?
        .unwrap_or_default();
    if let Some(path) = &latent_path {
        let bytes = fs::metadata(path)?.len();
        if opts.audio_from.is_some() {
            ensure!(
                bytes % 512 == 0 && (bytes / 512).abs_diff(music.len() as u64) <= 1,
                "native token and latent encoders disagree on the opening length"
            );
            let common = music.len().min((bytes / 512) as usize);
            music.truncate(common);
            if (common * 512) as u64 != bytes {
                File::options()
                    .write(true)
                    .open(path)?
                    .set_len((common * 512) as u64)?;
            }
        }
        ensure!(
            !music.is_empty() && fs::metadata(path)?.len() == (music.len() * 512) as u64,
            "audio prefix must have one 128-wide latent per token"
        );
    }
    ensure!(
        music.len() < limit && music.iter().all(|&code| code < 32768),
        "invalid music prefix"
    );
    let prefix_frames = music.len();
    ensure!(
        opts.restore_source.is_none() || prefix_frames > 0,
        "--restore-source requires encoded audio"
    );
    let new_codes = sample(
        &opts,
        &bin,
        &lm,
        "music",
        &prefix,
        &music,
        limit - music.len(),
    )?;
    if new_codes.is_empty() {
        bail!("model immediately ended music generation");
    }
    music.extend(new_codes);
    println!(
        "Sampled {} music tokens ({:.2} s)",
        music.len(),
        music.len() as f64 / 25.0
    );
    write_ids(&opts.out.join("music.i32"), &music)?;

    fs::write(
        opts.out.join("condition.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "seed": opts.seed, "music_frames": music.len(), "audio_prefix_frames": prefix_frames, "width": 2048
        }))?,
    )?;
    let dit = tokenizer(&opts.models.join("dit/tokenizer/tokenizer.json"))?;
    let lang = if lyrics.trim().is_empty() {
        "zxx".into()
    } else {
        field(&meta, "language", "und")
    };
    ensure!(
        lang != "und" && lang != "unknown",
        "supply --language for lyrics with no planned language"
    );
    let caption = field(&meta, "caption", &opts.caption);
    let bpm = field(&meta, "bpm", "N/A");
    let meter = field(&meta, "timesignature", "N/A").replace("time signature", "");
    let key = field(&meta, "keyscale", "N/A");
    let prompt = format!("# Instruction\n{INSTRUCTION}\n\n# Caption\n{caption}\n\n# Metas\n- bpm: {bpm}\n- timesignature: {}\n- keyscale: {key}\n- duration: {} seconds\n<|endoftext|>\n", meter.trim(), duration.ceil());
    let lyric = format!(
        "# Languages\n{}\n\n# Lyric\n{lyrics}<|endoftext|>\n",
        lang.split(',').next().unwrap().trim()
    );
    for (name, value, max) in [("prompt", prompt, 512), ("lyric", lyric, 2048)] {
        let mut tokens = ids(&dit, &value)?;
        tokens.truncate(max);
        write_ids(&opts.out.join(format!("{name}.i32")), &tokens)?;
        fs::write(opts.out.join(format!("{name}.txt")), value)?;
    }
    let dit_path = opts.models.join("dit.gguf");
    let mut condition = vec![os(&dit_path)];
    for name in [
        "prompt.i32",
        "lyric.i32",
        "prompt.f32",
        "lyric.f32",
        "music.i32",
        "music.f32",
    ] {
        condition.push(os(opts.out.join(name)));
    }
    run(&bin, "condition", &condition)?;
    let latents = opts.out.join("latent.f32");
    let mut flow = vec![
        os(dit_path),
        os(&opts.out),
        os(&latents),
        os(opts.seed.to_string()),
        os(opts.steps.to_string()),
        os(&opts.solver),
    ];
    if let Some(path) = latent_path {
        flow.push(os(path));
    }
    run(&bin, "flow", &flow)?;
    let output = opts.out.join("output.wav");
    let source = if opts.keep_reconstructed_opening {
        None
    } else {
        opts.restore_source.as_ref().or(opts.audio_from.as_ref())
    };
    // Restore the source inside the decoder, before its output gain, so the seam gets the same
    // gain as the audio on both sides of it.
    let mut decode = vec![
        os(opts.models.join("decoder.gguf")),
        os(latents),
        os(&output),
    ];
    if let Some(source) = source {
        ensure!(
            opts.crossfade_ms.is_finite() && (0.0..=1000.0).contains(&opts.crossfade_ms),
            "--crossfade-ms must be between 0 and 1000"
        );
        decode.extend([
            os("--restore"),
            os(source),
            os((prefix_frames * 40).to_string()),
            os("--crossfade-ms"),
            os(opts.crossfade_ms.to_string()),
            os("--reconstructed"),
            os(opts.out.join("reconstructed.wav")),
        ]);
        if opts.no_gain_match {
            decode.push(os("--no-gain-match"));
        }
    }
    run(&bin, "decode", &decode)?;
    println!("{}", output.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prevailing_meter_ignores_pickup() {
        let abc = "M:1/4\nV:Ins\nK:Cm\nV:Ins\nC|\nM:4/4\nCCCC|DDDD|";
        assert_eq!(prevailing_meter(abc), Some(4));
    }

    #[test]
    fn finish_only_complete_bars() {
        assert_eq!(complete_score("V:Ins\nC|D % ignored |"), "V:Ins\nC|");
    }
}
