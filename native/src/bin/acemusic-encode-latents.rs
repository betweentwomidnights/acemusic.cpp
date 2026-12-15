use anyhow::{ensure, Context, Result};
use clap::Parser;
use std::{
    fs::{self, OpenOptions},
    path::PathBuf,
    process::{Command, Output},
};

#[derive(Parser)]
#[command(about = "Encode a short WAV to Flash latents with native YuE2 and GGML tools")]
struct Options {
    audio: PathBuf,
    #[arg(long)]
    out: PathBuf,
    #[arg(long)]
    vae_encoder: PathBuf,
    /// YuE2 VAE backend, independent of the Flash inference backend
    #[arg(long, default_value = "cpu")]
    vae_device: String,
    /// YuE2 VAE CPU thread count
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u32).range(1..=256))]
    vae_threads: u32,
    #[arg(long)]
    vae: PathBuf,
    #[arg(long)]
    translator: PathBuf,
    #[arg(long)]
    bin: Option<PathBuf>,
    #[arg(long, default_value = "ffmpeg")]
    ffmpeg: PathBuf,
    #[arg(long, default_value_t = -3.0, allow_hyphen_values = true)]
    gain_db: f32,
}

fn checked(output: Output, name: &str) -> Result<()> {
    ensure!(
        output.status.success(),
        "{name} exited with {}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    eprint!("{}", String::from_utf8_lossy(&output.stderr));
    Ok(())
}

fn main() -> Result<()> {
    let options = Options::parse();
    ensure!(options.gain_db.is_finite(), "gain must be finite");
    let bin = match options.bin {
        Some(bin) => bin,
        None => std::env::current_exe()?
            .parent()
            .context("locate command directory")?
            .to_owned(),
    };
    if let Some(parent) = options.out.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(&options.out).context("create fresh output directory")?;
    let pcm = options.out.join("source.f32");
    let resample = format!(
        "aresample=48000:resampler=soxr:precision=20,volume={}dB",
        options.gain_db
    );
    checked(
        Command::new(options.ffmpeg)
            .args(["-nostdin", "-v", "error", "-i"])
            .arg(&options.audio)
            .args([
                "-map", "0:a:0", "-ac", "2", "-af", &resample, "-t", "40.04", "-f", "f32le",
            ])
            .arg(&pcm)
            .output()
            .context("start FFmpeg with libsoxr")?,
        "FFmpeg",
    )?;
    let file = OpenOptions::new().write(true).open(&pcm)?;
    const BYTES_PER_FRAME: u64 = 1920 * 2 * 4;
    let frames = file.metadata()?.len() / BYTES_PER_FRAME;
    ensure!(
        (1..=1000).contains(&frames),
        "prefix must be between 40 ms and 40 seconds"
    );
    file.set_len(frames * BYTES_PER_FRAME)?;
    drop(file);
    let means = options.out.join("yue2-means.f32");
    checked(
        Command::new(options.vae_encoder)
            // The CUDA VAE stays close to CPU FP32 only with TF32 disabled.
            .env("GGML_CUDA_TF32", "0")
            .arg("--model")
            .arg(options.vae)
            .arg("--pcm-f32")
            .arg(&pcm)
            .args(["--channels", "2", "--device"])
            .arg(options.vae_device)
            .arg("--threads")
            .arg(options.vae_threads.to_string())
            .args(["--full", "--out"])
            .arg(&means)
            .output()
            .context("start YuE2 VAE encoder")?,
        "YuE2 VAE encoder",
    )?;
    ensure!(
        fs::metadata(&means)?.len() == frames * 64 * 4,
        "unexpected VAE frame count"
    );
    let output = options.out.join("audio-prefix.f32");
    let command = bin.join(format!(
        "acemusic-translate-latents{}",
        std::env::consts::EXE_SUFFIX
    ));
    checked(
        Command::new(command)
            .arg(options.translator)
            .arg(&means)
            .arg(&output)
            .env("ACEMUSIC_DEVICE", "cpu")
            .output()
            .context("start Flash latent translator")?,
        "Flash latent translator",
    )?;
    ensure!(
        fs::metadata(&output)?.len() == frames * 128 * 4,
        "unexpected Flash latent frame count"
    );
    fs::remove_file(pcm)?;
    println!("{} frames: {}", frames, output.display());
    Ok(())
}
