use anyhow::{ensure, Context, Result};
use clap::{Parser, ValueEnum};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{BufReader, Read},
    path::{Path, PathBuf},
    process::Command,
};

const REVISION: &str = "65bc2dedd29d98cb30d7158778360ad40d2d3f55";
const MANIFEST_HASH: &str = "e4b839b71cd8f5b78bfc80f80f0e3bf682be0b9809c52ded3c5de2c96c4c1678";

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum Stage {
    Lm,
    Dit,
    Decoder,
}

#[derive(Parser)]
#[command(about = "Download the pinned ACE Music Flash GGUF files and verify SHA-256")]
struct Options {
    #[arg(long, default_value = "models")]
    models_dir: PathBuf,
    #[arg(long, default_value = "thepatch")]
    namespace: String,
    #[arg(long, value_enum)]
    stage: Vec<Stage>,
    #[arg(long)]
    dry_run: bool,
    #[arg(long)]
    replace: bool,
}

fn hash(path: &Path) -> Result<String> {
    let mut reader = BufReader::with_capacity(1 << 20, File::open(path)?);
    let mut sha = Sha256::new();
    let mut bytes = vec![0; 1 << 20];
    loop {
        let n = reader.read(&mut bytes)?;
        if n == 0 {
            break;
        }
        sha.update(&bytes[..n]);
    }
    Ok(format!("{:x}", sha.finalize()))
}

fn download(url: &str, path: &Path) -> Result<()> {
    let command = if cfg!(windows) { "curl.exe" } else { "curl" };
    let status = Command::new(command)
        .args([
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--retry",
            "2",
            "--output",
        ])
        .arg(path)
        .arg(url)
        .status()
        .context("launch curl")?;
    ensure!(status.success(), "download failed: {url}");
    Ok(())
}

fn main() -> Result<()> {
    let opts = Options::parse();
    ensure!(
        !opts.namespace.is_empty()
            && opts
                .namespace
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_'),
        "invalid Hugging Face namespace"
    );
    let repo = format!("{}/ACE-Music-V1-Flash-GGUF", opts.namespace);
    let prefix = format!("https://huggingface.co/{repo}/resolve/{REVISION}");
    println!("{repo}@{REVISION}\nLicense: https://huggingface.co/{repo}/blob/{REVISION}/LICENSE");
    let mut names = vec!["LICENSE", "LICENSE-APACHE-2.0.txt", "NOTICE"];
    for (stage, files) in [
        (Stage::Lm, &["lm-int8.gguf", "lm-int8/tokenizer.json"][..]),
        (
            Stage::Dit,
            &["dit.gguf", "dit/tokenizer/tokenizer.json"][..],
        ),
        (Stage::Decoder, &["decoder.gguf"][..]),
    ] {
        if opts.stage.is_empty() || opts.stage.contains(&stage) {
            names.extend(files);
        }
    }
    if opts.dry_run {
        for name in names {
            println!("{name}");
        }
        return Ok(());
    }
    fs::create_dir_all(&opts.models_dir)?;
    let manifest = tempfile::NamedTempFile::new_in(&opts.models_dir)?;
    download(&format!("{prefix}/SHA256SUMS"), manifest.path())?;
    ensure!(
        hash(manifest.path())? == MANIFEST_HASH,
        "unexpected checksum manifest"
    );
    let contents = fs::read_to_string(manifest.path())?;
    let expected: HashMap<_, _> = contents
        .lines()
        .filter_map(|line| line.split_once("  "))
        .map(|(sha, file)| (file, sha))
        .collect();
    for name in names {
        let dest = opts.models_dir.join(name);
        let expected = *expected
            .get(name)
            .with_context(|| format!("missing checksum for {name}"))?;
        if dest.exists() {
            if hash(&dest)? == expected {
                println!("Verified {name}");
                continue;
            }
            ensure!(
                opts.replace,
                "{} differs from this release; use --replace or a separate directory",
                dest.display()
            );
        }
        let parent = dest.parent().context("model destination directory")?;
        fs::create_dir_all(parent)?;
        let file = tempfile::NamedTempFile::new_in(parent)?;
        download(&format!("{prefix}/{name}"), file.path())?;
        ensure!(
            hash(file.path())? == expected,
            "checksum mismatch for {name}"
        );
        if opts.replace {
            file.persist(&dest)?;
        } else {
            file.persist_noclobber(&dest)?;
        }
        println!("Installed {}", dest.display());
    }
    manifest.persist(opts.models_dir.join("SHA256SUMS"))?;
    Ok(())
}
