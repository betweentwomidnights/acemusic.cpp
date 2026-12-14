use anyhow::{ensure, Context, Result};
use clap::Parser;
use serde_json::Value;
use std::{
    fs::{self, OpenOptions},
    io::{BufWriter, Write},
    path::PathBuf,
};

#[derive(Parser)]
#[command(about = "Convert the HoppouAI F32 latent translator from Safetensors to GGUF")]
struct Options {
    checkpoint: PathBuf,
    output: PathBuf,
    #[arg(long)]
    semantic_tokenizer: bool,
}

fn string(output: &mut impl Write, value: &str) -> Result<()> {
    output.write_all(&(value.len() as u64).to_le_bytes())?;
    output.write_all(value.as_bytes())?;
    Ok(())
}

fn padding(offset: usize) -> usize {
    (32 - offset % 32) % 32
}

fn main() -> Result<()> {
    let opts = Options::parse();
    let source = fs::read(opts.checkpoint)?;
    let size = u64::from_le_bytes(
        source
            .get(..8)
            .context("short Safetensors file")?
            .try_into()?,
    );
    ensure!(size <= 1_000_000, "unexpected Safetensors header size");
    let boundary = 8 + size as usize;
    let header: Value =
        serde_json::from_slice(source.get(8..boundary).context("truncated header")?)?;
    let checkpoint = source.get(boundary..).context("missing tensor data")?;
    let tensors = header.as_object().context("expected a Safetensors map")?;
    let stage = if opts.semantic_tokenizer {
        "semantic-tokenizer"
    } else {
        "latent-translator"
    };
    if opts.semantic_tokenizer {
        let metadata = tensors
            .get("__metadata__")
            .context("missing tokenizer metadata")?;
        ensure!(
            metadata["head.kind"] == "cvq"
                && metadata["head.offset"] == "0"
                && metadata["head.instnorm"] == "0",
            "unsupported Flash tokenizer profile"
        );
        let config: Value = serde_json::from_str(
            metadata["encoder.config"]
                .as_str()
                .context("missing encoder config")?,
        )?;
        ensure!(
            config["num_hidden_layers"] == 14 && config["causal_attention"] == true,
            "expected the 14-layer causal Flash encoder"
        );
    }
    let metadata = [
        ("general.architecture", "acemusic"),
        ("acemusic.stage", stage),
        (
            "general.description",
            "HoppouAI ACE Music V1 Flash latent translator. Original license applies.",
        ),
    ];
    let mut table = Vec::new();
    let mut data = Vec::new();
    let mut offset = 0;
    for (name, info) in tensors {
        if name == "__metadata__" {
            continue;
        }
        ensure!(info["dtype"] == "F32", "expected F32 tensor {name}");
        let shape = info["shape"].as_array().context("missing tensor shape")?;
        let span = info["data_offsets"]
            .as_array()
            .context("missing data offsets")?;
        ensure!(
            (1..=4).contains(&shape.len()) && span.len() == 2,
            "invalid tensor {name}"
        );
        let first = usize::try_from(span[0].as_u64().context("invalid start offset")?)?;
        let last = usize::try_from(span[1].as_u64().context("invalid end offset")?)?;
        let payload = checkpoint
            .get(first..last)
            .context("tensor outside checkpoint")?;
        let name = if opts.semantic_tokenizer {
            name.replace("encoder.subsampling_module.", "mert2.sub.")
                .replace("encoder.", "mert2.")
        } else {
            name.clone()
        };
        ensure!(name.len() < 64, "GGML tensor name too long: {name}");
        string(&mut table, &name)?;
        table.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        let mut count: u64 = 1;
        for extent in shape.iter().rev() {
            let dimension = extent.as_u64().context("invalid tensor extent")?;
            ensure!(dimension > 0, "empty tensor {name}");
            count = count
                .checked_mul(dimension)
                .context("tensor extent overflow")?;
            table.extend_from_slice(&dimension.to_le_bytes());
        }
        ensure!(
            count.checked_mul(4) == Some(payload.len() as u64),
            "invalid tensor byte count"
        );
        table.extend_from_slice(&0u32.to_le_bytes()); // GGML_TYPE_F32
        table.extend_from_slice(&(offset as u64).to_le_bytes());
        data.push(payload);
        offset += payload.len() + padding(payload.len());
    }
    if opts.semantic_tokenizer {
        ensure!(
            tensors.contains_key("head.codebook")
                && tensors.contains_key("encoder.layers.13.final_layer_norm.weight"),
            "incomplete Flash tokenizer"
        );
    } else {
        ensure!(
            data.len() == 82
                && tensors.contains_key("norm.yue_mean")
                && tensors.contains_key("out.1.weight"),
            "expected the released latent translator layout"
        );
    }

    let mut header = b"GGUF".to_vec();
    header.extend_from_slice(&3u32.to_le_bytes());
    header.extend_from_slice(&(data.len() as u64).to_le_bytes());
    header.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    for (key, value) in metadata {
        string(&mut header, key)?;
        header.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING
        string(&mut header, value)?;
    }
    header.extend_from_slice(&table);
    header.resize(header.len() + padding(header.len()), 0);
    let mut output = BufWriter::new(
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(opts.output)?,
    );
    output.write_all(&header)?;
    for payload in data {
        output.write_all(payload)?;
        output.write_all(&[0; 32][..padding(payload.len())])?;
    }
    output.flush()?;
    Ok(())
}
