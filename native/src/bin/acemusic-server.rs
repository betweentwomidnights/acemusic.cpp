use anyhow::{bail, ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use clap::Parser;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

const MAX_BODY: usize = 64 * 1024 * 1024;
const MAX_JOBS: usize = 8;

#[derive(Parser)]
#[command(about = "Native loopback job server for ACE Music Flash")]
struct Options {
    #[arg(long, default_value_t = 8087)]
    port: u16,
    #[arg(long, default_value = "models")]
    models: PathBuf,
    #[arg(long)]
    bin: Option<PathBuf>,
    #[arg(long, requires = "transcription_model")]
    transcriber: Option<PathBuf>,
    #[arg(long, requires = "transcriber")]
    transcription_model: Option<PathBuf>,
    #[arg(long, requires_all = ["vae_encoder", "vae", "translator"])]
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
}

#[derive(Default)]
struct Job {
    running: bool,
    cancelled: bool,
    pid: Option<u32>,
    finished: Option<Instant>,
    result: Option<Value>,
}

type Jobs = Arc<Mutex<HashMap<String, Job>>>;
type Task = (String, String, Value);

fn value<'a>(payload: &'a Value, name: &str) -> &'a str {
    payload[name].as_str().unwrap_or_default()
}

fn input_wav(root: &Path, payload: &Value) -> Result<(PathBuf, f64)> {
    let wav = STANDARD
        .decode(value(payload, "audio_data"))
        .context("audio_data must be base64 WAV")?;
    let reader =
        hound::WavReader::new(Cursor::new(&wav)).context("audio_data must be RIFF PCM WAV")?;
    let sample_rate = reader.spec().sample_rate;
    ensure!(sample_rate > 0 && reader.duration() > 0, "empty WAV");
    let seconds = f64::from(reader.duration()) / f64::from(sample_rate);
    let path = root.join("source.wav");
    fs::write(&path, wav)?;
    Ok((path, seconds))
}

fn add_num(cmd: &mut Command, payload: &Value, name: &str, flag: &str) -> Result<()> {
    if let Some(v) = payload.get(name) {
        ensure!(v.is_number(), "{name} must be numeric");
        cmd.arg(flag).arg(v.to_string());
    }
    Ok(())
}

fn setup(opts: &Options, bin: &Path, route: &str, payload: &Value, root: &Path) -> Result<Command> {
    let driver = std::env::current_exe()?
        .with_file_name(format!("acemusic-generate{}", std::env::consts::EXE_SUFFIX));
    let mut cmd = Command::new(driver);
    cmd.arg("--models")
        .arg(&opts.models)
        .arg("--bin")
        .arg(bin)
        .arg("--out")
        .arg(root.join("render"));
    let audio = if payload.get("audio_data").is_some() {
        Some(input_wav(root, payload)?)
    } else {
        None
    };
    let mut method = value(payload, "continuation_method");
    if method.is_empty() {
        method = if payload["use_continuation_adapter"] == true {
            "audio"
        } else {
            "score"
        };
    }
    let score_mode = match route {
        "/generate" => None,
        "/plan" => {
            cmd.arg("--plan-only");
            None
        }
        "/cover" => Some("--cover"),
        "/transcribe" => {
            cmd.arg("--transcribe-only");
            Some("--cover")
        }
        "/continue" if method == "score" => Some("--arrange-from"),
        "/continue" if matches!(method, "audio" | "audio_prefix") => {
            if let Some((path, _)) = &audio {
                ensure!(
                    payload.get("audio_prefix_tokens").is_none()
                        && payload.get("audio_prefix_latents").is_none(),
                    "choose raw WAV or pre-encoded audio arrays"
                );
                cmd.arg("--audio-from").arg(path);
                cmd.arg("--vae-device")
                    .arg(&opts.vae_device)
                    .arg("--vae-threads")
                    .arg(opts.vae_threads.to_string());
                for (flag, file) in [
                    ("--semantic-model", &opts.semantic_model),
                    ("--vae", &opts.vae),
                    ("--vae-encoder", &opts.vae_encoder),
                    ("--translator", &opts.translator),
                ] {
                    cmd.arg(flag).arg(
                        file.as_ref()
                            .context("raw audio continuation encoders are not configured")?,
                    );
                }
                if payload["keep_reconstructed_opening"] == true {
                    cmd.arg("--keep-reconstructed-opening");
                } else {
                    if payload["gain_match"] == false {
                        cmd.arg("--no-gain-match");
                    }
                    if let Some(ms) = payload.get("crossfade_ms") {
                        let ms = ms.as_f64().filter(|ms| (0.0..=1000.0).contains(ms));
                        cmd.arg("--crossfade-ms")
                            .arg(ms.context("crossfade_ms must be 0 to 1000")?.to_string());
                    }
                }
            } else {
                for (key, filename, flag) in [
                    ("audio_prefix_tokens", "tokens.i32", "--audio-prefix-tokens"),
                    (
                        "audio_prefix_latents",
                        "latents.f32",
                        "--audio-prefix-latents",
                    ),
                ] {
                    let bytes = STANDARD
                        .decode(value(payload, key))
                        .with_context(|| format!("invalid {key}"))?;
                    ensure!(!bytes.is_empty(), "{key} is required");
                    let dest = root.join(filename);
                    fs::write(&dest, raw_prefix(&bytes, filename)?)?;
                    cmd.arg(flag).arg(dest);
                }
            }
            None
        }
        _ => bail!("unsupported continuation method"),
    };
    if let Some(flag) = score_mode {
        cmd.arg(flag)
            .arg(&audio.as_ref().context("audio_data is required")?.0)
            .arg("--transcriber")
            .arg(
                opts.transcriber
                    .as_ref()
                    .context("native transcriber is not configured")?,
            )
            .arg("--transcription-model")
            .arg(
                opts.transcription_model
                    .as_ref()
                    .context("transcription model is not configured")?,
            );
    }
    let abc = value(payload, "abc");
    let opening = value(payload, "abc_prefix");
    ensure!(
        abc.is_empty() || opening.is_empty(),
        "choose abc or abc_prefix"
    );
    if !abc.is_empty() || !opening.is_empty() {
        ensure!(score_mode.is_none(), "this route transcribes its own score");
        let dest = root.join("score.abc");
        fs::write(&dest, if abc.is_empty() { opening } else { abc })?;
        cmd.arg(if abc.is_empty() {
            "--score-prefix"
        } else {
            "--score"
        })
        .arg(dest);
    } else if score_mode.is_none() && (route == "/plan" || payload["generate_score"] == true) {
        cmd.arg("--generate-score");
    }
    for (key, flag) in [
        ("duration", "--seconds"),
        ("bpm", "--bpm"),
        ("meter", "--meter"),
        ("steps", "--steps"),
    ] {
        add_num(&mut cmd, payload, key, flag)?;
    }
    if let Some(seed) = payload.get("seed") {
        let seed = seed.as_i64().context("seed must be an integer")?;
        cmd.arg("--seed").arg(
            if seed == -1 {
                rand::random::<u32>()
            } else {
                u32::try_from(seed)?
            }
            .to_string(),
        );
    }
    if payload.get("duration").is_none()
        && (matches!(route, "/generate" | "/continue") || !opening.is_empty())
    {
        let bpm = payload["bpm"].as_f64().unwrap_or(120.);
        let meter = payload["meter"].as_f64().unwrap_or(4.);
        ensure!(bpm > 0. && meter > 0., "BPM and meter must be positive");
        let bar = 60. * meter / bpm;
        let target = payload["target_bars"].as_u64().unwrap_or(0).min(256);
        let duration = if target > 0 {
            target as f64 * bar
        } else if route == "/continue" {
            let input = audio
                .as_ref()
                .context("encoded continuation requires duration")?
                .1;
            let extra = payload["continuation_bars"].as_u64().unwrap_or(0).min(256);
            input + if extra == 0 { 8. } else { extra as f64 } * bar
        } else {
            30.
        };
        cmd.arg("--seconds").arg(duration.min(600.).to_string());
    }
    for key in ["edit_score", "greedy"] {
        if payload[key] == true {
            cmd.arg(format!("--{}", key.replace('_', "-")));
        }
    }
    if let Some(solver) = payload["solver"].as_str() {
        cmd.arg("--solver").arg(solver);
    }
    for name in ["key", "language"] {
        let v = value(payload, name);
        if !v.is_empty() {
            cmd.arg(format!("--{name}")).arg(v);
        }
    }
    let lyrics = value(payload, "lyrics");
    if !lyrics.is_empty() && payload["instrumental"] != true {
        let path = root.join("lyrics.txt");
        fs::write(&path, lyrics)?;
        cmd.arg("--lyrics").arg(path);
    }
    let caption = if route == "/transcribe" {
        "Transcribe audio"
    } else {
        ["style", "caption", "prompt", "tags"]
            .into_iter()
            .map(|name| value(payload, name))
            .find(|v| !v.trim().is_empty())
            .context("prompt is required")?
    };
    cmd.arg("--").arg(caption);
    Ok(cmd)
}

fn raw_prefix<'a>(bytes: &'a [u8], filename: &str) -> Result<&'a [u8]> {
    let frame_bytes = if filename.ends_with(".i32") { 4 } else { 512 };
    if !bytes.starts_with(b"\x93NUMPY") {
        ensure!(
            bytes.len().is_multiple_of(frame_bytes),
            "invalid raw prefix byte count"
        );
        return Ok(bytes);
    }
    let major = *bytes.get(6).context("short NumPy header")?;
    let (size, start) = match major {
        1 => (
            u16::from_le_bytes(bytes.get(8..10).context("short NumPy header")?.try_into()?)
                as usize,
            10,
        ),
        2 | 3 => (
            u32::from_le_bytes(bytes.get(8..12).context("short NumPy header")?.try_into()?)
                as usize,
            12,
        ),
        _ => bail!("unsupported NumPy version"),
    };
    let header = std::str::from_utf8(
        bytes
            .get(start..start + size)
            .context("short NumPy header")?,
    )?;
    let dtype = if filename.ends_with(".i32") {
        "'<i4'"
    } else {
        "'<f4'"
    };
    ensure!(
        header.contains(dtype) && header.contains("'fortran_order': False"),
        "expected a little-endian contiguous NumPy array"
    );
    let data = &bytes[start + size..];
    ensure!(
        !data.is_empty() && data.len().is_multiple_of(frame_bytes),
        "unaligned NumPy data"
    );
    Ok(data)
}

fn launch(
    opts: &Options,
    bin: &Path,
    jobs: &Jobs,
    id: &str,
    route: &str,
    payload: &Value,
) -> Result<Value> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    let mut cmd = setup(opts, bin, route, payload, root)?;
    let log = root.join("driver.log");
    let stdout = File::create(&log)?;
    cmd.stdout(Stdio::from(stdout.try_clone()?))
        .stderr(Stdio::from(stdout));
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    let mut child = {
        let mut jobs = jobs.lock().unwrap();
        let job = jobs.get_mut(id).unwrap();
        ensure!(!job.cancelled, "cancelled");
        let child = cmd.spawn().context("launch native inference")?;
        job.pid = Some(child.id());
        job.running = true;
        child
    };
    let status = child.wait()?;
    {
        let mut jobs = jobs.lock().unwrap();
        if let Some(job) = jobs.get_mut(id) {
            job.pid = None;
        }
    }
    if !status.success() {
        let log = fs::read_to_string(log).unwrap_or_default();
        let last: Vec<_> = log.lines().rev().take(8).collect();
        bail!("{}", last.into_iter().rev().collect::<Vec<_>>().join("\n"));
    }
    let render = root.join("render");
    if route == "/transcribe" {
        let events: Value = serde_json::from_slice(&fs::read(render.join("events.json"))?)?;
        return Ok(json!({
            "abc": fs::read_to_string(render.join("transcription.abc"))?,
            "duration": events["duration_seconds"],
            "events": events,
            "midi_data": STANDARD.encode(fs::read(render.join("transcription.mid"))?),
        }));
    }
    let abc = fs::read_to_string(render.join("score.abc")).unwrap_or_default();
    let plan = fs::read_to_string(render.join("plan.yaml"))?;
    if route == "/plan" {
        return Ok(json!({"abc": abc, "plan_yaml": plan}));
    }
    let conditions: Value = serde_json::from_slice(&fs::read(render.join("condition.json"))?)?;
    let wav = fs::read(render.join("output.wav"))?;
    let reader = hound::WavReader::new(Cursor::new(&wav))?;
    let spec = reader.spec();
    Ok(json!({
        "abc": abc, "plan_yaml": plan, "audio_format": "wav", "audio_data": STANDARD.encode(&wav),
        "meta": {"duration": f64::from(reader.duration())/f64::from(spec.sample_rate),
                 "sample_rate":spec.sample_rate,"channels":spec.channels,
                 "seed":conditions["seed"],"audio_prefix_frames":conditions["audio_prefix_frames"]}
    }))
}

fn cancel(pid: u32) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let _ = Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .creation_flags(0x08000000)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(unix)]
    unsafe {
        libc::kill(-(pid as i32), libc::SIGKILL);
    }
}

fn json_response(request: Request, status: u16, value: Value) {
    let header = Header::from_bytes("Content-Type", "application/json; charset=utf-8").unwrap();
    let _ = request.respond(
        Response::from_string(value.to_string())
            .with_status_code(StatusCode(status))
            .with_header(header),
    );
}

fn state(id: &str, job: &Job) -> Value {
    let status = if job.finished.is_none() {
        if job.running {
            "running"
        } else {
            "queued"
        }
    } else if job.cancelled {
        "cancelled"
    } else if job
        .result
        .as_ref()
        .is_some_and(|v| v.get("error").is_some())
    {
        "failed"
    } else {
        "completed"
    };
    let mut response = json!({
        "success": !matches!(status, "failed" | "cancelled"),
        "session_id": id, "status": status, "stage": status, "progress": if status=="completed" {1} else {0},
        "generation_in_progress": job.finished.is_none(), "transform_in_progress": false,
        "step": 0, "total_steps": 0
    });
    if let Some(result) = job.result.as_ref().and_then(Value::as_object) {
        response.as_object_mut().unwrap().extend(result.clone());
    }
    response
}

fn handle(
    mut request: Request,
    jobs: &Jobs,
    sender: &mpsc::Sender<Task>,
    opts: &Options,
) -> Result<()> {
    let url = request.url().to_owned();
    let (path, query) = url.split_once('?').unwrap_or((&url, ""));
    let get = request.method() == &Method::Get;
    let post = request.method() == &Method::Post;
    if get && path == "/health" {
        json_response(request, 200, json!({"success":true,"status":"ok"}));
    } else if get && path == "/props" {
        let methods = if opts.semantic_model.is_some() {
            vec!["score", "audio", "audio_prefix"]
        } else {
            vec!["score", "audio_prefix"]
        };
        json_response(
            request,
            200,
            json!({"success":true,"model":"ACE Music V1 Flash","audio_formats":["wav"],
            "sample_rate":48000,"channels":2,"continuation_methods":methods,
            "routes":["/generate","/plan","/cover","/continue","/transcribe"]}),
        );
    } else if let Some(id) = path.strip_prefix("/poll_status/").filter(|_| get) {
        let mut jobs = jobs.lock().unwrap();
        if let Some(job) = jobs.get(id) {
            let response = state(id, job);
            if job.finished.is_some() && query.split('&').any(|v| v == "consume=1") {
                jobs.remove(id);
            }
            drop(jobs);
            json_response(request, 200, response);
        } else {
            json_response(
                request,
                404,
                json!({"success":false,"error":"unknown session"}),
            );
        }
    } else if let Some(id) = path.strip_prefix("/cancel/").filter(|_| post) {
        let mut jobs = jobs.lock().unwrap();
        let found = if let Some(job) = jobs.get_mut(id) {
            if job.finished.is_none() {
                job.cancelled = true;
                if let Some(pid) = job.pid {
                    cancel(pid);
                }
            }
            true
        } else {
            false
        };
        drop(jobs);
        json_response(
            request,
            if found { 200 } else { 404 },
            json!({"success":found}),
        );
    } else if post
        && matches!(
            path,
            "/generate" | "/plan" | "/cover" | "/continue" | "/transcribe"
        )
    {
        let mut bytes = Vec::new();
        let is_json = request.headers().iter().any(|h| {
            h.field.equiv("Content-Type")
                && h.value
                    .as_str()
                    .split(';')
                    .next()
                    .is_some_and(|v| v.trim().eq_ignore_ascii_case("application/json"))
        });
        if !is_json {
            json_response(
                request,
                415,
                json!({"success":false,"error":"send application/json"}),
            );
            return Ok(());
        }
        request
            .as_reader()
            .take((MAX_BODY + 1) as u64)
            .read_to_end(&mut bytes)?;
        if bytes.len() > MAX_BODY {
            json_response(
                request,
                413,
                json!({"success":false,"error":"request too large"}),
            );
            return Ok(());
        }
        let payload: Value = match serde_json::from_slice::<Value>(&bytes) {
            Ok(value) if value.is_object() => value,
            _ => {
                json_response(
                    request,
                    400,
                    json!({"success":false,"error":"expected a JSON object"}),
                );
                return Ok(());
            }
        };
        let mut jobs = jobs.lock().unwrap();
        jobs.retain(|_, job| {
            job.finished
                .is_none_or(|done| done.elapsed() <= Duration::from_secs(600))
        });
        if jobs.len() >= MAX_JOBS {
            json_response(
                request,
                429,
                json!({"success":false,"error":"job queue full"}),
            );
            return Ok(());
        }
        let id = format!("{:032x}", rand::random::<u128>());
        let job = Job::default();
        let response = state(&id, &job);
        jobs.insert(id.clone(), job);
        sender.send((id, path.to_owned(), payload))?;
        drop(jobs);
        json_response(request, 200, response);
    } else {
        json_response(
            request,
            404,
            json!({"success":false,"error":"unknown route"}),
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let opts = Arc::new(Options::parse());
    let bin = match &opts.bin {
        Some(bin) => bin.clone(),
        None => std::env::current_exe()?
            .parent()
            .context("locate packaged binaries")?
            .to_owned(),
    };
    let jobs: Jobs = Arc::new(Mutex::new(HashMap::new()));
    let (sender, receiver) = mpsc::channel::<Task>();
    let workers = jobs.clone();
    let worker_options = opts.clone();
    std::thread::spawn(move || {
        for (id, route, payload) in receiver {
            let result = launch(&worker_options, &bin, &workers, &id, &route, &payload);
            let mut jobs = workers.lock().unwrap();
            if let Some(job) = jobs.get_mut(&id) {
                job.result = Some(if job.cancelled {
                    json!({"error":"cancelled"})
                } else {
                    result.unwrap_or_else(|error| json!({"error": format!("{error:#}")}))
                });
                job.finished = Some(Instant::now());
            }
        }
    });
    let server = Server::http(("127.0.0.1", opts.port)).map_err(|e| anyhow::anyhow!("{e}"))?;
    eprintln!("acemusic-server listening on {}", server.server_addr());
    for request in server.incoming_requests() {
        if let Err(error) = handle(request, &jobs, &sender, &opts) {
            eprintln!("{error:#}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_accepts_raw_frames_and_numpy_header() {
        assert!(raw_prefix(&[0; 512], "latents.f32").is_ok());
        assert!(raw_prefix(&[0; 511], "latents.f32").is_err());
        let header = b"{'descr': '<i4', 'fortran_order': False, 'shape': (1,), }\n";
        let mut numpy = b"\x93NUMPY\x01\x00".to_vec();
        numpy.extend_from_slice(&(header.len() as u16).to_le_bytes());
        numpy.extend_from_slice(header);
        assert!(raw_prefix(&numpy, "tokens.i32").is_err());
        numpy.extend_from_slice(&42_i32.to_le_bytes());
        assert_eq!(
            raw_prefix(&numpy, "tokens.i32").unwrap(),
            &42_i32.to_le_bytes()
        );
        assert!(raw_prefix(&numpy, "latents.f32").is_err());
    }
}
