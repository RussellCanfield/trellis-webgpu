//! Run from studio/. The browser selects an ID, never a command or filesystem path.
use axum::{
    body::Bytes,
    extract::{DefaultBodyLimit, Path, Request, State},
    http::{header, HeaderValue, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    env,
    path::{Path as FilePath, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use tempfile::TempDir;
use tokio::{
    fs,
    process::Command,
    sync::{mpsc, watch},
};
use tower_http::services::{ServeDir, ServeFile};

type Error = (StatusCode, &'static str);
fn invalid(msg: &'static str) -> Error {
    (StatusCode::BAD_REQUEST, msg)
}
fn missing() -> Error {
    (StatusCode::NOT_FOUND, "Job not found or expired.")
}
fn io_error(e: std::io::Error) -> Error {
    eprintln!("{e}");
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        "Local file error. Check disk space and permissions.",
    )
}

fn python(name: &str) -> String {
    format!(
        "models/{name}/{}",
        if cfg!(windows) {
            "Scripts/python.exe"
        } else {
            "bin/python"
        }
    )
}
fn has(paths: &[&str]) -> bool {
    paths.iter().all(|p| FilePath::new(p).is_file())
}
const NATIVE: &str = if cfg!(windows) {
    "trellis/target/release/trellis-native.exe"
} else {
    "trellis/target/release/trellis-native"
};
fn image_provider(id: &str) -> bool {
    matches!(id, "triposr" | "native")
}
fn installed(id: &str) -> bool {
    match id {
        "unimate" => has(&[
            &python("unimate-env"),
            "models/unimate-v3/checkpoints/checkpoint_step_150000.pt",
            "models/google/flan-t5-base/model.safetensors",
            "models/UniMate/unimate/inference/sample.py",
        ]),
        "sfx" => has(&[
            &python("sfx-env"),
            "models/sfx/.verified",
            "models/sfx/8bit/config.json",
            "models/sfx/8bit/mlx_model.py",
            "models/sfx/8bit/tokenizer.model",
            "models/sfx/8bit/text_encoder.safetensors",
            "models/sfx/8bit/decoder.safetensors",
            "models/sfx/8bit/dit.safetensors",
            "models/sfx/8bit/conditioner.safetensors",
        ]),
        "ming" => has(&[
            &python("ming-env"),
            "models/ming/.verified",
            "models/ming/model.safetensors",
            "models/ming/campplus.safetensors",
            "models/ming/tokenizer.json",
            "models/ming/config.json",
        ]),
        "kimodo" => has(&[
            &python("kimodo-env"),
            "models/kimodo/.verified",
            "models/kimodo/Qwen/Qwen3-Embedding-0.6B/model.safetensors",
            "models/kimodo/nvidia/Kimodo-SOMA-RP-v1.2/model.safetensors",
            "models/kimodo/ubaada/kimodo-qwen3-0.6b-adapter/adapter.safetensors",
        ]),
        "triposr" => has(&[
            &python("tripo/env"),
            "models/tripo/.verified",
            "models/mask.onnx",
            "models/tripo/model.ckpt",
            "models/tripo/cpu/tsr/system.py",
        ]),
        "pose" => has(&[
            &python("bricks-env"),
            "models/pose/full.task",
            "models/motionbricks/motionbricks/assets/onnx/soma/mmm_v6_soma_fp32.onnx",
        ]),
        "custom" => env::var_os("TRELLIS_MOTION_COMMAND").is_some(),
        "native" => has(&[NATIVE]) && installed("trellis"),
        "trellis" => has(&[
            "models/dino.safetensors",
            "models/shape.safetensors",
            "models/shapedec.safetensors",
            "models/ss.safetensors",
            "models/ssdec.safetensors",
            "models/tex.safetensors",
            "models/texdec.safetensors",
            "models/mask.onnx",
        ]),
        _ => false,
    }
}
fn supported(id: &str) -> bool {
    match id {
        "sfx" | "ming" | "kimodo" => cfg!(all(target_os = "macos", target_arch = "aarch64")),
        "native" => has(&[NATIVE]),
        "custom" | "pose" => installed(id),
        "trellis" | "triposr" | "unimate" => true,
        _ => false,
    }
}
fn installable(id: &str) -> bool {
    matches!(
        id,
        "sfx" | "ming" | "kimodo" | "triposr" | "unimate" | "trellis"
    ) && supported(id)
}
async fn catalog() -> Json<Value> {
    let items = [
        (
            "sfx",
            "Stable Audio 3 Small SFX",
            "fx",
            "8-bit MLX · Stereo WAV",
            1.31,
            "Requires uv · Stability AI Community License and Gemma terms",
        ),
        (
            "ming",
            "Ming 3.0",
            "voice",
            "MLX · 44.1 kHz WAV",
            3.0,
            "0.5B BF16 · Requires uv",
        ),
        (
            "trellis",
            "TRELLIS.2",
            "image",
            "Browser WebGPU · PBR",
            11.01,
            "Local weights",
        ),
        (
            "triposr",
            "TripoSR",
            "image",
            "CPU · Vertex colors",
            1.68,
            "MIT · Requires Python 3.10, uv and Git",
        ),
        (
            "unimate",
            "UniMate",
            "motion",
            "PyTorch · 2 s window",
            2.18,
            "Noncommercial weights · Requires uv and Git",
        ),
        (
            "kimodo",
            "Kimodo",
            "motion",
            "MLX · Qwen · SOMA 1.2",
            2.41,
            "Requires uv and Python 3.12",
        ),
        (
            "pose",
            "Reference image",
            "motion",
            "MotionBricks",
            0.0,
            "Optional local setup",
        ),
    ];
    let mut models: Vec<_> = items
        .into_iter()
        .map(|(id, name, task, runtime, gb, note)| {
            let note = if !supported(id) && matches!(id, "kimodo" | "sfx" | "ming") {
                "Requires macOS on Apple Silicon"
            } else {
                note
            };
            json!({
                "id":id,"name":name,"task":task,"runtime":runtime,"gb":gb,"note":note,
                "installed":installed(id),"supported":supported(id),"installable":installable(id),
                "loop":match id {"kimodo"=>"cycle","unimate"=>"inbetween",_=>"none"}
            })
        })
        .collect();
    if supported("native") {
        models.push(json!({"id":"native","task":"image","name":"TRELLIS.2 native","runtime":"Experimental wgpu · PBR","installed":installed("native"),"supported":true,"installable":false,"note":"Shares TRELLIS.2 weights · Fixed benchmark settings","loop":"none"}))
    }
    if installed("custom") {
        models.push(json!({"id":"custom","task":"motion","name":env::var("TRELLIS_MOTION_NAME").unwrap_or_else(|_|"Custom local model".into()),"runtime":"Local command","installed":true,"supported":true,"loop":"none"}))
    }
    Json(json!({"models":models}))
}

struct Job {
    dir: TempDir,
    provider: String,
    install: bool,
    remove: bool,
    result: PathBuf,
    status: Mutex<(&'static str, Option<&'static str>, Instant)>,
    cancel: watch::Sender<bool>,
}
impl Job {
    fn set(&self, phase: &'static str, error: Option<&'static str>) {
        *self.status.lock().unwrap() = (phase, error, Instant::now())
    }
}
#[derive(Clone)]
struct App {
    jobs: Arc<Mutex<HashMap<String, Arc<Job>>>>,
    queue: mpsc::Sender<Arc<Job>>,
}
impl App {
    fn job(&self, id: &str) -> Result<Arc<Job>, Error> {
        self.jobs
            .lock()
            .unwrap()
            .get(id)
            .cloned()
            .ok_or_else(missing)
    }
    async fn submit(
        &self,
        provider: String,
        install: bool,
        remove: bool,
        body: &[u8],
    ) -> Result<impl IntoResponse, Error> {
        let permit = self
            .queue
            .try_reserve()
            .map_err(|_| (StatusCode::TOO_MANY_REQUESTS, "The local queue is full."))?;
        let dir = tempfile::Builder::new()
            .prefix("studio-")
            .rand_bytes(24)
            .tempdir()
            .map_err(io_error)?;
        let id = dir
            .path()
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        let image = image_provider(&provider);
        if !install {
            fs::write(
                dir.path()
                    .join(if image { "input.png" } else { "job.json" }),
                body,
            )
            .await
            .map_err(io_error)?;
        }
        let result = dir.path().join(if image {
            "model.glb"
        } else if provider == "sfx" {
            "effect.wav"
        } else if provider == "ming" {
            "voice.wav"
        } else {
            "motion.bvh"
        });
        let job = Arc::new(Job {
            dir,
            provider,
            install,
            remove,
            result,
            status: Mutex::new(("queued", None, Instant::now())),
            cancel: watch::channel(false).0,
        });
        self.jobs.lock().unwrap().insert(id.clone(), job.clone());
        permit.send(job);
        Ok((StatusCode::ACCEPTED, Json(json!({"id":id}))))
    }
}

fn points(data: &Value, count: usize) -> bool {
    data.as_array().is_some_and(|a| {
        a.len() == count
            && a.iter().all(|p| {
                p.as_array().is_some_and(|p| {
                    p.len() == 3
                        && p.iter().all(|x| {
                            x.as_f64()
                                .is_some_and(|x| x.is_finite() && (count != 33 || x.abs() <= 4.))
                        })
                })
            })
    })
}
fn validate(data: &Value) -> Result<String, Error> {
    let id = data["provider"].as_str().unwrap_or("");
    if !matches!(
        id,
        "sfx" | "ming" | "pose" | "kimodo" | "custom" | "unimate"
    ) {
        return Err(invalid("Unknown model."));
    }
    let prompt = data["prompt"].as_str().unwrap_or("").trim();
    if prompt.is_empty()
        || prompt.len() > 1200
        || prompt.chars().count() > 300
        || prompt.starts_with('-')
        || prompt.chars().any(char::is_control)
    {
        return Err(invalid("Enter one line of text."));
    }
    if id == "sfx" && (data.get("duration").is_none() || data.get("seed").is_none()) {
        return Err(invalid("Provide an effect duration and seed."));
    }
    if id == "ming" {
        let voice = data["voice"].as_str().unwrap_or("");
        let style = data["style"].as_str().unwrap_or("").trim();
        if !matches!(
            voice,
            "US_James" | "US_Stella" | "US_Emma" | "UK_George" | "UK_Charlotte" | "design"
        ) || !matches!(
            data["language"].as_str(),
            Some("en" | "zh" | "de" | "es" | "fr" | "ko" | "ja")
        ) || (voice == "design"
            && (style.is_empty()
                || style.chars().count() > 180
                || style.chars().any(char::is_control)))
            || prompt.chars().count() > 220
        {
            return Err(invalid(
                "Choose a voice, language and a line up to 220 characters.",
            ));
        }
    }
    if let Some(v) = data.get("loop") {
        if !v.is_boolean() || (v == true && !matches!(id, "unimate" | "kimodo")) {
            return Err(invalid("Loop unavailable for this model."));
        }
    }
    if id == "pose" && !points(&data["pose"], 33) {
        return Err(invalid("Expected 33 pose landmarks."));
    }
    if id == "unimate" && !points(&data["joints"], 17) {
        return Err(invalid("Fit the 17-joint rig first."));
    }
    if data
        .get("seed")
        .is_some_and(|s| s.as_u64().is_none_or(|n| n > u32::MAX as u64))
        || data.get("duration").is_some_and(|d| {
            !matches!(id, "kimodo" | "sfx")
                || !d
                    .as_u64()
                    .is_some_and(|s| (1..=if id == "sfx" { 30 } else { 10 }).contains(&s))
        })
    {
        return Err(invalid("Invalid seed or duration."));
    }
    Ok(id.into())
}
async fn submit(
    State(app): State<App>,
    headers: axum::http::HeaderMap,
    body: Bytes,
) -> Result<impl IntoResponse, Error> {
    let id = match headers
        .get(header::CONTENT_TYPE)
        .and_then(|h| h.to_str().ok())
    {
        Some("image/png") if body.starts_with(b"\x89PNG\r\n\x1a\n") => {
            let provider = headers
                .get("x-studio-provider")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("triposr");
            if !image_provider(provider) {
                return Err(invalid("Unknown image model."));
            }
            provider.to_owned()
        }
        Some("application/json") if body.len() <= 8192 => {
            validate(&serde_json::from_slice(&body).map_err(|_| invalid("Invalid JSON."))?)?
        }
        _ => return Err(invalid("Expected a PNG or a small motion request.")),
    };
    if !supported(&id) || !installed(&id) {
        return Err((
            StatusCode::CONFLICT,
            "Model unavailable. Check Models and install the selected runtime.",
        ));
    }
    app.submit(id, false, false, &body).await
}
async fn install(
    State(app): State<App>,
    Json(data): Json<Value>,
) -> Result<impl IntoResponse, Error> {
    let id = data["provider"].as_str().unwrap_or("");
    if !installable(id) {
        return Err(invalid("No installer for this platform or model."));
    }
    app.submit(id.into(), true, data["remove"] == true, &[])
        .await
}
async fn status(State(app): State<App>, Path(id): Path<String>) -> Result<Json<Value>, Error> {
    let job = app.job(&id)?;
    let (phase, error, _) = *job.status.lock().unwrap();
    Ok(Json(
        json!({"id":id,"provider":job.provider,"install":job.install,"phase":phase,"error":error}),
    ))
}
async fn cancel(State(app): State<App>, Path(id): Path<String>) -> Result<StatusCode, Error> {
    let job = app.job(&id)?;
    if job.install {
        return Err(invalid("Allow the current installation to finish."));
    }
    job.cancel.send_replace(true);
    Ok(StatusCode::ACCEPTED)
}
async fn result(State(app): State<App>, Path(id): Path<String>) -> Result<Response, Error> {
    let job = app.job(&id)?;
    if job.install || job.status.lock().unwrap().0 != "done" {
        return Err((StatusCode::CONFLICT, "No completed result."));
    }
    let mime = if image_provider(&job.provider) {
        "model/gltf-binary"
    } else if matches!(job.provider.as_str(), "ming" | "sfx") {
        "audio/wav"
    } else {
        "text/plain"
    };
    Ok((
        [(header::CONTENT_TYPE, mime)],
        fs::read(&job.result).await.map_err(io_error)?,
    )
        .into_response())
}
async fn run(job: &Job) -> Result<(), &'static str> {
    let input = job.dir.path().join("job.json");
    let mut cmd = if job.install {
        let mut command = Command::new("node");
        command.arg("scripts/install-local.mjs").arg(&job.provider);
        if job.remove {
            command.arg("--remove");
        }
        command
    } else if job.provider == "native" {
        let mut command = Command::new(NATIVE);
        command
            .arg(job.dir.path().join("input.png"))
            .arg(&job.result);
        command
    } else if job.provider == "custom" {
        let data: Value =
            serde_json::from_slice(&fs::read(&input).await.map_err(|_| "Missing input.")?).unwrap();
        let mut command = Command::new(env::var_os("TRELLIS_MOTION_COMMAND").unwrap());
        command
            .arg(data["prompt"].as_str().unwrap())
            .arg(&job.result);
        command
    } else {
        let (runtime, script) = match job.provider.as_str() {
            "unimate" => ("unimate-env", "unimate.py"),
            "sfx" => ("sfx-env", "sfx.py"),
            "ming" => ("ming-env", "ming.py"),
            "kimodo" => ("kimodo-env", "kimodo.py"),
            "pose" => ("bricks-env", "reference-pose.py"),
            "triposr" => ("tripo/env", "triposr.py"),
            _ => return Err("Unknown provider."),
        };
        let mut command = Command::new(python(runtime));
        command
            .arg(format!("scripts/{script}"))
            .arg(if image_provider(&job.provider) {
                job.dir.path().join("input.png")
            } else {
                input
            })
            .arg(&job.result);
        command
    };
    let mut child = cmd
        .kill_on_drop(true)
        .spawn()
        .map_err(|_| "Could not start the selected runtime. Check its installation.")?;
    let mut cancel = job.cancel.subscribe();
    let deadline = Duration::from_secs(if job.install { 7200 } else { 900 });
    let exit = tokio::select! {
        status=child.wait()=>status.map_err(|_|"Could not read worker status.")?,
        _=async { let _ = cancel.wait_for(|c|*c).await; }=>{let _=child.kill().await;return Err("Cancelled.")},
        _=tokio::time::sleep(deadline)=>{let _=child.kill().await;return Err("Worker timed out.")}
    };
    if !exit.success() {
        return Err(if job.remove {
            "Removal failed. Check for modified or redirected weights."
        } else if job.install {
            "Install failed. Check disk space, network, Git and uv in the server terminal."
        } else {
            "Generation failed. See the server terminal for worker details."
        });
    }
    if job.install {
        return if installed(&job.provider) != job.remove {
            Ok(())
        } else {
            Err("Installation incomplete.")
        };
    }
    let image = image_provider(&job.provider);
    let size = fs::metadata(&job.result)
        .await
        .map_err(|_| "No result from worker.")?
        .len();
    if size > if image { 128 << 20 } else { 8 << 20 } {
        return Err("Result too large.");
    }
    let data = fs::read(&job.result)
        .await
        .map_err(|_| "Unreadable result.")?;
    if image {
        if data.len() < 20
            || !data.starts_with(b"glTF\x02\0\0\0")
            || u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize != data.len()
        {
            return Err("Invalid GLB.");
        }
    } else if matches!(job.provider.as_str(), "ming" | "sfx") {
        if data.len() <= 44
            || !data.starts_with(b"RIFF")
            || &data[8..12] != b"WAVE"
            || u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize + 8 != data.len()
        {
            return Err("Invalid WAV.");
        }
    } else if !std::str::from_utf8(&data)
        .is_ok_and(|b| b.trim_start().starts_with("HIERARCHY") && b.contains("Frame Time:"))
    {
        return Err("Invalid BVH.");
    }
    Ok(())
}
async fn worker(mut rx: mpsc::Receiver<Arc<Job>>) {
    while let Some(job) = rx.recv().await {
        job.set("running", None);
        let result = if *job.cancel.borrow() {
            Err("Cancelled.")
        } else {
            run(&job).await
        };
        for name in ["job.json", "input.png"] {
            let _ = fs::remove_file(job.dir.path().join(name)).await;
        }
        match result {
            Ok(()) => job.set("done", None),
            Err("Cancelled.") => job.set("cancelled", None),
            Err(e) => job.set("failed", Some(e)),
        }
    }
}
#[tokio::main]
async fn main() {
    let port: u16 = env::var("STUDIO_PORT")
        .unwrap_or_else(|_| "5180".into())
        .parse()
        .expect("Invalid port");
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port))
        .await
        .expect("Choose another STUDIO_PORT");
    let host = listener.local_addr().unwrap().to_string();
    let origin = format!("http://{host}");
    println!("Studio at {origin}");
    let (queue, rx) = mpsc::channel(8);
    let state = App {
        jobs: Default::default(),
        queue,
    };
    tokio::spawn(worker(rx));
    let jobs = state.jobs.clone();
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_secs(300)).await;
            jobs.lock().unwrap().retain(|_, job| {
                let (phase, _, since) = *job.status.lock().unwrap();
                matches!(phase, "queued" | "running") || since.elapsed().as_secs() < 86400
            });
        }
    });
    let mut app = Router::new()
        .route("/api/v1/models", get(catalog))
        .route("/api/v1/installs", post(install))
        .route("/api/v1/jobs", post(submit))
        .route("/api/v1/jobs/{id}", get(status).delete(cancel))
        .route("/api/v1/jobs/{id}/result", get(result))
        .route_service(
            "/models/pose/full.task",
            ServeFile::new("models/pose/full.task"),
        )
        .nest_service(
            "/node_modules/@mediapipe/tasks-vision/wasm",
            ServeDir::new("node_modules/@mediapipe/tasks-vision/wasm"),
        );
    for key in [
        "dino", "ss", "ssdec", "shape", "shapedec", "tex", "texdec", "ss.q8", "shape.q8", "tex.q8",
        "mask",
    ] {
        let file = format!(
            "models/{key}.{}",
            if key == "mask" { "onnx" } else { "safetensors" }
        );
        app = app.route_service(&format!("/{file}"), ServeFile::new(file));
    }
    let app = app
        .fallback_service(ServeDir::new("dist-local"))
        .layer(DefaultBodyLimit::max(12 << 20))
        .layer(middleware::from_fn(move |req: Request, next: Next| {
            let allowed = req
                .headers()
                .get(header::HOST)
                .is_some_and(|v| v == host.as_str())
                && (matches!(
                    *req.method(),
                    axum::http::Method::GET | axum::http::Method::HEAD
                ) || req
                    .headers()
                    .get(header::ORIGIN)
                    .is_some_and(|v| v == origin.as_str()));
            async move {
                if !allowed {
                    return StatusCode::FORBIDDEN.into_response();
                }
                let api = req.uri().path().starts_with("/api/");
                let mut r = next.run(req).await;
                for (key, val) in [
                    ("cross-origin-opener-policy", "same-origin"),
                    ("cross-origin-embedder-policy", "require-corp"),
                    ("cross-origin-resource-policy", "same-origin"),
                    ("x-content-type-options", "nosniff"),
                ] {
                    r.headers_mut().insert(key, HeaderValue::from_static(val));
                }
                if api {
                    r.headers_mut()
                        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
                }
                r
            }
        }))
        .with_state(state);
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
        .unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_unknown_commands_and_unsupported_options() {
        let mut data =
            json!({"provider":"kimodo","prompt":"Walk","duration":4,"seed":42,"loop":true});
        assert_eq!(validate(&data).unwrap(), "kimodo");
        for (key, value) in [
            ("provider", json!("../cmd")),
            ("duration", json!(500)),
            ("seed", json!(-1)),
            ("prompt", json!("--bad")),
            ("loop", json!("false")),
        ] {
            let mut bad = data.clone();
            bad[key] = value;
            assert!(validate(&bad).is_err());
        }
        data["provider"] = json!("unimate");
        assert!(validate(&data).is_err());
        assert!(!installable("custom"));
        assert!(!image_provider("custom"));
    }
    #[test]
    fn validate_sfx() {
        let mut job = json!({"provider":"sfx","prompt":"Rain","duration":30,"seed":42});
        assert_eq!(validate(&job).unwrap(), "sfx");
        for d in [json!(0), json!(31), json!(2.3), Value::Null] {
            job["duration"] = d;
            assert!(validate(&job).is_err());
        }
    }
    #[test]
    fn validate_voice() {
        let mut job = json!({"provider":"ming","voice":"US_Emma","prompt":"Hello","language":"en"});
        assert_eq!(validate(&job).unwrap(), "ming");
        job["voice"] = json!("design");
        assert!(validate(&job).is_err());
        job["style"] = json!("Calm");
        assert!(validate(&job).is_ok());
        job["loop"] = json!(true);
        assert!(validate(&job).is_err());
    }
    #[tokio::test]
    async fn queued_cancellation_removes_input_without_starting_a_worker() {
        let (queue, rx) = mpsc::channel(1);
        let app = App {
            jobs: Default::default(),
            queue,
        };
        let _ = app
            .submit("kimodo".into(), false, false, b"{}")
            .await
            .unwrap();
        assert!(app
            .submit("kimodo".into(), false, false, b"{}")
            .await
            .is_err());
        let id = app.jobs.lock().unwrap().keys().next().unwrap().clone();
        let job = app.job(&id).unwrap();
        assert!(job.dir.path().join("job.json").exists());
        cancel(State(app.clone()), Path(id)).await.unwrap();
        drop(app);
        worker(rx).await;
        assert_eq!(job.status.lock().unwrap().0, "cancelled");
        assert!(!job.dir.path().join("job.json").exists());
    }
}
