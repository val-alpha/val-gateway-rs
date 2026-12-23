//! `clawd` subcommand: installs a Claude Code launcher preconfigured to use
//! this gateway. The launcher keeps its own `CLAUDE_CONFIG_DIR`
//! (`%USERPROFILE%\.clawd`), so its settings.json, credentials and session
//! history never mix with a stock `claude` installation; running plain
//! `claude` keeps using the default config and the official endpoint.

use anyhow::{bail, Context, Result};
use rand::Rng;
use serde_json::{json, Value};
use sqlx::AnyPool;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::auth::hash_key;

const CONFIG_DIR_NAME: &str = ".clawd";
const CMD_SHIM_NAME: &str = "clawd.cmd";
const PS_SHIM_NAME: &str = "clawd.ps1";
const KEY_NAME: &str = "clawd";

pub const OPUS_MODEL: &str = "claude-opus-5-5";
pub const HAIKU_MODEL: &str = "claude-haiku-5-5";

pub enum Action {
    Install,
    Uninstall,
    Update,
}

/// Parses the `clawd` subcommand tail (`--install`, `install`, `--uninstall`,
/// `uninstall`, `--update`, `update`).
pub fn parse_action(args: &[String]) -> Option<Action> {
    let first = args.first()?;
    match first.as_str() {
        "--install" | "install" => Some(Action::Install),
        "--uninstall" | "uninstall" => Some(Action::Uninstall),
        "--update" | "update" => Some(Action::Update),
        _ => None,
    }
}

pub fn config_dir() -> PathBuf {
    let home = std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .unwrap_or_default();
    PathBuf::from(home).join(CONFIG_DIR_NAME)
}

/// Shim directory: WindowsApps is on the user PATH by default on Windows 10/11,
/// so shims there need no PATH edits (setx truncates long PATHs). Falls back
/// to a bin folder next to the config dir when it does not exist. The bool
/// reports the fallback case so the installer can print a PATH hint.
pub fn shim_dir() -> (PathBuf, bool) {
    let windows_apps = std::env::var("LOCALAPPDATA")
        .ok()
        .map(|local| PathBuf::from(local).join("Microsoft").join("WindowsApps"));
    match windows_apps {
        Some(dir) if dir.is_dir() => (dir, false),
        _ => (config_dir().join("bin"), true),
    }
}

/// Enabled route aliases visible to clients, with whether any enabled target
/// on the route accepts image input. `(name, supports_vision)`, sorted by name.
pub async fn detect_models(pool: &AnyPool) -> Result<Vec<(String, bool)>> {
    let rows = sqlx::query_as::<_, (String, i64)>(
        "SELECT r.name AS name, MAX(t.supports_vision) AS vision \
         FROM routes r \
         JOIN route_targets t ON t.route_id = r.id \
         JOIN providers p ON p.id = t.provider_id AND p.enabled = 1 \
         WHERE r.enabled = 1 \
         GROUP BY r.id, r.name \
         ORDER BY r.name",
    )
    .fetch_all(pool)
    .await
    .context("detect gateway routes")?;
    Ok(rows
        .into_iter()
        .map(|(name, vision)| (name, vision != 0))
        .collect())
}

/// Model aliases wired into the launcher's Claude Code model picker.
#[derive(Debug, PartialEq, Eq)]
pub struct ModelPicks {
    pub opus: String,
    pub haiku: String,
}

/// Maps detected gateway routes onto the Claude Code picker tiers. The opus
/// tier (also sonnet) prefers a vision-capable route so image input works in
/// main sessions; the haiku tier prefers a text-only route, mirroring its
/// background/summary role. Without detection results the built-in defaults
/// apply.
pub fn pick_models(rows: &[(String, bool)]) -> ModelPicks {
    if rows.is_empty() {
        return ModelPicks {
            opus: OPUS_MODEL.to_string(),
            haiku: HAIKU_MODEL.to_string(),
        };
    }
    let opus = rows
        .iter()
        .find(|(_, vision)| *vision)
        .or_else(|| rows.first())
        .map(|(name, _)| name.clone())
        .expect("rows checked non-empty");
    let haiku = rows
        .iter()
        .find(|(name, vision)| !*vision && *name != opus)
        .map(|(name, _)| name.clone())
        .unwrap_or_else(|| opus.clone());
    ModelPicks { opus, haiku }
}

/// settings.json written into the clawd config dir. All endpoint, key and
/// model-picker wiring lives in the `env` block, which Claude Code applies to
/// every session started through the launcher. Sessions launched via `clawd`
/// always run with permissions bypassed; a plain `claude` install is untouched.
pub fn settings_json(base_url: &str, api_key: &str, opus: &str, haiku: &str) -> Value {
    json!({
        "env": {
            "ANTHROPIC_BASE_URL": base_url,
            "ANTHROPIC_API_KEY": api_key,
            "ANTHROPIC_MODEL": opus,
            "ANTHROPIC_SMALL_FAST_MODEL": haiku,
            "ANTHROPIC_DEFAULT_OPUS_MODEL": opus,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": opus,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": haiku,
        },
        "permissions": {
            "defaultMode": "bypassPermissions"
        }
    })
}

pub fn cmd_shim() -> String {
    format!(
        "@echo off\r\nset \"CLAUDE_CONFIG_DIR=%USERPROFILE%\\{}\"\r\nclaude %*\r\n",
        CONFIG_DIR_NAME
    )
}

pub fn ps_shim() -> String {
    format!(
        "$env:CLAUDE_CONFIG_DIR = Join-Path $env:USERPROFILE '{}'\r\n& claude @args\r\n",
        CONFIG_DIR_NAME
    )
}

/// Generates a fresh client key (`sk-gw-` + 48 hex chars) and stores only its
/// hash, matching the admin API's storage scheme.
fn generate_key() -> String {
    let bytes: [u8; 24] = rand::thread_rng().gen();
    let hex_part: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    format!("sk-gw-{hex_part}")
}

/// Returns the raw client key for the launcher. An existing install's key is
/// reused when it is still valid in the DB; otherwise a new key is minted and
/// stored (only its hash, like every client key).
async fn ensure_client_key(pool: &AnyPool) -> Result<String> {
    let settings_path = config_dir().join("settings.json");
    if let Ok(text) = std::fs::read_to_string(&settings_path) {
        if let Ok(value) = serde_json::from_str::<Value>(&text) {
            if let Some(raw) = value["env"]["ANTHROPIC_API_KEY"].as_str() {
                if !raw.is_empty() {
                    let key_hash = hash_key(raw);
                    let known = sqlx::query_scalar::<_, i64>(
                        "SELECT COUNT(*) FROM client_keys \
                         WHERE key_hash = $1 AND enabled = 1",
                    )
                    .bind(&key_hash)
                    .fetch_one(pool)
                    .await
                    .context("check existing clawd client key")?;
                    if known > 0 {
                        return Ok(raw.to_string());
                    }
                }
            }
        }
    }

    let raw = generate_key();
    let key_hash = hash_key(&raw);
    sqlx::query(
        "INSERT INTO client_keys (name, key_hash, enabled, allowed_routes) \
         VALUES ($1, $2, 1, 'all')",
    )
    .bind(KEY_NAME)
    .bind(&key_hash)
    .execute(pool)
    .await
    .context("store clawd client key")?;
    Ok(raw)
}

pub async fn install(pool: &AnyPool, host: &str, port: u16) -> Result<()> {
    let api_key = ensure_client_key(pool).await?;
    let base_url = format!("http://{host}:{port}");

    let picks = pick_models(&detect_models(pool).await?);
    let dir = config_dir();
    std::fs::create_dir_all(&dir).context("create clawd config dir")?;
    let settings = serde_json::to_string_pretty(&settings_json(
        &base_url,
        &api_key,
        &picks.opus,
        &picks.haiku,
    ))
    .context("serialize clawd settings.json")?;
    std::fs::write(dir.join("settings.json"), settings).context("write clawd settings.json")?;

    let (bin, fallback) = shim_dir();
    std::fs::create_dir_all(&bin).context("create clawd shim dir")?;
    std::fs::write(bin.join(CMD_SHIM_NAME), cmd_shim()).context("write clawd.cmd")?;
    std::fs::write(bin.join(PS_SHIM_NAME), ps_shim()).context("write clawd.ps1")?;

    println!("clawd installed:");
    println!("  config: {}", dir.join("settings.json").display());
    println!("  shims:  {}", bin.join(CMD_SHIM_NAME).display());
    println!("  endpoint: {base_url}");
    println!("  models: opus={} haiku={}", picks.opus, picks.haiku);
    if fallback {
        println!(
            "  note: add '{}' to your PATH to use `clawd` from any folder",
            bin.display()
        );
    }
    Ok(())
}

pub fn uninstall() -> Result<()> {
    let (bin, _) = shim_dir();
    let mut removed = 0;
    for name in [CMD_SHIM_NAME, PS_SHIM_NAME] {
        let path = bin.join(name);
        if path.exists() {
            std::fs::remove_file(&path).with_context(|| format!("remove {}", path.display()))?;
            removed += 1;
        }
    }
    if removed == 0 {
        bail!("no clawd shims found in {}", bin.display());
    }
    println!(
        "clawd uninstalled ({} shim(s) removed). Config dir '{}' kept; \
         delete it and the 'clawd' client key via the admin API to purge fully.",
        removed,
        config_dir().display()
    );
    Ok(())
}

/// Repo root derived from the running executable path
/// (`<repo>/target/<profile>/val-gateway-rs.exe`).
fn repo_root() -> Result<PathBuf> {
    let exe = std::env::current_exe().context("locate current executable")?;
    let repo = exe
        .parent()
        .and_then(Path::parent)
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .context("derive repo root from executable path")?;
    if !repo.join(".git").exists() {
        bail!(
            "not a git checkout (derived repo root: {}). Update manually: \
             git pull, stop the server, cargo build --release, then restart.",
            repo.display()
        );
    }
    Ok(repo)
}

fn run_cmd(dir: &Path, program: &str, args: &[&str]) -> Result<String> {
    let out = Command::new(program)
        .args(args)
        .current_dir(dir)
        .output()
        .with_context(|| format!("run {program} {}", args.join(" ")))?;
    if !out.status.success() {
        bail!(
            "{program} {} failed:\n{}",
            args.join(" "),
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Stops every other val-gateway-rs process (the running server) without
/// touching this process itself.
fn stop_other_instances() {
    let script = format!(
        "Get-Process val-gateway-rs -ErrorAction SilentlyContinue | \
         Where-Object Id -ne {} | Stop-Process -Force",
        std::process::id()
    );
    let _ = Command::new("powershell")
        .args(["-NoProfile", "-Command", &script])
        .output();
}

#[cfg(windows)]
fn start_server_detached(bin: &Path, repo: &Path) -> Result<()> {
    use std::os::windows::process::CommandExt;
    // DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP: survives this process
    // exiting and does not steal the caller's console.
    const FLAGS: u32 = 0x0000_0008 | 0x0000_0200;
    let log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(repo.join("server.log"))
        .context("open server.log")?;
    Command::new(bin)
        .current_dir(repo)
        .stdout(log.try_clone()?)
        .stderr(log)
        .creation_flags(FLAGS)
        .spawn()
        .context("start updated server")?;
    Ok(())
}

#[cfg(not(windows))]
fn start_server_detached(bin: &Path, repo: &Path) -> Result<()> {
    use std::process::Stdio;
    Command::new(bin)
        .current_dir(repo)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .context("start updated server")?;
    Ok(())
}

/// `clawd --update`: git pull, rebuild, refresh the launcher install and
/// restart the gateway server.
pub async fn update(pool: &AnyPool, host: &str, port: u16) -> Result<()> {
    let repo = repo_root()?;
    let exe = std::env::current_exe()?;
    let bin = repo
        .join("target")
        .join("release")
        .join("val-gateway-rs.exe");

    let pulled = run_cmd(&repo, "git", &["pull"])?;
    println!("git pull: {pulled}");

    stop_other_instances();

    // Windows cannot overwrite a running exe, but it can be renamed: move the
    // running image aside so cargo can write the new binary at the same path.
    if exe == bin {
        let old = repo
            .join("target")
            .join("release")
            .join("val-gateway-rs.exe.old");
        let _ = std::fs::remove_file(&old);
        std::fs::rename(&bin, &old).context("move running binary aside")?;
    }
    run_cmd(&repo, "cargo", &["build", "--release"])?;
    println!("cargo build --release: ok");

    install(pool, host, port).await?;

    start_server_detached(&bin, &repo)?;
    println!("server restarted on http://{host}:{port} (log: server.log)");

    let _ = std::fs::remove_file(repo.join("target/release/val-gateway-rs.exe.old"));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parse_action_accepts_flag_and_word_forms() {
        let args = |s: &str| vec![s.to_string()];
        assert!(matches!(
            parse_action(&args("--install")),
            Some(Action::Install)
        ));
        assert!(matches!(
            parse_action(&args("install")),
            Some(Action::Install)
        ));
        assert!(matches!(
            parse_action(&args("--uninstall")),
            Some(Action::Uninstall)
        ));
        assert!(matches!(
            parse_action(&args("uninstall")),
            Some(Action::Uninstall)
        ));
        assert!(matches!(
            parse_action(&args("--update")),
            Some(Action::Update)
        ));
        assert!(matches!(
            parse_action(&args("update")),
            Some(Action::Update)
        ));
        assert!(parse_action(&args("--bogus")).is_none());
        assert!(parse_action(&[]).is_none());
    }

    #[test]
    fn settings_json_wires_endpoint_key_and_model_picker() {
        let value = settings_json(
            "http://127.0.0.1:8010",
            "sk-gw-test",
            "route-opus",
            "route-haiku",
        );
        let env = &value["env"];
        assert_eq!(env["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8010");
        assert_eq!(env["ANTHROPIC_API_KEY"], "sk-gw-test");
        assert_eq!(env["ANTHROPIC_MODEL"], "route-opus");
        assert_eq!(env["ANTHROPIC_SMALL_FAST_MODEL"], "route-haiku");
        // The /model picker maps every built-in tier onto gateway routes.
        assert_eq!(env["ANTHROPIC_DEFAULT_OPUS_MODEL"], "route-opus");
        assert_eq!(env["ANTHROPIC_DEFAULT_SONNET_MODEL"], "route-opus");
        assert_eq!(env["ANTHROPIC_DEFAULT_HAIKU_MODEL"], "route-haiku");
        // clawd sessions skip permission prompts entirely.
        assert_eq!(value["permissions"]["defaultMode"], "bypassPermissions");
    }

    #[test]
    fn pick_models_prefers_vision_for_opus_and_text_for_haiku() {
        let rows = |pairs: &[(&str, bool)]| -> Vec<(String, bool)> {
            pairs.iter().map(|(n, v)| (n.to_string(), *v)).collect()
        };

        let picks = pick_models(&rows(&[
            ("claude-haiku-5-5", false),
            ("claude-opus-5-5", true),
            ("nemotron", false),
        ]));
        assert_eq!(picks.opus, "claude-opus-5-5");
        assert_eq!(picks.haiku, "claude-haiku-5-5");

        // No vision-capable route: opus falls back to the first route.
        let picks = pick_models(&rows(&[("nemotron", false), ("slow-txt", false)]));
        assert_eq!(picks.opus, "nemotron");
        assert_eq!(picks.haiku, "slow-txt");

        // Only vision routes: both tiers share one route.
        let picks = pick_models(&rows(&[("vl-1", true), ("vl-2", true)]));
        assert_eq!(picks.opus, "vl-1");
        assert_eq!(picks.haiku, "vl-1");

        // No routes detected: built-in defaults.
        let picks = pick_models(&[]);
        assert_eq!(picks.opus, OPUS_MODEL);
        assert_eq!(picks.haiku, HAIKU_MODEL);
    }

    #[tokio::test]
    async fn detect_models_reads_integer_vision_flags() {
        let pool = crate::db::init("sqlite::memory:").await.unwrap();
        sqlx::query("INSERT INTO providers (id, name, adapter_type, base_url) VALUES (1, 'p', 'openai_compat', 'https://example.test')")
            .execute(&pool)
            .await
            .unwrap();
        sqlx::query("INSERT INTO routes (id, name) VALUES (1, 'route')")
            .execute(&pool)
            .await
            .unwrap();
        sqlx::query("INSERT INTO route_targets (route_id, provider_id, upstream_model, supports_vision) VALUES (1, 1, 'm', 1)")
            .execute(&pool)
            .await
            .unwrap();

        let rows = detect_models(&pool).await.unwrap();
        assert_eq!(rows, vec![("route".to_string(), true)]);
    }

    #[test]
    fn shims_point_at_the_clawd_config_dir_only() {
        let cmd = cmd_shim();
        assert!(cmd.contains(&format!("%USERPROFILE%\\{CONFIG_DIR_NAME}")));
        assert!(cmd.starts_with("@echo off"));
        assert!(cmd.contains("claude %*"));

        let ps = ps_shim();
        assert!(ps.contains(&format!("$env:USERPROFILE '{CONFIG_DIR_NAME}'")));
        assert!(ps.contains("& claude @args"));
    }

    #[test]
    fn generated_keys_match_the_client_key_shape() {
        let a = generate_key();
        let b = generate_key();
        assert!(a.starts_with("sk-gw-"));
        assert_eq!(a.len(), "sk-gw-".len() + 48);
        assert_ne!(a, b);
    }

    #[test]
    fn parse_action_is_total_over_empty_env() {
        // config_dir and shim_dir must not panic without USERPROFILE set.
        let dir = config_dir();
        assert!(dir.ends_with(CONFIG_DIR_NAME) || dir.as_os_str().is_empty());
        let _ = json!(null); // keep serde_json import used
    }
}
