//! Zero-dependency self-updater and Git release listener (`electron update`).
//! Uses native OS tools (`curl` / PowerShell / `git`) and `serde_json` so
//! the crate retains its minimal dependency footprint (`memmap2`, `serde_json`).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const DEFAULT_REPO: &str = "Nama-ResearchLab/electron";
pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, Clone)]
pub struct UpdateOptions {
    pub repo: String,
    pub check_only: bool,
    pub watch: bool,
    pub apply: bool,
    pub from_git: bool,
    pub git_dir: Option<PathBuf>,
    pub interval_secs: u64,
    pub json: bool,
}

impl Default for UpdateOptions {
    fn default() -> Self {
        Self {
            repo: DEFAULT_REPO.to_string(),
            check_only: false,
            watch: false,
            apply: false,
            from_git: false,
            git_dir: None,
            interval_secs: 3600,
            json: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReleaseInfo {
    pub tag: String,
    pub version: String,
    pub html_url: String,
    pub assets: Vec<(String, String)>,
}

pub fn parse_semver(raw: &str) -> Option<(u64, u64, u64)> {
    let trimmed = raw.trim().trim_start_matches(['v', 'V']);
    let core = trimmed.split(['-', '+']).next()?;
    let mut parts = core.split('.');
    let maj = parts.next()?.parse::<u64>().ok()?;
    let min = parts.next()?.parse::<u64>().ok()?;
    let pat = parts.next()?.parse::<u64>().ok()?;
    Some((maj, min, pat))
}

pub fn is_newer(remote: &str, current: &str) -> bool {
    match (parse_semver(remote), parse_semver(current)) {
        (Some(r), Some(c)) => r > c,
        _ => remote.trim().trim_start_matches('v') != current.trim().trim_start_matches('v'),
    }
}

pub fn platform_asset_candidates(tag: &str) -> Vec<String> {
    let os = env::consts::OS;
    let arch = env::consts::ARCH;
    let t = if tag.starts_with('v') {
        tag.to_string()
    } else {
        format!("v{tag}")
    };
    match (os, arch) {
        ("windows", "x86_64") => vec![
            format!("electron-{t}-windows-x86_64.zip"),
            format!("electron-{t}-windows-amd64.zip"),
        ],
        ("windows", "aarch64") => vec![format!("electron-{t}-windows-aarch64.zip")],
        ("macos", _) => vec![
            format!("electron-{t}-macos-universal.tar.gz"),
            format!("electron-{t}-macos-{arch}.tar.gz"),
        ],
        ("linux", "x86_64") => vec![format!("electron-{t}-linux-x86_64.tar.gz")],
        ("linux", "aarch64") => vec![format!("electron-{t}-linux-aarch64.tar.gz")],
        _ => vec![format!("electron-{t}-{os}-{arch}.tar.gz")],
    }
}

pub fn parse_sha256sums(content: &str, filename: &str) -> Option<String> {
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let hash = parts.next()?;
        let name = parts.next()?;
        let clean_name = name.trim_start_matches('*').rsplit(['/', '\\']).next().unwrap_or(name);
        if clean_name == filename && hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Some(hash.to_ascii_lowercase());
        }
    }
    None
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn fetch_text_url(url: &str) -> Result<String, String> {
    #[cfg(windows)]
    {
        // Try curl.exe first (ships with Windows 10/11), then PowerShell Invoke-RestMethod
        if let Ok(out) = Command::new("curl.exe")
            .args(["-fsSL", "-A", "electron-updater", url])
            .output()
        {
            if out.status.success() {
                return String::from_utf8(out.stdout).map_err(|e| format!("utf8 error: {e}"));
            }
        }
        let script = format!(
            "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; \
             (Invoke-WebRequest -UseBasicParsing -Headers @{{'User-Agent'='electron-updater'}} -Uri '{url}').Content"
        );
        let out = Command::new("powershell")
            .args(["-NoProfile", "-Command", &script])
            .output()
            .map_err(|e| format!("powershell launch failed: {e}"))?;
        if !out.status.success() {
            return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
        }
        String::from_utf8(out.stdout).map_err(|e| format!("utf8 error: {e}"))
    }
    #[cfg(not(windows))]
    {
        let out = Command::new("curl")
            .args(["-fsSL", "-A", "electron-updater", url])
            .output()
            .map_err(|e| format!("curl launch failed: {e}"))?;
        if !out.status.success() {
            return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
        }
        String::from_utf8(out.stdout).map_err(|e| format!("utf8 error: {e}"))
    }
}

fn download_file(url: &str, dest: &Path) -> Result<(), String> {
    #[cfg(windows)]
    {
        if let Ok(out) = Command::new("curl.exe")
            .args(["-fsSL", "-L", "-A", "electron-updater", url, "-o"])
            .arg(dest)
            .output()
        {
            if out.status.success() && dest.exists() {
                return Ok(());
            }
        }
        let d = dest.to_string_lossy().replace('\'', "''");
        let script = format!(
            "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; \
             Invoke-WebRequest -UseBasicParsing -Headers @{{'User-Agent'='electron-updater'}} -Uri '{url}' -OutFile '{d}'"
        );
        let out = Command::new("powershell")
            .args(["-NoProfile", "-Command", &script])
            .output()
            .map_err(|e| format!("powershell download failed: {e}"))?;
        if !out.status.success() {
            return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let out = Command::new("curl")
            .args(["-fsSL", "-L", "-A", "electron-updater", url, "-o"])
            .arg(dest)
            .output()
            .map_err(|e| format!("curl download failed: {e}"))?;
        if !out.status.success() {
            return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
        }
        Ok(())
    }
}

fn compute_sha256(path: &Path) -> Result<String, String> {
    #[cfg(windows)]
    {
        let p = path.to_string_lossy().replace('\'', "''");
        let out = Command::new("powershell")
            .args(["-NoProfile", "-Command", &format!("(Get-FileHash -Algorithm SHA256 -Path '{p}').Hash.ToLowerInvariant()")])
            .output()
            .map_err(|e| format!("Get-FileHash failed: {e}"))?;
        if !out.status.success() {
            return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
        }
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
    }
    #[cfg(target_os = "macos")]
    {
        let out = Command::new("shasum")
            .args(["-a", "256"])
            .arg(path)
            .output()
            .map_err(|e| format!("shasum failed: {e}"))?;
        if !out.status.success() {
            return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
        }
        Ok(String::from_utf8_lossy(&out.stdout).split_whitespace().next().unwrap_or("").to_ascii_lowercase())
    }
    #[cfg(all(not(windows), not(target_os = "macos")))]
    {
        let out = Command::new("sha256sum")
            .arg(path)
            .output()
            .map_err(|e| format!("sha256sum failed: {e}"))?;
        if !out.status.success() {
            return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
        }
        Ok(String::from_utf8_lossy(&out.stdout).split_whitespace().next().unwrap_or("").to_ascii_lowercase())
    }
}

pub fn check_latest_release(repo: &str) -> Result<ReleaseInfo, String> {
    let api_url = format!("https://api.github.com/repos/{repo}/releases/latest");
    match fetch_text_url(&api_url) {
        Ok(body) => {
            let v: serde_json::Value = serde_json::from_str(&body)
                .map_err(|e| format!("invalid release json: {e}"))?;
            let tag = v.get("tag_name")
                .and_then(|x| x.as_str())
                .ok_or_else(|| "missing tag_name in release json".to_string())?
                .to_string();
            let html_url = v.get("html_url")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            let mut assets = Vec::new();
            if let Some(arr) = v.get("assets").and_then(|x| x.as_array()) {
                for item in arr {
                    if let (Some(name), Some(dl)) = (
                        item.get("name").and_then(|x| x.as_str()),
                        item.get("browser_download_url").and_then(|x| x.as_str()),
                    ) {
                        assets.push((name.to_string(), dl.to_string()));
                    }
                }
            }
            Ok(ReleaseInfo {
                version: tag.trim_start_matches(['v', 'V']).to_string(),
                tag,
                html_url,
                assets,
            })
        }
        Err(api_err) => {
            // Fallback to `git ls-remote --tags` when API rate-limited
            let git_url = format!("https://github.com/{repo}.git");
            let out = Command::new("git")
                .args(["ls-remote", "--tags", "--refs", &git_url])
                .output()
                .map_err(|e| format!("api error ({api_err}) and git ls-remote failed ({e})"))?;
            if !out.status.success() {
                return Err(format!("api error ({api_err}); git ls-remote failed"));
            }
            let stdout = String::from_utf8_lossy(&out.stdout);
            let mut best: Option<String> = None;
            for line in stdout.lines() {
                if let Some(r) = line.split_whitespace().nth(1) {
                    let tag = r.trim_start_matches("refs/tags/");
                    if parse_semver(tag).is_some() {
                        if best.as_ref().map_or(true, |b| is_newer(tag, b)) {
                            best = Some(tag.to_string());
                        }
                    }
                }
            }
            let tag = best.ok_or_else(|| format!("no semver tags found ({api_err})"))?;
            Ok(ReleaseInfo {
                version: tag.trim_start_matches(['v', 'V']).to_string(),
                html_url: format!("https://github.com/{repo}/releases/tag/{tag}"),
                tag,
                assets: Vec::new(),
            })
        }
    }
}

fn find_git_root(start: &Path) -> Option<PathBuf> {
    let mut cur = Some(start);
    while let Some(d) = cur {
        if d.join(".git").exists() {
            return Some(d.to_path_buf());
        }
        cur = d.parent();
    }
    None
}

fn apply_git_pull_and_build(repo_dir: &Path) -> Result<String, String> {
    let pull = Command::new("git")
        .current_dir(repo_dir)
        .args(["pull", "--ff-only"])
        .output()
        .map_err(|e| format!("git pull failed: {e}"))?;
    if !pull.status.success() {
        return Err(String::from_utf8_lossy(&pull.stderr).trim().to_string());
    }
    let pull_msg = String::from_utf8_lossy(&pull.stdout).trim().to_string();
    let build = Command::new("cargo")
        .current_dir(repo_dir)
        .args(["build", "--release"])
        .output()
        .map_err(|e| format!("cargo build --release failed: {e}"))?;
    if !build.status.success() {
        return Err(String::from_utf8_lossy(&build.stderr).trim().to_string());
    }
    Ok(format!("git updated ({pull_msg}) and rebuilt release binaries"))
}

fn install_dir_from_exe() -> Result<PathBuf, String> {
    let exe = env::current_exe().map_err(|e| format!("current_exe failed: {e}"))?;
    exe.parent()
        .map(|p| p.to_path_buf())
        .ok_or_else(|| "unable to resolve install directory".to_string())
}

fn find_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                find_files_recursive(&p, out);
            } else {
                out.push(p);
            }
        }
    }
}

fn swap_binary(src: &Path, dst: &Path) -> Result<(), String> {
    #[cfg(windows)]
    {
        let backup = dst.with_extension("exe.old");
        if backup.exists() {
            let _ = fs::remove_file(&backup);
        }
        if dst.exists() {
            fs::rename(dst, &backup)
                .map_err(|e| format!("failed staging {}: {e}", dst.display()))?;
        }
        if let Err(e) = fs::copy(src, dst) {
            if backup.exists() {
                let _ = fs::rename(&backup, dst);
            }
            return Err(format!("failed copying {}: {e}", dst.display()));
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        use std::os::unix::fs::PermissionsExt;
        let staged = dst.with_extension("new");
        fs::copy(src, &staged).map_err(|e| format!("failed staging {}: {e}", dst.display()))?;
        let mut perms = fs::metadata(&staged).map_err(|e| e.to_string())?.permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&staged, perms).map_err(|e| e.to_string())?;
        fs::rename(&staged, dst).map_err(|e| format!("failed replacing {}: {e}", dst.display()))?;
        Ok(())
    }
}

fn apply_release_pack(rel: &ReleaseInfo) -> Result<String, String> {
    let candidates = platform_asset_candidates(&rel.tag);
    let mut chosen: Option<(String, String)> = None;
    for cand in &candidates {
        if let Some((n, u)) = rel.assets.iter().find(|(name, _)| name == cand) {
            chosen = Some((n.clone(), u.clone()));
            break;
        }
    }
    let (asset_name, asset_url) = chosen.ok_or_else(|| {
        format!(
            "release {} has no matching binary pack for {}/{} (looked for: {})",
            rel.tag,
            env::consts::OS,
            env::consts::ARCH,
            candidates.join(", ")
        )
    })?;

    let tmp_root = env::temp_dir().join(format!("electron-update-{}", unix_secs()));
    let extract_dir = tmp_root.join("extract");
    fs::create_dir_all(&extract_dir).map_err(|e| format!("mkdir failed: {e}"))?;
    let archive_path = tmp_root.join(&asset_name);

    download_file(&asset_url, &archive_path)?;

    if let Some((_, sum_url)) = rel.assets.iter().find(|(n, _)| n == "SHA256SUMS.txt") {
        if let Ok(sums_txt) = fetch_text_url(sum_url) {
            if let Some(expected) = parse_sha256sums(&sums_txt, &asset_name) {
                let actual = compute_sha256(&archive_path)?;
                if actual != expected {
                    let _ = fs::remove_dir_all(&tmp_root);
                    return Err(format!(
                        "sha256 mismatch for {asset_name}: expected {expected}, got {actual}"
                    ));
                }
            }
        }
    }

    #[cfg(windows)]
    {
        let ap = archive_path.to_string_lossy().replace('\'', "''");
        let ed = extract_dir.to_string_lossy().replace('\'', "''");
        let out = Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                &format!("Expand-Archive -Path '{ap}' -DestinationPath '{ed}' -Force"),
            ])
            .output()
            .map_err(|e| format!("Expand-Archive failed: {e}"))?;
        if !out.status.success() {
            let _ = fs::remove_dir_all(&tmp_root);
            return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
        }
    }
    #[cfg(not(windows))]
    {
        let out = Command::new("tar")
            .args(["-xzf"])
            .arg(&archive_path)
            .args(["-C"])
            .arg(&extract_dir)
            .output()
            .map_err(|e| format!("tar extract failed: {e}"))?;
        if !out.status.success() {
            let _ = fs::remove_dir_all(&tmp_root);
            return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
        }
    }

    let install_dir = install_dir_from_exe()?;
    let mut files = Vec::new();
    find_files_recursive(&extract_dir, &mut files);

    #[cfg(windows)]
    let targets = ["electron.exe", "electron-serve.exe", "electron-bench.exe"];
    #[cfg(not(windows))]
    let targets = ["electron", "electron-serve", "electron-bench"];

    let mut updated = Vec::new();
    for t in targets {
        if let Some(src) = files
            .iter()
            .find(|p| p.file_name().and_then(|n| n.to_str()) == Some(t))
        {
            let dst = install_dir.join(t);
            swap_binary(src, &dst)?;
            updated.push(t.to_string());
        }
    }

    let _ = fs::remove_dir_all(&tmp_root);
    if updated.is_empty() {
        return Err(format!("no electron binaries found inside {asset_name}"));
    }
    Ok(format!(
        "updated {} ({}) in {}",
        rel.tag,
        updated.join(", "),
        install_dir.display()
    ))
}

fn check_git_ahead(repo_dir: &Path) -> Result<(bool, String), String> {
    let fetch = Command::new("git")
        .current_dir(repo_dir)
        .args(["fetch", "--quiet", "origin"])
        .output()
        .map_err(|e| format!("git fetch failed: {e}"))?;
    if !fetch.status.success() {
        return Err(String::from_utf8_lossy(&fetch.stderr).trim().to_string());
    }
    let local = Command::new("git")
        .current_dir(repo_dir)
        .args(["rev-parse", "HEAD"])
        .output()
        .map_err(|e| format!("git rev-parse HEAD failed: {e}"))?;
    let remote = Command::new("git")
        .current_dir(repo_dir)
        .args(["rev-parse", "@{u}"])
        .output()
        .or_else(|_| {
            Command::new("git")
                .current_dir(repo_dir)
                .args(["rev-parse", "origin/main"])
                .output()
        })
        .map_err(|e| format!("git rev-parse upstream failed: {e}"))?;
    let l = String::from_utf8_lossy(&local.stdout).trim().to_string();
    let r = String::from_utf8_lossy(&remote.stdout).trim().to_string();
    Ok((!r.is_empty() && l != r, r))
}

pub fn run_once(opts: &UpdateOptions) -> i32 {
    if opts.from_git {
        let start = opts
            .git_dir
            .clone()
            .unwrap_or_else(|| env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
        let Some(repo_dir) = find_git_root(&start) else {
            eprintln!("[electron-update] no git repository found from {}", start.display());
            return 2;
        };
        match check_git_ahead(&repo_dir) {
            Ok((false, head)) => {
                if opts.json {
                    println!(
                        "{{\"status\":\"up_to_date\",\"mode\":\"git\",\"head\":\"{}\"}}",
                        head
                    );
                } else {
                    println!("[electron-update] git repository is up to date ({head})");
                }
                return 0;
            }
            Ok((true, remote_head)) => {
                if opts.check_only || !opts.apply {
                    println!("[electron-update] new upstream commit available on git: {remote_head}");
                    return 0;
                }
                match apply_git_pull_and_build(&repo_dir) {
                    Ok(msg) => {
                        println!("[electron-update] {msg}");
                        return 0;
                    }
                    Err(e) => {
                        eprintln!("[electron-update] git apply error: {e}");
                        return 1;
                    }
                }
            }
            Err(e) => {
                eprintln!("[electron-update] git check failed: {e}");
                return 1;
            }
        }
    }

    match check_latest_release(&opts.repo) {
        Ok(rel) => {
            let newer = is_newer(&rel.version, CURRENT_VERSION);
            if opts.json {
                println!(
                    "{{\"status\":\"{}\",\"current\":\"v{}\",\"latest\":\"{}\",\"url\":\"{}\"}}",
                    if newer { "update_available" } else { "up_to_date" },
                    CURRENT_VERSION,
                    rel.tag,
                    rel.html_url
                );
            } else if newer {
                println!(
                    "[electron-update] new release available: {} (installed: v{}) -> {}",
                    rel.tag, CURRENT_VERSION, rel.html_url
                );
            } else {
                println!(
                    "[electron-update] up to date (installed: v{}, latest: {})",
                    CURRENT_VERSION, rel.tag
                );
            }

            if newer && !opts.check_only && opts.apply {
                match apply_release_pack(&rel) {
                    Ok(msg) => println!("[electron-update] {msg}"),
                    Err(e) => {
                        eprintln!("[electron-update] update failed: {e}");
                        return 1;
                    }
                }
            }
            0
        }
        Err(e) => {
            eprintln!("[electron-update] check failed: {e}");
            1
        }
    }
}

pub fn run_update_cli(args: &[String]) -> i32 {
    let mut opts = UpdateOptions {
        apply: true, // `electron update` applies by default unless `--check` or `--watch` without `--apply`
        ..Default::default()
    };
    let mut explicit_apply = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--check" => {
                opts.check_only = true;
                opts.apply = false;
                i += 1;
            }
            "--watch" => {
                opts.watch = true;
                if !explicit_apply {
                    opts.apply = false;
                }
                i += 1;
            }
            "--apply" => {
                opts.apply = true;
                explicit_apply = true;
                i += 1;
            }
            "--git" => {
                opts.from_git = true;
                i += 1;
            }
            "--json" => {
                opts.json = true;
                i += 1;
            }
            "--repo" if i + 1 < args.len() => {
                opts.repo = args[i + 1].clone();
                i += 2;
            }
            "--dir" if i + 1 < args.len() => {
                opts.git_dir = Some(PathBuf::from(&args[i + 1]));
                opts.from_git = true;
                i += 2;
            }
            "--interval" if i + 1 < args.len() => {
                opts.interval_secs = args[i + 1].parse().unwrap_or(3600).max(30);
                i += 2;
            }
            "-h" | "--help" => {
                println!(
                    "usage: electron update [--check] [--watch --interval 3600 --apply] [--git [--dir PATH]] [--repo owner/name] [--json]\n\n\
                     submodes:\n  \
                       (default)         check GitHub releases and install newer pack for this OS/arch\n  \
                       --check           check only, do not download or modify binaries\n  \
                       --watch           run as a persistent background update listener polling git/releases\n  \
                       --apply           automatically pull & swap binaries when --watch finds an update\n  \
                       --git             track git remote commits directly (git fetch/pull + cargo build --release)"
                );
                return 0;
            }
            _ => {
                i += 1;
            }
        }
    }

    if !opts.watch {
        return run_once(&opts);
    }

    println!(
        "[electron-watch] started listener | current=v{} | repo={} | mode={} | interval={}s | auto_apply={}",
        CURRENT_VERSION,
        opts.repo,
        if opts.from_git { "git-pull" } else { "github-releases" },
        opts.interval_secs,
        opts.apply
    );
    loop {
        let _ = run_once(&opts);
        thread::sleep(Duration::from_secs(opts.interval_secs));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semver_ordering_and_prefixes() {
        assert_eq!(parse_semver("v0.1.0"), Some((0, 1, 0)));
        assert_eq!(parse_semver("0.2.1-rc1"), Some((0, 2, 1)));
        assert!(is_newer("v0.1.1", "0.1.0"));
        assert!(is_newer("v0.2.0", "v0.1.9"));
        assert!(!is_newer("v0.1.0", "0.1.0"));
        assert!(!is_newer("v0.0.9", "0.1.0"));
    }

    #[test]
    fn sha256_lookup_matches_basename_and_star_prefix() {
        let sums = "\
            aabbccddeeff00112233445566778899aabbccddeeff00112233445566778899  electron-v0.1.0-windows-x86_64.zip\n\
            11223344556677889900aabbccddeeff11223344556677889900aabbccddeeff *dist/electron-v0.1.0-macos-universal.tar.gz\n";
        assert_eq!(
            parse_sha256sums(sums, "electron-v0.1.0-windows-x86_64.zip").as_deref(),
            Some("aabbccddeeff00112233445566778899aabbccddeeff00112233445566778899")
        );
        assert_eq!(
            parse_sha256sums(sums, "electron-v0.1.0-macos-universal.tar.gz").as_deref(),
            Some("11223344556677889900aabbccddeeff11223344556677889900aabbccddeeff")
        );
        assert_eq!(parse_sha256sums(sums, "missing.tar.gz"), None);
    }

    #[test]
    fn asset_candidates_include_current_platform() {
        let c = platform_asset_candidates("v0.1.0");
        assert!(!c.is_empty());
        assert!(c[0].starts_with("electron-v0.1.0-"));
    }
}
