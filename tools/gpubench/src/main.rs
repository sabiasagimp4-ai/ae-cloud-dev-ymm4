//! Times the effects' GPU mode on this machine.
//!
//! Next to the program: `cases.txt` and `photo.bgra` (from `pack.py`) and the
//! folders `old`, `new` (optional) with the DLLs as shipped, and `old_probe`,
//! `new_probe` (optional) with those built with `ae_gpu/probe`. Every effect
//! runs in a process of its own. The results go to `results.txt`; nothing is
//! sent anywhere.
//!
//! Lines of the results, tab separated, times in ms:
//! `time track pattern what median min first` (what: old, new = on the GPU,
//! old_cpu, new_cpu = GPU switched off), `diff track pattern pair bytes max`
//! (differing bytes and the largest difference of one byte), and per folder
//! with probes one job of a pattern: `job`, `cpu`, `pass` as `probe.rs` in
//! ae_gpu writes them. A pattern without a `job` line ran on the CPU.

use std::ffi::{c_char, c_void, CString};
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const W: usize = 1920;
const H: usize = 1080;
const NO_GPU: &str = "ONMK_NO_GPU";
const PROBE: &str = "ONMK_GPU_PROBE";
/// Longest time for one effect; a hung driver must not stop the rest.
const LIMIT: Duration = Duration::from_secs(420);

type Process =
    unsafe extern "C" fn(*const u8, i32, *mut u8, i32, i32, i32, i32, *const f64, usize) -> i32;

#[cfg(windows)]
mod os {
    use super::*;
    use std::os::windows::ffi::OsStrExt;
    pub const NAME: (&str, &str) = ("", ".dll");
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(path: *const u16) -> *mut c_void;
        fn GetProcAddress(lib: *mut c_void, name: *const c_char) -> *mut c_void;
        fn SetConsoleOutputCP(page: u32) -> i32;
    }
    pub fn utf8() {
        // SAFETY: no pointers; a failure only garbles text.
        unsafe { SetConsoleOutputCP(65001) };
    }
    pub fn symbol(path: &Path, name: &CString) -> *mut c_void {
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        // SAFETY: both strings end with a zero; the library is never unloaded.
        unsafe {
            let lib = LoadLibraryW(wide.as_ptr());
            if lib.is_null() {
                return lib;
            }
            GetProcAddress(lib, name.as_ptr())
        }
    }
}

#[cfg(not(windows))]
mod os {
    use super::*;
    pub const NAME: (&str, &str) = ("lib", ".so");
    extern "C" {
        fn dlopen(path: *const c_char, flags: i32) -> *mut c_void;
        fn dlsym(lib: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    pub fn utf8() {}
    pub fn symbol(path: &Path, name: &CString) -> *mut c_void {
        let path = CString::new(path.to_str().unwrap()).unwrap();
        // SAFETY: both strings end with a zero; the library is never unloaded.
        unsafe {
            let lib = dlopen(path.as_ptr(), 2);
            if lib.is_null() {
                return lib;
            }
            dlsym(lib, name.as_ptr())
        }
    }
}

struct Case {
    track: String,
    effect: String,
    name: String,
    params: Vec<f64>,
}

fn cases(dir: &Path) -> Vec<Case> {
    let text = fs::read_to_string(dir.join("cases.txt")).expect("cases.txt");
    text.lines()
        .map(|line| {
            let f: Vec<&str> = line.split('\t').collect();
            Case {
                track: f[0].into(),
                effect: f[1].into(),
                name: f[2].into(),
                params: f[3].split(' ').map(|v| v.parse().unwrap()).collect(),
            }
        })
        .collect()
}

fn load(dir: &Path, folder: &str, effect: &str) -> Option<Process> {
    let path = dir
        .join(folder)
        .join(format!("{}{effect}_ffi{}", os::NAME.0, os::NAME.1));
    if !path.exists() {
        return None;
    }
    let name = CString::new(format!("onmk_{effect}_process")).unwrap();
    let f = os::symbol(&path, &name);
    assert!(!f.is_null(), "cannot load {}", path.display());
    // SAFETY: every effect exports this function with this signature.
    Some(unsafe { std::mem::transmute::<*mut c_void, Process>(f) })
}

fn call(f: Process, input: &[u8], out: &mut [u8], params: &[f64]) -> f64 {
    assert!(input.len() == W * H * 4 && out.len() == input.len());
    let stride = (W * 4) as i32;
    let t = Instant::now();
    // SAFETY: both buffers hold H rows of `stride` bytes.
    let code = unsafe {
        f(
            input.as_ptr(),
            stride,
            out.as_mut_ptr(),
            stride,
            W as i32,
            H as i32,
            0,
            params.as_ptr(),
            params.len(),
        )
    };
    let ms = t.elapsed().as_secs_f64() * 1e3;
    assert_eq!(code, 0, "error code of the effect");
    ms
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    (v[(n - 1) / 2] + v[n / 2]) / 2.0
}

/// One effect: prints its result lines.
fn child(dir: &Path, track: &str, quick: bool) {
    let photo = fs::read(dir.join("photo.bgra")).expect("photo.bgra");
    let mut out = vec![0u8; photo.len()];
    let list: Vec<Case> = cases(dir)
        .into_iter()
        .filter(|c| c.track == track)
        .collect();
    let effect = &list[0].effect;
    let shipped: Vec<(&str, Process)> = ["old", "new"]
        .into_iter()
        .filter_map(|d| Some((d, load(dir, d, effect)?)))
        .collect();
    let probes: Vec<(&str, Process)> = ["old_probe", "new_probe"]
        .into_iter()
        .filter_map(|d| Some((d, load(dir, d, effect)?)))
        .collect();
    let budget = Duration::from_millis(if quick { 1 } else { 700 });
    let (least, most) = if quick { (1, 1) } else { (4, 15) };
    // All GPU work first: 36 looks at the switch only once per process.
    let mut images: Vec<Vec<(&str, Vec<u8>)>> = Vec::new();
    for c in &list {
        let mut kept = Vec::new();
        let mut first = Vec::new();
        for (what, f) in &shipped {
            first.push(call(*f, &photo, &mut out, &c.params));
            kept.push((*what, out.clone()));
        }
        times(
            c,
            &shipped,
            &first,
            "",
            &photo,
            &mut out,
            (budget, least, most),
        );
        for (what, f) in &probes {
            // The second job: the first one builds the pipelines.
            let file = std::env::temp_dir().join(format!("gpubench_{}.txt", std::process::id()));
            call(*f, &photo, &mut out, &c.params);
            std::env::set_var(PROBE, &file);
            call(*f, &photo, &mut out, &c.params);
            std::env::remove_var(PROBE);
            for line in fs::read_to_string(&file).unwrap_or_default().lines() {
                println!(
                    "{}\t{track}\t{}\t{what}\t{}",
                    line.split('\t').next().unwrap(),
                    c.name,
                    line.split_once('\t').map_or("", |l| l.1)
                );
            }
            let _ = fs::remove_file(&file);
            kept.push((*what, out.clone()));
        }
        images.push(kept);
        let _ = std::io::stdout().flush();
    }
    std::env::set_var(NO_GPU, "1");
    for (c, kept) in list.iter().zip(&mut images) {
        let mut first = Vec::new();
        for (what, f) in &shipped {
            first.push(call(*f, &photo, &mut out, &c.params));
            kept.push((
                if *what == "old" { "old_cpu" } else { "new_cpu" },
                out.clone(),
            ));
        }
        times(
            c,
            &shipped,
            &first,
            "_cpu",
            &photo,
            &mut out,
            (budget / 2, least.min(3), 7),
        );
        for (a, b) in [
            ("old", "new"),
            ("old", "old_probe"),
            ("new", "new_probe"),
            ("old_probe", "new_probe"),
            ("old", "old_cpu"),
            ("new", "new_cpu"),
        ] {
            let get = |n: &str| kept.iter().find(|k| k.0 == n).map(|k| &k.1);
            if let (Some(p), Some(q)) = (get(a), get(b)) {
                let (mut count, mut max) = (0usize, 0u8);
                for (x, y) in p.iter().zip(q) {
                    count += usize::from(x != y);
                    max = max.max(x.abs_diff(*y));
                }
                println!("diff\t{track}\t{}\t{a}:{b}\t{count}\t{max}", c.name);
            }
        }
        kept.clear();
        let _ = std::io::stdout().flush();
    }
}

/// Calls the builds alternately and prints a `time` line for each.
fn times(
    c: &Case,
    libs: &[(&str, Process)],
    first: &[f64],
    suffix: &str,
    photo: &[u8],
    out: &mut [u8],
    (budget, least, most): (Duration, usize, usize),
) {
    let mut all = vec![Vec::new(); libs.len()];
    let began = Instant::now();
    for round in 0..most {
        if round >= least && began.elapsed() > budget * libs.len() as u32 {
            break;
        }
        for (v, (_, f)) in all.iter_mut().zip(libs) {
            v.push(call(*f, photo, out, &c.params));
        }
    }
    for ((v, (what, _)), first) in all.iter_mut().zip(libs).zip(first) {
        let mid = median(v);
        println!(
            "time\t{}\t{}\t{what}{suffix}\t{mid:.3}\t{:.3}\t{first:.3}",
            c.track, c.name, v[0]
        );
    }
}

fn main() {
    os::utf8();
    let exe = std::env::current_exe().expect("own path");
    let args: Vec<String> = std::env::args().skip(1).collect();
    let quick = args.iter().any(|a| a == "--quick");
    let value = |flag: &str| {
        let i = args.iter().position(|a| a == flag)?;
        args.get(i + 1).cloned()
    };
    let dir = value("--dir").map_or(exe.parent().unwrap().to_path_buf(), PathBuf::from);
    if let Some(track) = value("--child") {
        return child(&dir, &track, quick);
    }
    let mut tracks: Vec<String> = cases(&dir).into_iter().map(|c| c.track).collect();
    tracks.dedup();
    if let Some(only) = value("--only") {
        tracks.retain(|t| only.split(',').any(|o| t.starts_with(o)));
    }
    let path = dir.join("results.txt");
    let mut results =
        fs::File::create(&path).expect("cannot write results.txt (unzip the folder first)");
    println!("エフェクトのGPUの速さを測ります。10分ほどかかります。");
    println!("その間はYMM4やゲームを閉じて、パソコンをそのままにしておいてください。\n");
    let cores = std::thread::available_parallelism().map_or(0, |n| n.get());
    let cpu = std::env::var("PROCESSOR_IDENTIFIER").unwrap_or_default();
    writeln!(
        results,
        "machine\t{}\t{cores} threads\t{cpu}",
        std::env::consts::OS
    )
    .unwrap();
    let mut failed = 0;
    for (i, track) in tracks.iter().enumerate() {
        print!("[{}/{}] {track} ... ", i + 1, tracks.len());
        let _ = std::io::stdout().flush();
        let mut cmd = Command::new(&exe);
        cmd.arg("--child").arg(track).arg("--dir").arg(&dir);
        if quick {
            cmd.arg("--quick");
        }
        // 36 uses the GPU only when asked to.
        cmd.env("ONMK_COOLBLUR_GPU", "1")
            .env_remove(NO_GPU)
            .env_remove(PROBE);
        // Straight to files: a pipe nobody empties would block the child.
        let part = dir.join("part.txt");
        let errors = dir.join("part_errors.txt");
        cmd.stdout(Stdio::from(fs::File::create(&part).unwrap()));
        cmd.stderr(Stdio::from(fs::File::create(&errors).unwrap()));
        let t = Instant::now();
        let mut state = "起動できませんでした".to_string();
        if let Ok(mut running) = cmd.spawn() {
            state = loop {
                match running.try_wait() {
                    Ok(Some(code)) if code.success() => break "ok".into(),
                    Ok(Some(code)) => break format!("途中で終了 ({code})"),
                    _ if t.elapsed() > LIMIT => {
                        let _ = running.kill();
                        let _ = running.wait();
                        break "時間切れ".into();
                    }
                    _ => std::thread::sleep(Duration::from_millis(50)),
                }
            };
        }
        let text = fs::read(&part).unwrap_or_default();
        results.write_all(&text).unwrap();
        writeln!(
            results,
            "state\t{track}\t{state}\t{:.0} s",
            t.elapsed().as_secs_f64()
        )
        .unwrap();
        if state != "ok" {
            failed += 1;
            let why = fs::read(&errors).unwrap_or_default();
            for line in String::from_utf8_lossy(&why).lines().take(20) {
                writeln!(results, "error\t{track}\t{line}").unwrap();
            }
        }
        let _ = fs::remove_file(&part);
        let _ = fs::remove_file(&errors);
        println!("{state} ({:.0}秒)", t.elapsed().as_secs_f64());
    }
    println!("\n終わりました（失敗 {failed} 本）。");
    println!("このファイルを Claude に渡してください: {}", path.display());
    if !args.iter().any(|a| a == "--no-wait") {
        println!("\nEnter キーで閉じます。");
        let _ = std::io::stdin().read_line(&mut String::new());
    }
}
