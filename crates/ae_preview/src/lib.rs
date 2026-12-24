//! Native preview helpers: run an effect's host-independent render function on
//! PNG files in a fraction of a second, with no After Effects and no emulator.
//!
//! This is level 2 of the check loop in `docs/plans/fast-loop.ja.md`. A preview
//! binary (one per effect, e.g. `ae_minimal_preview`) reads PNGs with
//! [`read_png`], calls the same `effect::render` the plug-in calls, and writes
//! the result with [`write_png`] and a [`contact_sheet`]. The options every
//! preview has (inputs, `--set`, `--repeat`, `--downsample`, sheets) and
//! their handling are in [`Common`]; a binary flattens it into its own
//! arguments and adds only its output directory and extras.
//!
//! Conventions match the AE boundary (`docs/alpha-contract.md`): pixels are
//! **straight** (not premultiplied) RGBA, normalized to 0..1; PNG is straight
//! alpha too, so nothing is multiplied or divided here. No colour management is
//! applied, like aexlo's PNG input and output.

use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};

pub use ae_plugin_kit::geometry::Downsample;
pub use ae_plugin_kit::image::Image;
pub use ae_plugin_kit::pixels::Rgba;

/// A straight, normalized RGBA image, row-major: the kit's [`Image`], so a
/// PNG read here goes into `effect::render` and back out without a copy.
pub type Frame = Image;

/// Read a PNG (gray, gray+alpha, RGB, RGB+alpha or palette; 8 or 16 bit).
pub fn read_png(path: &Path) -> Result<Frame> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut decoder = png::Decoder::new(BufReader::new(file));
    // Expand palette / low bit depth / tRNS so every file is gray/RGB(+alpha) at 8 or 16 bit.
    decoder.set_transformations(png::Transformations::EXPAND);
    let mut reader = decoder
        .read_info()
        .with_context(|| format!("read PNG header {}", path.display()))?;
    let mut buffer = vec![0; reader.output_buffer_size()];
    let info = reader
        .next_frame(&mut buffer)
        .with_context(|| format!("decode PNG {}", path.display()))?;
    let (width, height) = (info.width as usize, info.height as usize);
    let channels = match info.color_type {
        png::ColorType::Grayscale => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        png::ColorType::Indexed => bail!("{}: palette PNG was not expanded", path.display()),
    };
    let sample_bytes = match info.bit_depth {
        png::BitDepth::Eight => 1,
        png::BitDepth::Sixteen => 2,
        other => bail!("{}: unsupported bit depth {other:?}", path.display()),
    };
    let max = if sample_bytes == 1 { 255.0 } else { 65535.0 };
    let sample = |px: &[u8], i: usize| -> f32 {
        if sample_bytes == 1 {
            px[i] as f32 / max
        } else {
            u16::from_be_bytes([px[i * 2], px[i * 2 + 1]]) as f32 / max
        }
    };
    let stride = channels * sample_bytes;
    let data = &buffer[..info.buffer_size()];
    if data.len() < width * height * stride {
        bail!("{}: truncated image data", path.display());
    }
    let pixels = data
        .chunks_exact(stride)
        .take(width * height)
        .map(|px| {
            let c = |i| sample(px, i);
            match channels {
                1 => [c(0), c(0), c(0), 1.0],
                2 => [c(0), c(0), c(0), c(1)],
                3 => [c(0), c(1), c(2), 1.0],
                _ => [c(0), c(1), c(2), c(3)],
            }
        })
        .collect();
    Ok(Frame::new(width, height, pixels))
}

/// Write an 8-bit RGBA PNG (straight alpha). Values are clamped to 0..1 and
/// rounded; NaN becomes 0.
pub fn write_png(path: &Path, frame: &Frame) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
    }
    let file = File::create(path).with_context(|| format!("create {}", path.display()))?;
    let mut encoder = png::Encoder::new(
        BufWriter::new(file),
        u32::try_from(frame.width)?,
        u32::try_from(frame.height)?,
    );
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header()?;
    let bytes: Vec<u8> = frame.pixels.iter().flat_map(|p| p.map(to_u8)).collect();
    writer.write_image_data(&bytes)?;
    writer.finish()?;
    Ok(())
}

fn to_u8(v: f32) -> u8 {
    if v.is_nan() {
        0
    } else {
        (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
    }
}

/// Frames side by side, each scaled to `thumb_width` (area average, composited
/// over mid-gray). **For looking at only** - the frames you write with
/// [`write_png`] stay at full size.
pub fn contact_sheet(frames: &[&Frame], thumb_width: usize) -> Frame {
    const GAP: usize = 8;
    const BACKGROUND: Rgba = [0.16, 0.16, 0.16, 1.0];
    let thumbs: Vec<Frame> = frames.iter().map(|f| thumbnail(f, thumb_width)).collect();
    let height = thumbs.iter().map(|t| t.height).max().unwrap_or(0);
    let width =
        thumbs.iter().map(|t| t.width).sum::<usize>() + GAP * thumbs.len().saturating_sub(1);
    let mut pixels = vec![BACKGROUND; width * height];
    let mut left = 0;
    for thumb in &thumbs {
        for y in 0..thumb.height {
            let row = &mut pixels[y * width + left..y * width + left + thumb.width];
            row.copy_from_slice(&thumb.pixels[y * thumb.width..(y + 1) * thumb.width]);
        }
        left += thumb.width + GAP;
    }
    Frame::new(width, height, pixels)
}

fn thumbnail(frame: &Frame, target_width: usize) -> Frame {
    if frame.width <= target_width || frame.width == 0 || frame.height == 0 || target_width == 0 {
        return over_gray(frame);
    }
    let target_height = ((frame.height * target_width + frame.width / 2) / frame.width).max(1);
    let gray = over_gray(frame);
    let mut pixels = Vec::with_capacity(target_width * target_height);
    for ty in 0..target_height {
        let y0 = ty * frame.height / target_height;
        let y1 = ((ty + 1) * frame.height / target_height).max(y0 + 1);
        for tx in 0..target_width {
            let x0 = tx * frame.width / target_width;
            let x1 = ((tx + 1) * frame.width / target_width).max(x0 + 1);
            let mut sum = [0.0f32; 3];
            for y in y0..y1 {
                for x in x0..x1 {
                    let p = gray.pixels[y * frame.width + x];
                    for c in 0..3 {
                        sum[c] += p[c];
                    }
                }
            }
            let n = ((y1 - y0) * (x1 - x0)) as f32;
            pixels.push([sum[0] / n, sum[1] / n, sum[2] / n, 1.0]);
        }
    }
    Frame::new(target_width, target_height, pixels)
}

fn over_gray(frame: &Frame) -> Frame {
    let pixels = frame
        .pixels
        .iter()
        .map(|p| {
            let a = p[3].clamp(0.0, 1.0);
            let bg = 0.16;
            [
                p[0] * a + bg * (1.0 - a),
                p[1] * a + bg * (1.0 - a),
                p[2] * a + bg * (1.0 - a),
                1.0,
            ]
        })
        .collect();
    Frame::new(frame.width, frame.height, pixels)
}

/// The command-line options every preview binary shares. Put it in the
/// binary's own `clap::Parser` struct with `#[command(flatten)]`, next to the
/// effect's output directory and extra options.
#[derive(clap::Args, Debug, Clone)]
pub struct Common {
    /// PNG files (default: every testdata/*.png)
    pub inputs: Vec<PathBuf>,
    /// Parameter as "Name=Value" (the plug-in's names). Repeatable.
    #[arg(long = "set", value_name = "NAME=VALUE")]
    pub set: Vec<String>,
    /// Width of each tile in the contact sheet (the written PNGs stay full size)
    #[arg(long, default_value_t = 640)]
    pub sheet_width: usize,
    /// Do not write contact sheets
    #[arg(long)]
    pub no_sheet: bool,
    /// Render N times and report the median render time
    #[arg(long, default_value_t = 1)]
    pub repeat: usize,
    /// Render at 1/N resolution like AE's preview (box-averaged input; the
    /// effect sees the host downsampling from `Common::ratio`)
    #[arg(long, default_value_t = 1)]
    pub downsample: usize,
}

impl Common {
    /// The PNGs given, or every `testdata/*.png` (sorted) when none was.
    pub fn inputs(&self) -> Result<Vec<PathBuf>> {
        if !self.inputs.is_empty() {
            return Ok(self.inputs.clone());
        }
        let mut found: Vec<PathBuf> = std::fs::read_dir("testdata")
            .context("no PNG given and testdata/ not found (run from the repository root)")?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("png")))
            .collect();
        found.sort();
        if found.is_empty() {
            bail!("no PNG given and testdata/ has no .png files");
        }
        Ok(found)
    }

    /// The `--downsample` factor, at least 1.
    pub fn factor(&self) -> usize {
        self.downsample.max(1)
    }

    /// The host downsampling an effect sees at `--downsample N` (1/N on both
    /// axes).
    pub fn ratio(&self) -> Downsample {
        Downsample::uniform(1.0 / self.factor() as f64)
    }

    /// Read a PNG and box-average it to `--downsample`, like the host does.
    pub fn load(&self, path: &Path) -> Result<Frame> {
        Ok(read_png(path)?.downsampled(self.factor()))
    }

    /// Run `render` `--repeat` times (at least once); the last result and the
    /// median time.
    pub fn timed<T>(&self, mut render: impl FnMut() -> T) -> (T, Duration) {
        let mut times = Vec::new();
        let mut result = None;
        for _ in 0..self.repeat.max(1) {
            let t = Instant::now();
            result = Some(render());
            times.push(t.elapsed());
        }
        (result.expect("at least one render"), median(times))
    }

    /// Write `output` as `DIR/NAME-out.png` and, unless `--no-sheet`, the
    /// contact sheet of `frames` as `DIR/sheet-NAME.png`.
    pub fn save(&self, dir: &Path, name: &str, output: &Frame, frames: &[&Frame]) -> Result<()> {
        write_png(&dir.join(format!("{name}-out.png")), output)?;
        self.save_sheet(dir, &format!("sheet-{name}"), frames)
    }

    /// Unless `--no-sheet`, the contact sheet of `frames` as `DIR/FILE.png`.
    pub fn save_sheet(&self, dir: &Path, file: &str, frames: &[&Frame]) -> Result<()> {
        if self.no_sheet {
            return Ok(());
        }
        write_png(
            &dir.join(format!("{file}.png")),
            &contact_sheet(frames, self.sheet_width),
        )
    }
}

/// The middle value (the upper one for an even count). Panics when empty.
pub fn median(mut times: Vec<Duration>) -> Duration {
    times.sort();
    times[times.len() / 2]
}

/// The file name without extension, for naming outputs.
pub fn stem(path: &Path) -> String {
    path.file_stem()
        .map_or_else(|| "image".into(), |s| s.to_string_lossy().into_owned())
}

/// `Name=Value` assignments from the command line (`--set "Blur Radius=16"`).
///
/// Names match case-insensitively. Take the ones the effect knows, then call
/// [`Assignments::finish`] so a typo (`--set "Blur Radus=16"`) is an error
/// instead of being silently ignored.
#[derive(Debug, Default)]
pub struct Assignments(Vec<(String, String)>);

impl Assignments {
    pub fn parse<S: AsRef<str>>(items: &[S]) -> Result<Self> {
        let mut out = Vec::new();
        for item in items {
            let item = item.as_ref();
            let (name, value) = item
                .split_once('=')
                .ok_or_else(|| anyhow!("expected Name=Value, got {item:?}"))?;
            if name.trim().is_empty() || value.trim().is_empty() {
                bail!("expected Name=Value, got {item:?}");
            }
            out.push((name.trim().to_owned(), value.trim().to_owned()));
        }
        Ok(Self(out))
    }

    fn take(&mut self, name: &str) -> Option<String> {
        let at = self
            .0
            .iter()
            .rposition(|(n, _)| n.eq_ignore_ascii_case(name))?;
        let value = self.0[at].1.clone();
        self.0.retain(|(n, _)| !n.eq_ignore_ascii_case(name));
        Some(value)
    }

    /// The raw text, or `None` when not given.
    pub fn take_text(&mut self, name: &str) -> Option<String> {
        self.take(name)
    }

    /// A finite number, or `None` when not given.
    pub fn take_f64(&mut self, name: &str) -> Result<Option<f64>> {
        self.take(name)
            .map(|v| {
                v.parse::<f64>()
                    .ok()
                    .filter(|n| n.is_finite())
                    .ok_or_else(|| anyhow!("{name}: {v:?} is not a number"))
            })
            .transpose()
    }

    /// A popup choice as its **1-based** AE value: a label (case-insensitive)
    /// or the number itself. `None` when not given.
    pub fn take_choice(&mut self, name: &str, labels: &[&str]) -> Result<Option<i32>> {
        self.take(name)
            .map(|v| {
                if let Some(i) = labels.iter().position(|l| l.eq_ignore_ascii_case(&v)) {
                    return Ok(i as i32 + 1);
                }
                match v.parse::<i32>() {
                    Ok(n) if (1..=labels.len() as i32).contains(&n) => Ok(n),
                    _ => Err(anyhow!(
                        "{name}: {v:?} is not one of {labels:?} (or 1..={})",
                        labels.len()
                    )),
                }
            })
            .transpose()
    }

    /// Error if any assignment was not taken.
    pub fn finish(self) -> Result<()> {
        if self.0.is_empty() {
            Ok(())
        } else {
            let names: Vec<&str> = self.0.iter().map(|(n, _)| n.as_str()).collect();
            bail!("unknown parameter(s): {}", names.join(", "))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("ae_preview_{}_{name}", std::process::id()))
    }

    #[test]
    fn png_round_trip_keeps_straight_alpha() {
        let frame = Frame::new(
            2,
            2,
            vec![
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 0.5],
                [0.25, 0.5, 0.75, 0.0],
                [1.0, 1.0, 1.0, 0.25],
            ],
        );
        let path = temp("rt.png");
        write_png(&path, &frame).unwrap();
        let back = read_png(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!((back.width, back.height), (2, 2));
        for (a, b) in frame.pixels.iter().zip(&back.pixels) {
            for c in 0..4 {
                assert!((a[c] - b[c]).abs() <= 0.5 / 255.0 + 1e-6, "{a:?} vs {b:?}");
            }
        }
        // RGB under zero alpha must not be changed (no premultiplication).
        assert_eq!(
            back.pixels[2][..3],
            [64.0 / 255.0, 128.0 / 255.0, 191.0 / 255.0]
        );
    }

    #[test]
    fn writing_clamps_and_survives_non_finite() {
        let frame = Frame::new(1, 1, vec![[2.0, -1.0, f32::NAN, 1.0]]);
        let path = temp("clamp.png");
        write_png(&path, &frame).unwrap();
        let back = read_png(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(back.pixels[0], [1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn sixteen_bit_gray_alpha_is_read() {
        let path = temp("g16.png");
        {
            let mut enc = png::Encoder::new(BufWriter::new(File::create(&path).unwrap()), 1, 1);
            enc.set_color(png::ColorType::GrayscaleAlpha);
            enc.set_depth(png::BitDepth::Sixteen);
            let mut w = enc.write_header().unwrap();
            w.write_image_data(&[0x80, 0x00, 0xFF, 0xFF]).unwrap();
        }
        let back = read_png(&path).unwrap();
        std::fs::remove_file(&path).ok();
        let p = back.pixels[0];
        assert!((p[0] - 32768.0 / 65535.0).abs() < 1e-6 && p[0] == p[1] && p[1] == p[2]);
        assert_eq!(p[3], 1.0);
    }

    #[test]
    fn contact_sheet_scales_and_keeps_height_of_the_tallest() {
        let a = Frame::new(40, 20, vec![[1.0, 0.0, 0.0, 1.0]; 800]);
        let b = Frame::new(40, 20, vec![[0.0, 0.0, 1.0, 1.0]; 800]);
        let sheet = contact_sheet(&[&a, &b], 10);
        assert_eq!((sheet.width, sheet.height), (10 + 8 + 10, 5));
        assert_eq!(sheet.pixels[0], [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(sheet.pixels[10 + 8], [0.0, 0.0, 1.0, 1.0]);
    }

    #[test]
    fn common_options_parse_with_defaults_and_flatten() {
        use clap::Parser;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            common: Common,
            #[arg(long, default_value = "out")]
            out: PathBuf,
        }
        let cli = Cli::parse_from(["x", "a.png", "--set", "A=1", "--downsample", "0"]);
        assert_eq!(cli.common.inputs().unwrap(), [PathBuf::from("a.png")]);
        assert_eq!(cli.common.set, ["A=1"]);
        assert_eq!(cli.common.factor(), 1);
        assert_eq!(cli.common.sheet_width, 640);
        assert_eq!(cli.out, PathBuf::from("out"));
        let cli = Cli::parse_from(["x", "--downsample", "4", "--repeat", "3"]);
        assert_eq!(cli.common.ratio(), Downsample::uniform(0.25));
        let mut calls = 0;
        let (last, _) = cli.common.timed(|| {
            calls += 1;
            calls
        });
        assert_eq!((last, calls), (3, 3));
    }

    #[test]
    fn median_and_stem() {
        let ms = Duration::from_millis;
        assert_eq!(median(vec![ms(5), ms(1), ms(3)]), ms(3));
        assert_eq!(median(vec![ms(4), ms(2)]), ms(4));
        assert_eq!(stem(Path::new("dir/test01.png")), "test01");
        assert_eq!(stem(Path::new("")), "image");
    }

    #[test]
    fn assignments_match_names_and_reject_unknown() {
        let mut a = Assignments::parse(&["blur radius=16", "Mode=Invert", "Amount=50"]).unwrap();
        assert_eq!(a.take_f64("Blur Radius").unwrap(), Some(16.0));
        assert_eq!(
            a.take_choice("Mode", &["Invert", "Box Blur"]).unwrap(),
            Some(1)
        );
        assert_eq!(a.take_f64("Missing").unwrap(), None);
        assert!(a.finish().unwrap_err().to_string().contains("Amount"));
    }

    #[test]
    fn assignments_reject_bad_input() {
        assert!(Assignments::parse(&["novalue"]).is_err());
        assert!(Assignments::parse(&["=3"]).is_err());
        let mut a = Assignments::parse(&["Amount=abc", "Mode=9"]).unwrap();
        assert!(a.take_f64("Amount").is_err());
        assert!(a.take_choice("Mode", &["A", "B"]).is_err());
        let mut b = Assignments::parse(&["Mode=2"]).unwrap();
        assert_eq!(b.take_choice("Mode", &["A", "B"]).unwrap(), Some(2));
    }
}
