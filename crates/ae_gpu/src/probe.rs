//! Times of the passes of a job, for `tools/gpubench` (feature `probe`).
//! Every job appends lines to the file named by `ONMK_GPU_PROBE`:
//! `job <pixels> <ms> <adapter>`, `cpu <what> <ms>` and
//! `pass <file:line> <calls> <ms on the GPU>`.

use std::cell::RefCell;
use std::fmt::Write as _;
use std::io::Write as _;
use std::panic::Location;
use std::time::Instant;

use crate::{wgpu, Gpu};

const PASSES: u32 = 2000;

pub struct Probe {
    adapter: String,
    /// Two time stamps per pass; `None` where the adapter has none.
    set: Option<wgpu::QuerySet>,
    period: f32,
    began: Instant,
    places: RefCell<Vec<&'static Location<'static>>>,
    spans: RefCell<Vec<(&'static str, f64)>>,
}

/// Adds its lifetime to the job's report.
pub struct Span<'a>(&'a Probe, &'static str, Instant);

impl Drop for Span<'_> {
    fn drop(&mut self) {
        let ms = self.2.elapsed().as_secs_f64() * 1e3;
        self.0.spans.borrow_mut().push((self.1, ms));
    }
}

impl Probe {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, info: &wgpu::AdapterInfo) -> Self {
        let stamps = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        Probe {
            adapter: format!("{} / {} {}", info.name, info.driver, info.driver_info),
            set: stamps.then(|| {
                device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: None,
                    ty: wgpu::QueryType::Timestamp,
                    count: PASSES * 2,
                })
            }),
            period: queue.get_timestamp_period(),
            began: Instant::now(),
            places: RefCell::default(),
            spans: RefCell::default(),
        }
    }

    pub fn start(&mut self) {
        self.began = Instant::now();
        self.places.borrow_mut().clear();
        self.spans.borrow_mut().clear();
    }

    pub fn span(&self, what: &'static str) -> Span<'_> {
        Span(self, what, Instant::now())
    }

    /// The stamps of the next pass, filed under the caller's line.
    #[track_caller]
    pub fn pass(&self, _source: &str) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let mut places = self.places.borrow_mut();
        let i = places.len() as u32;
        let set = self.set.as_ref().filter(|_| i < PASSES)?;
        places.push(Location::caller());
        Some(wgpu::ComputePassTimestampWrites {
            query_set: set,
            beginning_of_pass_write_index: Some(i * 2),
            end_of_pass_write_index: Some(i * 2 + 1),
        })
    }
}

impl Gpu {
    pub(crate) fn report_probe(&mut self, pixels: usize) {
        let ms = self.probe.began.elapsed().as_secs_f64() * 1e3;
        let Some(path) = std::env::var_os("ONMK_GPU_PROBE") else {
            return;
        };
        let mut text = format!("job\t{pixels}\t{ms:.3}\t{}\n", self.probe.adapter);
        for (what, ms) in self.probe.spans.take() {
            let _ = writeln!(text, "cpu\t{what}\t{ms:.3}");
        }
        let places = self.probe.places.take();
        if let (Some(set), false) = (self.probe.set.clone(), places.is_empty()) {
            let n = places.len() as u32 * 2;
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: u64::from(n) * 8,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let mut enc = self.encoder();
            enc.resolve_query_set(&set, 0..n, &buffer, 0);
            if let Some(stamps) = self.finish_and_read::<u64>(enc, &buffer, n as usize) {
                let mut sums: Vec<(String, u32, f64)> = Vec::new();
                for (place, t) in places.iter().zip(stamps.chunks_exact(2)) {
                    let file = place.file().rsplit(['/', '\\']).next().unwrap_or("");
                    let name = format!("{file}:{}", place.line());
                    let ms = t[1].saturating_sub(t[0]) as f64 * self.probe.period as f64 / 1e6;
                    match sums.iter_mut().find(|s| s.0 == name) {
                        Some(s) => (s.1, s.2) = (s.1 + 1, s.2 + ms),
                        None => sums.push((name, 1, ms)),
                    }
                }
                for (name, calls, ms) in sums {
                    let _ = writeln!(text, "pass\t{name}\t{calls}\t{ms:.4}");
                }
            }
        }
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        {
            let _ = f.write_all(text.as_bytes());
        }
    }
}
