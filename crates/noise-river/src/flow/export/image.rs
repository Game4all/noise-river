//! Image export that saves the trail image as a PNG file at its own resolution.
//! The exporter uses an async readback to write the file, so the app does not freeze.

use std::{
    fs::File,
    io::BufWriter,
    path::{Path, PathBuf},
};

use egui_material_icons::icons::ICON_IMAGE;

use super::{
    ExportFrame, ExportStatus, ExportUiContext, Exporter,
    capture::CaptureJob,
    readback::Wait,
    timestamped_path,
    worker::{self, FrameSink},
};
use crate::flow::ui::{icon_label, pick_export_path};

#[derive(Default)]
pub struct ImageExporter {
    /// Output directory. Empty means the working directory.
    pub dir: PathBuf,
    /// The file for the next export, used once. Without it the name is made from the time.
    pub path: Option<PathBuf>,
    requested: bool,
    /// The export in progress.
    job: Option<CaptureJob>,
    /// What became of the last export.
    status: ExportStatus,
}

impl ImageExporter {
    fn end(&mut self, result: Result<PathBuf, String>) {
        self.job = None;
        self.status = match result {
            Ok(path) => ExportStatus::Saved(path),
            Err(reason) => ExportStatus::Failed(reason.into()),
        };
    }

    /// Ends the job with what the worker said as it stopped, if it said anything.
    fn fail(&mut self, reason: String) {
        let last_words = self.job.as_ref().and_then(CaptureJob::last_words);
        self.end(Err(last_words.unwrap_or(reason)));
    }
}

impl Exporter for ImageExporter {
    fn id(&self) -> &'static str {
        "image export"
    }

    fn menu_ui(&mut self, ui: &mut egui::Ui, _ctx: &ExportUiContext, _window_open: &mut bool) {
        let saving = self.is_busy();
        if ui
            .add_enabled(
                !saving,
                egui::Button::new(icon_label(ICON_IMAGE, "export as an image")),
            )
            .on_hover_text(
                "Saves the image as a PNG, at the resolution of the image. Asks where to \
                 put it.",
            )
            .clicked()
        {
            ui.close();
            if let Some(path) = pick_export_path("PNG image", "flow-field", "png") {
                self.path = Some(path);
                self.request();
            }
        }
    }

    fn bar_status(&self) -> Option<String> {
        self.get_status_text()
    }

    fn request(&mut self) {
        if !self.is_busy() {
            self.requested = true;
        }
    }

    fn status(&self) -> &ExportStatus {
        &self.status
    }

    /// There is no stopping a save once the worker has the frame, and it is quick.
    fn cancel(&mut self) {
        self.requested = false;
        self.path = None;
        if self.job.as_ref().is_some_and(|job| job.sent() == 0) {
            self.job = None;
            self.status = ExportStatus::Cancelled;
        }
    }

    /// Hands the frame to the worker once it is off the GPU, and takes its result.
    fn poll(&mut self) {
        let Some(job) = &mut self.job else {
            return;
        };
        if let Err(reason) = job.pump(Wait::Never) {
            return self.fail(reason);
        }
        if let Some(result) = job.poll_events() {
            self.end(result);
        }
    }

    /// Starts reading the image back when an export was asked for.
    fn on_frame(&mut self, frame: &ExportFrame) {
        if !std::mem::take(&mut self.requested) || self.is_busy() {
            return; // one at a time
        }
        let path = self
            .path
            .take()
            .unwrap_or_else(|| timestamped_path(&self.dir, "flow-field", "png"));
        let size = frame.size;
        let worker = worker::spawn("flow png writer", 1, move || Ok(PngSink { path, size }));
        let job = self.job.insert(CaptureJob::start(frame, 1, 1, worker));
        self.status = ExportStatus::Running { progress: None };
        if let Err(reason) = job.capture(frame) {
            self.fail(reason);
        }
    }
}

/// Writes the one frame it gets as a PNG.
struct PngSink {
    path: PathBuf,
    size: [u32; 2],
}

impl FrameSink for PngSink {
    fn consume(&mut self, _index: u32, rgba: &[u8]) -> Result<(), String> {
        write_png(&self.path, self.size, rgba)
    }

    fn finish(self) -> Result<PathBuf, String> {
        Ok(self.path)
    }

    /// Nothing to remove: stopping short of one frame means nothing was written.
    fn abort(self) {}
}

pub(in crate::flow) fn write_png(path: &Path, size: [u32; 2], rgba: &[u8]) -> Result<(), String> {
    let fail = |err: &dyn std::fmt::Display| format!("{}: {err}", path.display());

    let file = File::create(path).map_err(|err| fail(&err))?;

    let mut encoder = png::Encoder::new(BufWriter::new(file), size[0], size[1]);
    // opaque image, so no alpha
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    let mut writer = encoder.write_header().map_err(|err| fail(&err))?;

    let rgb: Vec<u8> = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|&[r, g, b, _]| [r, g, b])
        .collect();
    writer.write_image_data(&rgb).map_err(|err| fail(&err))
}
