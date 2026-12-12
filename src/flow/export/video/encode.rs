//! The video's [`FrameSink`]. On the export's worker thread it turns frames into an `.mp4`:
//! rgba8 frames --> YUV, then encodes them using H264, then muxes them into an mp4 file.
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::PathBuf,
};

use muxide::api::{Muxer, MuxerBuilder, VideoCodec};
use openh264::{
    OpenH264API, Timestamp,
    encoder::{
        BitRate, Complexity, Encoder, EncoderConfig, FrameRate, FrameType, IntraFramePeriod,
        MatrixCoefficients, RateControlMode, TransferCharacteristics, VuiConfig,
    },
};

use super::{
    crossfade::{InputRole, input_role},
    settings::{VideoExportSettings, even_size},
    yuv::Yuv420,
};
use crate::flow::export::worker::{self, FrameSink, SinkProgress, WorkerHandle};

/// What the encoder needs to know.
pub struct EncodeJob {
    pub path: PathBuf,
    /// Size of the frames that arrive.
    pub size: [u32; 2],
    pub settings: VideoExportSettings,
}

/// Starts the worker thread that encodes the video.
pub fn spawn(job: EncodeJob) -> WorkerHandle {
    let frames = job.settings.input_frames();
    worker::spawn("flow video encoder", frames, move || H264Sink::new(job))
}

/// H.264 encoder and file, in one. The muxer keeps the encoded frames in memory, and writes the
/// whole file when it finishes.
struct H264Sink {
    path: PathBuf,
    /// Size of the frames that arrive.
    input_size: [u32; 2],
    fps: u32,
    loop_frames: u32,
    crossfade_frames: u32,
    /// The first `crossfade_frames` of the loop, waiting to be blended into its end.
    head: Vec<Yuv420>,
    encoder: Encoder,
    muxer: Muxer<BufWriter<File>>,
    written: u32,
    /// Size of the encoded frames so far.
    bytes: u64,
}

impl H264Sink {
    fn new(job: EncodeJob) -> Result<Self, String> {
        let size = even_size(job.size);
        let settings = &job.settings;
        let fps = settings.fps.hz();

        let config = EncoderConfig::new()
            .bitrate(BitRate::from_bps(settings.bitrate(size)))
            .max_frame_rate(FrameRate::from_hz(fps as f32))
            .rate_control_mode(RateControlMode::Bitrate)
            .skip_frames(false) // frame skipping could break the loop visual perception
            .complexity(Complexity::High)
            .intra_frame_period(IntraFramePeriod::from_num_frames(fps * 2))
            // the images are gamma encoded sRGB, and openh264 makes YUV with the BT.601 matrix
            .vui(
                VuiConfig::bt709()
                    .matrix_coefficients(MatrixCoefficients::Smpte170M)
                    .transfer_characteristics(TransferCharacteristics::Srgb),
            );
        let encoder = Encoder::with_api_config(OpenH264API::from_source(), config)
            .map_err(|err| format!("starting the H.264 encoder: {err}"))?;

        let fail = |err: &dyn std::fmt::Display| format!("{}: {err}", job.path.display());
        let file = File::create(&job.path).map_err(|err| fail(&err))?;
        let muxer = MuxerBuilder::new(BufWriter::new(file))
            .video(VideoCodec::H264, size[0], size[1], f64::from(fps))
            .build()
            .map_err(|err| fail(&err))?;

        let crossfade_frames = settings.crossfade_frames();
        Ok(Self {
            loop_frames: settings.loop_frames(),
            crossfade_frames,
            head: Vec::with_capacity(crossfade_frames as usize),
            input_size: job.size,
            path: job.path,
            fps,
            encoder,
            muxer,
            written: 0,
            bytes: 0,
        })
    }

    fn write(&mut self, frame: &Yuv420) -> Result<(), String> {
        let at = u64::from(self.written) * 1000 / u64::from(self.fps);
        let bitstream = self
            .encoder
            .encode_at(frame, Timestamp::from_millis(at))
            .map_err(|err| format!("encoding frame {}: {err}", self.written))?;

        if bitstream.frame_type() == FrameType::Skip {
            return Err("the encoder skipped a frame".to_owned());
        }

        let is_sync = matches!(bitstream.frame_type(), FrameType::IDR | FrameType::I);
        let mut stream = Vec::new();
        bitstream.write_vec(&mut stream);

        let pts = f64::from(self.written) / f64::from(self.fps);
        self.muxer
            .write_video(pts, &stream, is_sync)
            .map_err(|err| format!("muxing frame {}: {err}", self.written))?;
        self.bytes += stream.len() as u64;
        self.written += 1;
        Ok(())
    }
}

impl FrameSink for H264Sink {
    fn consume(&mut self, index: u32, rgba: &[u8]) -> Result<(), String> {
        let mut frame = Yuv420::from_rgba(rgba, self.input_size);

        match input_role(index, self.loop_frames, self.crossfade_frames) {
            InputRole::Head(_) => {
                self.head.push(frame);
                return Ok(());
            }
            InputRole::Direct => {}
            InputRole::Blend { head: at, weight } => {
                let start = self
                    .head
                    .get(at)
                    .ok_or("the crossfade needs a frame that never came")?;
                frame.blend_toward(start, weight);
            }
        }
        self.write(&frame)
    }

    fn progress(&self) -> SinkProgress {
        SinkProgress {
            written: self.written,
            bytes: self.bytes,
        }
    }

    fn finish(mut self) -> Result<PathBuf, String> {
        // the muxer would make a file with a made up header
        if self.written == 0 {
            return Err("there was no frame to write".to_owned());
        }
        let fail =
            |err: &dyn std::fmt::Display| format!("finishing {}: {err}", self.path.display());
        self.muxer.finish_in_place().map_err(|err| fail(&err))?;
        self.muxer.into_writer().flush().map_err(|err| fail(&err))?;
        Ok(self.path)
    }

    fn abort(self) {
        drop(self.muxer);
        let _ = fs::remove_file(&self.path);
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::flow::export::{
        video::{VideoFps, VideoQuality},
        worker::{RawFrame, WorkerEvent},
    };

    const SIZE: [u32; 2] = [64, 48];

    /// A frame of one gray, as the GPU hands it over: half floats, alpha 1.
    fn gray_texels(gray: f32) -> Vec<u8> {
        let texel = [gray, gray, gray, 1.0].map(|v| half::f16::from_f32(v).to_le_bytes());
        texel.concat().repeat((SIZE[0] * SIZE[1]) as usize)
    }

    fn test_dir() -> PathBuf {
        let dir = std::env::current_exe()
            .unwrap()
            .parent()
            .unwrap()
            .join("flow-test-exports");
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn settings() -> VideoExportSettings {
        VideoExportSettings {
            // 12 frames, 4 of them crossfaded
            loop_seconds: 0.4,
            crossfade_seconds: 4.0 / 30.0,
            fps: VideoFps::Fps30,
            quality: VideoQuality::VeryHigh,
        }
    }

    /// Waits for the encoder thread to say it is done.
    fn finish(handle: &WorkerHandle) -> Result<PathBuf, String> {
        loop {
            match handle.events.recv_timeout(Duration::from_secs(60)) {
                Ok(WorkerEvent::Done(result)) => return result,
                Ok(WorkerEvent::Progress(_)) => {}
                Err(err) => panic!("the encoder never finished: {err}"),
            }
        }
    }

    #[test]
    fn cancelling_removes_the_half_written_file() {
        let path = test_dir().join("cancelled-test.mp4");
        let mut handle = spawn(EncodeJob {
            path: path.clone(),
            size: SIZE,
            settings: settings(),
        });
        let frames = handle.frames.take().unwrap();
        // past the held back frames, so there is a file to remove
        for index in 0..8 {
            frames
                .send(RawFrame {
                    index,
                    texels: gray_texels(0.5),
                })
                .unwrap();
        }
        drop(frames); // short of the 16 frames of the render

        assert_eq!(finish(&handle), Err("cancelled".to_owned()));
        assert!(!path.exists());
    }

    #[test]
    fn used_buffers_are_handed_back() {
        let path = test_dir().join("recycle-test.mp4");
        let mut handle = spawn(EncodeJob {
            path: path.clone(),
            size: SIZE,
            settings: settings(),
        });
        let frames = handle.frames.take().unwrap();
        for index in 0..settings().input_frames() {
            frames
                .send(RawFrame {
                    index,
                    texels: gray_texels(0.5),
                })
                .unwrap();
        }
        drop(frames);
        finish(&handle).unwrap();

        assert_eq!(handle.recycled.try_iter().count(), 16);
        let _ = fs::remove_file(&path);
    }
}
