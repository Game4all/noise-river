//! The pipeline every export goes through: frames are copied into a [`ReadbackRing`], and the
//! ones that came through go on to a [worker thread](super::worker) that makes the file.

use std::{path::PathBuf, sync::mpsc::TryRecvError};

use super::{
    ExportFrame, TRAIL_TEXEL_BYTES,
    readback::{ReadbackRing, Wait},
    worker::{RawFrame, WorkerEvent, WorkerHandle, WorkerProgress},
};

/// A fixed number of frames on their way to a file. Dropping it before they were all passed on
/// cancels it.
pub struct CaptureJob {
    /// Drives the readback when there is no frame at hand.
    device: wgpu::Device,
    /// Size of the trail texture.
    size: [u32; 2],
    /// Total count of frames the job is made of.
    total: u32,
    ring: ReadbackRing,
    worker: WorkerHandle,
    /// Count of frames copied into the ring so far.
    captured: u32,
    /// Count of frames passed on to the worker thread so far.
    sent: u32,
    progress: WorkerProgress,
}

impl CaptureJob {
    /// A job of `total` frames the size of `frame`, with up to `slots` of them in the readback at
    /// once. `worker` must expect the same number of frames.
    pub fn start(frame: &ExportFrame, total: u32, slots: usize, worker: WorkerHandle) -> Self {
        Self {
            device: frame.device.clone(),
            size: frame.size,
            total,
            ring: ReadbackRing::new(frame.device, frame.size, TRAIL_TEXEL_BYTES, slots),
            worker,
            captured: 0,
            sent: 0,
            progress: WorkerProgress::default(),
        }
    }

    /// Copies this frame off the GPU, and passes on the ones that came through.
    pub fn capture(&mut self, frame: &ExportFrame) -> Result<(), String> {
        if frame.size != self.size {
            return Err("the image size changed during the render".to_owned());
        }
        if self.ring.is_full() {
            // waits for the oldest copy: this is what holds a render back when the CPU can't keep up
            self.pump(Wait::ForOldest)?;
        }
        self.ring
            .push(frame.device, frame.queue, frame.texture, self.captured);
        self.captured += 1;
        self.pump(Wait::Never)
    }

    /// Passes the frames that came through on to the worker, and tells it when that was the last.
    pub fn pump(&mut self, wait: Wait) -> Result<(), String> {
        let Some(frames) = &self.worker.frames else {
            return Ok(());
        };
        let layout = self.ring.layout();
        let recycled = &self.worker.recycled;
        let sent = &mut self.sent;

        self.ring.take_ready(&self.device, wait, |index, mapped| {
            let mut texels = recycled.try_recv().unwrap_or_default();
            layout.unpad_rows(mapped, &mut texels);
            // blocks while the worker has a full queue
            frames
                .send(RawFrame { index, texels })
                .map_err(|_| "the worker stopped".to_owned())?;
            *sent += 1;
            Ok(())
        })?;

        if self.sent == self.total {
            self.worker.frames = None;
        }
        Ok(())
    }

    /// Takes in what the worker has to say. Gives how the job ended once it did.
    pub fn poll_events(&mut self) -> Option<Result<PathBuf, String>> {
        let mut done = None;
        loop {
            match self.worker.events.try_recv() {
                Ok(WorkerEvent::Progress(progress)) => self.progress = progress,
                Ok(WorkerEvent::Done(result)) => done = Some(result),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    done.get_or_insert(Err("the worker thread died".to_owned()));
                    break;
                }
            }
        }
        done
    }

    /// What the worker said when it stopped, if it did.
    pub fn last_words(&self) -> Option<String> {
        self.worker.events.try_iter().find_map(|event| match event {
            WorkerEvent::Done(Err(reason)) => Some(reason),
            _ => None,
        })
    }

    pub fn size(&self) -> [u32; 2] {
        self.size
    }

    pub fn captured(&self) -> u32 {
        self.captured
    }

    pub fn sent(&self) -> u32 {
        self.sent
    }

    /// Count of frames in the readback right now.
    pub fn in_flight(&self) -> usize {
        self.ring.in_flight()
    }

    /// The worker's progress, as of the last [`CaptureJob::poll_events`].
    pub fn progress(&self) -> WorkerProgress {
        self.progress
    }
}
