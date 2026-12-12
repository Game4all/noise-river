//! The worker thread of an export. It takes raw frames read back from the GPU, narrows them to
//! rgba8, and hands them to a [`FrameSink`] that turns them into a file.
//!
//! The main thread only hands frames over. A bounded queue gives it backpressure: if the sink
//! can't keep up, the capture waits instead of piling up frames in RAM.

use std::{
    path::PathBuf,
    sync::mpsc::{self, Receiver, Sender, SyncSender},
    thread::{self, JoinHandle},
};

use super::f16_texels_to_rgba8;

/// Frames that wait for the worker, on top of the one it works on.
pub const WORKER_QUEUE: usize = 3;

/// A frame as the GPU had it: the trail texels, half floats, with the rows unpadded.
pub struct RawFrame {
    /// Counts from 0 in the order the simulation made them.
    pub index: u32,
    pub texels: Vec<u8>,
}

/// How much of its file a sink has made so far.
#[derive(Debug, Clone, Copy, Default)]
pub struct SinkProgress {
    /// Frames that are in the file.
    pub written: u32,
    /// Size of the file so far, in bytes.
    pub bytes: u64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct WorkerProgress {
    /// Frames that were taken in.
    pub consumed: u32,
    /// Frames that are in the file.
    pub written: u32,
    /// Size of the file so far, in bytes.
    pub bytes: u64,
}

pub enum WorkerEvent {
    Progress(WorkerProgress),
    /// The last thing the thread says. `Err` holds what went wrong.
    Done(Result<PathBuf, String>),
}

/// What turns frames into a file, on the worker thread.
pub trait FrameSink {
    /// Takes in a frame as tightly packed rgba8. `index` is the one of its [`RawFrame`].
    fn consume(&mut self, index: u32, rgba: &[u8]) -> Result<(), String>;

    /// What is in the file so far, for sinks that can tell.
    fn progress(&self) -> SinkProgress {
        SinkProgress::default()
    }

    /// Finishes the file once every frame came, and says where it is.
    fn finish(self) -> Result<PathBuf, String>;

    /// Called instead of [`FrameSink::finish`] when the frames stop short. Removes the partial
    /// file, if the sink made one.
    fn abort(self);
}

/// The main thread's end of a worker thread.
pub struct WorkerHandle {
    /// Dropped to say that there are no more frames. Dropped before the last one, it cancels.
    pub frames: Option<SyncSender<RawFrame>>,
    pub events: Receiver<WorkerEvent>,
    /// Buffers that the thread is done with, to be filled again.
    pub recycled: Receiver<Vec<u8>>,
    _thread: JoinHandle<()>,
}

/// Starts a thread that feeds `total_frames` frames to a sink. The sink is made on that thread,
/// so a failure to make it comes back as [`WorkerEvent::Done`] like any other.
pub fn spawn<S: FrameSink>(
    name: &str,
    total_frames: u32,
    make_sink: impl FnOnce() -> Result<S, String> + Send + 'static,
) -> WorkerHandle {
    let (frames_send, frames_receive) = mpsc::sync_channel(WORKER_QUEUE);
    let (events_send, events_receive) = mpsc::channel();
    let (recycled_send, recycled_receive) = mpsc::channel();

    let thread = thread::Builder::new()
        .name(name.to_owned())
        .spawn(move || {
            let result = make_sink().and_then(|sink| {
                run(
                    sink,
                    total_frames,
                    &frames_receive,
                    &events_send,
                    &recycled_send,
                )
            });
            // the receiver is gone when the job was cancelled
            let _ = events_send.send(WorkerEvent::Done(result));
        })
        .expect("the OS has no threads left");

    WorkerHandle {
        frames: Some(frames_send),
        events: events_receive,
        recycled: recycled_receive,
        _thread: thread,
    }
}

fn run(
    mut sink: impl FrameSink,
    total_frames: u32,
    frames: &Receiver<RawFrame>,
    events: &Sender<WorkerEvent>,
    recycled: &Sender<Vec<u8>>,
) -> Result<PathBuf, String> {
    let mut rgba = Vec::new();
    let mut consumed = 0;

    for raw in frames {
        f16_texels_to_rgba8(&raw.texels, &mut rgba);
        let _ = recycled.send(raw.texels);
        sink.consume(raw.index, &rgba)?;

        consumed += 1;
        let SinkProgress { written, bytes } = sink.progress();
        let _ = events.send(WorkerEvent::Progress(WorkerProgress {
            consumed,
            written,
            bytes,
        }));
    }

    if consumed < total_frames {
        sink.abort();
        return Err("cancelled".to_owned());
    }

    sink.finish()
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    /// What a [`Recorder`] was told to do.
    #[derive(Debug, PartialEq)]
    enum Call {
        Consume(u32, Vec<u8>),
        Finish,
        Abort,
    }

    struct Recorder(Sender<Call>);

    impl FrameSink for Recorder {
        fn consume(&mut self, index: u32, rgba: &[u8]) -> Result<(), String> {
            self.0.send(Call::Consume(index, rgba.to_vec())).unwrap();
            Ok(())
        }

        fn finish(self) -> Result<PathBuf, String> {
            self.0.send(Call::Finish).unwrap();
            Ok(PathBuf::from("done"))
        }

        fn abort(self) {
            self.0.send(Call::Abort).unwrap();
        }
    }

    /// One white texel.
    fn white() -> Vec<u8> {
        [half::f16::ONE.to_le_bytes(); 4].concat()
    }

    /// Sends `sent` frames to a worker that expects `total`, and gives what came of it.
    fn drive(total: u32, sent: u32) -> (Result<PathBuf, String>, Vec<Call>, usize) {
        let (calls_send, calls) = mpsc::channel();
        let mut worker = spawn("test worker", total, move || Ok(Recorder(calls_send)));
        let frames = worker.frames.take().unwrap();
        for index in 0..sent {
            frames
                .send(RawFrame {
                    index,
                    texels: white(),
                })
                .unwrap();
        }
        drop(frames);

        let result = loop {
            match worker.events.recv_timeout(Duration::from_secs(10)) {
                Ok(WorkerEvent::Done(result)) => break result,
                Ok(WorkerEvent::Progress(_)) => {}
                Err(err) => panic!("the worker never finished: {err}"),
            }
        };
        (
            result,
            calls.iter().collect(),
            worker.recycled.try_iter().count(),
        )
    }

    #[test]
    fn every_frame_reaches_the_sink_in_order_as_rgba() {
        let (result, calls, recycled) = drive(2, 2);
        assert_eq!(result, Ok(PathBuf::from("done")));
        assert_eq!(
            calls,
            [
                Call::Consume(0, vec![255; 4]),
                Call::Consume(1, vec![255; 4]),
                Call::Finish
            ]
        );
        assert_eq!(recycled, 2);
    }

    #[test]
    fn stopping_short_aborts_the_sink() {
        let (result, calls, _) = drive(3, 1);
        assert_eq!(result, Err("cancelled".to_owned()));
        assert_eq!(calls, [Call::Consume(0, vec![255; 4]), Call::Abort]);
    }

    #[test]
    fn a_sink_that_cant_be_made_says_why() {
        let worker = spawn("test worker", 1, || Err::<Recorder, _>("no".to_owned()));
        let event = worker.events.recv_timeout(Duration::from_secs(10)).unwrap();
        assert!(matches!(event, WorkerEvent::Done(Err(reason)) if reason == "no"));
    }
}
