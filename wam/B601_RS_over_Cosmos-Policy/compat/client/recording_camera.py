"""Required demo overview video in a separate process; never supplies policy images.

This module uses only the standard library in the control process. Camera and
codec calls, buffering, retries and disk writes belong to the child process.
"""
import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time


DEFAULTS = dict(enabled=False, device="", width=1280, height=720, fps=30)


def validate_options(options, forbidden_devices=()):
    if not isinstance(options, dict) or set(options) - set(DEFAULTS):
        raise ValueError("recording_camera accepts enabled, device, width, height and fps")
    cfg = {**DEFAULTS, **options}
    if type(cfg["enabled"]) is not bool or not isinstance(cfg["device"], str):
        raise ValueError("recording_camera requires boolean enabled and string device")
    for key, limit in (("width", 1920), ("height", 1080), ("fps", 30)):
        if type(cfg[key]) is not int or not 1 <= cfg[key] <= limit:
            raise ValueError(f"recording_camera.{key} must be an integer in 1..{limit}")
    if cfg["enabled"]:
        device = Path(cfg["device"]).expanduser()
        if not cfg["device"] or not device.is_absolute():
            raise ValueError("recording_camera.device must be an absolute device path")
        if device.resolve() in {Path(p).expanduser().resolve() for p in forbidden_devices}:
            raise ValueError("Recording-only camera must be different from every policy camera")
    return cfg


def _save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class TimestampResampler:
    """Causal constant-rate video: hold the last real frame between timestamps.

    Source timestamps remain intact; mapping identifies duplicates and the
    presentation clock. A shared origin before the first capture emits marked
    black frames. The last frame is held to the explicit stop time, or for one
    nominal frame interval if no stop time is supplied.
    """

    def __init__(self, fps, emit, *, clock_key="received_monotonic", max_gap_s=10.0, start_time=None):
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video fps must be finite and positive")
        self.fps, self.emit, self.clock_key = fps, emit, clock_key
        self.max_gap_s = max_gap_s
        self.origin = start_time
        self.first_time = self.last_time = None
        self.leading_blank_frames = 0
        self.pending = None
        self.sources = self.frames = self.duplicates = self.used_sources = 0
        self.last_source = None
        self.max_gap = 0.0
        self.finished = False
        self.end_time = None

    def push(self, frame, row):
        if self.finished:
            raise RuntimeError("Video timing is already finalized")
        stamp = float(row[self.clock_key])
        if not math.isfinite(stamp):
            raise ValueError("Video timestamp must be finite")
        if self.last_time is not None:
            gap = stamp - self.last_time
            if gap <= 0:
                raise ValueError("Video timestamps must be strictly increasing")
            if self.max_gap_s is not None and gap > self.max_gap_s:
                raise ValueError(f"Video timestamp gap exceeds {self.max_gap_s:g}s: {gap:g}s")
            self.max_gap = max(self.max_gap, gap)
            self._until(stamp)
        else:
            self.first_time = stamp
            if self.origin is None:
                self.origin = stamp
            elif stamp < self.origin:
                raise ValueError("Source frame precedes the demo origin")
            # Never show a future camera frame before its capture timestamp.
            # A short, explicitly marked black lead-in aligns all three views.
            if self.origin < stamp:
                import numpy as np
                def blank(value):
                    if isinstance(value, dict): return {k: blank(v) for k, v in value.items()}
                    if isinstance(value, (tuple, list)): return type(value)(blank(v) for v in value)
                    return np.zeros_like(value)
                empty = {k: None for k in row}
                self.pending = (blank(frame), empty, -1)
                self._until(stamp)
        self.pending = (frame, dict(row), self.sources)
        self.sources += 1
        self.last_time = stamp

    def _until(self, end):
        # Work in relative time to avoid cumulative drift and large clock origins.
        count = math.ceil((end - self.origin) * self.fps - 1e-6)
        while self.frames < count:
            frame, row, source = self.pending
            duplicate = source == self.last_source
            mapping = dict(index=self.frames, source_index=source,
                           presentation_time_s=self.frames / self.fps,
                           presentation_monotonic=self.origin + self.frames / self.fps,
                           source_monotonic=row[self.clock_key], duplicated=duplicate,
                           missing_source=source == -1)
            self.emit(frame, row, mapping)
            self.frames += 1
            self.leading_blank_frames += int(source == -1)
            self.duplicates += int(duplicate and source >= 0)
            self.used_sources += int(not duplicate and source >= 0)
            self.last_source = source

    def finish(self, end_time=None):
        if not self.finished:
            if self.pending is not None:
                end = self.last_time + 1 / self.fps if end_time is None else float(end_time)
                if not math.isfinite(end) or end < self.origin:
                    raise ValueError("Invalid video end time")
                # A late asynchronous stop may precede a buffered frame. Final
                # canonical video validation trims any already encoded tail.
                self.end_time = end
                self._until(end)
            self.finished = True
        return self.summary()

    def summary(self):
        elapsed = 0.0 if self.last_time is None else self.last_time - self.first_time
        return dict(schema="timestamp_hold_v1", clock=self.clock_key,
                    fps=self.fps, source_frames=self.sources, frames_written=self.frames,
                    duplicated_frames=self.duplicates,
                    skipped_source_frames=self.sources - self.used_sources,
                    first_source_monotonic=self.first_time, last_source_monotonic=self.last_time,
                    presentation_origin_monotonic=self.origin, leading_blank_frames=self.leading_blank_frames,
                    source_span_s=elapsed, duration_s=self.frames / self.fps,
                    source_fps=(self.sources - 1) / elapsed if elapsed > 0 else None,
                    max_source_gap_s=self.max_gap, end_monotonic=self.end_time,
                    final_frame_duration_s=(max(0.,self.end_time-self.last_time) if self.end_time is not None and self.last_time is not None else 1 / self.fps))


def validate_capture_clock(stamp, received, previous):
    """Keep one verified host-monotonic clock; never silently switch clocks."""
    if (not math.isfinite(stamp) or stamp <= 0 or stamp > received + .001
            or received - stamp > 5 or (previous is not None and stamp <= previous)):
        raise RuntimeError("Invalid/non-monotonic V4L2 buffer timestamp; recording stopped")
    return stamp


class NativeMjpegTimeline:
    """Mux every received camera JPEG unchanged, with its original relative PTS."""

    def __init__(self, path, width, height, fps):
        import av
        self.av, self.path, self.fps = av, Path(path), fps
        self.container = av.open(str(path), "w", format="matroska")
        self.stream = self.container.add_stream("mjpeg", rate=fps)
        self.stream.width, self.stream.height = width, height
        self.stream.pix_fmt = "yuvj420p"
        self.time_base = Fraction(1, 1000000)
        self.stream.time_base = self.stream.codec_context.time_base = self.time_base
        self.origin = self.last_time = self.wall_origin = None
        self.pending = None
        self.sources = self.written = 0
        self.closed = False
        self.final_duration = 1 / fps

    def push(self, jpeg, row):
        if self.closed:
            raise RuntimeError("Source video already closed")
        stamp = float(row["frame_monotonic"])
        if not math.isfinite(stamp) or (self.last_time is not None and stamp <= self.last_time):
            raise ValueError("Source timestamps must be finite and increasing")
        if self.origin is None:
            self.origin = stamp
            self.wall_origin = row["frame_wall_estimate"]
            self.stream.metadata.update(clock="v4l2_buffer_monotonic",
                                        origin_monotonic=str(stamp),
                                        origin_wall_estimate=str(self.wall_origin))
        pts = round((stamp - self.origin) * 1000000)
        if self.pending is not None:
            self.pending.duration = pts - self.pending.pts
            if self.pending.duration <= 0:
                raise ValueError("Source timestamps are closer than the time base")
            self.container.mux(self.pending)
            self.written += 1
        packet = self.av.Packet(jpeg)
        packet.stream = self.stream
        packet.time_base = self.time_base
        packet.pts = packet.dts = pts
        packet.is_keyframe = True
        self.pending, self.last_time = packet, stamp
        mapping = dict(source_index=self.sources, source_pts_us=pts,
                       source_jpeg_sha256=hashlib.sha256(jpeg).hexdigest())
        self.sources += 1
        return mapping

    def close(self, end_time=None):
        if not self.closed:
            try:
                if self.pending is not None:
                    duration = 1 / self.fps if end_time is None else end_time - self.last_time
                    if not math.isfinite(duration):
                        raise ValueError("Invalid source video end")
                    duration = max(duration, 1 / self.fps if duration < 0 else 0.)
                    self.final_duration = duration
                    self.pending.duration = round(1000000 * duration)
                    self.container.mux(self.pending)
                    self.written += 1
                    self.pending = None
            finally:
                self.container.close()
                self.closed = True
        return dict(schema="native_mjpeg_vfr_v1", path=self.path.name,
                    clock="v4l2_buffer_monotonic", source_frames=self.sources,
                    frames_written=self.written, first_source_monotonic=self.origin,
                    last_source_monotonic=self.last_time,
                    first_source_wall_estimate=self.wall_origin,
                    container_time_base_s=float(self.stream.time_base),
                    final_frame_duration_s=self.final_duration, jpeg_bytes_preserved=True)


class RecordingCamera:
    """Isolated recorder with nonblocking health checks for required demo capture."""

    def __init__(self, options, output, *, save_video=True, display=None):
        self.options, self.output = dict(options), Path(output)
        self.required = save_video
        self.health = {}
        self._health_buffer = b""
        self._status_read = self._status_write = None
        self.process = None
        self.error = None
        self.started = False
        self.recording_stopped = False
        self.window = dict(start_monotonic=None, deadline_monotonic=None, stop_monotonic=None)
        self.closed = False
        self._result = None
        try:
            self._status_read, self._status_write = os.pipe()
            os.set_blocking(self._status_read, False)
            # Spawn before motor enable. No preexec_fn in a multithreaded parent.
            with (self.output / "overview.log").open("ab", buffering=0) as log:
                self.process = subprocess.Popen(
                    [sys.executable, "-u", str(Path(__file__).resolve()),
                     "--worker", "--options", json.dumps(options), "--output", str(self.output),
                     "--save-video", json.dumps(save_video), "--display", json.dumps(display),
                      "--status-fd", str(self._status_write)],
                    stdin=subprocess.PIPE, stdout=log, stderr=log,
                    env={**os.environ, "OPENCV_VIDEOIO_V4L_SELECT_TIMEOUT": "1",
                         "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
                    start_new_session=True, pass_fds=(self._status_write,),
                )
            os.close(self._status_write); self._status_write = None
            os.set_blocking(self.process.stdin.fileno(), False)
        except Exception as exc:
            self.error = f"Recorder startup: {exc}"
            print(f"Overview recording unavailable: {self.error}", file=sys.stderr, flush=True)

    def check(self, *, waiting=False):
        if not self.required:
            return
        if self._status_read is not None:
            while True:
                try: data = os.read(self._status_read, 8192)
                except BlockingIOError: break
                if not data: break
                self._health_buffer += data
            while b"\n" in self._health_buffer:
                line, self._health_buffer = self._health_buffer.split(b"\n", 1)
                self.health = json.loads(line)
        error = self.error or self.health.get("error")
        if not error and (self.process is None or self.process.poll() is not None):
            error = "Overview recorder exited; see overview.log"
        now = time.monotonic()
        if not waiting and not error:
            if not self.health.get("ready"):
                error = "Overview camera/codec/disk preflight is not ready"
            elif now - self.health.get("heartbeat_monotonic", 0) > 1.:
                error = "Overview recorder heartbeat timed out"
            elif now - self.health.get("last_capture_monotonic", 0) > 1.:
                error = "Overview camera timed out"
            elif self.health.get("recording_queue_drops", 0):
                error = "Overview recording dropped source frames"
        if error:
            self.error = error
            raise RuntimeError("Required demo recording failed: " + error)

    def wait_ready(self, timeout=8.):
        # This wait is called only while motors are disabled.
        deadline = time.monotonic() + timeout
        while True:
            self.check(waiting=True)
            if self.health.get("ready"):
                self.check()
                return dict(self.health)
            if time.monotonic() >= deadline:
                raise RuntimeError("Overview camera/codec/disk preflight timed out")
            time.sleep(.02)

    def _signal(self, value):
        if self.process is None or self.error:
            return
        try:
            os.write(self.process.stdin.fileno(), value)
        except (OSError, ValueError) as exc:
            self.error = f"Recorder communication: {exc}"

    def start(self, started=None, deadline=None):
        if not self.started and not self.closed and not self.recording_stopped:
            started = time.monotonic() if started is None else started
            if not math.isfinite(started) or (deadline is not None and
                    (not math.isfinite(deadline) or deadline <= started)):
                raise ValueError("Invalid overview recording window")
            self.check()
            self.started = True
            self.window.update(start_monotonic=started, deadline_monotonic=deadline)
            # One nonblocking small write; no read, acknowledgment or disk IO.
            suffix = "" if deadline is None else f" {deadline:.9f}"
            self._signal(f"start {started:.9f}{suffix}\n".encode())

    def stop_recording(self, stopped=None):
        """Close only the recording gate; never wait before robot homing."""
        if self.recording_stopped:
            return
        stopped = time.monotonic() if stopped is None else stopped
        if not math.isfinite(stopped):
            raise ValueError("Invalid overview stop timestamp")
        if self.window["deadline_monotonic"] is not None:
            stopped = min(stopped, self.window["deadline_monotonic"])
        self.recording_stopped = True
        self.window["stop_monotonic"] = stopped
        self._signal(f"end {stopped:.9f}\n".encode())

    def close(self):
        if self._result is not None:
            return self._result
        self.closed = True
        forced = False
        try:
            if self.process:
                self._signal(b"stop\n")
                self.process.stdin.close()
                try:
                    self.process.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    forced = True
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait(timeout=1)
            p = self.output / "overview.json"
            result = json.loads(p.read_text()) if p.exists() else {}
            if forced:
                self.error = self.error or "Overview worker exceeded shutdown budget; video may be incomplete"
            elif self.process and self.process.returncode and not result.get("error"):
                self.error = self.error or f"Overview worker exited {self.process.returncode}; see overview.log"
            result.update(config=self.options, recording_requested=self.started,
                          control_dependency=False, required_for_demo=self.required, forced_stop=forced, recording_window=dict(self.window))
            if self.error:
                # A dead worker's pipe failure is secondary to its capture error.
                result.update(status="failed", parent_error=self.error)
                result["error"] = result.get("error") or self.error
            _save(p, result)
        except Exception as exc:
            result = dict(status="failed", error=f"Overview cleanup: {exc}", control_dependency=False)
        if result.get("error"):
            print(f"Overview recording warning: {result['error']}", file=sys.stderr, flush=True)
        self._result = result
        for attr in ("_status_read", "_status_write"):
            fd = getattr(self, attr, None)
            if fd is not None:
                os.close(fd); setattr(self, attr, None)
        return result


def run_worker(options, output, commands, *, save_video=True, display=None, status_fd=None):
    """Capture owner may block; encoder can still finalize on stop/parent death."""
    import cv2

    cv2.setNumThreads(1)
    try:
        os.nice(10)
    except OSError:
        pass
    output = Path(output)
    if status_fd is not None: os.set_blocking(status_fd, False)
    ready = False
    last_status = 0.
    def publish_health(force=False):
        nonlocal last_status
        now = time.monotonic()
        if status_fd is None or (not force and now-last_status < .1): return
        payload = dict(ready=ready, heartbeat_monotonic=now,
                       last_capture_monotonic=state["last_frame_monotonic"],
                       recording_queue_drops=state["recording_queue_drops"], error=state["error"])
        try: os.write(status_fd, (json.dumps(payload)+"\n").encode())
        except (BlockingIOError, BrokenPipeError): pass
        last_status = now
    stop = threading.Event()
    frames = queue.Queue(maxsize=4)
    state = dict(start_after=None, stop_before=None, error=None, reopens=0, dropped_frames=0,
                 captured_frames=0, recorded_frames_received=0, recording_queue_drops=0,
                 excluded_after_stop=0,
                 last_frame_monotonic=time.monotonic(), capture_format=None)
    result = dict(status="waiting", frames_written=0, config=options, control_dependency=False,
                  save_video=save_video, display_requested=bool(display), display_frames=0, display_error=None)
    stream = rr = None
    if display:
        try:
            import rerun as rr
            stream = rr.RecordingStream(display["application_id"], recording_id=display["recording_id"], send_properties=False)
            stream.connect_grpc(display.get("url"))
        except Exception as exc:
            result["display_error"] = f"Rerun overview initialization: {exc}"
            stream = None
    _save(output / "overview.json", result)

    def listen():
        try:
            for line in commands:
                if line.startswith("start ") and state["start_after"] is None:
                    fields = line.split()
                    value = float(fields[1])
                    end = float(fields[2]) if len(fields) > 2 else None
                    if not math.isfinite(value) or (end is not None and
                            (not math.isfinite(end) or end <= value)):
                        raise ValueError("Invalid start timestamp")
                    state.update(start_after=value, stop_before=end)
                elif line.startswith("end "):
                    end = float(line.split()[1])
                    if not math.isfinite(end):
                        raise ValueError("Invalid stop timestamp")
                    state["stop_before"] = end if state["stop_before"] is None else min(end, state["stop_before"])
                elif line.strip() == "stop":
                    break
        except Exception as exc:
            state["error"] = f"Overview control pipe: {exc}"
        finally:
            stop.set()  # EOF also stops an orphaned recording process.

    def capture():
        cap = None
        previous_stamp = None
        try:
            while not stop.is_set():
                if cap is None:
                    cap = cv2.VideoCapture(options["device"], cv2.CAP_V4L2)
                    if not cap.isOpened():
                        raise RuntimeError("Cannot open recording-only camera: " + options["device"])
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, options["width"])
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, options["height"])
                    cap.set(cv2.CAP_PROP_FPS, options["fps"])
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
                    if not cap.set(cv2.CAP_PROP_CONVERT_RGB, 0):
                        raise RuntimeError("Recording-only camera cannot expose original MJPEG")
                    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
                    state["capture_format"] = dict(
                        device=options["device"], width=cap.get(cv2.CAP_PROP_FRAME_WIDTH),
                        height=cap.get(cv2.CAP_PROP_FRAME_HEIGHT), fps=cap.get(cv2.CAP_PROP_FPS),
                        fourcc="".join(chr((fourcc >> (8 * i)) & 255) for i in range(4)),
                        buffer_size=cap.get(cv2.CAP_PROP_BUFFERSIZE),
                    )
                    print("Overview camera opened: " + json.dumps(state["capture_format"]), flush=True)
                    if state["capture_format"]["fourcc"] != "MJPG":
                        raise RuntimeError("Recording-only camera did not negotiate MJPG")
                began = time.monotonic()
                ok, raw = cap.read()
                received = time.monotonic()
                if stop.is_set():
                    break
                if not ok or raw is None:
                    if state["start_after"] is not None:
                        raise RuntimeError("Overview capture interrupted during demo")
                    if state["reopens"] >= 3:
                        raise RuntimeError(
                            "Recording-only camera read failed after 3 reopens; "
                            "check device ownership and kernel USB bandwidth/errors (journalctl -k)"
                        )
                    cap.release(); cap = None
                    state["reopens"] += 1
                    stop.wait(0.2)
                    continue
                stamp = validate_capture_clock(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000,
                                               received, previous_stamp)
                previous_stamp = stamp
                if raw.ndim != 2 or raw.shape[0] != 1:
                    raise RuntimeError("Expected original MJPEG bytes from V4L2")
                state["captured_frames"] += 1
                state["last_frame_monotonic"] = received
                after = state["start_after"]
                before = state["stop_before"]
                recorded = (save_video and after is not None and began >= after and stamp >= after
                            and (before is None or stamp < before))
                state["recorded_frames_received"] += int(recorded)
                row = dict(capture_started_monotonic=began, received_monotonic=received,
                           received_wall=time.time(), read_duration_s=received-began, recorded=recorded,
                           frame_monotonic=stamp, timestamp_source="v4l2_buffer_monotonic",
                           capture_to_receive_s=received-stamp)
                row["frame_wall_estimate"] = row["received_wall"] - (received - stamp)
                try:
                    frames.put_nowait((raw, row))
                except queue.Full:
                    state["dropped_frames"] += 1
                    state["recording_queue_drops"] += int(recorded)
                    if recorded: raise RuntimeError("Overview recording queue overflow")
        except Exception as exc:
            state["error"] = f"{type(exc).__name__}: {exc}"
            print("Overview capture failed: " + state["error"], file=sys.stderr, flush=True)
            stop.set()
        finally:
            if cap is not None:
                cap.release()  # Only the capture thread owns this handle.

    threading.Thread(target=listen, name="overview-control", daemon=True).start()
    reader = threading.Thread(target=capture, name="overview-capture", daemon=True)
    reader.start()
    writer = timestamps = capture_timestamps = resampler = native = None
    last_display = 0.0
    try:
        while not stop.is_set() or not frames.empty():
            try:
                raw, row = frames.get(timeout=0.1)
            except queue.Empty:
                publish_health()
                if time.monotonic() - state["last_frame_monotonic"] > (1. if ready else 5.):
                    raise RuntimeError("Recording-only camera produced no frame for 5 seconds")
                continue
            frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError("Cannot decode overview camera JPEG")
            if not ready:
                if save_video:
                    # Confirm both formats can actually write before motor enable.
                    import tempfile
                    with tempfile.TemporaryDirectory(prefix=".media-probe-", dir=output) as tmp:
                        shape = (frame.shape[1], frame.shape[0])
                        probe = cv2.VideoWriter(str(Path(tmp)/"probe.avi"), cv2.VideoWriter_fourcc(*"MJPG"), options["fps"], shape)
                        try:
                            if not probe.isOpened(): raise RuntimeError("Overview AVI preflight failed")
                            probe.write(frame)
                        finally: probe.release()
                        archive = NativeMjpegTimeline(Path(tmp)/"probe.mkv", *shape, options["fps"])
                        archive.push(raw.tobytes(), row); archive.close()
                ready = True
                publish_health(force=True)
            publish_health()
            if stream is not None and row["received_monotonic"]-last_display >= 0.1:
                try:
                    preview = frame
                    if frame.shape[1] > 640:
                        height = max(1, round(frame.shape[0] * 640 / frame.shape[1]))
                        preview = cv2.resize(frame, (640, height), interpolation=cv2.INTER_AREA)
                    rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
                    # Static image is always the latest live view, independently
                    # of policy sample timelines and the video recording gate.
                    stream.log("recording/overview", rr.Image(rgb), static=True)
                    result["display_frames"] += 1
                    last_display = row["received_monotonic"]
                except Exception as exc:
                    result["display_error"] = f"Rerun overview: {exc}"
                    try:
                        stream.disconnect()
                    except Exception:
                        pass
                    stream = None
            if not row["recorded"]:
                continue
            if state["stop_before"] is not None and row["frame_monotonic"] >= state["stop_before"]:
                state["excluded_after_stop"] += 1
                continue
            if writer is None:
                shape = (frame.shape[1], frame.shape[0])
                writer = cv2.VideoWriter(str(output / "overview.avi"), cv2.VideoWriter_fourcc(*"MJPG"), options["fps"], shape)
                if not writer.isOpened():
                    raise RuntimeError("Cannot open overview.avi video writer")
                timestamps = (output / "overview_timestamps.jsonl").open("w", buffering=1)
                capture_timestamps = (output / "overview_capture_timestamps.jsonl").open("w", buffering=1)

                def emit(image, source, mapping):
                    writer.write(image)
                    timestamps.write(json.dumps({**source, **mapping}) + "\n")
                    result["frames_written"] += 1

                native = NativeMjpegTimeline(output / "overview_source.mkv", *shape, options["fps"])
                resampler = TimestampResampler(options["fps"], emit, clock_key="frame_monotonic", start_time=state["start_after"])
                result.update(status="recording", width=shape[0], height=shape[1], fps=options["fps"])
            if (frame.shape[1], frame.shape[0]) != (result["width"], result["height"]):
                raise RuntimeError("Recording-only camera changed resolution")
            source_mapping = native.push(raw.tobytes(), row)
            capture_timestamps.write(json.dumps({**source_mapping, **row}) + "\n")
            resampler.push(frame, row)
    except Exception as exc:
        state["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        stop.set()
        reader.join(timeout=0.2)
        final_end = state["stop_before"]
        if final_end is not None:
            final_end = min(final_end, time.monotonic())
        if native is not None:
            try:
                result["source_video"] = native.close(final_end)
                expected = state["recorded_frames_received"] - state["excluded_after_stop"]
                result["source_video"].update(
                    recorded_frames_received=state["recorded_frames_received"],
                    excluded_after_stop=state["excluded_after_stop"],
                    recording_queue_drops=state["recording_queue_drops"],
                    all_received_frames_saved=(native.written == expected))
                if native.written != expected:
                    state["error"] = state["error"] or "Overview source archive incomplete; see source_video counts"
            except Exception as exc:
                state["error"] = state["error"] or f"Overview source finalization: {exc}"
        if resampler is not None:
            try:
                result["timing"] = resampler.finish(end_time=final_end)
            except Exception as exc:
                state["error"] = state["error"] or f"Overview timing finalization: {exc}"
        if writer is not None:
            writer.release()
        if capture_timestamps is not None:
            capture_timestamps.close()
        if timestamps is not None:
            timestamps.close()
        if stream is not None:
            try:
                stream.flush(timeout_sec=1)
                stream.disconnect()
            except Exception as exc:
                result["display_error"] = result["display_error"] or f"Rerun overview cleanup: {exc}"
        result.update(status="failed" if state["error"] else ("saved" if writer else "not_started"),
                      error=state["error"], reopens=state["reopens"], dropped_frames=state["dropped_frames"],
                      captured_frames=state["captured_frames"], start_after_monotonic=state["start_after"],
                      stop_before_monotonic=state["stop_before"],
                      capture_format=state["capture_format"],
                      capture_thread_stuck=reader.is_alive())
        publish_health(force=True)
        _save(output / "overview.json", result)
        print("Overview final status: " + json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--options", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--save-video", default="true")
    parser.add_argument("--display", default="null")
    parser.add_argument("--status-fd", type=int)
    args = parser.parse_args()
    result = run_worker(validate_options(json.loads(args.options)), args.output, sys.stdin,
                        save_video=json.loads(args.save_video), display=json.loads(args.display), status_fd=args.status_fd)
    # A stuck daemon capture thread must not keep a detached worker alive.
    os._exit(1 if result["error"] else 0)
