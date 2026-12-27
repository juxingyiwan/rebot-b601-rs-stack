"""LeRobot Rerun telemetry from existing snapshots; no hardware access."""
import logging
import math
import os
import threading
import time

from wire import JOINTS

LOGGER = logging.getLogger(__name__)


class RerunDisplay:
    """Keep only the latest display frame, independently of motor control."""

    def __init__(self, session_name, *, ip=None, port=None, max_hz=10., include_overview=False):
        if not math.isfinite(max_hz) or max_hz <= 0:
            raise ValueError('Display rate must be finite and positive')
        self.max_hz = float(max_hz)
        self.include_overview = include_overview
        self.ip, self.port = ip, port
        if not ip and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
            raise RuntimeError(
                'display_data=true requires a desktop terminal (DISPLAY/WAYLAND_DISPLAY). '
                'Use --display_data=false over plain SSH, or specify --display_ip and --display_port.')
        # Reuse the installed LeRobot initialization, images, scalars and layout.
        from lerobot.utils import rerun_visualization as backend
        backend.init_rerun(session_name=session_name, ip=ip, port=port)
        backend.log_rerun_data.blueprint = None
        self.backend = backend
        self.condition = threading.Condition()
        self.latest = None
        self.closing = False
        self.error = None
        self.submitted = self.logged = self.dropped = 0
        self.thread = threading.Thread(target=self._run, name='b601-rerun', daemon=True)
        self.thread.start()

    def overview_sink(self):
        import rerun as rr
        return dict(application_id=rr.get_application_id(), recording_id=rr.get_recording_id(),
                    url=f"rerun+http://{self.ip}:{self.port}/proxy" if self.ip and self.port else None)

    def _overview_blueprint(self):
        import rerun as rr
        import rerun.blueprint as rrb
        blueprint=rrb.Blueprint(rrb.Vertical(
            rrb.Horizontal(rrb.Spatial2DView(name='top',origin='observation.images.top'),
                           rrb.Spatial2DView(name='wrist',origin='observation.images.wrist'),
                           rrb.Spatial2DView(name='overview (recording only)',origin='/recording/overview'),
                           column_shares=[3.0,3.0,4.0]),
            rrb.Horizontal(rrb.TimeSeriesView(name='observation',contents=[f'observation.{j}.pos' for j in JOINTS]),
                           rrb.TimeSeriesView(name='action',contents=[f'action.{j}.pos' for j in JOINTS]))))
        rr.send_blueprint(blueprint)
        self.backend.log_rerun_data.blueprint=blueprint

    def publish(self, images, observed, action=None):
        # CameraRecorder.snapshot already owns immutable copies of RGB frames.
        # Convert only the seven scalar values here; image encoding stays off the control thread.
        observation = {'images.top': images[0], 'images.wrist': images[1]}
        observation.update({j+'.pos': float(v) for j, v in zip(JOINTS, observed)})
        targets = None if action is None else {j+'.pos': float(action[j+'.pos']) for j in JOINTS}
        with self.condition:
            if self.closing or self.error:
                return
            self.submitted += 1
            if self.latest is not None:
                self.dropped += 1
            self.latest = (observation, targets)
            self.condition.notify()

    def _run(self):
        actions_visible = False
        next_log_at = 0.
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.latest is not None or self.closing)
                    if self.latest is None:
                        break
                    # Wait only in the display worker. Publishers keep replacing
                    # the pending frame, so display never builds a stale queue.
                    while not self.closing and time.monotonic() < next_log_at:
                        self.condition.wait(timeout=next_log_at-time.monotonic())
                    observation, action = self.latest
                    self.latest = None
                    next_log_at = time.monotonic() + 1. / self.max_hz
                # The preflight has observation only; rebuild LeRobot's layout once
                # actual driver targets become available, so the action view appears.
                if action is not None and not actions_visible:
                    self.backend.log_rerun_data.blueprint = None
                    actions_visible = True
                if self.include_overview and self.backend.log_rerun_data.blueprint is None:
                    self._overview_blueprint()
                self.backend.log_rerun_data(observation=observation, action=action)
                self.logged += 1
        except Exception as exc:
            self.error = f'{type(exc).__name__}: {exc}'
            LOGGER.warning('Rerun display stopped: %s; robot control continues.', self.error)
        finally:
            try:
                self.backend.shutdown_rerun()
            except Exception as exc:
                if self.error is None:
                    self.error = f'{type(exc).__name__}: {exc}'
                LOGGER.warning('Rerun shutdown: %s', exc)

    def close(self):
        with self.condition:
            self.closing = True
            self.condition.notify()
        self.thread.join(timeout=2)
        return dict(submitted=self.submitted, logged=self.logged, dropped=self.dropped,
                    error=self.error, worker_stopped=not self.thread.is_alive(), max_hz=self.max_hz)
