"""Runtime observation-snapshot alignment patch for XR-Harness resident platform.

Fixes two upstream interactions between ``observations/service.py`` and
``robot_toolset_mcp/rap_visual.py`` without modifying any file inside
your XR-Harness checkout:

1. ``Service.snapshot()`` overwrites ``pb.Sample.frame_id`` with ``sample.identity``
   (``<uuid>:<seq>``), which breaks ``rap_visual._dynamic()`` when verifying
   PNG-embedded ``rap.extrinsics`` (``optical_frame_id`` such as
   ``cam_left_wrist_optical``).
2. ``Service.snapshot()`` can return ``arm.*.state`` and ``camera.*.rgb`` from
   different store ticks when UI/telemetry polling runs concurrently, which
   breaks ``rap_visual.observation_result()``'s single-capture TCP/camera check
   (``TCP and camera geometry do not share one capture``).

For devices advertising ``environment.state.semantics.snapshot_read == True``,
multi-target observation reads through ``platform_observations.Reader.Read``
route the device's ``snapshot_targets`` (arms, hands, RGB cameras) through a
single atomic ``native_read(..., exact=True)`` call, preserving both original
optical ``frame_id``s and identical ``capture_id``/``timestamp_unix_ns``.
"""
from __future__ import annotations

import importlib.abc
import sys
import threading
import time

_INSTALLED = False


def _apply_to_module(pool) -> None:
    global _INSTALLED
    if _INSTALLED or getattr(pool.Reader.Read, "_xr_b601_atomic_snapshot", False):
        _INSTALLED = True
        return
    from cerebellum_robot.rap_v3_protocol import rap_pb2 as pb

    orig_read = pool.Reader.Read

    class _AtomicFrameIter:
        def __init__(self, frame):
            self._frame = frame
            self._done = False
            self._cancelled = threading.Event()

        def __iter__(self):
            return self

        def __next__(self):
            if self._done or self._cancelled.is_set():
                raise StopIteration
            self._done = True
            return self._frame

        def cancel(self):
            self._cancelled.set()
            return True

        def is_active(self):
            return not self._done and not self._cancelled.is_set()

    def _snapshot_targets_for(address: str, timeout: float):
        svc = pool.local_service()
        if svc is None:
            return frozenset()
        try:
            dev = svc.device(address)
            svc.describe(address, timeout=min(timeout, 3.0))
            return getattr(dev, "snapshot_targets", frozenset()) or frozenset()
        except Exception:
            return frozenset()

    def _patched_read(self, request, timeout=None, **kwargs):
        if not self._managed():
            return orig_read(self, request, timeout=timeout, **kwargs)
        targets = list(request.targets)
        if not targets or request.HasField("operation"):
            return orig_read(self, request, timeout=timeout, **kwargs)

        has_rgb = any(t.capability == "rgb" for t in targets)
        if not has_rgb:
            return orig_read(self, request, timeout=timeout, **kwargs)

        eff_timeout = float(timeout) if timeout is not None else 10.0
        snap_set = _snapshot_targets_for(self.address, eff_timeout)
        if not snap_set:
            return orig_read(self, request, timeout=timeout, **kwargs)

        atomic_refs = [t for t in targets if (t.instance_id, t.capability) in snap_set]
        other_refs = [t for t in targets if (t.instance_id, t.capability) not in snap_set]
        if not atomic_refs:
            return orig_read(self, request, timeout=timeout, **kwargs)

        try:
            deadline = time.monotonic() + eff_timeout
            req_pb = pb.ReadRequest.FromString(request.SerializeToString())
            atomic_req = pb.ReadRequest(
                targets=[pb.TargetRef(instance_id=t.instance_id, capability=t.capability) for t in atomic_refs],
                max_age_ms=req_pb.max_age_ms,
                max_skew_ms=req_pb.max_skew_ms,
            )
            if req_pb.options.fields:
                atomic_req.options.CopyFrom(req_pb.options)
            atomic_frame = pool.native_read(
                self.address,
                atomic_req,
                timeout=max(0.5, min(10.0, deadline - time.monotonic())),
                exact=True,
            )
            samples_by_key = {
                (s.target.instance_id, s.target.capability): s
                for s in atomic_frame.samples
            }

            if other_refs:
                other_req = pb.ReadRequest(
                    targets=[pb.TargetRef(instance_id=t.instance_id, capability=t.capability) for t in other_refs],
                    max_age_ms=req_pb.max_age_ms,
                    max_skew_ms=req_pb.max_skew_ms,
                )
                if req_pb.options.fields:
                    other_req.options.CopyFrom(req_pb.options)
                # Read remaining non-snapshot targets (robot.state, environment.*)
                # via the resident store / native_read.
                other_iter = orig_read(
                    self,
                    other_req,
                    timeout=max(0.5, deadline - time.monotonic()),
                    **kwargs,
                )
                try:
                    other_frame = next(other_iter)
                finally:
                    other_iter.cancel()
                for s in other_frame.samples:
                    samples_by_key[(s.target.instance_id, s.target.capability)] = s

            ordered = [samples_by_key[(t.instance_id, t.capability)] for t in targets]
            stamps = [s.timestamp_unix_ns for s in ordered if s.timestamp_unix_ns > 0]
            skew_ms = ((max(stamps) - min(stamps)) / 1_000_000.0) if len(stamps) > 1 else 0.0
            merged = pb.DataFrame(skew_ms=skew_ms, samples=ordered)
            return _AtomicFrameIter(merged)
        except Exception as exc:
            sys.stderr.write(f"[xr_b601_platform_patch] atomic read fallback: {type(exc).__name__}: {exc}\n")
            return orig_read(self, request, timeout=timeout, **kwargs)

    _patched_read._xr_b601_atomic_snapshot = True
    pool.Reader.Read = _patched_read
    _INSTALLED = True


class _LazyPatchLoader(importlib.abc.Loader):
    def __init__(self, orig_loader):
        self._orig = orig_loader

    def create_module(self, spec):
        return self._orig.create_module(spec) if hasattr(self._orig, "create_module") else None

    def exec_module(self, module):
        self._orig.exec_module(module)
        _apply_to_module(module)


class _LazyPatchFinder(importlib.abc.MetaPathFinder):
    _TARGET = "cerebellum_robot.platform_observations"

    def __init__(self):
        self._in_find = False

    def find_spec(self, fullname, path, target=None):
        if fullname != self._TARGET or self._in_find:
            return None
        self._in_find = True
        try:
            for finder in sys.meta_path:
                if finder is self:
                    continue
                if hasattr(finder, "find_spec"):
                    spec = finder.find_spec(fullname, path, target)
                    if spec is not None and spec.loader is not None:
                        spec.loader = _LazyPatchLoader(spec.loader)
                        return spec
            return None
        finally:
            self._in_find = False


def install() -> None:
    if _INSTALLED:
        return
    mod = sys.modules.get("cerebellum_robot.platform_observations")
    if mod is not None:
        _apply_to_module(mod)
        return
    if not any(isinstance(f, _LazyPatchFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _LazyPatchFinder())
