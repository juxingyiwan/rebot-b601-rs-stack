"""Hardware-free unit tests for xr_b601_platform_patch atomic snapshot routing."""
from __future__ import annotations

import importlib
import sys
import types
import unittest

import xr_b601_platform_patch as patch_mod


class _FakeTargetRef:
    def __init__(self, instance_id: str = "", capability: str = "") -> None:
        self.instance_id = instance_id
        self.capability = capability


class _FakeOptions:
    def __init__(self, fields: dict[str, str] | None = None) -> None:
        self.fields = dict(fields or {})

    def CopyFrom(self, other: _FakeOptions) -> None:
        self.fields = dict(other.fields)


class _FakeSample:
    def __init__(
        self,
        instance_id: str,
        capability: str,
        *,
        frame_id: str = "",
        timestamp_unix_ns: int = 0,
    ) -> None:
        self.target = _FakeTargetRef(instance_id, capability)
        self.frame_id = frame_id
        self.timestamp_unix_ns = timestamp_unix_ns


class _FakeDataFrame:
    def __init__(self, skew_ms: float = 0.0, samples: list[_FakeSample] | None = None) -> None:
        self.skew_ms = skew_ms
        self.samples = list(samples or [])


class _FakeReadRequest:
    def __init__(
        self,
        targets: list[_FakeTargetRef] | None = None,
        max_age_ms: int = 0,
        max_skew_ms: int = 0,
        *,
        has_operation: bool = False,
        options: dict[str, str] | None = None,
    ) -> None:
        self.targets = list(targets or [])
        self.max_age_ms = max_age_ms
        self.max_skew_ms = max_skew_ms
        self._has_operation = has_operation
        self.options = _FakeOptions(options)

    def HasField(self, name: str) -> bool:
        return name == "operation" and self._has_operation

    def SerializeToString(self) -> object:
        return {
            "targets": [(t.instance_id, t.capability) for t in self.targets],
            "max_age_ms": self.max_age_ms,
            "max_skew_ms": self.max_skew_ms,
            "options": dict(self.options.fields),
        }

    @classmethod
    def FromString(cls, payload: object) -> _FakeReadRequest:
        assert isinstance(payload, dict)
        return cls(
            targets=[_FakeTargetRef(i, c) for i, c in payload["targets"]],
            max_age_ms=payload["max_age_ms"],
            max_skew_ms=payload["max_skew_ms"],
            options=payload["options"],
        )


def _make_fake_pb_module() -> types.ModuleType:
    mod = types.ModuleType("cerebellum_robot.rap_v3_protocol.rap_pb2")
    mod.TargetRef = _FakeTargetRef
    mod.ReadRequest = _FakeReadRequest
    mod.DataFrame = _FakeDataFrame
    return mod


def _make_fake_pool_module(
    snap_targets: frozenset[tuple[str, str]],
    *,
    native_error: Exception | None = None,
) -> tuple[types.ModuleType, dict[str, list[object]]]:
    calls: dict[str, list[object]] = {"orig": [], "native": []}
    pool = types.ModuleType("cerebellum_robot.platform_observations")

    class _Dev:
        snapshot_targets = snap_targets

    class _Svc:
        def device(self, address: str) -> _Dev:
            return _Dev()

        def describe(self, address: str, timeout: float = 3.0) -> None:
            return None

    def local_service() -> _Svc:
        return _Svc()

    def native_read(address: str, req: _FakeReadRequest, timeout: float = 5.0, exact: bool = False) -> _FakeDataFrame:
        calls["native"].append((address, [(t.instance_id, t.capability) for t in req.targets], exact))
        if native_error is not None:
            raise native_error
        return _FakeDataFrame(
            skew_ms=0.0,
            samples=[
                _FakeSample(
                    t.instance_id,
                    t.capability,
                    frame_id=f"{t.instance_id}_optical" if t.capability == "rgb" else "b601_base",
                    timestamp_unix_ns=1_000_000_000,
                )
                for t in req.targets
            ],
        )

    class _Reader:
        def __init__(self, address: str = "127.0.0.1:50056", managed: bool = True) -> None:
            self.address = address
            self._is_managed = managed

        def _managed(self) -> bool:
            return self._is_managed

        def Read(self, request: _FakeReadRequest, timeout: float | None = None, **kwargs: object):
            calls["orig"].append([(t.instance_id, t.capability) for t in request.targets])
            frame = _FakeDataFrame(
                skew_ms=0.0,
                samples=[
                    _FakeSample(
                        t.instance_id,
                        t.capability,
                        frame_id="store-uuid:1",
                        timestamp_unix_ns=1_005_000_000,
                    )
                    for t in request.targets
                ],
            )

            class _It:
                def __iter__(self_it):
                    return iter([frame])

                def __next__(self_it):
                    return frame

                def cancel(self_it):
                    return True

            return _It()

    pool.local_service = local_service
    pool.native_read = native_read
    pool.Reader = _Reader
    return pool, calls


class PlatformPatchTests(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_installed = patch_mod._INSTALLED
        self._orig_meta_path = list(sys.meta_path)
        self._saved_modules = {
            k: sys.modules.get(k)
            for k in (
                "cerebellum_robot",
                "cerebellum_robot.rap_v3_protocol",
                "cerebellum_robot.rap_v3_protocol.rap_pb2",
                "cerebellum_robot.platform_observations",
            )
        }
        patch_mod._INSTALLED = False

    def tearDown(self) -> None:
        patch_mod._INSTALLED = self._orig_installed
        sys.meta_path[:] = self._orig_meta_path
        for k, mod in self._saved_modules.items():
            if mod is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = mod

    def _register_fakes(
        self,
        snap_targets: frozenset[tuple[str, str]],
        *,
        native_error: Exception | None = None,
    ) -> tuple[types.ModuleType, dict[str, list[object]]]:
        pkg = types.ModuleType("cerebellum_robot")
        proto = types.ModuleType("cerebellum_robot.rap_v3_protocol")
        pb = _make_fake_pb_module()
        pool, calls = _make_fake_pool_module(snap_targets, native_error=native_error)
        sys.modules["cerebellum_robot"] = pkg
        sys.modules["cerebellum_robot.rap_v3_protocol"] = proto
        sys.modules["cerebellum_robot.rap_v3_protocol.rap_pb2"] = pb
        sys.modules["cerebellum_robot.platform_observations"] = pool
        return pool, calls

    def test_install_is_idempotent_and_registers_lazy_finder(self) -> None:
        sys.modules.pop("cerebellum_robot.platform_observations", None)
        patch_mod.install()
        patch_mod.install()
        finders = [f for f in sys.meta_path if isinstance(f, patch_mod._LazyPatchFinder)]
        self.assertEqual(len(finders), 1)

    def test_atomic_snapshot_preserves_optical_frame_ids_and_order(self) -> None:
        snap = frozenset({("arm.right", "state"), ("camera.front", "rgb")})
        pool, calls = self._register_fakes(snap)
        patch_mod.install()
        patch_mod.install()  # idempotent on already-patched module

        reader = pool.Reader()
        req = _FakeReadRequest(
            targets=[
                _FakeTargetRef("robot", "state"),
                _FakeTargetRef("arm.right", "state"),
                _FakeTargetRef("camera.front", "rgb"),
            ]
        )
        frame = next(reader.Read(req, timeout=5.0))
        self.assertEqual(len(calls["native"]), 1)
        self.assertTrue(calls["native"][0][2])  # exact=True
        self.assertEqual(calls["orig"], [[("robot", "state")]])
        self.assertEqual(
            [(s.target.instance_id, s.target.capability) for s in frame.samples],
            [("robot", "state"), ("arm.right", "state"), ("camera.front", "rgb")],
        )
        self.assertEqual(frame.samples[2].frame_id, "camera.front_optical")
        self.assertAlmostEqual(frame.skew_ms, 5.0, places=3)

    def test_non_snapshot_device_passes_through_to_orig_read(self) -> None:
        pool, calls = self._register_fakes(frozenset())
        patch_mod.install()
        reader = pool.Reader()
        req = _FakeReadRequest(targets=[_FakeTargetRef("camera.front", "rgb")])
        frame = next(reader.Read(req, timeout=5.0))
        self.assertEqual(calls["native"], [])
        self.assertEqual(len(calls["orig"]), 1)
        self.assertEqual(frame.samples[0].frame_id, "store-uuid:1")

    def test_native_read_exception_falls_back_gracefully(self) -> None:
        snap = frozenset({("camera.front", "rgb")})
        pool, calls = self._register_fakes(snap, native_error=RuntimeError("boom"))
        patch_mod.install()
        reader = pool.Reader()
        req = _FakeReadRequest(targets=[_FakeTargetRef("camera.front", "rgb")])
        frame = next(reader.Read(req, timeout=5.0))
        self.assertEqual(len(calls["native"]), 1)
        self.assertEqual(len(calls["orig"]), 1)
        self.assertEqual(frame.samples[0].frame_id, "store-uuid:1")

    def test_non_rgb_request_skips_atomic_override(self) -> None:
        snap = frozenset({("arm.right", "state"), ("camera.front", "rgb")})
        pool, calls = self._register_fakes(snap)
        patch_mod.install()
        reader = pool.Reader()
        req = _FakeReadRequest(targets=[_FakeTargetRef("arm.right", "state")])
        next(reader.Read(req, timeout=5.0))
        self.assertEqual(calls["native"], [])
        self.assertEqual(len(calls["orig"]), 1)


if __name__ == "__main__":
    unittest.main()
