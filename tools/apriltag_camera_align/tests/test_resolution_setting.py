import json
import re
import shutil
import subprocess
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from werkzeug.serving import make_server

from apriltag_align_live import Tracker, create_app, parse_args
from pair_image_reference import scaled_min_edge_px
from test_alignment import feed
from test_pair_image_reference import REFERENCE, render_pair, synthetic_detection


def get_csrf_token(html: str) -> str:
    m = re.search(r"const token='([^']+)'", html)
    assert m, "CSRF token missing from HTML"
    return m.group(1)


def wait_until(predicate, timeout=4.0):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert predicate()


def test_paused_resolution_update_via_http_never_opens_camera(tmp_path, monkeypatch):
    def forbidden_capture(*_args, **_kwargs):
        raise AssertionError("Must not open VideoCapture while paused")

    monkeypatch.setattr("apriltag_align_live.cv2.VideoCapture", forbidden_capture)
    tracker = Tracker(
        parse_args(
            [
                "--camera",
                "/dev/res-paused",
                "--data-dir",
                str(tmp_path),
                "--start-paused",
                "--dual-image-reference",
            ]
        )
    )
    client = create_app(tracker).test_client()
    token = get_csrf_token(client.get("/").get_data(as_text=True))

    initial = client.get("/api/state").get_json()
    assert initial["requested_resolution"] == [1280, 720]
    assert [640, 480] in initial["resolution_presets"]
    assert initial["camera_enabled"] is False and initial["camera_open"] is False

    resp = client.post(
        "/api/action/resolution",
        json={"width": 640, "height": 480},
        headers={"X-Action-Token": token},
    )
    assert resp.status_code == 200
    assert resp.get_json()["requested_resolution"] == [640, 480]

    after = client.get("/api/state").get_json()
    assert after["requested_resolution"] == [640, 480]
    assert after["camera_enabled"] is False and after["camera_open"] is False
    assert after["status"] == "CAMERA_PAUSED"


def test_live_resolution_switch_reconfigures_capture_and_blocks_in_flight_actions(tmp_path, monkeypatch):
    captures = []

    class FakeResCapture:
        def __init__(self, *_args, **_kwargs):
            self.released = False
            self.width = 1280
            self.height = 720
            self.props = {}
            captures.append(self)

        def isOpened(self):
            return not self.released

        def set(self, prop, value):
            self.props[prop] = value
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                self.width = int(value)
            elif prop == cv2.CAP_PROP_FRAME_HEIGHT:
                self.height = int(value)
            return True

        def get(self, prop):
            return self.props.get(prop, 0)

        def read(self):
            return True, np.full((self.height, self.width, 3), 255, np.uint8)

        def release(self):
            self.released = True

    monkeypatch.setattr("apriltag_align_live.cv2.VideoCapture", FakeResCapture)
    tracker = Tracker(
        parse_args(
            [
                "--camera",
                "/dev/res-live",
                "--data-dir",
                str(tmp_path),
                "--fps",
                "30",
                "--dual-image-reference",
            ]
        )
    )
    client = create_app(tracker).test_client()
    token = get_csrf_token(client.get("/").get_data(as_text=True))

    worker = threading.Thread(target=tracker.run, daemon=True)
    worker.start()
    try:
        wait_until(lambda: (tracker.snapshot().get("active_resolution") == [1280, 720]))

        # Switch to 640x480 via HTTP endpoint
        resp = client.post(
            "/api/action/resolution",
            json={"width": 640, "height": 480},
            headers={"X-Action-Token": token},
        )
        assert resp.status_code == 200
        assert captures[0].props[cv2.CAP_PROP_FRAME_WIDTH] == 1280
        assert captures[0].props[cv2.CAP_PROP_FRAME_HEIGHT] == 720

        wait_until(lambda: len(captures) >= 2 and captures[0].released and tracker.snapshot().get("active_resolution") == [640, 480])
        assert captures[1].props[cv2.CAP_PROP_FRAME_WIDTH] == 640
        assert captures[1].props[cv2.CAP_PROP_FRAME_HEIGHT] == 480

        # Switching state rejects in-flight snapshot/goal actions cleanly
        tracker.requested_resolution = [1280, 720]
        assert tracker.switching() is True
        for blocked_action in ("save_images", "pair_goal"):
            blocked = client.post(
                f"/api/action/{blocked_action}",
                json={},
                headers={"X-Action-Token": token},
            )
            assert blocked.status_code == 409

        wait_until(lambda: len(captures) >= 3 and captures[1].released and tracker.snapshot().get("active_resolution") == [1280, 720])
        assert captures[2].props[cv2.CAP_PROP_FRAME_WIDTH] == 1280
        assert captures[2].props[cv2.CAP_PROP_FRAME_HEIGHT] == 720
    finally:
        tracker.stop.set()
        worker.join(timeout=3.0)

    assert not worker.is_alive()
    assert all(cap.released for cap in captures)


def test_per_resolution_references_stay_independent_and_scale_min_edge_px(tmp_path):
    assert scaled_min_edge_px(28, 1280, 720) == pytest.approx(28.0)
    assert scaled_min_edge_px(28, 1920, 1080) == pytest.approx(28.0)
    assert scaled_min_edge_px(28, 640, 480) == pytest.approx(14.0)

    tracker = Tracker(
        parse_args(
            [
                "--camera",
                "/dev/res-isolation",
                "--data-dir",
                str(tmp_path),
                "--dual-image-reference",
            ]
        )
    )

    # Save 1280x720 baseline into default <key>.json
    synthetic_detection(tracker, REFERENCE)
    tracker.action("pair_goal", {})
    hd_path = tracker.goal_path([1280, 720])
    assert hd_path.name.endswith(".json") and "_1280x720" not in hd_path.name
    hd_saved_bytes = hd_path.read_bytes()

    # Switch to 640x480 while paused, feed 640x480 frames with 18 px tags (> 14 px threshold)
    tracker.action("camera_stop", {})
    tracker.action("resolution", {"width": 640, "height": 480})
    assert tracker.saved_goal_summary() is None

    vga_ref = np.array(
        [
            [[100.0, 200.0], [118.0, 200.0], [118.0, 218.0], [100.0, 218.0]],
            [[420.0, 140.0], [438.0, 140.0], [438.0, 158.0], [420.0, 158.0]],
        ],
        dtype=float,
    )
    tracker.detector = SimpleNamespace(
        detectMarkers=lambda _frame: (
            [np.asarray(p, np.float32).reshape(1, 4, 2) + 24 for p in vga_ref],
            np.zeros((2, 1), np.int32),
            [],
        )
    )
    tracker.capture_enabled.set()
    feed(tracker, np.full((480, 640, 3), 255, np.uint8), count=15)
    assert tracker.state["valid"] and tracker.state["stable"]

    tracker.action("pair_goal", {})
    vga_path = tracker.goal_path([640, 480])
    assert vga_path.name.endswith("_640x480.json")
    assert hd_path.read_bytes() == hd_saved_bytes
    assert tracker.available_goal_resolutions() == [[640, 480], [1280, 720]]

    # Switching back to 1280x720 auto-loads and matches the untouched 1280x720 reference
    tracker.action("camera_stop", {})
    tracker.action("resolution", {"width": 1280, "height": 720})
    tracker.capture_enabled.set()
    synthetic_detection(tracker, REFERENCE)
    assert tracker.goal["context"]["image_size"] == [1280, 720]
    assert tracker.state["image_matched"] is True
    assert hd_path.read_bytes() == hd_saved_bytes


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"width": 0, "height": 480},
        {"width": -640, "height": 480},
        {"width": True, "height": 480},
        {"width": 99999, "height": 480},
        {"width": 640.5, "height": 480},
        {"width": 640, "height": 80},
        {"width": "bad", "height": 480},
    ],
)
def test_invalid_resolution_payloads_and_csrf_rejected(tmp_path, payload):
    tracker = Tracker(
        parse_args(
            [
                "--camera",
                "/dev/res-invalid",
                "--data-dir",
                str(tmp_path),
                "--start-paused",
                "--dual-image-reference",
            ]
        )
    )
    client = create_app(tracker).test_client()
    token = get_csrf_token(client.get("/").get_data(as_text=True))

    resp = client.post("/api/action/resolution", json=payload, headers={"X-Action-Token": token})
    assert resp.status_code == 409
    assert tracker.requested_resolution == [1280, 720]

    assert (
        client.post("/api/action/resolution", json={"width": 640, "height": 480}).status_code
        == 403
    )
    assert (
        client.post(
            "/api/action/resolution",
            json={"width": 640, "height": 480},
            headers={"X-Action-Token": token, "Origin": "https://evil.example"},
        ).status_code
        == 403
    )


@pytest.mark.parametrize("dual_mode", [True, False])
def test_both_pages_render_resolution_controls_and_pass_js_check(tmp_path, dual_mode):
    args = ["--camera", "/dev/res-ui", "--data-dir", str(tmp_path), "--start-paused"]
    if dual_mode:
        args.append("--dual-image-reference")
    tracker = Tracker(parse_args(args))
    app = create_app(tracker)
    html = app.test_client().get("/").get_data(as_text=True)

    for needle in ("resolutionPreset", "resWidth", "resHeight", "applyResolution", "/api/action/", "action('resolution'"):
        assert needle in html

    chrome = shutil.which("google-chrome")
    if chrome:
        srv = make_server("127.0.0.1", 0, app)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            proc = subprocess.run(
                [
                    chrome,
                    "--headless=new",
                    "--no-sandbox",
                    "--disable-gpu",
                    "--virtual-time-budget=1200",
                    "--dump-dom",
                    f"http://127.0.0.1:{srv.server_port}/",
                ],
                capture_output=True,
                text=True,
                timeout=45,
            )
            assert proc.returncode == 0
            js_errors = [line for line in proc.stderr.splitlines() if "Uncaught" in line or "SyntaxError" in line]
            assert not js_errors
            assert "相机已释放" in proc.stdout
        finally:
            srv.shutdown()
            thread.join(timeout=2)

def _render_small_pair(width, height, centers, side_px):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    marker = cv2.aruco.generateImageMarker(d, 0, 200)
    gray = np.full((height, width), 235, np.uint8)
    for cx, cy in centers:
        pts = np.array(
            [
                [cx - side_px / 2, cy + side_px / 2],
                [cx - side_px / 2 - 0.6, cy - side_px / 2],
                [cx + side_px / 2, cy - side_px / 2 - 0.4],
                [cx + side_px / 2 + 0.5, cy + side_px / 2],
            ],
            np.float32,
        )
        m = cv2.getPerspectiveTransform(
            np.array([[0, 0], [199, 0], [199, 199], [0, 199]], np.float32), pts
        )
        warped = cv2.warpPerspective(marker, m, (width, height), flags=cv2.INTER_AREA, borderValue=235)
        gray = np.minimum(gray, warped)
    gray = cv2.GaussianBlur(gray, (3, 3), 0.55)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def test_real_decoder_accepts_23px_hd_tags_and_updates_reference(tmp_path):
    assert scaled_min_edge_px(12.0, 1280, 720) == pytest.approx(12.0)
    assert scaled_min_edge_px(12.0, 640, 480) == pytest.approx(8.0)

    tracker = Tracker(
        parse_args(
            [
                "--camera",
                "/dev/small-hd",
                "--data-dir",
                str(tmp_path),
                "--dual-image-reference",
            ]
        )
    )
    app = create_app(tracker)
    client = app.test_client()
    token = get_csrf_token(client.get("/").get_data(as_text=True))

    old_ref = np.array(
        [
            [[494.0, 719.0], [496.9, 679.8], [533.4, 679.4], [533.0, 719.0]],
            [[750.0, 719.0], [747.9, 679.7], [784.2, 678.2], [788.2, 719.5]],
        ],
        dtype=float,
    )
    feed(tracker, np.full((720, 1280, 3), 255, np.uint8), count=1)
    tracker.action("pair_manual_goal", {"corners": old_ref.tolist(), "image_size": [1280, 720]})
    old_bytes = tracker.goal_path([1280, 720]).read_bytes()

    hd_frame = _render_small_pair(1280, 720, [(721.7, 476.2), (905.3, 478.7)], 23.8)
    feed(tracker, hd_frame, count=15)
    assert tracker.state["decoded_count"] == 2
    assert tracker.state["valid"] is True
    assert tracker.state["stable"] is True
    assert tracker.state["can_record"] is True
    assert tracker.state["status"] == "PAIR_TRACKING"
    assert tracker.state["quality"]["min_edge_px"] < 28.0

    resp = client.post("/api/action/pair_goal", json={}, headers={"X-Action-Token": token})
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["backup"] is not None
    from pathlib import Path
    assert Path(payload["backup"]["file"]).read_bytes() == old_bytes

    feed(tracker, hd_frame, count=15)
    assert tracker.state["image_matched"] is True
    assert np.mean(tracker.goal["corners"], axis=1)[:, 0].tolist() == pytest.approx([721.7, 905.3], abs=2.5)


def test_real_decoder_accepts_12px_vga_tags_and_saves_vga_goal(tmp_path):
    tracker = Tracker(
        parse_args(
            [
                "--camera",
                "/dev/small-vga",
                "--data-dir",
                str(tmp_path),
                "--start-paused",
                "--dual-image-reference",
            ]
        )
    )
    tracker.action("resolution", {"width": 640, "height": 480})
    tracker.capture_enabled.set()

    vga_frame = _render_small_pair(640, 480, [(360.0, 317.0), (452.0, 319.0)], 11.9)
    feed(tracker, vga_frame, count=15)
    assert tracker.state["decoded_count"] == 2
    assert tracker.state["valid"] is True
    assert tracker.state["stable"] is True
    assert tracker.state["can_record"] is True

    tracker.action("pair_goal", {})
    vga_path = tracker.goal_path([640, 480])
    assert vga_path.name.endswith("_640x480.json")
    assert vga_path.is_file()


def test_pair_ambiguous_against_old_reference_still_allows_recording_new_reference(tmp_path):
    tracker = Tracker(
        parse_args(
            [
                "--camera",
                "/dev/ambiguous-rec",
                "--data-dir",
                str(tmp_path),
                "--dual-image-reference",
            ]
        )
    )
    horizontal_ref = np.array(
        [
            [[500.0, 680.0], [540.0, 680.0], [540.0, 715.0], [500.0, 715.0]],
            [[740.0, 680.0], [780.0, 680.0], [780.0, 715.0], [740.0, 715.0]],
        ],
        dtype=float,
    )
    feed(tracker, np.full((720, 1280, 3), 255, np.uint8), count=1)
    tracker.action("pair_manual_goal", {"corners": horizontal_ref.tolist(), "image_size": [1280, 720]})

    # Symmetric vertical tags along x=640 (perpendicular bisector of horizontal_ref) -> |direct - swapped| == 0.
    vertical_bisector = np.array(
        [
            [[628.0, 308.0], [652.0, 308.0], [652.0, 332.0], [628.0, 332.0]],
            [[628.0, 468.0], [652.0, 468.0], [652.0, 492.0], [628.0, 492.0]],
        ],
        dtype=float,
    )
    synthetic_detection(tracker, vertical_bisector, count=15)
    assert tracker.state["status"] == "PAIR_AMBIGUOUS"
    assert tracker.state["valid"] is False
    assert tracker.state["image_matched"] is False
    assert tracker.state["can_record"] is True

    tracker.action("pair_goal", {})
    synthetic_detection(tracker, vertical_bisector, count=15)
    assert tracker.state["valid"] is True
    assert tracker.state["image_matched"] is True


def test_degenerate_sub_8px_quads_rejected_as_pair_too_small(tmp_path):
    tracker = Tracker(
        parse_args(
            [
                "--camera",
                "/dev/tiny-quad",
                "--data-dir",
                str(tmp_path),
                "--dual-image-reference",
            ]
        )
    )
    tiny_quads = np.array(
        [
            [[200.0, 200.0], [206.0, 200.0], [206.0, 206.0], [200.0, 206.0]],
            [[500.0, 200.0], [506.0, 200.0], [506.0, 206.0], [500.0, 206.0]],
        ],
        dtype=float,
    )
    tracker.detector = SimpleNamespace(
        detectMarkers=lambda _f: (
            [np.asarray(p, np.float32).reshape(1, 4, 2) + 24 for p in tiny_quads],
            np.zeros((2, 1), np.int32),
            [],
        )
    )
    feed(tracker, np.full((720, 1280, 3), 255, np.uint8), count=15)
    assert tracker.state["status"] == "PAIR_TOO_SMALL"
    assert tracker.state["valid"] is False
    assert tracker.state["can_record"] is False
    assert tracker.state["quality"]["min_edge_px"] < tracker.state["quality"]["required_min_edge_px"]


def test_intrinsics_path_isolates_non_hd_resolutions(tmp_path):
    tracker = Tracker(
        parse_args(
            [
                "--camera",
                "/dev/intr-iso",
                "--data-dir",
                str(tmp_path),
                "--start-paused",
                "--dual-image-reference",
            ]
        )
    )
    hd_path = tracker.intrinsics_path([1280, 720])
    vga_path = tracker.intrinsics_path([640, 480])
    assert hd_path.parent == vga_path.parent
    assert hd_path.name.endswith(".json") and "_1280x720" not in hd_path.name
    assert vga_path.name.endswith("_640x480.json")
    assert vga_path != hd_path


def test_pair_image_reference_resets_history_on_geometry_switch():
    from pair_image_reference import PairImageReference

    ref = PairImageReference(min_edge_px=12.0, tolerance_px=3.0)
    frame = np.full((720, 1280, 3), 255, np.uint8)
    corners = [np.asarray(p, np.float32).reshape(1, 4, 2) for p in REFERENCE]
    ids = np.zeros((2, 1), np.int32)
    for i in range(12):
        ref.process(frame, corners, ids, 0, now=1.0 + i * 0.05, geometry="corners")
    assert len(ref.history) == 12
    assert ref.previous is not None

    ref.process(frame, corners, ids, 0, now=1.65, geometry="bounds")
    assert len(ref.history) == 1

