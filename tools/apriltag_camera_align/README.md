[← Back to Repository Root](../../README.md) · [Tools](../README.md) · [QUICKSTART](QUICKSTART.md)

# Dual-AprilTag Fixed-Pixel 2D View Alignment

> [!NOTE]
> **Status**: Available — 15 Python modules, 4 HTML UIs, 5 printable/marker assets, 10 test suites / **130** pytest tests. Default `--dual-image-reference` mode performs 2D fixed-pixel view alignment only (no camera intrinsics, no 3D SE(3) pose recovery, and no robot hand-eye extrinsics; real physical camera-relocation rehearsal pending).

Lightweight Flask + OpenCV + Waitress web utility for repeatable top-camera re-alignment across lab relocations without full extrinsic recalibration. See [`docs/hardware_and_calibration.md`](../../docs/hardware_and_calibration.md).

## Capabilities

- Fixed-pixel dual-AprilTag (36h11 ID 0) alignment overlay (REF A/B vs. live NOW) and 2D image-space baseline angle guidance.
- Decoupled 2D pixel edge threshold (12.0 px default, floor 8.0 px) vs. 3D pose threshold (28.0 px), with 2× bicubic fallback.
- Runtime resolution switching (`/api/action/resolution`) with per-resolution isolated references (`*_WxH.json`).
- Partial-tag optical-flow continuation, manual drag-box fallback, atomic backup history, and `--start-paused` on-demand camera ownership.
- Verified test coverage: **130 pytest tests passing** (synthetic images + mocked devices; zero physical camera opened).

## Operational Docs

| Document | Contents |
| --- | --- |
| [`GUIDE.zh-CN.md`](GUIDE.zh-CN.md) | Chinese operating guide (dual-tag alignment, resolution switching, snapshots) |
| [`RELOCATION_GUIDE.md`](RELOCATION_GUIDE.md) | Full lab-relocation recovery workflow |
| [`TOP_CAMERA_REHEARSAL.md`](TOP_CAMERA_REHEARSAL.md) | Photo-reference rehearsal procedure |
| [`VALIDATION.md`](VALIDATION.md) | Deployment & regression verification log |

## Directory Layout

```text
tools/apriltag_camera_align/
├── README.md                  # Tool overview & status
├── QUICKSTART.md              # Setup, launch & test checklist
├── GUIDE.zh-CN.md             # Detailed Chinese operating guide
├── RELOCATION_GUIDE.md        # Lab relocation recovery guide
├── TOP_CAMERA_REHEARSAL.md    # Top-camera rehearsal notes
├── VALIDATION.md              # Verification record
├── requirements.txt           # OpenCV, NumPy, Flask, Waitress
├── pytest.ini                 # Pytest configuration
├── environment_layout.json    # Multi-marker environment schema
├── start.sh / stop.sh         # Configurable launcher & graceful stop
├── apriltag_align_live.py     # Main web server & camera lifecycle
├── pair_image_reference.py    # Dual-tag fixed-pixel reference logic
├── reference_history.py       # Atomic timestamped backups & rollback
├── partial_tag_tracking.py    # Optical-flow continuation fallback
├── image_angle.py             # 2D image-space baseline angle estimation
├── image_snapshots.py         # Non-mutating raw/overlay PNG + ZIP export
├── calibration.py / pose.py   # ChArUco calibration & 3D pose helpers
├── restoration.py / ...       # Environment restoration & utility modules (15 .py total)
├── web/                       # 4 HTML UI templates (pair_image, single_tag, index, rehearsal)
├── assets/                    # 5 printable AprilTag/ChArUco PDFs, PNG, SVG & marker JSON
└── tests/                     # 10 synthetic/mock pytest suites (130 tests)
```
