[← Tool README](README.md) · [Repository Root](../../README.md)

# AprilTag Camera Alignment — QUICKSTART

> **Status**: Ready (`15` Python modules, `4` HTML UIs, `5` printable/marker assets, `128` pytest tests).

```bash
cd tools/apriltag_camera_align

# Install dependencies (recommended in a dedicated venv)
pip install -r requirements.txt

# Run synthetic/mock test suite (no physical camera opened)
python -m pytest -q

# Launch web UI in paused mode so cameras remain free until requested
# Override CAMERA_DEVICE, HOST, or PYTHON_BIN as needed
CAMERA_DEVICE=/dev/v4l/by-id/<your-camera-by-id> ./start.sh

# Gracefully stop the server and release the camera
./stop.sh
```
