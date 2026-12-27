[← Package README](README.md) · [Repository Root](../../README.md)

# B601-RS × FastWAM — QUICKSTART

```bash
git clone https://github.com/juxingyiwan/fastwam.git
cd fastwam

# Source & CPU regression checks (no hardware / GPU required)
python scripts/check_submission.py
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/src:$PWD" \
  python -m pytest -q experiments/b601/tests experiments/libero/visual_ttt
```

Full B601 data conversion, training, export, and Guided RTC deployment instructions live in [`juxingyiwan/fastwam`](https://github.com/juxingyiwan/fastwam) (`docs/rebot.md` / `docs/rebot.zh-CN.md`).
