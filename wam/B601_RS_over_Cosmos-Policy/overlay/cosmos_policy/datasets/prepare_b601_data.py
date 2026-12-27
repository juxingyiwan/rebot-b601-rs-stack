"""Validate a LeRobot v3 subset and cache synchronized RGB episodes for Cosmos.

An output directory is immutable once prepared. Bad episodes are reported, never
filled with invented frames. Videos are aligned by decoded PTS and metadata offsets.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cosmos_policy.datasets.b601_common import (
    CAMERA_KEYS, CHUNK_SIZE, IMAGE_SIZE, JOINT_NAMES, PREPROCESS, calculate_stats,
    normalize, preprocess_rgb, sha256_file, write_json,
)


def decode_video(path, targets, output, fps, decoder_threads=2):
    import av
    targets = np.asarray(targets, dtype=np.float64)
    if len(targets) == 0 or np.any(np.diff(targets) <= 0):
        raise ValueError("Video target timestamps must be strictly increasing")
    frames = np.lib.format.open_memmap(output, mode="w+", dtype=np.uint8,
                                      shape=(len(targets), IMAGE_SIZE, IMAGE_SIZE, 3))
    errors, i, previous = [], 0, None
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = decoder_threads
        container.seek(max(0, int((targets[0] - 1) / float(stream.time_base))), stream=stream)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            stamp = float(frame.pts * stream.time_base)
            while i < len(targets) and stamp >= targets[i]:
                chosen, chosen_time = frame, stamp
                if previous is not None and abs(previous[0] - targets[i]) < abs(stamp - targets[i]):
                    chosen_time, chosen = previous
                error = abs(chosen_time - targets[i])
                if error > 0.55 / fps:
                    raise ValueError(f"Video timestamp gap at {targets[i]:.6f}s: nearest error {error:.6f}s")
                frames[i] = preprocess_rgb(chosen.to_ndarray(format="rgb24"))
                errors.append(error)
                i += 1
            if i == len(targets):
                break
            previous = (stamp, frame)
        if i < len(targets) and previous is not None and len(targets) - i == 1:
            error = abs(previous[0] - targets[i])
            if error <= 0.55 / fps:
                frames[i] = preprocess_rgb(previous[1].to_ndarray(format="rgb24"))
                errors.append(error)
                i += 1
    frames.flush()
    del frames
    if i != len(targets):
        raise ValueError(f"Video ended early: matched {i}/{len(targets)} frames")
    return max(errors)


def _read_tables(paths, problems):
    tables = []
    for path in sorted(paths):
        try:
            if path.stat().st_size == 0:
                raise ValueError("zero-byte Parquet")
            tables.append(pd.read_parquet(path))
        except Exception as exc:
            problems.append({"path": str(path), "reason": str(exc)})
    return tables


def prepare(source, output, *, chunk_size=CHUNK_SIZE, seed=42, val_fraction=0.0, task=None,
            primary_camera=None, wrist_camera=None, decoder_threads=2):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or source in output.parents:
        raise ValueError("Use a separate cache directory outside the raw dataset")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output is not empty; use a new data version: {output}")
    output.mkdir(parents=True, exist_ok=True)
    problems, episodes = [], []
    info = json.loads((source / "meta/info.json").read_text())
    camera_keys = dict(CAMERA_KEYS)
    if primary_camera is not None:
        camera_keys["primary"] = primary_camera
    if wrist_camera is not None:
        camera_keys["wrist"] = wrist_camera
    if len(set(camera_keys.values())) != 2:
        raise ValueError("Primary and wrist cameras must refer to different streams")
    if decoder_threads < 1:
        raise ValueError("decoder_threads must be positive")
    if not str(info.get("codebase_version", "")).startswith("v3"):
        raise ValueError("This adapter expects LeRobot v3 metadata")
    if chunk_size != CHUNK_SIZE:
        raise ValueError("First B601 model contract fixes chunk_size=16")
    fps = float(info["fps"])
    if not np.isfinite(fps) or fps <= 0 or not 0 <= val_fraction < 1:
        raise ValueError("Invalid fps or validation fraction")
    for key in ("action", "observation.state"):
        feature = info["features"][key]
        if feature["shape"] != [7] or feature["names"] != JOINT_NAMES:
            raise ValueError(f"Unexpected joint order for {key}: {feature}")
    meta_tables = _read_tables((source / "meta/episodes").glob("**/*.parquet"), problems)
    meta = {}
    for table in meta_tables:
        for row in table.to_dict("records"):
            eid = int(row["episode_index"])
            if eid in meta:
                raise ValueError(f"Duplicate episode metadata: {eid}")
            meta[eid] = row
    tasks = {}
    task_path = source / "meta/tasks.parquet"
    if task_path.is_file() and task_path.stat().st_size:
        frame = pd.read_parquet(task_path)
        for label, row in frame.iterrows():
            tasks[int(row["task_index"])] = str(row.get("task", label))
    data_paths = sorted((source / "data").glob("**/*.parquet"))
    tables = _read_tables(data_paths, problems)
    provenance = {str(p.relative_to(source)): sha256_file(p) for p in data_paths if p.stat().st_size}
    data = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    if len(data) and "episode_index" not in data:
        raise ValueError("Missing episode_index in raw records")
    video_hashes = {}
    for eid, records in (data.groupby("episode_index", sort=True) if len(data) else []):
        eid = int(eid)
        try:
            row = meta[eid]
            records = records.sort_values("frame_index")
            length = len(records)
            if length != int(row["length"]) or length <= chunk_size:
                raise ValueError(f"Incomplete/too short episode: {length} records, metadata {row['length']}")
            if not np.array_equal(records.frame_index.to_numpy(), np.arange(length)):
                raise ValueError("Frame indices are duplicated, missing or do not start at zero")
            timestamp = records.timestamp.to_numpy(dtype=np.float64)
            if not np.isfinite(timestamp).all() or not np.allclose(np.diff(timestamp), 1 / fps, atol=0.1 / fps, rtol=0):
                raise ValueError("Irregular or missing control timesteps")
            if "index" in records and not np.all(np.diff(records["index"].to_numpy()) == 1):
                raise ValueError("Noncontiguous global row indices")
            actions = np.stack(records["action"]).astype(np.float32)
            proprio = np.stack(records["observation.state"]).astype(np.float32)
            if actions.shape != (length, 7) or proprio.shape != (length, 7):
                raise ValueError("Invalid action/proprio dimensions")
            if not np.isfinite(actions).all() or not np.isfinite(proprio).all():
                raise ValueError("Nonfinite action/proprio values")
            task_ids = records.task_index.unique()
            if len(task_ids) != 1:
                raise ValueError("Task changes within episode")
            labels = row.get("tasks", [])
            label = tasks.get(int(task_ids[0]))
            if label is None and len(labels) == 1:
                label = str(labels[0])
            label = label or task
            if not label:
                raise ValueError("No task text; provide verified --task if task metadata is missing")
            cache = output / "episodes" / f"episode_{eid:06d}"
            cache.mkdir(parents=True, exist_ok=True)
            alignment = {}
            for camera, key in camera_keys.items():
                prefix = f"videos/{key}"
                relative = info["video_path"].format(
                    video_key=key, chunk_index=int(row[f"{prefix}/chunk_index"]),
                    file_index=int(row[f"{prefix}/file_index"]), episode_index=eid,
                )
                video = (source / relative).resolve()
                if source not in video.parents or not video.is_file() or video.stat().st_size == 0:
                    raise ValueError(f"Missing/invalid {camera} video: {relative}")
                if str(video) not in video_hashes:
                    video_hashes[str(video)] = sha256_file(video)
                targets = timestamp - timestamp[0] + float(row[f"{prefix}/from_timestamp"])
                end = float(row[f"{prefix}/to_timestamp"])
                if targets[-1] >= end + 0.1 / fps:
                    raise ValueError(f"{camera} timestamps exceed episode video interval")
                alignment[camera] = decode_video(video, targets, cache / f"{camera}.npy", fps, decoder_threads)
            np.save(cache / "actions.npy", actions)
            np.save(cache / "proprio.npy", proprio)
            np.save(cache / "timestamps.npy", timestamp)
            episodes.append({"episode_index": eid, "length": length, "task": label,
                             "cache": str(cache.relative_to(output)), "windows": length - chunk_size,
                             "dropped_tail_starts": chunk_size, "max_alignment_error_seconds": alignment})
            print(f"Prepared episode {eid}: {length} frames; cameras={camera_keys}", flush=True)
        except Exception as exc:
            problems.append({"episode_index": eid, "reason": str(exc)})
    report = {"source": str(source), "usable_episode_ids": [e["episode_index"] for e in episodes],
              "skipped": problems, "synthetic": False}
    write_json(output / "preparation_report.json", report)
    if not episodes:
        raise ValueError(f"No complete synchronized episodes. See {output / 'preparation_report.json'}")
    ids = np.array([e["episode_index"] for e in episodes])
    np.random.default_rng(seed).shuffle(ids)
    val_count = (min(len(ids) - 1, max(1, round(len(ids) * val_fraction)))
                 if val_fraction > 0 and len(ids) > 1 else 0)
    val_ids = set(ids[:val_count].tolist())
    for e in episodes:
        e["split"] = "val" if e["episode_index"] in val_ids else "train"
    train = [e for e in episodes if e["split"] == "train"]
    actions = np.concatenate([np.load(output / e["cache"] / "actions.npy") for e in train])
    proprio = np.concatenate([np.load(output / e["cache"] / "proprio.npy") for e in train])
    stats = calculate_stats(actions, proprio)
    post = calculate_stats(normalize(actions, stats, "actions"), normalize(proprio, stats, "proprio"))
    write_json(output / "dataset_statistics.json", stats)
    write_json(output / "dataset_statistics_post_norm.json", post)
    manifest = {"schema_version": 1, "synthetic": False, "source": str(source), "episodes": episodes,
                "chunk_size": chunk_size, "data_fps": fps, "model_fps": 16, "joint_names": JOINT_NAMES,
                "preprocess": PREPROCESS, "camera_keys": camera_keys, "seed": seed,
                "val_fraction": val_fraction, "independent_validation": bool(val_count),
                "source_parquet_sha256": provenance, "source_video_sha256": video_hashes,
                "statistics_sha256": {n: sha256_file(output / n) for n in
                    ("dataset_statistics.json", "dataset_statistics_post_norm.json")}}
    write_json(output / "manifest.json", manifest)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-fraction", type=float, default=0.0,
                   help="Fraction of episodes held out; default 0 uses every episode for training")
    p.add_argument("--task")
    p.add_argument("--primary-camera", help="LeRobot feature used as the primary view")
    p.add_argument("--wrist-camera", help="LeRobot feature used as the wrist view")
    p.add_argument("--decoder-threads", type=int, default=2)
    args = p.parse_args()
    result = prepare(**vars(args))
    print(json.dumps({"episodes": len(result["episodes"]), "independent_validation": result["independent_validation"]}))


if __name__ == "__main__":
    main()
