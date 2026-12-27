"""Episode-local, half-open intervals for RL phases and human interventions."""

from __future__ import annotations

import json
from pathlib import Path


class EpisodeIntervalTracker:
    def __init__(self, label: str = "Human intervention"):
        self.label = label
        self._episode_index: int | None = None
        self._start_frame: int | None = None
        self._intervals: dict[int, list[dict]] = {}

    @property
    def is_active(self) -> bool:
        return self._start_frame is not None

    def __len__(self) -> int:
        return sum(len(intervals) for intervals in self._intervals.values())

    def on_episode_start(self, episode_index: int) -> None:
        if self.is_active:
            raise RuntimeError("Close the active interval before starting another episode")
        self._episode_index = episode_index
        self._intervals.setdefault(episode_index, [])

    def start(self, frame_index: int) -> None:
        if self._episode_index is None:
            raise RuntimeError("Call on_episode_start before starting an interval")
        if frame_index < 0:
            raise ValueError("Frame index must be non-negative")
        if not self.is_active:
            self._start_frame = frame_index

    def _stop(self, frame_index: int, outcome: str | None = None) -> None:
        if not self.is_active:
            return
        if frame_index < self._start_frame:
            raise ValueError("Interval end precedes its start")
        if frame_index > self._start_frame:
            interval = {"start_frame": self._start_frame, "end_frame": frame_index}
            if isinstance(self, CriticalPhaseTracker):
                interval["outcome"] = outcome
            self._intervals[self._episode_index].append(interval)
        self._start_frame = None
        self._save()

    def stop(self, frame_index: int) -> None:
        self._stop(frame_index)

    def on_episode_end(self, frame_count: int) -> None:
        self.stop(frame_count)

    def discard_episode(self, episode_index: int) -> None:
        self._intervals.pop(episode_index, None)
        if self._episode_index == episode_index:
            self._start_frame = None
        self._save()

    def serialize_episode_intervals(self, episode_index: int) -> list[dict]:
        return [dict(interval) for interval in self._intervals.get(episode_index, [])]

    def _save(self) -> None:
        pass


class CriticalPhaseTracker(EpisodeIntervalTracker):
    def __init__(self, auto_save_path: Path | None = None):
        super().__init__(label="RL phase")
        self.auto_save_path = Path(auto_save_path) if auto_save_path is not None else None

    def toggle(self, frame_index: int) -> None:
        if self.is_active:
            self.stop(frame_index)
        else:
            self.start(frame_index)

    def mark_success(self, frame_index: int) -> None:
        self._stop(frame_index, "success")

    def mark_failure(self, frame_index: int) -> None:
        self._stop(frame_index, "failure")

    def get_intervals(self) -> list[tuple[int, int, int, str | None]]:
        return [
            (episode_index, interval["start_frame"], interval["end_frame"], interval["outcome"])
            for episode_index, intervals in sorted(self._intervals.items())
            for interval in intervals
        ]

    def load_existing(self, path: Path | None = None, *, max_episode_index: int | None = None) -> int:
        src = Path(path) if path is not None else self.auto_save_path
        if src is None or not src.is_file():
            return 0
        raw = json.loads(src.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return 0
        loaded = 0
        for item in raw:
            if not isinstance(item, dict):
                continue
            ep = item.get("episode_index")
            start = item.get("start_frame")
            end = item.get("end_frame")
            if (
                not isinstance(ep, int)
                or isinstance(ep, bool)
                or not isinstance(start, int)
                or isinstance(start, bool)
                or not isinstance(end, int)
                or isinstance(end, bool)
            ):
                continue
            if ep < 0 or (max_episode_index is not None and ep >= max_episode_index):
                continue
            if end <= start:
                continue
            self._intervals.setdefault(ep, []).append(
                {"start_frame": start, "end_frame": end, "outcome": item.get("outcome")}
            )
            loaded += 1
        return loaded

    def _save(self) -> None:
        if self.auto_save_path is None:
            return
        self.auto_save_path.parent.mkdir(parents=True, exist_ok=True)
        data = [
            {"episode_index": ep, "start_frame": start, "end_frame": end, "outcome": outcome}
            for ep, start, end, outcome in self.get_intervals()
        ]
        temporary = self.auto_save_path.with_suffix(self.auto_save_path.suffix + ".tmp")
        temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.auto_save_path)
