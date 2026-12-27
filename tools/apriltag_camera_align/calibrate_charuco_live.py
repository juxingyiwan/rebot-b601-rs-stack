#!/usr/bin/env python3
"""Use the same browser UI, with ChArUco capture enabled on startup."""
import sys
import apriltag_align_live as live

OriginalTracker = live.Tracker


class CalibrationTracker(OriginalTracker):
    def __init__(self, args):
        super().__init__(args)
        self.calibration_mode = True


if __name__ == '__main__':
    live.Tracker = CalibrationTracker
    live.main()
