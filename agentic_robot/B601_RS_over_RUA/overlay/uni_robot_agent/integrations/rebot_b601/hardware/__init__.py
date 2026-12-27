"""B601-RS hardware drivers, identity verification, cameras, and fake simulator.

All native CAN/USB/OpenCV imports stay lazy inside module functions and classes so
importing this package never opens hardware or requires native runtimes.
"""

from .protocol import B601HardwareProtocol, HardwareSnapshot, MotionReceipt, ShutdownReport

__all__ = [
    "B601HardwareProtocol",
    "HardwareSnapshot",
    "MotionReceipt",
    "ShutdownReport",
]
