"""Shared user-selected thermal thresholds; no device I/O."""
from .driver_limits import load

_policy=load()
DRIVER_DISABLE_C=float(_policy['temperature_limit_c'])
AUTO_HOME_C=float(_policy['automatic_home_temperature_c'])
START_UPPER_EXCLUSIVE_C=float(_policy['startup_temperature_upper_exclusive_c'])
RECORDING_READY_C=float(_policy['recording_ready_temperature_c'])
CALIBRATION_START_C=float(_policy['calibration_start_temperature_c'])

if not 0<CALIBRATION_START_C<=RECORDING_READY_C<START_UPPER_EXCLUSIVE_C==AUTO_HOME_C<DRIVER_DISABLE_C:
    raise RuntimeError('Invalid shared thermal admission/return/disable ordering')
