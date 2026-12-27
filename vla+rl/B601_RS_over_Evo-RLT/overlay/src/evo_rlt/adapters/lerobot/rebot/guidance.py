"""Shared six-axis controller for the supervised probe and recording owner."""
import numpy as np

from .deflection_guide import (DeflectionGuide, YIELD_NM, LIGHT_YIELD_NM,
    LIGHT_KD, LIGHT_DAMPING_BEGIN_DEG_S, LIGHT_DAMPING_FULL_DEG_S)
from .manual_control import HandGuideDamping, smooth
from .position_probe import KP, KD
from .thermal_policy import AUTO_HOME_C,START_UPPER_EXCLUSIVE_C

SCHEMA = 'evo-rlt.b601-deflection-profile.v3'
CONTROLLER = 'native_deflection_wrist_light_v4'


def accepted_parameters():
    """Current control contract."""
    return dict(controller=CONTROLLER, manual_kp=list(KP), damping=LIGHT_KD.tolist(),
        yield_torque_proxy_nm=LIGHT_YIELD_NM.tolist(),
        damping_begin_deg_s=LIGHT_DAMPING_BEGIN_DEG_S.tolist(),
        damping_full_deg_s=LIGHT_DAMPING_FULL_DEG_S.tolist(),
        transition_seconds=0.5, entry_hold_seconds=0.0, target_speed_deg_s=120.,
        raw_speed_limit_deg_s=240., filtered_speed_limit_deg_s=180.,
        thermal_pretrip_c=AUTO_HOME_C, start_max_temperature_c=START_UPPER_EXCLUSIVE_C,
        feedforward_torque_caps_nm=[36.,36.,36.,14.,14.,14.])


def validate_parameters(data):
    for key in ('manual_kp', 'damping', 'yield_torque_proxy_nm', 'feedforward_torque_caps_nm'):
        supplied = data.get(key)
        flat = np.asarray(supplied)
        if flat.dtype.kind not in 'fi' or flat.shape != (6,) or not np.isfinite(flat).all():
            raise ValueError('Deflection profile invalid shape/type: ' + key)
        if key == 'manual_kp':
            if np.any(flat < 0):
                raise ValueError('Deflection profile negative Kp: ' + key)
        elif np.any(flat <= 0):
            raise ValueError('Deflection profile requires positive values: ' + key)
    if data.get('gripper_mode') not in ('native_hold', 'passive_native_damping'):
        raise ValueError('Unsupported gripper_mode: ' + repr(data.get('gripper_mode')))


def entry_frame(age, origin, full_ff, *, guide_kp=KP, guide_kd=LIGHT_KD, transition_seconds=0.5):
    """Smooth entry ramp from native position hold to compliant hand guidance."""
    base, old_target, old_ff, old_kp, old_kd = origin
    a=smooth(age/max(float(transition_seconds), 0.05))
    kp=(1-a)*old_kp+a*np.asarray(guide_kp)
    kd=(1-a)*old_kd+a*np.asarray(guide_kd)
    ff=(1-a)*old_ff+a*full_ff
    initial_spring=old_kp*np.deg2rad(old_target[:6]-base[:6])
    target=base.copy()
    target[:6]+=np.rad2deg((1-a)*initial_spring/kp)
    return target,ff,kp,kd


class SupportedGuidance:
    def __init__(self, target, bounds, *, light=True, max_speed_deg_s=120.0):
        self.light=light
        self.guide=DeflectionGuide(target,kp=KP,
            yield_nm=LIGHT_YIELD_NM if light else YIELD_NM,bounds=bounds,
            max_speed_deg_s=max_speed_deg_s)
        self.damping=(HandGuideDamping(floor=LIGHT_KD,
            begin_deg_s=LIGHT_DAMPING_BEGIN_DEG_S,
            full_deg_s=LIGHT_DAMPING_FULL_DEG_S) if light else None)

    @property
    def state(self):
        return self.guide.state

    @property
    def force_proxy_nm(self):
        return self.guide.force_proxy_nm

    def frame(self,t,q,speed,full_ff,*,allow_follow):
        target=self.guide.update(t,q,speed,allow_follow=allow_follow)
        kd=self.damping.update(t,speed) if self.light else np.array(KD)
        return target,np.asarray(full_ff).copy(),np.array(KP),kd
