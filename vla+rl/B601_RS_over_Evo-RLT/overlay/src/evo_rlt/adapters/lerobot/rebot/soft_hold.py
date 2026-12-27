"""Cold, bounded static low-stiffness acceptance; no human drag authorization.

All connections, native homing, packet ownership and shutdown stay with the
existing compensation probe. This module never writes a motor register/zero.
"""
import math,time
from collections import deque
import numpy as np
from . import load_hold,reference_dose
from .position_probe import KP,KD,sample_check
from .joints import JOINTS
from .lifecycle import CommandRejected

DURATION_S=108.
FADE_START=57.
LOW_START=60.
LOW_END=66.
RESTORE_END=71.
RETURN_START=73.
CAPS=np.array([0.,2.,8.5,2.5,0.,0.])
SPEED_DEG_S=np.full(6,10.)
LOW_KP=np.full(6,15.)
LOW_KD=np.array([3.,5.,5.,3.,4.,4.])
ACTIVE=(1,2,3)
POSE_ERROR_DEG=5.
RESIDUAL_MEAN_NM=float(np.min(LOW_KP[list(ACTIVE)])*math.radians(POSE_ERROR_DEG))


def recipe(t):
    if not math.isfinite(t) or not 0<=t<=DURATION_S:raise CommandRejected('Soft hold duration exceeded')
    smooth=lambda x:(1.-math.cos(math.pi*x))/2.
    if t<32:return (*reference_dose.recipe(t)[:4],0.)
    if t>=RETURN_START:return (*reference_dose.recipe(61.+t-RETURN_START)[:4],0.)
    q=np.array(load_hold.load_plan()['reference'])
    if t<38:return q,None,0.,'soft_baseline',0.
    for start,end,hold,dose,previous in ((38.,42.,44.,.5,0.),(44.,46.,48.,.75,.5),
                                      (48.,50.,52.,1.,.75),(52.,54.,57.,1.1,1.)):
        if start<=t<end:return q,'all',previous+(dose-previous)*smooth((t-start)/(end-start)),'support_ramp',0.
        if end<=t<hold:return q,'all',dose,'support_'+str(dose),0.
    if t<LOW_START:return q,'all',1.1,'soft_fade_down',smooth((t-FADE_START)/3.)
    if t<LOW_END:return q,'all',1.1,'soft_static_hold',1.
    if t<RESTORE_END:
        alpha=1.-smooth((t-LOW_END)/5.)
        return q,'all',1.1*alpha,'soft_restore_and_withdraw',alpha
    return q,None,0.,'soft_native_settle',0.


class State:
    def __init__(self):
        self.caps=None;self.baseline=None;self.qualified=False;self.bad_since=None
    def observe(self,rows,t,q):
        ref=np.array(load_hold.load_plan()['reference']);q=np.asarray(q)
        if self.caps is None and t>=38.:
            r,positions=reference_dose.stable_window(rows,35.,38.,30,2.5)
            if any(np.any(np.asarray(x['feedforward_nm'])!=0) for x in r):raise CommandRejected('Soft-hold baseline must be zero feedforward')
            pd=np.array([x['estimated_pd_hold_nm'] for x in r]);g=np.mean([x['native_gravity_prediction_nm'] for x in r],axis=0)
            mean=np.mean(pd,axis=0);self.caps=np.zeros(6)
            for i in ACTIVE:
                if mean[i]<=.1 or g[i]<=.05 or not .5<=mean[i]/g[i]<=1.5:raise CommandRejected('Local load/model mismatch before soft hold')
                self.caps[i]=min(CAPS[i],.95*float(np.min(pd[:,i])))
            self.baseline=dict(physical_mean_deg=np.mean(positions,axis=0).tolist(),
                error_deg=(ref-np.mean(positions,axis=0)).tolist(),caps_nm=self.caps.tolist(),
                mean_pd_nm=mean.tolist(),native_torque_bound_nm=(np.max(np.abs([x['native_reported_torque_nm'] for x in r]),axis=0)[:6]+1.).tolist())
        if 38.<=t<LOW_END and self.baseline is not None:
            # Native-gain dose response applies only to the loaded axes. Once
            # Once stiffness fades, use the temporary absolute commissioning
            # envelope; the independent runtime tracking guard stays tighter.
            ids=list(ACTIVE)
            worse=t<FADE_START and np.any(np.abs(q[ids]-ref[ids])>np.abs(np.asarray(self.baseline['error_deg'])[ids])+.15)
            above=np.any(q[list(ACTIVE)]>ref[list(ACTIVE)]+.2)
            self.bad_since=(t if self.bad_since is None else self.bad_since) if worse or above else None
            if self.bad_since is not None and t-self.bad_since>=.25:raise CommandRejected('Support worsened error or exceeded demonstrated pose')
        if FADE_START<=t<LOW_END and not self.qualified:
            r,_=reference_dose.stable_window(rows,FADE_START-2.,FADE_START,20,1.7)
            pd=np.array([x['estimated_pd_hold_nm'] for x in r])
            residual=np.abs(np.mean(pd,axis=0))
            if np.max(residual[list(ACTIVE)])>RESIDUAL_MEAN_NM or np.max(np.abs(pd[:,ACTIVE]))>.6:
                raise CommandRejected('Remaining position-loop load too large to reduce stiffness: '+str(residual.tolist()))
            self.qualification=dict(remaining_pd_mean_nm=residual.tolist(),remaining_pd_peak_nm=np.max(np.abs(pd),axis=0).tolist(),low_position_kp=LOW_KP.tolist())
            self.qualified=True
        if FADE_START<=t<LOW_END and np.max(np.abs(q[:6]-ref[:6]))>POSE_ERROR_DEG:
            raise CommandRejected(f'Low-stiffness hold left the {POSE_ERROR_DEG:.1f}-degree demonstrated-pose envelope')
    def frame(self,t,q,model):
        target,axis,fraction,phase,alpha=recipe(t);ff=np.zeros(6)
        if axis is not None and fraction>0:
            if self.caps is None:raise CommandRejected('No same-run load baseline')
            for i in ACTIVE:
                if model[i]<=0:raise CommandRejected('Wrong support direction')
                ff[i]=min(float(model[i])*fraction,float(self.caps[i]))
        if alpha>0 and t<LOW_END and not self.qualified:raise CommandRejected('Low gains forbidden before support qualification')
        kp=(1.-alpha)*np.array(KP)+alpha*LOW_KP
        kd=(1.-alpha)*np.array(KD)+alpha*LOW_KD
        if self.baseline is not None and 38.<=t<RESTORE_END:
            predicted=kp*np.deg2rad(target[:6]-np.asarray(q)[:6])+ff
            bounds=np.array(self.baseline['native_torque_bound_nm'])
            if np.any(np.abs(predicted[list(ACTIVE)])>bounds[list(ACTIVE)]):
                raise CommandRejected('Predicted P plus feedforward exceeded same-run load margin')
        return target,ff,phase,fraction,model,kp,kd


def plan(*,execute=False):
    p=reference_dose.plan(execute=execute);p.update(stage='soft-hold',duration_s=DURATION_S,
        gravity_compensation='bounded local support then qualified static stiffness reduction; no manual mode',
        dose_fractions=[.5,.75,1.,1.1],same_run_pd_fraction_cap=.95,feedforward_caps_nm=CAPS.tolist(),
        low_position_kp=LOW_KP.tolist(),low_position_kd=LOW_KD.tolist(),low_hold_window_s=[LOW_START,LOW_END],
        residual_pd_before_fade_nm=RESIDUAL_MEAN_NM,human_push_allowed=False)
    p.pop('combined_window_s',None);p.pop('cool_start_temperature_c',None)
    from .feedback import TEMPERATURE_LIMIT_C
    p['stop']['temperature_c']=TEMPERATURE_LIMIT_C
    p['temperature_policy']='same shared feedback guard as follower; no probe-specific temperature limits'
    p['assessment']['window_s']=4.
    p['stop']['encoder_speed_deg_s']=SPEED_DEG_S.tolist()
    return p


def effect_result(rows):
    try:
        r,q=reference_dose.stable_window(rows,LOW_END-4.,LOW_END,50,3.5)
        ref=np.array(load_hold.load_plan()['reference']);error=q-ref;maximum=np.max(np.abs(error),axis=0)
        low=all(np.allclose(x['position_kp'],LOW_KP,rtol=0,atol=1e-8) for x in r)
        return dict(soft_static=dict(passed=bool(low and np.all(maximum[:6]<=POSE_ERROR_DEG) and maximum[6]<=.5),
            reference_deg=ref.tolist(),measured_mean_deg=np.mean(q,axis=0).tolist(),
            mean_error_deg=np.mean(error,axis=0).tolist(),max_abs_error_deg=maximum.tolist(),
            peak_to_peak_deg=np.ptp(q,axis=0).tolist(),mean_ff_nm=np.mean([x['feedforward_nm'] for x in r],axis=0).tolist(),
            position_kp=LOW_KP.tolist(),native_motor_kd=LOW_KD.tolist(),samples=len(r),
            hand_drag_or_release_hover_accepted=False,contact_clearance_verified=False,gravity_model_commissioned=False))
    except (CommandRejected,KeyError,ValueError) as exc:return dict(soft_static=dict(passed=False,reason=str(exc)))


def run(robot,emit,stop):
    from .native_manual import NativeManualSender
    from .native_homing import homing_deadline
    from .compensation_probe import NativeWireAudit
    class Wire(NativeWireAudit):
        def check(self):
            for _ in range(128):
                m=self.bus.recv(timeout=0)
                if m is None:break
                if m.is_error_frame:raise CommandRejected('CAN error in soft-hold wire audit')
                if not m.is_extended_id or m.is_remote_frame:continue
                d=self.decode(m.arbitration_id,bytes(m.data))
                if d is None:continue
                i=d['motor_id']-1
                if i<6:
                    a=(KP[i]-d['kp'])/(KP[i]-LOW_KP[i]);want=(1-a)*KD[i]+a*LOW_KD[i]
                    if not -.003<=a<=1.003 or abs(d['kd']-want)>.015:raise CommandRejected('Wire gains outside native-to-soft interpolation')
                elif abs(d['kp'])>.01 or abs(d['kd']-1.5)>.003:raise CommandRejected('Changed native gripper gains')
                cap=CAPS[i] if i<6 else 3.5
                if abs(d['ff_nm'])>cap+.002:raise CommandRejected('Wire feedforward beyond soft-hold cap')
                self.seen.add(i+1);self.last[str(i+1)]=d;self.peak_ff[str(i+1)]=max(self.peak_ff.get(str(i+1),0.),abs(d['ff_nm']))
    sender=NativeManualSender(robot);scope=robot._compensation_probe;state=scope.soft_state
    wire=Wire(robot.config.port,caps=CAPS);rows=[];history=deque();previous=None;applied=np.zeros(7);applied_kp=np.array(KP);applied_kd=np.array(KD);applied_ff=np.zeros(6);start=time.monotonic();announced=False;qualified_announced=False
    emit('compensation_probe_started',plan=plan(execute=True),gravity_reference_verified=False)
    try:
        while True:
            if stop.is_set():raise CommandRejected('Soft hold stopped by operator/peer')
            t=time.monotonic()-start
            if t>DURATION_S:break
            with homing_deadline(.4):
                q,health=robot.sft_home.feedback().refresh_disabled()
                from .manual_control import thermal_pretrip
                if health.get('temperature_max') is not None:thermal_pretrip(float(health['temperature_max']),'soft_hold')
                target=recipe(t)[0];emit('compensation_probe_observation',elapsed_s=t,phase=recipe(t)[3],physical_deg=np.asarray(q).tolist(),target_physical_deg=target.tolist(),health=health)
                q=sample_check(q,target,previous,tracking_error_deg=load_hold.TRACKING_DEG)
                history.append((t,q.copy()))
                while len(history)>1 and t-history[0][0]>.2:history.popleft()
                dt=t-history[0][0];v=(q-history[0][1])/dt if dt>=.05 else np.zeros(7)
                if np.any(np.abs(v[:6])>SPEED_DEG_S) or abs(v[6])>20:raise CommandRejected('Soft-hold encoder speed exceeded: '+str(v.tolist()))
                wire.check()
                if t>=2 and wire.seen!=set(range(1,8)):raise CommandRejected('Missing native wire observations')
                state.observe(rows,t,q)
                if state.qualified and not qualified_announced:
                    emit('soft_hold_qualified',**state.qualification);qualified_announced=True
                if state.baseline is not None and not announced:emit('soft_hold_baseline',**state.baseline);announced=True
                target,ff,phase,fraction,model=scope.prepare_frame(t,q);kp,kd=scope.pending[2:4]
                sender.prepare(target,kp=kp,kd=kd,gravity=ff,gripper_kp=robot.config.gripper_mit_kp,
                    gripper_kd=robot.config.gripper_mit_kd,gripper_feedforward_limit=robot.config.gripper_mit_torque_limit)
                sender.send();torques=[float(robot.motors[j].get_state().torq) for j in JOINTS]
                if not np.isfinite(torques).all():raise CommandRejected('Invalid native torque feedback')
            r=dict(elapsed_s=t,phase=phase,fraction=fraction,physical_deg=q.tolist(),target_physical_deg=target.tolist(),
                native_gravity_prediction_nm=model.tolist(),feedforward_nm=ff.tolist(),
                estimated_pd_hold_nm=(applied_kp*np.deg2rad(applied[:6]-q[:6])).tolist(),pd_target_physical_deg=applied.tolist(),
                position_kp=list(applied_kp),position_kd=list(applied_kd),commanded_position_kp=list(kp),commanded_position_kd=list(kd),applied_feedforward_nm=applied_ff.tolist(),feedback_age_s=[health['feedback_age_max']]*6,
                diagnostic_encoder_velocity_deg_s=v.tolist(),native_reported_torque_nm=torques,health=health)
            rows.append(r);emit('compensation_probe_sample',**r);previous=q.copy();applied=target.copy();applied_kp=np.array(kp);applied_kd=np.array(kd);applied_ff=ff.copy();time.sleep(.05)
        emit('compensation_probe_complete',samples=len(rows),wire_gains_verified=sorted(wire.seen),last_wire_commands=wire.last,wire_peak_feedforward_nm=wire.peak_ff)
    except BaseException as exc:emit('compensation_probe_rejected',error=f'{type(exc).__name__}: {exc}',wire_gains_verified=sorted(wire.seen));raise
    finally:sender.reset();scope.pending=None;wire.close()
