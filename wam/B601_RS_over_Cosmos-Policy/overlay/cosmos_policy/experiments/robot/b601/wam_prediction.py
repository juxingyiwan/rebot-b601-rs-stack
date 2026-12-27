"""Optional action-conditioned world-model image payload; never changes actions."""
import time
from cosmos_policy.experiments.robot.b601.wire import encode_rgb


def request_options(body):
    enabled=body.get('return_wam',False);steps=body.get('wam_steps',1)
    if type(enabled) is not bool or type(steps) is not int or steps not in (1,2,3,5):
        raise ValueError('Invalid WAM request: return_wam is bool and wam_steps is 1/2/3/5')
    return enabled,steps


def predict_payload(policy,action_result,body):
    enabled,steps=request_options(body)
    if not enabled:return None
    started=time.monotonic()
    future=policy.predict_future(action_result,action_result['actions'],seed=body['seed'],steps=steps)
    images=future['future_image_predictions']
    return dict(protocol=1,horizon_steps=16,conditioning='predicted_full_action_chunk',
        denoising_steps=steps,seed=body['seed'],seconds=time.monotonic()-started,
        primary_image=encode_rgb(images['future_image']),wrist_image=encode_rgb(images['future_wrist_image']))
