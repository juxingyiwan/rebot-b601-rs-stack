"""Save model input/future pairs and render after hardware has disconnected."""
import json
from pathlib import Path

import cv2
import numpy as np
from wire import decode_rgb


def validate_prediction(prediction, steps):
    if (not isinstance(prediction,dict) or prediction.get('protocol')!=1
            or prediction.get('horizon_steps')!=16 or prediction.get('denoising_steps')!=steps
            or prediction.get('conditioning')!='predicted_full_action_chunk'):
        raise ValueError('Missing or incompatible WAM future prediction; upgrade the policy server')
    images={k:decode_rgb(prediction[k]) for k in ('primary_image','wrist_image')}
    if any(v.shape!=(224,224,3) for v in images.values()):
        raise ValueError('Expected 224x224 WAM RGB predictions')
    return images


def save_pair(directory,index,observation,response,*,generation,execution_horizon,steps):
    prediction=response['wam'];images=validate_prediction(prediction,steps)
    folder=Path(directory)/'wam';folder.mkdir(exist_ok=True)
    name=f'query_{index:05d}'
    arrays=dict(current_primary=observation['primary_image'],current_wrist=observation['wrist_image'],
        future_primary=images['primary_image'],future_wrist=images['wrist_image'])
    if any(v.dtype!=np.uint8 or v.shape!=(224,224,3) for v in arrays.values()):
        raise ValueError('WAM current panels must be the exact policy input RGB')
    np.savez_compressed(folder/(name+'.npz'),**arrays)
    metadata=dict(query_index=index,request_id=response['request_id'],captured_at=response['captured_at'],
        generation=generation,model_sha256=response['model_sha256'],adapter_version=response.get('adapter_version','base'),
        planned_actions=16,execution_horizon=execution_horizon,
        **{k:v for k,v in prediction.items() if k not in ('primary_image','wrist_image')})
    (folder/(name+'.json')).write_text(json.dumps(metadata,indent=2))
    return metadata


def panel_frame(arrays,metadata):
    # Layout is always camera rows x current/predicted columns; RGB remains unflipped.
    canvas=np.zeros((536,448,3),np.uint8)
    for key,x,y in (('current_primary',0,30),('future_primary',224,30),
                    ('current_wrist',0,284),('future_wrist',224,284)):
        canvas[y:y+224,x:x+224]=arrays[key]
    labels=[('Third: current',5,20),('WAM future t+16',229,20),
            ('Wrist: current',5,274),('WAM future t+16',229,274)]
    for label,x,y in labels:cv2.putText(canvas,label,(x,y),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1,cv2.LINE_AA)
    footer=f"query={metadata['query_index']} | planned=16, execute={metadata['execution_horizon']} | 1 query/frame"
    cv2.putText(canvas,footer,(5,526),cv2.FONT_HERSHEY_SIMPLEX,.35,(255,255,255),1,cv2.LINE_AA)
    return canvas


def render_rollout(directory,*,fps=2):
    directory=Path(directory);folder=directory/'wam'
    entries=[]
    for path in sorted(folder.glob('query_*.json')):
        metadata=json.loads(path.read_text())
        if metadata['generation']>=0:entries.append((path,metadata))
    if not entries:return dict(saved=False,reason='No post-home WAM predictions',frames=0)
    output=directory/'wam_comparison.mp4'
    writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'mp4v'),fps,(448,536))
    if not writer.isOpened():raise RuntimeError('Could not open WAM MP4 recorder')
    try:
        for path,metadata in entries:
            with np.load(path.with_suffix('.npz'),allow_pickle=False) as arrays:
                writer.write(cv2.cvtColor(panel_frame(arrays,metadata),cv2.COLOR_RGB2BGR))
    finally:writer.release()
    result=dict(saved=True,path=str(output),frames=len(entries),fps=fps,
        layout='rows=third_person,wrist; columns=current,WAM_future',
        timing='one prediction query per frame; playback FPS is not physical control FPS',
        horizon_steps=16,conditioning='predicted_full_action_chunk',
        frame_metadata=[metadata for _,metadata in entries])
    (folder/'video_manifest.json').write_text(json.dumps(result,indent=2))
    return {k:v for k,v in result.items() if k!='frame_metadata'}
