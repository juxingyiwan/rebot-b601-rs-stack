import json
import time
from types import SimpleNamespace
import cv2
import numpy as np
import pytest
from apriltag_align_live import Tracker, parse_args, create_app
from partial_tag_tracking import PartialTagTracking
from pair_image_reference import validate_pair
from test_alignment import make_tracker, feed, render_tag


REFERENCE = np.array([[[240,420],[300,420],[300,480],[240,480]],
                      [[900,260],[960,260],[960,320],[900,320]]], dtype=float)


def pair_tracker(tmp_path):
    return Tracker(parse_args(['--camera','/dev/pair-test','--data-dir',str(tmp_path),'--dual-image-reference']))


def render_pair(points=REFERENCE):
    marker=cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),0,200)
    frame=np.full((720,1280),255,np.uint8)
    for p in points:
        h=cv2.getPerspectiveTransform(np.array([[0,0],[199,0],[199,199],[0,199]],np.float32),np.asarray(p,np.float32))
        frame=np.minimum(frame,cv2.warpPerspective(marker,h,(1280,720),borderValue=255))
    return cv2.cvtColor(frame,cv2.COLOR_GRAY2BGR)


def synthetic_detection(t, points, count=15):
    t.detector=SimpleNamespace(detectMarkers=lambda frame:([np.asarray(p,np.float32).reshape(1,4,2)+24 for p in points],
                                                          np.zeros((len(points),1),np.int32) if len(points) else None,[]))
    feed(t,render_pair(points),count)


def test_real_decoder_accepts_two_identical_ids_without_roi(tmp_path):
    t=pair_tracker(tmp_path)
    feed(t,render_pair())
    assert t.state['valid'] and t.state['stable'] and t.state['pair_count']==2
    t.action('pair_goal',{})
    feed(t,render_pair())
    assert t.goal['kind']=='image_pair' and np.asarray(t.goal['corners']).shape==(2,4,2)
    assert t.state['image_matched']
    assert not t.marker_region.roi


@pytest.mark.parametrize('movement',['translation','rotation','scale','one_tag'])
def test_reference_stays_absolute_when_camera_image_moves(tmp_path,movement):
    t=pair_tracker(tmp_path)
    synthetic_detection(t,REFERENCE);t.action('pair_goal',{})
    saved=t.goal_path().read_bytes();frozen=json.loads(saved)['corners']
    if movement=='translation':
        moved=REFERENCE+[45,-28]
    elif movement=='rotation':
        a=np.deg2rad(12);r=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
        moved=(REFERENCE-[640,360])@r.T+[640,360]
    elif movement=='scale':
        moved=(REFERENCE-[640,360])*1.18+[640,360]
    else:
        moved=REFERENCE.copy();moved[1]+=[0,25]
    synthetic_detection(t,moved)
    assert t.state['valid'] and t.state['stable']
    assert not t.state['image_matched'] and t.state['worst_corner_px']>20
    assert np.allclose(t.state['current_markers'],moved)
    assert t.goal['corners']==frozen and t.goal_path().read_bytes()==saved
    if movement=='translation':
        assert t.state['pair_comparison'][0]['delta_to_reference_px']==pytest.approx([-45,28])
    synthetic_detection(t,REFERENCE)
    assert t.state['image_matched'] and t.state['worst_corner_px']<.001
    assert t.goal_path().read_bytes()==saved


def test_detection_order_does_not_swap_reference_boxes(tmp_path):
    t=pair_tracker(tmp_path)
    synthetic_detection(t,REFERENCE);t.action('pair_goal',{})
    synthetic_detection(t,REFERENCE[::-1]+[6,0])
    assert np.allclose(t.state['current_markers'],REFERENCE+[6,0])
    assert t.state['pair_comparison'][0]['delta_to_reference_px']==pytest.approx([-6,0])


def test_reference_is_drawn_at_same_pixels_even_when_all_tags_lost(tmp_path):
    t=pair_tracker(tmp_path)
    synthetic_detection(t,REFERENCE);t.action('pair_goal',{})
    saved=t.goal_path().read_bytes()
    t.detector=SimpleNamespace(detectMarkers=lambda f:([],None,[]))
    t.pair_tracker.partial.reset()
    out=t.process(np.full((720,1280,3),255,np.uint8),time.monotonic())
    assert not t.state['valid'] and not t.state['image_matched']
    # Cyan reference lines at both old top edges survive detection loss.
    for x,y in [(245,420),(905,260)]:
        assert out[y,x,0]>200 and out[y,x,1]>150 and out[y,x,2]<100
    assert t.goal_path().read_bytes()==saved


def test_sensor_edge_is_no_longer_an_automatic_rejection(tmp_path):
    t=pair_tracker(tmp_path)
    points=REFERENCE.copy();points[0]+=[-239,-420]
    synthetic_detection(t,points)
    assert t.state['valid'] and t.state['stable']
    t.action('pair_goal',{})
    assert np.allclose(t.goal['corners'][0],points[0])


def test_padding_detects_tag_with_almost_no_white_margin(tmp_path):
    t=pair_tracker(tmp_path)
    points=REFERENCE.copy();points[0]+=[-239,-419]
    feed(t,render_pair(points))
    assert t.state['valid'] and t.state['pair_count']==2


def test_manual_reference_can_be_saved_without_any_decodable_tags(tmp_path):
    t=pair_tracker(tmp_path)
    blank=np.full((720,1280,3),255,np.uint8)
    feed(t,blank)
    assert not t.state['valid']
    t.action('pair_manual_goal',dict(corners=REFERENCE.tolist(),image_size=[1280,720]))
    assert t.goal['geometry']=='bounds' and t.goal['source']=='manual_visible_boxes'
    synthetic_detection(t,REFERENCE+[10,4])
    assert t.state['pair_comparison'][0]['delta_to_reference_px']==pytest.approx([-10,-4])
    assert not t.state['image_matched']


def test_old_single_reference_never_silently_becomes_two(tmp_path):
    t=make_tracker(tmp_path,False)
    feed(t,render_tag());t.action('orientation_goal',{})
    saved=t.goal_path().read_bytes()
    pair=Tracker(parse_args(['--camera','/dev/test','--data-dir',str(tmp_path),'--dual-image-reference']))
    feed(pair,render_pair())
    assert pair.goal is None and pair.saved_goal_summary()['kind']=='image'
    assert pair.goal_path().read_bytes()==saved
    result=pair.action('pair_goal',{})
    from pathlib import Path
    assert Path(result['backup']['file']).read_bytes()==saved
    assert pair.goal['kind']=='image_pair'


def test_reference_is_loaded_after_restart_and_cannot_save_stale_frame(tmp_path):
    t=pair_tracker(tmp_path)
    synthetic_detection(t,REFERENCE);t.action('pair_goal',{})
    saved=t.goal_path().read_bytes()
    t=pair_tracker(tmp_path)
    synthetic_detection(t,REFERENCE+[12,0])
    assert np.allclose(t.goal['corners'],REFERENCE)
    assert not t.state['image_matched']
    t.frame_time=time.monotonic()-2
    for action,payload in [('pair_goal',{}),('pair_manual_goal',{'corners':REFERENCE.tolist(),'image_size':[1280,720]})]:
        with pytest.raises(ValueError):t.action(action,payload)
    s=t.snapshot()
    assert 'current_markers' not in s and 'pair_comparison' not in s
    assert t.goal_path().read_bytes()==saved


def test_failed_backup_preserves_active_pair_and_saved_file(tmp_path):
    t=pair_tracker(tmp_path)
    synthetic_detection(t,REFERENCE);t.action('pair_goal',{})
    synthetic_detection(t,REFERENCE+[20,0])
    old=t.goal;before=t.goal_path().read_bytes()
    (t.goal_path().parent/'history').write_text('not a directory')
    with pytest.raises(OSError):t.action('pair_goal',{})
    assert t.goal is old and t.goal_path().read_bytes()==before


def test_partial_texture_tracking_continues_short_occlusion_then_expires():
    tracker=PartialTagTracking(max_age=2)
    first=render_pair()
    tracker.update(first,list(REFERENCE),1.)
    moved=REFERENCE+[3,2]
    second=render_pair(moved)
    # Cover the corner so decoding can fail; use only surviving texture.
    second[415:444,234:262]=255
    points,estimated=tracker.update(second,[moved[1]],1.05)
    assert len(points)==2 and estimated.count(True)==1
    tracked=points[estimated.index(True)]
    assert np.max(np.linalg.norm(tracked-moved[0],axis=1))<2
    points,estimated=tracker.update(second,[moved[1]],3.1)
    assert len(points)==1 and not any(estimated)


def test_empty_image_does_not_hallucinate_tracked_tags():
    tracker=PartialTagTracking()
    tracker.update(render_pair(),list(REFERENCE),1.)
    points,_=tracker.update(np.full((720,1280,3),255,np.uint8),[],1.05)
    assert not points


def test_invalid_or_invisible_pair_reference_rejected():
    for points in [[],[REFERENCE[0].tolist()],np.full((2,4,2),np.nan),REFERENCE*100]:
        with pytest.raises(ValueError):validate_pair(points,[1280,720])


def test_dual_page_has_fixed_reference_controls_and_no_roi(tmp_path):
    t=pair_tracker(tmp_path)
    html=create_app(t).test_client().get('/').get_data(as_text=True)
    assert '双码固定参考' in html and '手动框定两个参考' in html
    assert 'selection_roi' not in html and 'drawCompare' not in html
