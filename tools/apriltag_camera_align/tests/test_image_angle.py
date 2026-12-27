import time
import numpy as np
import pytest
from image_angle import pair_line_angle
from test_pair_image_reference import pair_tracker, synthetic_detection, REFERENCE


def rotate(points, degrees):
    a=np.radians(degrees)
    rotation=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    return (points-[640,360])@rotation.T+[640,360]


@pytest.mark.parametrize('degrees',[0,12,-12,45,-45,89,-89])
def test_clockwise_angle_and_opposite_correction(degrees):
    result=pair_line_angle(rotate(REFERENCE,degrees),REFERENCE)
    assert result['valid']
    assert result['deviation_deg']==pytest.approx(degrees)
    assert result['correction_deg']==pytest.approx(-degrees)


def test_translation_and_uniform_scale_do_not_masquerade_as_rotation():
    assert pair_line_angle(REFERENCE+[30,-90],REFERENCE)['deviation_deg']==0
    assert pair_line_angle(REFERENCE*1.2+[30,-90],REFERENCE)['deviation_deg']==0


def test_identical_id_permutation_and_180_degree_line_wrap():
    current=rotate(REFERENCE,12)
    assert pair_line_angle(current[::-1],REFERENCE)['deviation_deg']==pytest.approx(12)
    assert pair_line_angle(rotate(REFERENCE,179),REFERENCE)['deviation_deg']==pytest.approx(-1)
    assert pair_line_angle(rotate(REFERENCE,-179),REFERENCE)['deviation_deg']==pytest.approx(1)


def test_close_or_missing_centers_never_produce_an_angle():
    close=REFERENCE.copy();close[1]=close[0]+[10,0]
    for bad in [[],np.full((2,4,2),np.nan),close]:
        assert not pair_line_angle(bad,REFERENCE)['valid']


def test_rotation_display_does_not_move_reference_or_change_alignment_rules(tmp_path):
    t=pair_tracker(tmp_path)
    synthetic_detection(t,REFERENCE);t.action('pair_goal',{})
    old=t.goal_path().read_bytes()
    synthetic_detection(t,rotate(REFERENCE,12))
    assert t.state['image_angle']['deviation_deg']==pytest.approx(12,abs=.001)
    assert not t.state['image_matched'] and t.goal_path().read_bytes()==old
    synthetic_detection(t,REFERENCE+[20,0])
    assert t.state['image_angle']['deviation_deg']==pytest.approx(0)
    assert not t.state['image_matched']  # Zero angle is not a matching camera view.
    t.frame_time=time.monotonic()-2
    assert 'image_angle' not in t.snapshot()
    t.action('camera_stop',{})
    assert 'image_angle' not in t.snapshot()


def test_manual_or_tracked_centers_are_labelled_approximate():
    assert pair_line_angle(REFERENCE,REFERENCE,approximate=True)['approximate']
