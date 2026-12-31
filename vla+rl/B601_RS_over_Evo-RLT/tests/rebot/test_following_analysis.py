import importlib.util
from pathlib import Path
import pytest

_script = Path(__file__).resolve().parents[2]/'scripts/hardware/analyze_hand_follow.py'
if not _script.is_file():
    pytest.skip('lab-only scripts/hardware/analyze_hand_follow.py absent', allow_module_level=True)
spec=importlib.util.spec_from_file_location('following_analysis', _script)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


@pytest.mark.parametrize('gain,bias,expected',[(1.,2.,'fixed_offset_better_in_sampled_range'),(.65,0.,'proportional_error_better_in_sampled_range'),(.7,1.5,'mixed_or_inconclusive')])
def test_distinguishes_offset_from_scale_without_forcing_a_choice(gain,bias,expected):
    points=[dict(target_deg=x,measured_deg=gain*x-bias) for x in (3.,6.,9.,6.,3.)]
    assert module.compare(points)['conclusion']==expected


def test_sparse_evidence_does_not_claim_a_fixed_or_proportional_error():
    assert module.compare([dict(target_deg=3.,measured_deg=1.)])['conclusion']=='insufficient_span_or_plateaus'


def test_plateaus_exclude_motion_lag_and_zero_support_floor():
    rows=[]
    for i,target in enumerate((0.,3.,6.,9.,6.,3.)):
        rows.append(dict(event='manual_applied',action={'elbow_flex.pos':-target}))
        for k in range(60):
            rows.append(dict(event='handoff_sample',phase='hand_follow',time=i*3+k*.05,
                physical_deg={'follower':[0.,0.,max(0.,target-2.)-(.5 if k<10 else 0.),0.,0.,0.,0.],
                    'leader':[0.,0.,target,0.,0.,0.,0.]}))
    result=module.analyze(rows)
    assert len(result['points'])==5 and result['fixed_offset_deg']==pytest.approx(2.)
    assert result['conclusion']=='fixed_offset_better_in_sampled_range'
