"""Audit-only kernel CAN isolation; permits CPU/CUDA and file video tests."""
import ctypes
import errno
import os
import shutil
import socket
import sys


def install():
    if sys.platform != 'linux':
        raise RuntimeError('Offline robot verification requires Linux seccomp')
    class Compare(ctypes.Structure):
        _fields_=[('arg',ctypes.c_uint),('op',ctypes.c_int),('a',ctypes.c_uint64),('b',ctypes.c_uint64)]
    lib=ctypes.CDLL('libseccomp.so.2',use_errno=True)
    lib.seccomp_init.argtypes=[ctypes.c_uint32];lib.seccomp_init.restype=ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes=[ctypes.c_char_p];lib.seccomp_syscall_resolve_name.restype=ctypes.c_int
    lib.seccomp_rule_add_array.argtypes=[ctypes.c_void_p,ctypes.c_uint32,ctypes.c_int,ctypes.c_uint,ctypes.POINTER(Compare)]
    lib.seccomp_load.argtypes=[ctypes.c_void_p];lib.seccomp_release.argtypes=[ctypes.c_void_p]
    context=lib.seccomp_init(0x7fff0000)
    assert context
    try:
        for family in [socket.AF_CAN,socket.AF_PACKET]:
            comparison=Compare(0,4,int(family),0)
            assert lib.seccomp_rule_add_array(context,0x50000|errno.EPERM,lib.seccomp_syscall_resolve_name(b'socket'),1,ctypes.byref(comparison))==0
        assert lib.seccomp_load(context)==0
    finally:lib.seccomp_release(context)
    try:socket.socket(socket.AF_CAN,socket.SOCK_RAW,socket.CAN_RAW)
    except OSError as exc:assert exc.errno==errno.EPERM
    else:raise RuntimeError('CAN isolation failed')
    def audit(event,args):
        if event=='open' and args and isinstance(args[0],(str,bytes)):
            path=os.fsdecode(args[0])
            if path.startswith(('/dev/ttyUSB','/dev/ttyACM','/dev/serial/','/dev/pcan','/dev/video')):
                raise PermissionError('Hardware device access forbidden in this audit: '+path)
    sys.addaudithook(audit)
    return {'CAN_socket':'EPERM','AF_PACKET_socket':'denied','camera_and_serial_open':'denied'}


def verify():
    from pathlib import Path
    import time
    root = Path(__file__).resolve().parents[3]
    output = root/'runs/rebot_verification'/str(time.time_ns())
    output.mkdir(parents=True, exist_ok=False)
    os.environ.update(PYTEST_DISABLE_PLUGIN_AUTOLOAD='1', HF_HUB_OFFLINE='1',
                      HF_DATASETS_OFFLINE='1', OMP_NUM_THREADS='1')
    isolation = install()
    import json
    (output/'isolation.json').write_text(json.dumps(isolation, indent=2)+'\n')
    import pytest
    tests = [root/'tests/rebot', root/'tests/rlt/test_intervention_blend.py',
             root/'tests/rlt/test_record_entrypoint.py', root/'tests/rlt/test_record_online_replay.py',
             root/'tests/rlt/test_terminal_keyboard.py']
    try:
        return pytest.main(['-q', '--tb=short', '--maxfail=1', '--junitxml', str(output/'results.xml'), '-p', 'no:cacheprovider',
                            '--basetemp', str(output/'pytest_tmp'), *map(str, tests)])
    finally:
        shutil.rmtree(output/'pytest_tmp', ignore_errors=True)
