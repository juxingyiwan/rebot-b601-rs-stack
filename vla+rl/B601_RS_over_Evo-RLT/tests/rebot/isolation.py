import ctypes
import errno
import os
import socket
import sys

def isolate():
    if sys.platform != 'linux':
        raise RuntimeError('This verification requires Linux seccomp; refusing an unisolated run')
    lib = ctypes.CDLL('libseccomp.so.2', use_errno=True)
    lib.seccomp_init.argtypes=[ctypes.c_uint32];lib.seccomp_init.restype=ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes=[ctypes.c_char_p];lib.seccomp_syscall_resolve_name.restype=ctypes.c_int
    lib.seccomp_rule_add.argtypes=[ctypes.c_void_p,ctypes.c_uint32,ctypes.c_int,ctypes.c_uint]
    lib.seccomp_load.argtypes=[ctypes.c_void_p]
    lib.seccomp_release.argtypes=[ctypes.c_void_p]
    ctx=lib.seccomp_init(0x7fff0000)
    if not ctx:raise RuntimeError('Cannot allocate seccomp filter')
    denied=['socket','socketpair','ioctl','execve','execveat']
    try:
        for name in denied:
            number=lib.seccomp_syscall_resolve_name(name.encode())
            error=errno.ENOTTY if name=='ioctl' else errno.EPERM
            if number<0 or lib.seccomp_rule_add(ctx,0x50000|error,number,0)!=0:
                raise RuntimeError('Cannot install rule: '+name)
        if lib.seccomp_load(ctx)!=0:raise RuntimeError('Cannot load seccomp filter')
    finally:lib.seccomp_release(ctx)
    def device_guard(event,args):
        if event=='open' and args and isinstance(args[0],(str,bytes)):
            name=os.fsdecode(args[0])
            if name.startswith('/dev/') and name not in ('/dev/null','/dev/urandom','/dev/random','/dev/zero'):
                raise PermissionError('Offline verification forbids opening devices: '+name)
    sys.addaudithook(device_guard)
    for family in [socket.AF_INET,socket.AF_CAN]:
        try:socket.socket(family,socket.SOCK_RAW if family==socket.AF_CAN else socket.SOCK_STREAM)
        except OSError as exc:
            if exc.errno!=errno.EPERM:raise
        else:raise RuntimeError('Kernel socket isolation probe failed')
    os.environ['EVO_B601_OFFLINE_SANDBOX']='1'
    return {'kernel_denied_syscalls':denied,'CAN_socket_probe':'EPERM','INET_socket_probe':'EPERM','device_open_guard':True}

