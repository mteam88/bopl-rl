"""Resource check for single-GPU screens on the desktop, not a GPU lock."""
import os
import subprocess

SUNSHINE = 'app-dev.lizardbyte.app.Sunshine.service'


def available(*, allow_self=False):
    def smi(query):
        return subprocess.check_output(['nvidia-smi', '-i', '0', '--format=csv,noheader,nounits',
                                        '--query-' + query], text=True, timeout=10).strip()
    if int(smi('gpu=memory.free')) <= 7600:
        raise ValueError('low GPU memory')
    for row in smi('compute-apps=pid,process_name,used_memory').splitlines():
        fields = [s.strip() for s in row.split(',')]
        if len(fields) == 3:
            pid, name, mib = fields
            if allow_self and pid == str(os.getpid()):
                continue
            # The always-on desktop capture service holds a small CUDA context
            # even with zero GPU utilization. Never stop it or allow by name alone.
            if (name == '/usr/bin/sunshine' and pid.isdecimal() and int(pid) > 0
                    and mib.isdecimal() and int(mib) <= 256):
                identity = subprocess.check_output(['systemctl', '--user', 'show', SUNSHINE,
                    '-p', 'MainPID', '-p', 'ActiveState'], text=True, timeout=10,
                    env={'PATH': '/usr/bin:/bin', 'XDG_RUNTIME_DIR': f'/run/user/{os.getuid()}'})
                if set(identity.splitlines()) == {'MainPID='+pid, 'ActiveState=active'}:
                    continue
        raise ValueError('other GPU compute job or unknown utilization: '+row)
