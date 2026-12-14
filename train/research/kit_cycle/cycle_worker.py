"""Keep the D01 pins intact. Change the engine's specific bootstrap reference only."""
import os
import sys
from unittest.mock import patch

import train_cycle as s


class JobSource:
    def __getattr__(self,name):
        return getattr(s.rsp,name)

    def pins(self):
        return dict(models={'142b':dict(s.IDENTITY,path=str(s.PARENT.relative_to(s.ROOT)))})


if __name__=='__main__':
    if sys.argv[1:]!=['resolve']:
        s.require(len(sys.argv)==5 and sys.argv[1]=='run' and sys.argv[2] in s.ARMS,'job')
        s.require(os.path.samestat(os.fstat(int(sys.argv[4])),(s.A/'research-gpu.lock').stat()),'lock')
        plan = s.mx.allocation(s.spec(),dict(kc01=s.SEAL))
        s.require(plan['pin']==sys.argv[3] and s.read(s.OUT/'plan.json')==plan,'allocation')
        with (s.OUT/sys.argv[2]/'attempt').open('x') as marker:
            marker.write(plan['pin'])
    with patch.multiple(s.engine,s=s,rsp=JobSource()):
        s.engine.main()
