"""Private single-use KS01 worker. No direct training invocation."""
import os
import sys
from unittest.mock import patch

import specialist as s
from specialist import engine, require

if __name__ == '__main__':
    if sys.argv[1:] != ['resolve']:
        require(len(sys.argv)==5 and sys.argv[1:3]==['run',s.NAME], 'worker arguments')
        dest = s.OUT/s.NAME
        require(os.path.samestat(os.fstat(int(sys.argv[4])),(s.A/'research-gpu.lock').stat()), 'missing lock')
        plan = s.mx.allocation(s.spec(),{})
        require(plan['pin']==sys.argv[3] and s.read(s.OUT/'plan.json')==plan, 'allocation')
        with (dest/'attempt').open('x') as marker:
            marker.write(plan['pin'])
    with patch.object(engine,'s',s):
        engine.main()
