"""KS03 fixed-history diagnostic after training. No use of evaluation games."""
import json
from unittest.mock import patch

import film_hold as f

KS = f.A/'ks03'
T = '9b22eab539530fbb2b9d4e5cb7a6b3bab4a61fcdfe480a41657ef5b8b1525b8f'


def main():
    assert __debug__ and not (KS/'PAUSE').exists() and f.c.digest(KS/'complete.json')==T
    models = dict(base=f.PATHS['base'],founder=f.PATHS['g'])
    records = json.loads((KS/'complete.json').read_bytes())['records']
    for name in ('ordinary','joint','roll'):
        file = KS/name/'receipt.json'
        assert f.c.digest(file)==records[name]
        rec = json.loads(file.read_bytes())
        path = f.Path(rec['path'])
        assert f.c.digest(path)==rec['endpoint']['sha256']
        assert f.c.digest(path.with_suffix('.bin.json'))==rec['endpoint']['metadata_sha256']
        models[name] = path
    with patch.object(f,'PATHS',models):
        readout = f.hold()
    old = json.loads(f.HERE.joinpath('film_hold.json').read_bytes())
    assert readout['replay']==old['replay']
    for tick,obs in readout['ticks'].items():
        ref = old['ticks'][str(tick)]
        for key,prior in [('base','base'),('founder','g')]:
            assert obs['choices'][key]==ref['choices'][prior]
    return readout


if __name__=='__main__':
    print(json.dumps(main(),indent=2,allow_nan=False))
