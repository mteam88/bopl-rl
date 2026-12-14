"""Same 14 post-training histories as KC01, replacing only teacher and student."""
from pathlib import Path
from unittest.mock import patch
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'consolidate'))
import film

if __name__=='__main__':
    root = film.c.ART
    paths = dict(parent=film.PARENT,teacher=root/'ks02/film/train/checkpoints/policy-029491200.bin',
                 student=root/'kc03/round12.bin')
    assert not any((p/'PAUSE').exists() for p in (root/'kc03',root/'ks02'))
    with patch.object(film,'PATHS',paths):
        result = film.main()
    old = json.loads(Path(film.__file__).with_name('film.json').read_text())
    key = 'platform_without_beam_when_both_ready'
    assert old[key]['parent']==result[key]['parent']
    print(json.dumps(result,indent=2,allow_nan=False))
