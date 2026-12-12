"""Post-hoc episode sensitivity. Reproduce SC01, keep every window, no new actions."""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import resource
import sys
from unittest.mock import patch

import check

HERE = Path(__file__).resolve().parent
REPORT = 'afff6b6d825fa4750ca59d24d0e8aa1f367ba47ac54cf8a9775dc846e7d7bdcf'


def summarize(episodes):
    def part(rows):
        totals = sum((e['counts'] for e in rows), Counter())
        effects = ['skipped_lower','comparable','maximal_creates','priority_miss_active','active_chords']
        tab = {k:dict(n=totals[k],episodes=sum(e['counts'][k]>0 for e in rows),
                      largest=max((e['counts'][k] for e in rows),default=0)) for k in effects}
        pairs = [(e['counts']['skipped_lower'],e['counts']['comparable']) for e in rows if e['counts']['comparable']]
        a,b = totals['skipped_lower'],totals['comparable']
        rates = [(a-x)/(b-y) for x,y in pairs if b>y]
        return dict(episodes=len(rows),counts=tab,skip_equal_episode=sum(x/y for x,y in pairs)/len(pairs) if pairs else None,
                    skip_leave_one_out=[min(rates),max(rates)] if rates else None)
    return dict(all=part(episodes), clean=part([e for e in episodes if not e['overflow']]),
                first_choice=part([dict(e,counts=e['first']) for e in episodes]),
                distinct_start_kit=part([dict(e,counts=e['distinct']) for e in episodes]),
                overflow=sum(e['overflow'] for e in episodes))


def main(lib,dest):
    check.replay.guard()
    assert not any(k.startswith('BOPL') for k in os.environ)
    report = HERE/'report.json'
    assert check.replay.sha(report)==REPORT
    expected = json.loads(report.read_bytes())
    assert all(check.replay.sha(check.ROOT/k)==v for k,v in expected['sources'].items() if k!='private')
    assert check.replay.sha(lib)==expected['sources']['private']
    script = check.replay.sha(__file__)
    orig = check.metrics
    tapes, pending = [], []

    def metrics(*args):
        out = orig(*args)
        pending.append(out)
        return out

    # Import only once check.main has selected the hash-checked private library.
    collect = check.collect
    def per_tape(sample,seed,path,labels):
        episodes = []
        class Witness(sample.Environment):
            def step(self,actions):
                if self.state.header.episode_ticks==0:
                    episodes.append(dict(counts=Counter(),distinct=Counter(),first=Counter(),overflow=0,kits=self.loadouts))
                e = episodes[-1]
                for seat in range(2):
                    if self.mask[seat,256:272].sum()>1 and int(actions[seat,1])&14:
                        record = pending.pop(0)
                        e['counts'].update(record)
                        if len(set(e['kits'][seat]))==3:
                            e['distinct'].update(record)
                        if record.get('comparable') and not e['first']:
                            e['first'].update(record)  # seat 1 first on a simultaneous choice
                assert not pending
                before = self.observation_overflow
                super().step(actions)
                e['overflow'] += self.observation_overflow-before
        with patch.object(sample,'Environment',Witness):
            result = collect(sample,seed,path,labels)
        assert sum((e['counts'] for e in episodes),Counter()) == Counter(result['groups']['all'])
        summary = summarize(episodes)
        assert summary['overflow']==result['parity']['overflow']
        tapes.append((seed,summary))
        return result

    buf = StringIO()
    with patch.object(check,'metrics',metrics),patch.object(check,'collect',per_tape),redirect_stdout(buf):
        check.main(lib,dest)
    assert buf.getvalue().encode()==report.read_bytes() and script==check.replay.sha(__file__)
    print(json.dumps(dict(sc01=REPORT,source=script,tapes=dict(tapes)),sort_keys=True,indent=2,allow_nan=False))


if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_CPU,(600,600))
    main(*(Path(x).resolve() for x in sys.argv[1:]))
