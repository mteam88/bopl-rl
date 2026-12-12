"""Synthetic data only. No simulator or artifact access."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import audit as a


def leg(side=0, pts=0, ticks=24, losses=(), sd=0):
    n = (ticks+3)//4
    kits = [[2,4,14],[9,20,2]]
    players = [[0,2],[0,0],[2,0]][pts]
    b = n+3*len(losses)
    return dict(seed=50,level=4,side=side,kits=kits[::-1] if side else kits,
                players=players[::-1] if side else players,ticks=ticks,sd=sd,
                flags=7 if ticks==10800 else 5, decisions=n,losses=list(losses),
                branches=b,fork_ticks=b,history='f'*64,overflow=0)


class Tests(unittest.TestCase):
    def test_seal_before_read(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/'receipt.json').write_bytes(b'not even JSON')
            with self.assertRaisesRegex(ValueError,'changed receipt'):
                a.closed(path, 'a'*64)
            with self.assertRaisesRegex(ValueError,'seal required'):
                a.closed(path,'')

    def test_skip_before_decode(self):
        fs = [dict(level=a.MAPS[0])]+[dict(level=next(m for m in range(124) if m not in a.MAPS))]*991
        lines = b'{}\n{}\n'+b'not json\n'*1982
        self.assertEqual([i for i,_,_ in a.development(dict(fixtures=fs),lines)], [0,1])
        with self.assertRaisesRegex(ValueError,'duplicate'):
            a.decode('{"a":null,"a":false}')

    def test_choice(self):
        f = dict(policy=1,track='stress',seed=50,level=4,mine=[2,4,14],theirs=[9,20,2])
        s = [-1,-1,0,1]
        for arm, pick in [('U',1), ('T',3)]:
            r = leg(losses=[[0,s,pick],[1,s,0]])
            self.assertEqual(a.switches(r,f,0,arm,[0,0],True),r['losses'][:1])
            with self.assertRaisesRegex(ValueError,'choice'):
                a.switches(r,f,0,arm,[0,0])
        for arm in 'TU':
            self.assertFalse(a.switches(leg(losses=[[0,[-1]*4,0]]),f,0,arm,[0]))

    def test_join_and_prefix(self):
        f = dict(policy=777,track='generalist',seed=50,level=4,mine=[2,4,14],theirs=[9,20,2])
        draws = a.tape(f['policy'],1)
        scores = [-1,0,0,0]
        logs = [[n,scores,a.ORDERS[draws[n]][0]] for n in (0,2)]
        g = dict(R=dict(leg(1),branches=0,fork_ticks=0),T=leg(1,losses=logs),U=leg(1,losses=logs))
        r = leg(1,pts=2,losses=[logs[0],[2,scores,0]])
        item = dict(control='',root='a'*64,missing={'TU':dict(row=r,second='b'*64)})
        joined, todo = a.expand(g,f,1,item,set())
        self.assertEqual(set(todo),{'TU'})
        self.assertIs(joined['T1'],joined['U1'])
        for field,value in [('root','d'),('missing',{}),('control','T')]:
            with self.assertRaises(ValueError):
                a.expand(g,f,1,{**item,field:value},set())
        for loss in [[2,[-1,-1,0,0],0],logs[1],[3,scores,0]]:
            bad = deepcopy(item)
            bad['missing']['TU']['row']['losses'][1] = loss
            with self.assertRaises(ValueError):
                a.expand(g,f,1,bad,set())
        self.assertEqual(set(a.paths({'T':[[0,scores,1],[1,scores,1]],
                                      'U':[[0,scores,2],[2,scores,3]]})), {'T','U'})

    def test_full_inventory(self):
        # A complete synthetic schedule with 298 shared missing paths, 83 U-only paths,
        # one- and zero-switch controls in every stratum. Other maps are not JSON.
        fs, old, new = [], [], []
        controls = set()
        for m in range(124):
            for deal in range(4):
                for track in ('stress', 'generalist'):
                    f = dict(level=m, policy=300+len(fs), seed=50, track=track,
                             mine=[2,4,14], theirs=[9,20,2])
                    fs.append(f)
                    for side in range(2):
                        if m not in a.MAPS:
                            old.append('REDACTED')
                            continue
                        index = len(new)
                        first, second = (a.ORDERS[d][0] for d in a.tape(f['policy'],side)[:2])
                        ranking = first if not 298 <= index < 381 else 1+first%3
                        s = [-1,0,0,0]
                        s[ranking] = 1
                        other = [-1,0,0,0]
                        tu = [[0,s,ranking],[1,other,second]]
                        u = [[0,s,first],[1,other,second]]
                        t_n = 2 if index < 298 else 1 if index < 500 else 0
                        u_n = 2 if index < 381 else t_n
                        raw = dict(leg(side),branches=0,fork_ticks=0,level=m)
                        g = dict(R=raw,T=dict(leg(side,losses=tu[:t_n]),level=m),
                                 U=dict(leg(side,losses=u[:u_n]),level=m))
                        control = ''
                        for arm, n in [('T',t_n),('U',u_n)]:
                            key = (track,side,arm,n)
                            if n < 2 and key not in controls:
                                controls.add(key)
                                control += arm
                        missing = {}
                        if u_n == 2:
                            row = dict(leg(side,losses=[u[0],[1,other,0]]),level=m)
                            missing['TU' if t_n == 2 else 'U'] = dict(row=row,second='1'*64)
                        item = dict(control=control,missing=missing,root='2'*64 if t_n else None)
                        new.append(json.dumps([len(old),item if missing or control else None]))
                        old.append(json.dumps(g))
        raw = '\n'.join(old).encode()
        rows, counts = a.pairs(dict(fixtures=fs),raw,'\n'.join(new).encode())
        self.assertEqual((len(rows),counts),(1280,dict(paths={'U':83,'TU':298},controls=16)))
        with self.assertRaisesRegex(ValueError,'ledger order'):
            a.pairs(dict(fixtures=fs),raw,'\n'.join(new[::-1]).encode())
        with self.assertRaises(ValueError):
            a.pairs(dict(fixtures=fs),raw,'\n'.join(new[:1]).encode())

    def test_points(self):
        for side in range(2):
            for p in range(3):
                self.assertEqual(a.half(leg(side,p)),p)
                self.assertEqual(a.half(leg(side,p,10800)),1)
            self.assertEqual(a.half(dict(leg(side),players=[2,2])),1)

    def test_contrasts(self):
        rows = []
        for m in (0,1):
            for side in (0,1):
                for track in ('generalist','stress'):
                    g = dict(R=leg(side,0,28),T1=leg(side,1,16),U1=leg(side,0,29),
                             T=leg(side,2*m,6960,[[1,[-1,1,0,0],1]]),U=leg(side,2,40,sd=16))
                    rows.append((m,track,side,g))
        z, transitions = a.summarize(rows,[0,1],1000)
        e = z['effects']
        self.assertEqual(e['T-R']['score'],dict(delta=.5,ci95=[0.,1.]))
        self.assertEqual(e['T-T1']['score'],dict(delta=0.,ci95=[-.5,.5]))
        self.assertEqual(e['T-T1']['late_draw']['ci95'],[0.,0.])
        self.assertEqual(e['U-R']['sd_draw']['delta'],.5)
        self.assertEqual(e['T1-U1']['1'],.5)
        self.assertEqual(e['repeat_ranking']['score']['delta'],-1.)
        self.assertEqual(e['first_minus_repeat_ranking']['score']['delta'],1.5)
        self.assertEqual(e['first_minus_repeat_lift']['score']['delta'],.5)
        self.assertEqual(z['windows']['U1'],dict(roots=8,raw=8,losses=0,averted=8,induced=0))
        self.assertEqual(transitions['T-R'][0],[4,0,4])
        a.agree(z,json.loads(json.dumps(z,allow_nan=False)))
        with self.assertRaises(ValueError):
            a.agree(z,dict(z,n=1))


if __name__ == '__main__':
    unittest.main()
