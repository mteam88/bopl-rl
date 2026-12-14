"""Post-hoc seat, late and leave-one-map-out checks for KQ01 after full verification."""
from collections import Counter
import json

import check_qualify as c

R = '382b5935f905f38cfb0d490e6091ee0221721c7f387f0b32fce3f5f26bd99b96'


def main():
    c.main(R)
    games = []
    for name,family,model,rival,_ in c.fixtures(c.exclusions()):
        if family in c.KITS:
            rows = list(map(json.loads,(c.D/(name+'.jsonl')).read_bytes().splitlines()))
            games.append((family,model,rival,rows))
    for side in (0,1):
        d = c.reconstruct([(f,m,r,rows[side::2]) for f,m,r,rows in games])
        for family in c.KITS:
            for p in ('joint','specialist'):
                print(family,p,'seat',side,d[family][p]['minus_pp']['founder'])
    for player in ('founder','roll','joint'):
        late = Counter(x['outcome'] for f,m,_,rows in games if f=='roll' and m==player
                       for x in rows if x['ticks']>=6960)
        print('Roll late',player,late)
    recoded = c.reconstruct([(f,m,r,[dict(x,outcome='draw') if x['ticks']>=6960 else x for x in rows])
                             for f,m,r,rows in games])
    print('Late as draw, pooled vs joint',recoded['combined']['specialist']['minus_pp']['joint'])
    print('Late as draw, Roll vs founder',recoded['roll']['specialist']['minus_pp']['founder'])
    z = c.np.zeros(124)
    for f,m,_,rows in games:
        if f=='roll' and m in ('roll','founder'):
            for row in rows:
                z[row['map']] += (1 if m=='roll' else -1)*dict(a=100,draw=50,b=0)[row['outcome']]/12
    bounds = []
    for i in range(124):
        v = c.np.delete(z,i)
        bounds.append(v.mean()-1.96*v.std(ddof=1)/len(v)**.5)
    print('Roll positive lower bounds after omitting one map',sum(x>0 for x in bounds),'of',len(bounds))


if __name__=='__main__':
    main()
