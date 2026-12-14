"""Paired four-tick intervention on KB08 starts. Keep unedited pairs."""
import numpy as np

from kb08_metrics import ORDERS, RIVALS, NAMES, OUTCOMES, need

ARMS = ('base','dash','other')
FIELDS = (*OUTCOMES.values(),'root_dash','root_rock','root_meteor','root_multiple','root_none')


def measure(game,t,kit):
    row = np.zeros(len(FIELDS),int)
    row[FIELDS.index(OUTCOMES[game['outcome']])] = 1
    if t>=0:
        counts = game['tape'][t,12:15]
        n = counts.sum()
        name = 'none' if not n else 'multiple' if n>1 else NAMES[kit[counts.argmax()]]
        row[FIELDS.index('root_'+name)] = 1
    return row


def summary(cube,choice):
    starts = int(choice.size)
    trigger = choice!=0
    count = int(trigger.sum())
    result = dict(starts=starts,triggered=count,arms={},contrasts={})
    for name,values in zip(ARMS,cube.reshape(-1,3,len(FIELDS)).sum(0),strict=True):
        need(values[:4].sum()==starts and values[4:].sum()==count,'denominator')
        result['arms'][name] = dict(zip(FIELDS,values.tolist(),strict=True))
    score = cube[...,0]-cube[...,1]
    for i,j in ((1,2),(1,0),(2,0)):
        diff = score[...,i]-score[...,j]
        need(not diff[~trigger].any(),'unchanged')
        def estimate(subset):
            d = (diff*subset).reshape(124,-1).mean(1)*50
            return [float(d.mean()),float(1.96*d.std(ddof=1)/124**.5)]
        result['contrasts'][ARMS[i]+'-'+ARMS[j]] = dict(
            better=int((diff>0).sum()),worse=int((diff<0).sum()),tied=int((diff[trigger]==0).sum()),
            early_pp=estimate(trigger),rock_pp=estimate(choice==9),meteor_pp=estimate(choice==20))
    return result


def score(records):
    choice = np.full((124,2,6,2),-1,int)
    cube = np.zeros((*choice.shape,3,len(FIELDS)),int)
    for item in records:
        m,r,o,s = (item[key] for key in ('map','rival','order','side'))
        idx = m,RIVALS.index(r),o,s
        kit,t,other = item['kit'],item['root'],item['alternative']
        need(0<=m<124 and o in range(6) and s in (0,1) and tuple(kit)==ORDERS[o],'assignment')
        need(choice[idx]==-1 and -1<=t<75 and (other in (9,20) if t>=0 else other==0),'trigger')
        choice[idx] = other
        for j,arm in enumerate(ARMS):
            cube[idx+(j,)] = measure(item[arm],t,kit)
    need((choice>=0).all(),'incomplete')
    groups = dict(all=summary(cube,choice))
    def group(label,axis,ids):
        groups[label] = summary(cube.take(ids,axis),choice.take(ids,axis))
    for i,r in enumerate(RIVALS):
        group(r,1,[i])
        group(f'seat{i}',3,[i])
    for j in range(6):
        group(f'order{j}',2,[j])
    for a,b in ((9,20),(20,9)):
        group(NAMES[a]+'_earlier',2,[j for j,kit in enumerate(ORDERS) if kit.index(a)<kit.index(b)])
    return dict(starts=int(choice.size),triggered=int((choice>0).sum()),groups=groups)
