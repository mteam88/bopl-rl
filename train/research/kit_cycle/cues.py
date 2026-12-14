"""Fixed-history CPU analysis. No KQ02 artifacts and no action sampling."""
from hashlib import sha256
from math import comb
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import opportunity as o
from opportunity import HERE, OUT, h, r, gpu, need
from rank_transfer.proxy import Proxy
import native_policy

L = gpu.layout
TRAIN = 'e763bac2618933932c7c30cfbf70471d324e8a305040ab47381ca2afe6b93e50'
CASES = '7389bc03be209a7b38d76288cffaf04a7dd85a225b059dcd328fc54454d538dd'
LIB = r.A/'menu00/x01.so'
PREV = np.arange(L.V4_PREVIOUS_OFFSET,L.V4_TERRAIN_OFFSET)
BEAM = PREV[[5,10]]  # bopl_previous_action: bit 2 and its held run
ACTIONS = np.arange(16)
KS = r.A/'ks04'


def ready():
    for d in (HERE,HERE.parent,r.ROOT,r.ROOT/'train',r.A,OUT,KS):
        need(not (d/'PAUSE').exists(),'pause')


def actors():
    need(h.sha(KS/'complete.json')==TRAIN and
         h.sha(LIB)=='fac43bf7487d92d36bd8d15397ed3198b1d5d1b30c9c7a14432e7c837040ce23','inputs')
    receipt = KS/'roll/receipt.json'
    need(h.sha(receipt)==h.read(KS/'complete.json')['records']['roll'],'training')
    rec = h.read(receipt)
    paths = dict(kc03=r.A/'kc03/round12.bin',founder=r.A/'br01/broad_27579/train/checkpoints/policy-491520000.bin',
                 roll=Path(rec['path']))
    need(h.identify(paths['kc03'])==h.read(OUT/'plan.json')['models'][0] and
         h.identify(paths['founder'])==[rec['initial']['sha256'],
              '180165ae969890ec7bc1bf2f91bdb53ca4ca07ecc4e497c8ead19d5ce719b41f'] and
         h.identify(paths['roll'])==[rec['endpoint'][k] for k in ('sha256','metadata_sha256')],'identities')
    nets = {}
    for name,path in paths.items():
        model,_ = native_policy.load(path,library=LIB)
        need(model.v4_shape['ablate']==112 and model.obs_size==L.V4_OBS_TOTAL and
             (model.aim_ar,model.aim_fourier,model.actflags)==(1,4,0),'actor')
        nets[name] = Proxy(model)
    return nets,{k:h.identify(v) for k,v in paths.items()}


class Capture:
    """Observe pre-step inputs from the unchanged KB03 replay, through root + 1."""
    def __init__(self,lib,block,leg):
        self.lib = lib
        file = OUT/f'{block}-{leg}.jsonl'
        rows = list(map(json.loads,file.read_bytes().splitlines()))
        self.tape = np.load(file.with_suffix('.npy'),allow_pickle=False)
        self.roots = [(t,i) for t,i in zip(*np.nonzero(self.tape[:,:,3]),strict=True)
                      if t<rows[i]['behavior']['decisions']]
        self.prefix = {i:[] for _,i in self.roots}
        self.root_mask = {}
        self.next = {}
        self.t = 0

    def __getattr__(self,key):
        return getattr(self.lib,key)

    def gpu_eval_step(self,pool,done,count):
        n = len(self.roots)
        if self.t<=self.roots[-1][0]+1:
            def view(ptr,width):
                return np.ctypeslib.as_array(ptr(pool),shape=(n,width))
            obs = view(self.gpu_eval_obs_a,self.gpu_eval_obs_stride())
            mask = view(self.gpu_eval_mask_a,self.gpu_eval_mask_size())
            active = np.ctypeslib.as_array(self.gpu_eval_active(pool),shape=(n,))
            for j,(t,i) in enumerate(self.roots):
                if self.t>t+1 or not active[j]:
                    continue
                x = obs[j,:L.V4_OBS_TOTAL].copy()
                x[L.V4_PRIVILEGED_OFFSET:L.V4_OBS_GEO_OFFSET] = 0
                if self.t<=t:
                    self.prefix[i].append(x)
                    if self.t==t:
                        self.root_mask[i] = mask[j,256:272].astype(bool)
                else:
                    self.next[i] = (x,mask[j,256:272].astype(bool),int(self.tape[self.t,i,1]))
        self.t += 1
        return self.lib.gpu_eval_step(pool,done,count)

    def run(self,opts,block,leg):
        self.records,_,self.follow = o.replay(self,opts,block,leg)
        for t,i in self.roots:
            x = self.prefix[i]
            need(len(x)==t+1 and self.records[i]['tick']==4*t and
                 sha256(x[-1][:L.V4_PRIVILEGED_OFFSET].tobytes()).hexdigest()==self.records[i]['observation'],
                 'root capture')
            need((i in self.next)==bool(self.follow[i]),'survival')
        return self


def without_box(obs):
    out = obs.copy()
    rows = out[L.V4_ENTITY_OFFSET:L.V4_SLIME_OFFSET].reshape(48,48)
    box = np.all(rows[:,[2,8,18,21,26,47]]==[1,1,1,10/32,0,0],axis=1)&(rows[:,33]*64<=7)
    need(box.any(),'box')
    rows[box] = 0
    return out


def off(net,x,state,mask):
    need(mask.shape==(16,) and mask.any(),'buttons')
    z = net.step(x,state)[0][144:160][mask].astype(float)
    v = np.exp(z-z.max())
    return float(v[(ACTIONS[mask]&4)==0].sum()/v.sum())


def clear(obs,subset):
    # Only the most recent previous button bits and their corresponding run lengths.
    out = obs.copy()
    for i in range(4):
        if subset&(1<<i):
            out[PREV[[3+i,8+i]]] = 0
    return out


def attribute(table):
    # Average the marginal contribution across all 24 orders of removal.
    result = []
    for i in (1,2,4,8):
        result.append(sum((table[s|i]-table[s])/(4*comb(3,s.bit_count()))
                          for s in range(16) if not s&i))
    need(abs(sum(result)-(table[15]-table[0]))<1e-12,'button decomposition')
    return result


def swap(a,b,cols):
    x = a.copy()
    x[cols] = b[cols]
    return x


def analyze(net,prefix,mask,both):
    state = net.initial()
    for x in prefix[:-1]:
        state = net.step(x,state)[1]
    root = prefix[-1]
    table = [off(net,clear(root,s),state,mask) for s in range(16)]
    out = dict(root=table[0],hidden_box=off(net,without_box(root),state,mask),
               cleared=table,hidden_cleared=off(net,without_box(clear(root,15)),state,mask))
    if both:
        state = net.step(root,state)[1]
        (a,ma,_),(b,mb,_) = both
        out.update(keep=off(net,a,state,ma),release=off(net,b,state,mb))
        for key,cols in [('history',PREV),('beam',BEAM)]:
            out[key+'_on_keep'] = off(net,swap(a,b,cols),state,ma)
            out[key+'_on_release'] = off(net,swap(b,a,cols),state,mb)
    return out


def cases(lib,plan,nets):
    prior = {v['observation']:v for v in h.read(HERE/'opportunity.json')['cases']}
    need(len(prior)==47,'denominator')
    for block,opts in enumerate(plan['tasks']):
        ready()
        a,b = [Capture(lib,block,j).run(opts,block,j) for j in (0,1)]
        need(a.records==b.records and a.roots==b.roots,'paired roots')
        for t,i in a.roots:
            root = a.records[i]
            old = prior.pop(root['observation'])
            need(all(old[k]==v for k,v in root.items()) and a.follow[i]==old['keep_active'] and
                 b.follow[i]==old['release_active'],'prior replay')
            need(np.array_equal(a.prefix[i],b.prefix[i]) and np.array_equal(a.root_mask[i],b.root_mask[i]) and
                 np.array_equal(a.tape[:t+1,i],b.tape[:t+1,i]),'history')
            row = dict(map=root['map'],observation=root['observation'],sampled=int(a.tape[t,i,1]),
                       previous=int(a.prefix[i][-1][PREV[3:7]] @ np.array([1,2,4,8])),
                       root_legal=int(a.root_mask[i].sum()))
            both = None
            if i in a.next and i in b.next:
                both = a.next[i],b.next[i]
                (x,m,u),(y,n,v) = both
                need(a.follow[i][0]==b.follow[i][0]==1,'active')
                need(np.array_equal(x[PREV[3:7]],(a.tape[t,i,1]>>np.arange(4))&1) and
                     not y[PREV[3:7]].any() and a.tape[t,i,2]==0,'applied button drift')
                row.update(changed_history=np.flatnonzero(x[PREV]!=y[PREV]).tolist(),
                           masks_equal=bool(np.array_equal(m,n)),keep_buttons=u,release_buttons=v,
                           keep_off=not bool(u&4),release_off=not bool(v&4))
            row['policies'] = {k:analyze(net,a.prefix[i],a.root_mask[i],both) for k,net in nets.items()}
            yield row
        del a,b
    need(not prior,'missing roots')


def interval(values,maps):
    v = np.asarray(values)*100
    ids = np.unique(maps,return_inverse=True)[1]
    sums = np.bincount(ids,weights=v-v.mean())
    return [float(v.mean()),float(1.96*np.linalg.norm(sums)*np.sqrt(len(sums)/(len(sums)-1))/len(v))]


def summary(rows):
    paired = [x for x in rows if 'keep_off' in x]
    need((len(rows),len(paired))==(47,41),'coverage')
    maps = [x['map'] for x in paired]
    result = dict(roots=len(rows),maps=len({x['map'] for x in rows}),paired=len(paired),paired_maps=len(set(maps)),
                  mask_changes=sum(not x['masks_equal'] for x in paired),
                  history_changes=sorted(set().union(*(x['changed_history'] for x in paired))),
                  sampled_off={k:sum(x[k] for x in paired) for k in ('keep_off','release_off')},actors={})
    for name in rows[0]['policies']:
        def values(key,records=paired):
            return np.array([x['policies'][name][key] for x in records])
        def read(x):
            return interval(x,maps)
        root = values('root',rows)
        delta = values('hidden_box',rows)-root
        root_maps = [x['map'] for x in rows]
        table = values('cleared',rows)
        effects = np.asarray(list(map(attribute,table)))
        hidden = values('hidden_box',rows)
        need(np.all((root>0)&(root<1)&(hidden>0)&(hidden<1)),'log odds')
        shift = np.log(hidden/(1-hidden))-np.log(root/(1-root))
        keep,release = values('keep'),values('release')
        total = release-keep
        def contribution(key):
            return ((values(key+'_on_keep')-keep)+(release-values(key+'_on_release')))/2
        prev = contribution('history')
        rest = ((values('history_on_release')-keep)+(release-values('history_on_keep')))/2
        need(np.allclose(prev+rest,total,atol=1e-12,rtol=0),'decomposition')
        result['actors'][name] = dict(root_off_pct=100*root.mean(),
            hidden_minus_visible_pp=interval(delta,root_maps),
            hidden_minus_visible_median_log_odds=float(np.median(shift)),
            hidden_increases=int((shift>0).sum()),
            clear_all_pp=interval(table[:,15]-root,root_maps),
            clear_beam_pp=interval(table[:,4]-root,root_maps),
            clear_others_pp=interval(table[:,11]-root,root_maps),
            contribution_pp={k:interval(effects[:,i],root_maps)
                             for i,k in enumerate(('jump','roll','beam','platform'))},
            mean_abs_box_after_clear_pp=100*np.abs(values('hidden_cleared',rows)-table[:,15]).mean(),
            mean_abs_box_pp=100*np.abs(delta).mean(),max_abs_box_pp=100*np.abs(delta).max(),
            keep_off_pct=read(keep),release_off_pct=read(release),change_pp=read(total),
            history_pp=read(prev),rest_pp=read(rest),beam_only_pp=read(contribution('beam')),
            clear_beam_on_keep_pp=read(values('beam_on_keep')-keep),
            restore_beam_on_release_pp=read(values('beam_on_release')-release),
            clear_history_on_keep_pp=read(values('history_on_keep')-keep),
            restore_history_on_release_pp=read(values('history_on_release')-release),
            mean_abs_history_pp=100*np.abs(prev).mean(),mean_abs_rest_pp=100*np.abs(rest).mean())
    return result


def main():
    need(__debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and
         not any(k.startswith('BOPL') for k in os.environ),'cpu')
    ready()
    plan = o.spec()
    need(h.sha(HERE/'opportunity.json')==CASES and h.sha(OUT/'complete.json')==o.SEAL,'seal')
    receipt = h.read(OUT/'complete.json')
    need(o.digest(plan)==receipt['pin'] and all(h.sha(OUT/k)==v for k,v in receipt['files'].items()),'files')
    nets,ids = actors()
    with TemporaryDirectory() as scratch:
        os.environ.update(r.environment(Path(scratch)))
        rows = list(cases(gpu._load_lib(),plan,nets))
    need(h.sha(KS/'complete.json')==TRAIN and h.sha(OUT/'complete.json')==o.SEAL,'drift')
    return dict(ks04=TRAIN,kb03=o.SEAL,models=ids,summary=summary(rows),cases=rows)


if __name__=='__main__':
    print(json.dumps(main(),indent=2,allow_nan=False))
