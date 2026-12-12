"""Private D0 Linux display witnesses. No user input, network, hardware GL or installed edits."""
import argparse
import json
import os
from pathlib import Path
import re
import resource
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'seat_runtime'))
import probe
from probe import ART, MODEL, ROOT, decode, patch, sha256

SCENES = {'bow': ([19,4,14], 32,124,192, [24,120,128,192,204,236]),
          'drill': ([19,26,2], 288,336,408, [280,332,344,360,408])}


def guard():
    if not __debug__ or not sys.dont_write_bytecode:
        raise RuntimeError('use python -B without -O')
    assert os.sched_getaffinity(0) == {8} and os.nice(0) == 19
    assert not any((d/'PAUSE').exists() for d in (HERE,HERE.parent,ROOT,ART))
    assert shutil.disk_usage('/tmp').free > 28*2**30


def source_hashes():
    paths = [Path(__file__).resolve(),Path(probe.__file__),HERE/'Script.cs',HERE/'RenderWitness.cs',
             ROOT/'Makefile', ROOT/'native/target-q32/release/libbopl_sim.so', MODEL,MODEL.with_suffix('.bin.json')]
    for pattern in ('train/*.h','train/*.c','sim/abi/**/*.h','bridge/*.cs','game/Assets/Scripts/Assembly-CSharp/**/*.cs'):
        paths.extend(ROOT.glob(pattern))
    return {str(p.relative_to(ROOT)):sha256(p) for p in paths}


def adapt(tmp, sources):
    path = tmp/'PerfHud.cs'
    patch(path, path, [('private bool visible = true;', 'private bool visible = false;')])
    path = tmp/'Updater.cs'
    patch(path, path, [('SeatProbe.Tick();', ''), ('25117179;', '17440071;')])
    src = ROOT/'bridge/RlAgent.cs'
    patch(src, tmp/src.name, [('if (decisionMs.Count != previousDecisions)', '''
        for (int i=0; i<players.Count; i++) {
            var pkt = ReplayArchive.Input(zero.seqNumber, 0, SeatProbe.Buttons(episodeTicks,i));
            applied[players[i].Id] = pkt;
            players[i].OverrideInputWithNetworkInput(pkt);
        }
        if (decisionMs.Count != previousDecisions)'''),
        ('episodeTicks++;', 'episodeTicks++; SeatProbe.After(episodeTicks,shadowStatus,bopl_shadow_compared(shadow),shadowRecording);')])
    sources[sources.index(src)] = tmp/src.name
    return [HERE/'Script.cs', HERE/'RenderWitness.cs']


def capture(tmp,d,kit,seat,hidden):
    d.mkdir(mode=0o700)
    env = dict(PATH='/usr/bin:/bin', HOME='/out', XDG_CONFIG_HOME='/out', XDG_RUNTIME_DIR='/out', TMPDIR='/tmp',
               CUDA_VISIBLE_DEVICES='', LIBGL_ALWAYS_SOFTWARE='1', GALLIUM_DRIVER='llvmpipe', LP_NUM_THREADS='1',
               __GLX_VENDOR_LIBRARY_NAME='mesa', __EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/50_mesa.json',
               LD_LIBRARY_PATH='/player/BoplBattle_Data/Plugins/x86_64', BOPL_AGENT='/policy/policy.bin',
               BOPL_AGENT_SEED='1234', BOPL_AGENT_SEAT=str(seat+1), BOPL_AGENT_SHADOW='1',
               BOPL_AGENT_RESULTS='/out/results.jsonl', BOPL_DEMOLOG='1', PROBE_TRACE='/out/trace',
               BOPL_AGENT_KIT=','.join(map(str,kit)), BOPL_RENDER_WITNESS='/out', FADE=str(int(hidden)))
    cmd = ['timeout','-k','5','600','bwrap','--unshare-net','--unshare-pid','--die-with-parent',
           '--ro-bind','/usr','/usr','--ro-bind','/etc','/etc','--symlink','usr/bin','/bin',
           '--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64','--proc','/proc','--dev','/dev',
           '--tmpfs','/tmp','--dir','/tmp/.X11-unix','--dir','/var/tmp','--ro-bind',tmp/'Linux','/player',
           '--ro-bind',tmp/'model','/policy','--bind',d,'/out','--chdir','/player',
           'xvfb-run','-a','-s','-screen 0 640x360x24 -nolisten tcp','./BoplBattle.x86_64','-force-glcore',
           '-screen-width','640','-screen-height','360','-screen-fullscreen','0','-noaudio',
           '-job-worker-count','1','-logFile','/out/Player.log']
    with (d/'stdout').open('xb') as f:
        with subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT) as child:
            try:
                while child.poll() is None:
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        guard()
                if child.returncode:
                    raise subprocess.CalledProcessError(child.returncode,cmd)
            finally:
                if child.poll() is None:
                    child.terminate()  # timeout relays TERM to the whole leg
        guard()


def verify(d,scene,seat,hidden):
    kit,fade,start,stop,ticks = SCENES[scene]
    log = (d/'Player.log').read_text(errors='replace')
    assert re.search('^RW renderer=llvmpipe ',log,re.M)
    assert 'SPAWNLOG P1' in log and not re.search('Exception|desync|shader error|shader .*not supported|shim tick failed',log[log.index('SPAWNLOG P1'):],re.I)
    n = ticks[-1]+2
    rows = [list(map(int,r)) for r in re.findall(r'^RW t=(\d+) frame=(\d+) sim=(\d+) status=(\d+) compared=(\d+)',log,re.M)]
    assert n <= len(rows) <= n+1
    for i,(t,f,s,status,c) in enumerate(rows,1):
        assert (t,s,status,c)==(i,240+i,1,i) and (i==1 or f==rows[i-2][1]+1), (i,rows[i-1])
    replay,inputs=decode(d/'script.rep')
    assert (replay['level'],replay['seed'],replay['mode'],replay['stocks'],replay['ticks'])==(0,17440071,0,0,240+n)
    assert len(replay['players'])==2
    assert not inputs['delay'].any() and not inputs['angle'].any()
    for i,p in enumerate(replay['players']):
        assert (p['id'],p['team'],p['abilities'],p['color'],p['keyboard'])==(i+1,(1,5)[i],kit,int(i==seat),False)
        expected=[0]*(240+n)
        if i==seat:
            if hidden: expected[240+fade:244+fade]=[2]*4
            expected[240+start:240+stop]=[4]*(stop-start)
        assert inputs['buttons'][:,i].tolist()==expected
    trace=[list(map(int,l.split())) for l in (d/'trace').read_text().splitlines()]
    assert len(trace)==len(rows) and all(r[:4]==[i,seat,i//4+1,i//4*4] for i,r in enumerate(trace))
    data=[json.loads(l) for l in (d/'witness.jsonl').read_text().splitlines()]
    assert [(r['tick'],r['phase']) for r in data]==[(t,p) for t in ticks for p in ('tick','end')]
    for tick_row,end_row in zip(data[::2],data[1::2]):
        for p,q in zip(tick_row['players'],end_row['players'],strict=True):
            for k in ('seat','id','position','invisible','timeSinceEnteredAbility','timeSpentInvisible','activeAbilities'):
                assert p[k]==q[k], (k,p,q)
    for r in data:
        t=r['tick']
        if start<t<=stop:
            assert r['players'][seat]['activeAbilities']==['1:'+scene.capitalize()+'(Clone)']
        assert not r['error'] and r['graphics'] and not r['online'], r['error']
        assert (r['caster'],r['hidden'],r['width'],r['height'])==(seat,hidden,640,360)
        assert r['frame']==r['requestedFrame']==rows[t-1][1] and r['simTick']==r['requestedSimTick']==240+t
        assert [(p['seat'],p['id'],p['alive'],p['invisible']) for p in r['players']]==[(i,i+1,True,i==seat and hidden and t>fade) for i in (0,1)]
        cam,=[c for c in r['cameras'] if c['id']==r['mainCamera']]
        assert [(p['team'],p['local']) for p in r['players']]==[(1,seat!=0),(5,seat!=1)]
        assert cam['path']=='ShakyCamTransform/Main Camera' and cam['ortho']
        assert [cam['pixelRect'][k] for k in ('x','y','width','height')]==[0,0,640,360]
        assert cam['enabled'] and cam['active'] and not cam['target'] and cam['targetDisplay']==0
        if r['phase']=='end':
            assert r['png']==f"s{seat}_{'hidden' if hidden else 'visible'}_{t}_{r['frame']}.png"
            assert sha256(d/r['png'])==r['sha256']
    return dict(name=d.name,episode_ticks=n,samples=ticks,files={k:sha256(d/k) for k in ('Player.log','script.rep','trace','witness.jsonl')})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',type=Path)
    parser.add_argument('--smoke',action='store_true',help='only first pair')
    args=parser.parse_args()
    guard()
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    sources=source_hashes()
    dest=args.verify or Path(tempfile.mkdtemp(prefix='bopl-render-',dir='/tmp'))
    print(dest,flush=True)
    with tempfile.TemporaryDirectory(prefix='rw-build-',dir='/tmp') as work:
        tmp=Path(work)
        if not args.verify:
            side=MODEL.with_suffix('.bin.json')
            meta=json.loads(side.read_text()); config=meta['config']
            assert config['learner_delay_ticks']==config['observation_delay_ticks']==0
            (tmp/'model').mkdir()
            shutil.copy2(MODEL,tmp/'model/policy.bin'); shutil.copy2(side,tmp/'model/policy.bin.json')
            assert sha256(tmp/'model/policy.bin')==meta['weights_sha256']
            probe.build(tmp,adapt_sources=adapt)
            assembly=tmp/'Linux/BoplBattle_Data'
            paths=[assembly/'Managed/Assembly-CSharp.dll',*(assembly/'Plugins/x86_64'/n for n in ('libbopl_agent.so','libbopl_sim_q32.so')),MODEL,side,tmp/'Linux/UnityPlayer.so',tmp/'Linux/BoplBattle.x86_64']
            (dest/'build.json').write_text(json.dumps({p.name:sha256(p) for p in paths},sort_keys=True))
        legs=[]
        for scene,(kit,*_) in SCENES.items():
            for seat in (0,1):
                if args.smoke and (scene!='bow' or seat!=0): continue
                for hidden in (False,True):
                    guard()
                    d=dest/f'{scene}-{seat}-{int(hidden)}'
                    print(d.name,flush=True)
                    if not args.verify: capture(tmp,d,kit,seat,hidden)
                    legs.append(verify(d,scene,seat,hidden))
        assert sources==source_hashes(), 'source drift'
        receipt=dict(legs=legs,build=sha256(dest/'build.json'),sources=sources)
        if args.verify: assert receipt==json.loads((dest/'receipt.json').read_text())
        else:
            with (dest/'receipt.json').open('x') as f:
                f.write(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
        print(sha256(dest/'receipt.json'))

if __name__=='__main__': main()
