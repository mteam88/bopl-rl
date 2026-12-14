"""Post hoc checks on the value of the existing KC03 action edit. No new policy play."""
import json
from pathlib import Path
from hashlib import sha256

HERE = Path(__file__).resolve().parent


def read(file,digest):
    raw = (HERE/file).read_bytes()
    assert sha256(raw).hexdigest()==digest
    return json.loads(raw)


def main():
    assert __debug__
    rows = read('cues.json','ded25b798e670c0407afb12c416c0e4a70f7288c230057576c9d5e8f65909037')['cases']
    old = read('opportunity.json','7389bc03be209a7b38d76288cffaf04a7dd85a225b059dcd328fc54454d538dd')['cases']
    scores = {'a':1,'b':0,'draw':.5}
    gains = {x['observation']:scores[x['release']]-scores[x['keep']] for x in old}
    assert len({x['observation'] for x in rows})==len(rows)==len(gains)==47 and sum(gains.values())==-1
    rules = dict(platform=lambda p:p['cleared'][8]>.5,visible=lambda p:p['root']>p['hidden_box'])
    for name in rows[0]['policies']:
        for key,rule in rules.items():
            g = [gains[x['observation']] for x in rows if rule(x['policies'][name])]
            print(name,key,len(g),sum(v>0 for v in g),sum(v<0 for v in g),sum(g))


if __name__=='__main__':
    main()
