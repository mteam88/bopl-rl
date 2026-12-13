import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import check as c
import endpoints


class Archive(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.old, self.new, self.remote = self.root/'old', self.root/'new', self.root/'remote'
        for root, ids in [(self.old,'ab'),(self.new,'c'),(self.remote,'abcd')]:
            root.mkdir()
            for i in ids:
                (root/(i+'.rep')).write_bytes(i.encode())
            self.write(root, ids)

    def write(self, root, ids, change=None):
        rows = [dict(session='s', failed=False, replay='elsewhere/'+i+'.rep', replay_sha256=c.sha(i.encode()),
                     players=[dict(agent=a,keyboard=False,abilities=[2,14,4]) for a in (False,True)]) for i in ids]
        if change:
            change(rows[-1])
        (root/'games.jsonl').write_bytes(b''.join(map(c.canonical, rows)))

    def run_check(self, remote=None):
        return c.compare(remote or c.snapshot(self.remote,{1,2}), c.snapshot(self.old,{1,2}),
                         c.snapshot(self.new,{1}), c.local_files((self.old,self.new)))

    def test_count_missing_and_elsewhere(self):
        a = self.run_check()
        self.assertEqual((2,1,1,0),(a['prior_overlap'],a['recent_overlap'],a['missing_locally'],a['elsewhere_local']))
        self.assertNotIn(c.sha(b'a'), json.dumps(a))
        (self.old/'extra').mkdir()
        (self.old/'extra/renamed.rep').write_bytes(b'd')
        b = self.run_check()
        self.assertEqual((0,1),(b['missing_locally'],b['elsewhere_local']))

    def test_outcome_not_a_join_key(self):
        self.write(self.new,'c',lambda r:r.update(outcome='a'))
        a = self.run_check()
        self.write(self.new,'c',lambda r:r.update(outcome='b'))
        b = self.run_check()
        self.assertNotEqual(a.pop('local_recent'), b.pop('local_recent'))  # journal bytes change
        self.assertEqual(a,b)

    def test_roles(self):
        for fn in (lambda r:r.update(failed=True), lambda r:r['players'].reverse(),
                   lambda r:r['players'][0].update(keyboard=True)):
            self.write(self.new,'c',fn)
            with self.assertRaisesRegex(ValueError,'conflict'):
                self.run_check()

    def test_invalid_flags(self):
        for fn in (lambda r:r.update(failed=1), lambda r:r['players'][1].update(agent=0),
                   lambda r:r['players'][0].update(abilities=[True])):
            self.write(self.new,'c',fn)
            with self.assertRaises(ValueError):
                self.run_check()

    def test_order(self):
        self.write(self.old,'ba')
        with self.assertRaisesRegex(ValueError,'prefix'):
            self.run_check()

    def test_overlap(self):
        (self.new/'c.rep').unlink()
        (self.new/'a.rep').write_bytes(b'a')
        self.write(self.new,'a')
        with self.assertRaisesRegex(ValueError,'overlap'):
            self.run_check()

    def test_replay_bytes(self):
        path = self.old/'b.rep'
        path.unlink()
        with self.assertRaisesRegex(ValueError,'reference'):
            self.run_check()
        path.write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError,'hash'):
            self.run_check()
        path.write_bytes(b'a')
        self.write(self.old,'ab',lambda r:r.update(replay_sha256=c.sha(b'a')))
        with self.assertRaisesRegex(ValueError,'duplicate'):
            self.run_check()

    def test_unindexed_and_repeated(self):
        (self.old/'z.rep').write_bytes(b'other')
        with self.assertRaisesRegex(ValueError,'unindexed'):
            self.run_check()
        self.write(self.old,'aa')
        with self.assertRaisesRegex(ValueError,'repeated'):
            self.run_check()

    def test_malformed_stream(self):
        for text in ('{"a":1,"a":1}', '{"x":NaN}'):
            with self.assertRaises(ValueError):
                c.parse(text)
        for fn in (lambda r:r['records'].pop(c.sha(b'd')), lambda r:r['cuts']['4'].update(failed=True),
                   lambda r:r['cuts']['4'].update(players_2=5), lambda r:r['records'].update({c.sha(b'd'):'bad'}),
                   lambda r:r['cuts']['4'].update(replay_set_sha256=c.sha(b'bad'))):
            obj = c.snapshot(self.remote,{1,2})
            fn(obj)
            with self.assertRaises(ValueError):
                self.run_check(obj)

    def test_classify(self):
        winners = [True,False]
        for end, flags, natural, expected in [(20,winners,True,(True,True)),(20,winners,False,(True,False)),
                (16,winners,True,(True,False)), (15,winners,True,(False,False)),(20,winners[::-1],True,(False,False))]:
            with patch.object(endpoints,'playback',return_value=(end,flags,natural)) as mock:
                self.assertEqual(endpoints.classify({'ticks':20}, None, None, winners),expected)
                self.assertEqual([x.args[-1] for x in mock.call_args_list],[20,21])


if __name__ == '__main__':
    unittest.main()
