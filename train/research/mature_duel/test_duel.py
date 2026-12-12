"""CPU-only checks with fabricated outcomes. Never launches the experiment."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import duel as d

ROWS = d.schedule()


def game(row, win=True, ticks=200, sd=None):
    return dict(ticks=ticks, sd_tick=sd, timeout=False, trace='ab'*32,
                won=[i == (row['seat'] ^ (not win)) for i in range(2)])


class Duel(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(d.checksum(ROWS), '431c8b469a398156ff53988b11646fce3f9a670162a712fc394247f36aa9d5ae')
        for i in range(0,d.N,4):
            a,b,c,e = ROWS[i:i+4]
            self.assertEqual([a['kits'],b['kits']], [c['kits'][::-1],e['kits'][::-1]])
            self.assertEqual([r['seat'] for r in (a,b,c,e)], [0,1,0,1])
            self.assertEqual(len({(r['world'],r['sampler']) for r in (a,b,c,e)}),1)

    def test_cluster_and_direction(self):
        tied = d.summarize(ROWS,[game(r,r['level'] < 62) for r in ROWS])
        self.assertIsNone(tied['primary'])
        self.assertAlmostEqual(tied['results']['pooled']['all']['upper95'],.5+.98/(123**.5))
        for win, label in ((True,'142B'),(False,'70B')):
            g = [game(r,win) for r in ROWS]
            self.assertEqual(d.summarize(ROWS,g)['primary'],label)
            self.assertTrue(d.summarize(ROWS,g)['direction_guard'])
            for row,event in zip(ROWS,g):
                if row['cell'] == 'iid':
                    event['sd_tick'] = 199
                else:
                    event['ticks'] = d.CUTOFF
            s = d.summarize(ROWS,g)
            self.assertFalse(s['direction_guard'])
            self.assertEqual(s['results']['iid']['sd_draw']['points'],.5)
            self.assertEqual(s['results']['reordered']['cutoff_draw']['points'],.5)

    def test_receipt(self):
        spec = d.freeze(ROWS,d.schedule(True))
        games = [game(r) for r in ROWS]
        games[0].update(won=[True,True])
        games[1].update(won=[False,False])
        games[2].update(ticks=10800,timeout=True)
        with self.assertRaises(AssertionError):
            d.summarize(ROWS,games[:-1])
        record = d.receipt(spec,ROWS,games,d.SMOKE_HASH)
        self.assertEqual(record['summary']['results']['pooled']['draw_kinds'],
                         {'timeout':1,'both-dead':1,'neither-won':1})
        with TemporaryDirectory(dir=d.HERE) as tmp, patch.object(d,'OUT',Path(tmp)), \
                patch.object(d,'RECEIPT',Path(tmp)/'receipt.json'), redirect_stdout(StringIO()), \
                patch.object(sys,'argv',['duel.py','verify','--pin',d.checksum(spec)]):
            (d.OUT/'PAUSE').touch()
            with self.assertRaises(AssertionError):
                d.publish(record)
            self.assertFalse(d.RECEIPT.exists())
            (d.OUT/'PAUSE').unlink()
            d.publish(record)
            with self.assertRaises(FileExistsError):
                d.publish(record)
            d.main()
            record['schedule'] = record['schedule'][1:]
            d.RECEIPT.write_bytes(d.canonical(record))
            with self.assertRaises(AssertionError):
                d.main()


if __name__ == '__main__':
    unittest.main()
