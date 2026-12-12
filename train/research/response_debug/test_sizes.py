"""CPU-only: apply the private rollout patch in a temp tree, test its actual C++ helpers."""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parents[1]


class WeightSizes(unittest.TestCase):
    def test_extents(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root/'train').mkdir()
        files = {'bopl_rollout.cu': 4, 'bopl_rollout_v4.cu': 12}
        for name in files:
            shutil.copyfile(TRAIN/name, root/'train'/name)
        subprocess.run(['patch', '--batch', '--fuzz=0', '-p1', '-i', HERE/'weights.patch'],
                       cwd=root, check=True)
        # Every transpose destination must change size function, not shape or guard.
        for name, count in files.items():
            def allocations(path):
                return re.findall(r'zalloc\(&w\.[^;]+;', path.read_text())
            old, new = allocations(TRAIN/name), allocations(root/'train'/name)
            self.assertEqual(len(old), count)
            self.assertEqual(new, [line.replace('(size_t)br_frag_floats(', 'br_weight_floats(*p, ')
                                   for line in old])

        cu = (root/'train/bopl_rollout.cu').read_text()
        bench = (TRAIN/'fwd_bench.cu').read_text()
        # Host helpers, plus the real benchmark's legacy -> packed converter.
        helpers = '\n'.join(re.search(r'^.*\b'+name+r'\([^\n]+\{\n[\s\S]*?^}', cu, re.M)[0]
                            for name in ('br_tf32_bits', 'br_frag_floats', 'br_frag_pack_lane', 'br_weight_floats'))
        convert = bench[bench.index('static long frag2_index'):bench.index('Weights load_weights(')]
        code = r'''
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define __host__
#define __device__
#define __forceinline__ inline
struct BrPlan { int tf32, bf16; };
''' + helpers + '\n' + convert + r'''
int main() {
    // D01 ent_q[0,235] lands at word 30080, outside the former 20480-word buffer.
    assert(br_frag_floats(256,128) <= 235*128);
    assert(br_weight_floats({0,0},256,128) > 235*128);
    // v3, v4 +/- geo, attention, fused, FFN, GRU, privileged critic and decoder;
    // also exercise both sides of tile boundaries and >32-bit element products.
    for (int k : {1,7,8,9,15,16,17,31,32,33,64,98,128,256,492,512,516,560,768,1280,1408,65536})
    for (int n : {1,7,8,9,15,16,17,31,32,33,63,64,65,96,128,165,166,256,277,278,512,1536,4117,4118,65536})
    for (int ld : {n, (n+7)&~7, (n+8)&~7}) {
        // Last FP32 row plus N; each packed tile has 32 lanes of 5 or 8 words.
        const size_t end = size_t(k-1)*ld+n, lanes = size_t(1+(n-1)/32)*32;
        const size_t tf = (1+(k-1)/8)*lanes*5, bf = (1+(k-1)/16)*lanes*8;
        for (BrPlan p : {BrPlan{0,0}, {1,0}, {0,1}, {1,1}}) {
            size_t cap = br_weight_floats(p, k, ld);
            assert(cap >= (p.bf16 ? bf : p.tf32 ? tf : end));
            if (p.tf32 || p.bf16) assert(cap == size_t(br_frag_floats(k, ld)));
            else assert(cap == size_t(k)*ld);
        }
        if (ld == n) assert(size_t(br_frag_floats(k,n)) == std::max(tf,bf));
    }
    for (int frag : {1,2,3}) {
        int k = 17, n = 33;  // both dimensions spill into a partial tile
        auto packed = frag_convert(std::vector<char>(frag == 3 ? 24*48*4 : 32*40*4), frag, k, n);
        assert(packed.size() == 4*br_weight_floats({1,0}, k, n));
    }
}
'''
        subprocess.run(['c++', '-std=c++17', '-x', 'c++', '-', '-o', root/'sizes'],
                       input=code, text=True, cwd=root, check=True)
        subprocess.run([root/'sizes'], cwd=root, check=True)


if __name__ == '__main__':
    unittest.main()
