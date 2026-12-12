"""Isolate the patched dense kernel from trainer graphs, workers and prelaunch."""
from pathlib import Path
import fcntl
import os
import re
import subprocess
import sys
import shutil

import build_private as b
from probe import guard, rsp, OUT, BUILD_SHA


def source():
    cu = (b.BUILD/'train/bopl_rollout.cu').read_text()
    parts = [re.search(pat, cu, re.M)[0] for pat in
             [r'^#define BR_MAX_GROUPS .*$', r'^struct BrLinear .*$',
              r'^__host__ .* br_frag_floats\(.*?\{\n[\s\S]*?^}',
              r'^static inline size_t br_weight_floats\(.*?\{\n[\s\S]*?^}',
              r'^__global__ void br_transpose\(.*?\{\n[\s\S]*?^}']]
    return r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cassert>
#include <cstdio>
#include <vector>
struct BrPlan { int tf32, bf16; };
''' + '\n'.join(parts) + r'''
#define OK(x) do { auto status=(x); if(status!=0){fprintf(stderr,"%s returned %d\n",#x,(int)status);return 1;} } while(0)
int main(int argc,char**) {
    OK(cudaSetDevice(0));
    CUgreenCtx green=nullptr;
    cudaStream_t stream;
    if(argc>1){
        CUdevice dev; CUdevResource all, part, rest; unsigned groups=1; CUdevResourceDesc desc;
        OK(cuDeviceGet(&dev,0)); OK(cuDeviceGetDevResource(dev,&all,CU_DEV_RESOURCE_TYPE_SM));
        OK(cuDevSmResourceSplitByCount(&part,&groups,&all,&rest,0,32));
        assert(groups==1 && part.sm.smCount==32);
        OK(cuDevResourceGenerateDesc(&desc,&part,1)); OK(cuGreenCtxCreate(&green,desc,dev,CU_GREEN_CTX_DEFAULT_STREAM));
        OK(cuGreenCtxStreamCreate(&stream,green,CU_STREAM_NON_BLOCKING,0));
    } else { OK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)); }
    cudaStreamCaptureStatus cap;
    OK(cudaStreamIsCapturing(stream,&cap)); assert(cap==cudaStreamCaptureStatusNone);
    puts("capture query OK"); fflush(stdout);
    const int shapes[][3]={{256,128,128},{516,256,256},{512,512,512},{512,1536,1536},
                           {512,165,168},{512,166,168},{1408,512,512},{33,17,24},{17,33,40}};
    for (auto &shape:shapes) {
        int K=shape[0],N=shape[1],ldt=shape[2],n=3;
        BrLinear src{},dst{};
        size_t words=br_weight_floats({0,0},K,ldt);
        assert(words==size_t(K)*ldt);
        std::vector<float> in(K*N),out(words);
        float *x[3], *y[3];
        for(int g=0;g<n;g++) {
            OK(cudaMalloc(&x[g],4*in.size())); OK(cudaMalloc(&y[g],4*words));
            src.w[g]=x[g];dst.w[g]=y[g];
            for(int i=0;i<N*K;i++) in[i]=float(1+i+g*N*K);
            OK(cudaMemcpy(x[g],in.data(),4*in.size(),cudaMemcpyHostToDevice));
            OK(cudaMemsetAsync(y[g],0,4*words,stream));
        }
        // Default-stream pageable transfers can return before DMA completes.
        OK(cudaStreamSynchronize(nullptr));
        dim3 grid((K + 31) / 32, (N + 31) / 32, n);
        br_transpose<<<grid, dim3(32, 8), 0, stream>>>(src, dst, N, K, ldt);
        OK(cudaGetLastError());OK(cudaStreamSynchronize(stream));
        for(int g=0;g<n;g++) {
            OK(cudaMemcpy(out.data(),y[g],4*words,cudaMemcpyDeviceToHost));
            for(int k=0;k<K;k++) for(int j=0;j<ldt;j++)
                assert(out[k*ldt+j]==(j<N ? float(1+j*K+k+g*N*K) : 0.f));
            OK(cudaFree(x[g]));OK(cudaFree(y[g]));
        }
    }
    OK(cudaStreamDestroy(stream)); if(green) { OK(cuGreenCtxDestroy(green)); }
    puts("verified 9 shapes x 3 groups, including padding");
}
'''


def main():
    record = b.BUILD/'receipt.json'
    rsp.require(b.digest(record) == BUILD_SHA and b.receipt() == rsp.read(record), 'private inputs')
    dest = OUT/'isolated-transpose-fenced'
    nv = Path(sys.prefix)/'lib/python3.11/site-packages/nvidia/cu13'
    exe = dest/'isolated'
    if sys.argv[1:] == ['build']:
        rsp.require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
        dest.mkdir()
        (dest/'isolated.cu').write_text(source())
        subprocess.run([nv/'bin/nvcc','-O3','-std=c++17','-arch=sm_120','-ccbin',shutil.which('g++-15') or 'g++',
                        '-lineinfo',dest/'isolated.cu','-lcuda','-o',exe],check=True)
        (dest/'binary.sha256').write_text(b.digest(exe))
        return
    mode, = sys.argv[1:]
    rsp.require(mode in ('plain','green','green-check') and (dest/'isolated.cu').read_text()==source()
                and b.digest(exe)==(dest/'binary.sha256').read_text(), 'harness drift')
    with (b.A/'research-gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard(); rsp.preflight()
        cmd = [exe]+(['green'] if mode!='plain' else [])
        if mode!='green':
            cmd = [OUT/'sanitizer/bin/compute-sanitizer','--tool','memcheck','--error-exitcode','12',
                   '--padding','128','--print-limit','2','--kill',*cmd]
        log = dest/(mode+'.log')
        with log.open('xb') as f:
            rc = subprocess.run(cmd,pass_fds=(lock.fileno(),),timeout=45,stdout=f,stderr=subprocess.STDOUT).returncode
        lines = log.read_text().splitlines()
        print(mode,rc,b.digest(log),[s for s in lines if not s.startswith('=========     ')])
        rsp.require(rc==0 and 'verified 9 shapes x 3 groups, including padding' in lines and
                    (mode=='green' or '========= ERROR SUMMARY: 0 errors' in lines),'isolation failed')


if __name__=='__main__':
    main()
