import os
# os.environ['CUDA_HOME']="/usr/local/cuda-12.9"
# os.environ['TORCH_CUDA_ARCH_LIST']="8.9"
import torch
from xordist import ref_hamming, xor_dist, xor_topk, greedy_matching_gpu, greedy_matching_cpu




def bench(N, S, with_ref=False, warmup=10, rep=100):
    mask = torch.randint(0, 2, (N, S), dtype=torch.bool, device="cuda")
    start = torch.cuda.Event(enable_timing=True)
    end   = torch.cuda.Event(enable_timing=True)

    xor_dist_ = torch.compile(xor_dist, mode="reduce-overhead")
    for _ in range(warmup):
        xor_dist_(mask)
    torch.cuda.synchronize()
    start.record()
    for _ in range(rep):
        xor_dist_(mask)
    end.record()
    torch.cuda.synchronize()
    triton_ms = start.elapsed_time(end) / rep

    if with_ref:
        ref_hamming_ = torch.compile(ref_hamming, mode="reduce-overhead")
        for _ in range(warmup):
            ref_hamming_(mask)
        torch.cuda.synchronize()
        start.record()
        for _ in range(rep):
            ref_hamming_(mask)
        end.record()
        torch.cuda.synchronize()
        ref_ms = start.elapsed_time(end) / rep
        print(f"N={N:5d}  S={S:5d}  triton={triton_ms:.3f}ms  torch={ref_ms:.3f}ms  speedup={ref_ms/triton_ms:.2f}x")
    else:
        print(f"N={N:5d}  S={S:5d}  triton={triton_ms:.3f}ms")


def bench_topk(dists, k=16):
    N = dists.shape[0]
    start = torch.cuda.Event(enable_timing=True)
    end   = torch.cuda.Event(enable_timing=True)

    for _ in range(10):
        torch.topk(dists, k=k, largest=False)
    torch.cuda.synchronize()
    start.record()
    for _ in range(100):
        torch.topk(dists, k=k, largest=False)
    end.record()
    torch.cuda.synchronize()
    print(f"N={N:5d}  k={k:4d}  topk={start.elapsed_time(end) / 100:.3f}ms")


def bench_xor_topk(mask, k=16, warmup=10, rep=100):
    N = mask.shape[0]
    start = torch.cuda.Event(enable_timing=True)
    end   = torch.cuda.Event(enable_timing=True)

    for _ in range(warmup):
        xor_topk(mask, k=k)
    torch.cuda.synchronize()
    start.record()
    for _ in range(rep):
        xor_topk(mask, k=k)
    end.record()
    torch.cuda.synchronize()
    print(f"N={N:5d}  k={k:4d}  xor_topk={start.elapsed_time(end) / rep:.3f}ms")


def bench_greedy_matching(dists_topk, G=4):
    N = dists_topk.values.shape[0]
    k = dists_topk.values.shape[1]

    start = torch.cuda.Event(enable_timing=True)
    end   = torch.cuda.Event(enable_timing=True)

    print('doing CPU benchmark...')
    dists_topk_indices_cpu = dists_topk.indices.to(torch.int32).cpu()
    for _ in range(10):
        greedy_matching_cpu(dists_topk_indices_cpu, G)
    start.record()
    for _ in range(100):
        greedy_matching_cpu(dists_topk_indices_cpu, G)
    end.record()
    torch.cuda.synchronize()
    cpu_ms = start.elapsed_time(end) / 100
    print(f"greedy_matching_cpu: {cpu_ms:.3f}ms")

    print('doing GPU benchmark...')
    for _ in range(10):
        greedy_matching_gpu(dists_topk.indices, G)
    torch.cuda.synchronize()
    start.record()
    for _ in range(100):
        greedy_matching_gpu(dists_topk.indices, G)
    end.record()
    torch.cuda.synchronize()
    gpu_ms = start.elapsed_time(end) / 100

    print(f"N={N:5d}  k={k:4d} G={G:2d} greedy_matching_gpu={gpu_ms:.3f}ms  greedy_matching_cpu={cpu_ms:.3f}ms")



def benchmark_e2e(N, S, k=32, G=8, warmup=10, rep=100):
    """End-to-end benchmark: pack → xor_dist → topk → greedy_matching (GPU)."""
    mask = torch.randint(0, 2, (N, S), dtype=torch.bool, device="cuda")

    start = torch.cuda.Event(enable_timing=True)
    end   = torch.cuda.Event(enable_timing=True)

    def run_full():
        dist       = xor_dist(mask)
        topk       = torch.topk(dist, k=k, largest=False)
        groups     = greedy_matching_gpu(topk.indices, G)
        return groups

    def run_topk():
        _, topk_idx = xor_topk(mask, k=k)
        groups      = greedy_matching_cpu(topk_idx.to(torch.int32).cpu(), G)
        # groups      = greedy_matching_gpu(topk_idx, G)
        return groups

    for run_, label in [ (run_topk, "xor_topk")]:
        for _ in range(warmup):
            run_()
        torch.cuda.synchronize()
        start.record()
        for _ in range(rep):
            run_()
        end.record()
        torch.cuda.synchronize()
        ms = start.elapsed_time(end) / rep
        print(f"e2e  N={N:5d}  S={S:5d}  k={k:3d}  G={G:2d}  [{label}]  {ms:.3f}ms")



if __name__ == "__main__":


    print(f"{'N':>7}  {'S':>7}  {'triton':>12}  {'torch':>10}  {'speedup':>8}")
    for N in [256, 512, 1024, 2048, 4096, 8192]:
        bench(N + 25, S=15 + 75600//32)
    print()
    for S in [128, 256, 512, 1024, 2048, 4096]:
        bench(N=4096, S=S)

    N, S = 4096, 75600//32
    mask = torch.randint(0, 2, (N, S), dtype=torch.bool, device="cuda")
    dists = xor_dist(mask)
    dists_topk = torch.topk(dists, k=128, largest=False)
    print('shape of dists_topk:', dists_topk.values.shape, dists_topk.indices.shape)
    print(dists_topk.values[:5, :5])

    topk_vals, topk_idx = xor_topk(mask, k=128)
    print('shape of xor_topk:', topk_vals.shape, topk_idx.shape)
    print(topk_vals[:5, :5])

    # there are 40 attention heads. So we need to do this 
    N, S = 10*75600//32, 75600//32
    mask = torch.randint(0, 2, (N, S), dtype=torch.bool, device="cuda")
    for k in [16, 32, 64]:
        bench_xor_topk(mask, k=k)

    # benchmark copy to CPU, 
    start = torch.cuda.Event(enable_timing=True)
    end   = torch.cuda.Event(enable_timing=True)
    for _ in range(10):
        dists_topk.indices.to(torch.int32).cpu()
    torch.cuda.synchronize()
    start.record()
    for _ in range(100):
        dists_topk.indices.to(torch.int32).cpu()
    end.record()
    torch.cuda.synchronize()
    print(f"copy to CPU: {start.elapsed_time(end) / 100:.3f}ms")

    
    # benchmark greedy matching on CPU, GPU
    for G in [4, 8, 16]:
        bench_greedy_matching(dists_topk, G=G)

    print()
    for G in [4, 8, 16]:
        benchmark_e2e(N=24 * 75600//32, S=75600//32, k=32, G=G)






