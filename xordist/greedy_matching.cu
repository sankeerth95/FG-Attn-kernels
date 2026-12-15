#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

// ── GPU greedy grouping ───────────────────────────────────────────────────────
//
// group_id[i]   == -1  → node i is ungrouped
// group_size[g]        → number of nodes currently in group g
// next_gid             → atomic counter for allocating new group IDs
//
// Each ungrouped node i:
//   1. Scans its k neighbors in distance order.
//      If neighbor j already has a group with room (size < G), join it.
//   2. If no joinable group found, atomically allocate a new group.
//
// Run the kernel for multiple rounds until all nodes are grouped.

__global__ void group_kernel(
    const int* __restrict__ indices,    // [N, k]
    int*       __restrict__ group_id,   // [N]
    int*       __restrict__ group_size, // [N]  (max N groups)
    int*       __restrict__ next_gid,   // [1]  atomic group counter
    int N, int k, int G)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N || group_id[i] != -1) return;

    // try to join an existing neighbor's group
    for (int s = 0; s < k; ++s) {
        int j = indices[i * k + s];
        int gj = group_id[j];
        if (gj == -1) continue;

        int old = atomicAdd(&group_size[gj], 1);
        if (old < G) {
            group_id[i] = gj;  // joined group gj as the (old+1)-th member
            return;
        }
        // group full — undo and keep scanning
        atomicSub(&group_size[gj], 1);
    }

    // no joinable neighbor group — seed a new group
    int g = atomicAdd(next_gid, 1);
    group_size[g] = 1;   // write size before making group visible to other threads
    __threadfence();     // ensure group_size[g]=1 is globally visible before group_id[i]=g
    group_id[i] = g;
}

// Returns groups: int32 [N/G, G], groups[g] = node indices in group g.
torch::Tensor greedy_matching_cuda(
    torch::Tensor indices,  // [N, k] int32 neighbor indices
    int G)
{
    TORCH_CHECK(indices.is_cuda(), "indices must be a CUDA tensor");

    int N = indices.size(0);
    int k = indices.size(1);

    auto opts = torch::TensorOptions().dtype(torch::kInt32).device(indices.device());
    auto group_id   = torch::full({N}, -1, opts);
    auto group_size = torch::zeros({N},     opts);
    auto next_gid   = torch::zeros({1},     opts);

    const int threads = 256;
    const int blocks  = (N + threads - 1) / threads;

    int rounds = (N + G - 1) / G;
    for (int r = 0; r < rounds; ++r) {
        group_kernel<<<blocks, threads>>>(
            indices.data_ptr<int>(),
            group_id.data_ptr<int>(),
            group_size.data_ptr<int>(),
            next_gid.data_ptr<int>(),
            N, k, G);
    }

    // Scatter node indices into [num_groups, G] output.
    int num_groups = next_gid.item<int>();
    // Scatter on CPU to avoid per-slot atomics on GPU.
    auto group_id_cpu = group_id.cpu();
    auto groups_cpu   = torch::full({num_groups, G}, -1, torch::dtype(torch::kInt32));
    auto cursor_cpu   = torch::zeros({num_groups},       torch::dtype(torch::kInt32));
    const int* gid = group_id_cpu.data_ptr<int>();
    int* grp       = groups_cpu.data_ptr<int>();
    int* cur       = cursor_cpu.data_ptr<int>();
    for (int i = 0; i < N; ++i) {
        int g = gid[i];
        if (g < 0 || cur[g] >= G) continue;  // guard against ungrouped nodes or race overflow
        grp[g * G + cur[g]++] = i;
    }
    return groups_cpu.to(indices.device());
}

// ── CPU greedy grouping ───────────────────────────────────────────────────────
//
// Outer loop: iterate nodes 0..N-1. For each ungrouped node i, open a new
// group. Inner loop: scan i's k neighbors in distance order, adding each
// ungrouped neighbor until the group reaches size G.
//
// Returns groups: int32 [num_groups, G], groups[g] = node indices in group g.

torch::Tensor greedy_grouping_cpu(
    torch::Tensor indices,  // [N, k] int32 neighbor indices
    int G)
{
    TORCH_CHECK(!indices.is_cuda(), "indices must be a CPU tensor");
    TORCH_CHECK(indices.dtype() == torch::kInt32, "indices must be int32");
    TORCH_CHECK(indices.is_contiguous(), "indices must be contiguous");
    int N = indices.size(0);
    int k = indices.size(1);

    const int* idx_ptr = indices.data_ptr<int>();

    // Worst case: every node seeds its own group (e.g. k=1 with no ungrouped neighbors).
    auto groups = torch::full({N, G}, -1, torch::dtype(torch::kInt32));
    int* grp = groups.data_ptr<int>();

    // membership tracker — not returned, just used to skip grouped nodes
    std::vector<bool> grouped(N, false);
    int next_g = 0;

    for (int i = 0; i < N; ++i) {          // outer: iterate nodes in order
        if (grouped[i]) continue;           // already grouped — skip

        int g = next_g++;
        grp[g * G + 0] = i;
        grouped[i] = true;
        int count = 1;

        for (int s = 0; s < k && count < G; ++s) {  // inner: nearest neighbors first
            int j = idx_ptr[i * k + s];
            if (!grouped[j]) {
                grouped[j] = true;
                grp[g * G + count++] = j;
            }
        }
    }

    return groups.slice(0, 0, next_g);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("greedy_matching", &greedy_matching_cuda,
          "Greedy grouping → int32 [num_groups, G] node indices (CUDA)",
          py::arg("indices"), py::arg("G"));
    m.def("greedy_grouping_cpu", &greedy_grouping_cpu,
          "Greedy grouping → int32 [num_groups, G] node indices (CPU)",
          py::arg("indices"), py::arg("G"));
}
