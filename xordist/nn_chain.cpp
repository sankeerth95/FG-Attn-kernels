#include <torch/extension.h>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

// Greedy nearest-neighbor chain traversal.
// topk_idx: [M, k] int32 (CPU) — precomputed k nearest neighbors per row.
// Returns order: [M] int64 — row indices forming the chain.
torch::Tensor nn_chain_cpu(torch::Tensor topk_idx) {
    TORCH_CHECK(topk_idx.device().is_cpu(), "topk_idx must be on CPU");
    TORCH_CHECK(topk_idx.dtype() == torch::kInt32, "topk_idx must be int32");

    const int M = topk_idx.size(0);
    const int k = topk_idx.size(1);
    auto idx = topk_idx.accessor<int32_t, 2>();

    std::vector<bool> visited(M, false);
    auto order = torch::empty(M, torch::kInt64);
    auto order_ptr = order.data_ptr<int64_t>();

    int current      = 0;
    int fallback_ptr = 1;   // never re-scans already-visited prefix → O(M) total
    visited[0]   = true;
    order_ptr[0] = 0;

    for (int step = 1; step < M; step++) {
        int next = -1;
        for (int ki = 0; ki < k; ki++) {
            int nb = idx[current][ki];
            if (!visited[nb]) { next = nb; break; }
        }
        if (next == -1) {
            while (fallback_ptr < M && visited[fallback_ptr]) ++fallback_ptr;
            next = fallback_ptr++;
        }
        visited[next]   = true;
        order_ptr[step] = next;
        current         = next;
    }

    return order;
}

// Batched greedy NN-chain: runs one chain per batch element in parallel (OpenMP).
// topk_idx: [B, M, k] int32 (CPU)
// Returns:  [B, M]    int64 (CPU)
torch::Tensor nn_chain_cpu_batched(torch::Tensor topk_idx) {
    TORCH_CHECK(topk_idx.device().is_cpu(), "topk_idx must be on CPU");
    TORCH_CHECK(topk_idx.dtype() == torch::kInt32, "topk_idx must be int32");
    TORCH_CHECK(topk_idx.dim() == 3, "expected [B, M, k]");

    const int B = topk_idx.size(0);
    const int M = topk_idx.size(1);
    const int k = topk_idx.size(2);
    auto idx   = topk_idx.accessor<int32_t, 3>();
    auto order = torch::empty({B, M}, torch::kInt64);
    auto ord   = order.accessor<int64_t, 2>();

    #pragma omp parallel for schedule(dynamic)
    for (int b = 0; b < B; b++) {
        std::vector<bool> visited(M, false);
        int current = 0, fallback_ptr = 1;
        visited[0] = true;
        ord[b][0]  = 0;
        for (int step = 1; step < M; step++) {
            int next = -1;
            for (int ki = 0; ki < k; ki++) {
                int nb = idx[b][current][ki];
                if (!visited[nb]) { next = nb; break; }
            }
            if (next == -1) {
                while (fallback_ptr < M && visited[fallback_ptr]) ++fallback_ptr;
                next = fallback_ptr++;
            }
            visited[next]  = true;
            ord[b][step]   = next;
            current        = next;
        }
    }
    return order;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("nn_chain_cpu",         &nn_chain_cpu,
          "Greedy nearest-neighbor chain traversal (CPU)");
    m.def("nn_chain_cpu_batched", &nn_chain_cpu_batched,
          "Batched greedy NN-chain, parallel over batch dim via OpenMP");
}
