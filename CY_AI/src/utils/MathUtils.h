#pragma once
#include <vector>
#include <tuple>
#include <cmath>
#include <torch/torch.h>

// ─────────────────────────────────────────────────────────────────────────────
// SymTensorIndex
//
// Precomputes the index layout for the symmetric triple intersection tensor
// I_{abc} with 0 ≤ a ≤ b ≤ c < h11_max.
//
// The generator outputs I in a flattened vector of length n_unique.
// We store (a,b,c) triples and symmetry factors so that:
//
//   Volume = Σ_k sym_factor[k] · I_flat[k] · t[a_k] · t[b_k] · t[c_k]
//
// This reproduces (1/6) Σ_{all a,b,c} I_{abc} t^a t^b t^c correctly.
// ─────────────────────────────────────────────────────────────────────────────
struct SymTensorIndex {
    std::vector<int>   a, b, c;
    std::vector<float> sym_factor;   // 1 if a<b<c, 0.5 if two equal, 1/6 if all equal
    int n_unique = 0;

    // bc_factor[k]: for scatter into c2(V)_a, accounts for the (b,c) symmetry
    // factor so that c2(V)_a = Σ_{b≤c} bc_factor[k] · I_flat[k] · Σ_i B_i[b] B_i[c]
    std::vector<float> bc_factor;    // 1 if b=c, 2 if b<c  (before the 1/2 from c2 def)

    static SymTensorIndex build(int h) {
        SymTensorIndex out;
        for (int ai = 0; ai < h; ++ai)
            for (int bi = ai; bi < h; ++bi)
                for (int ci = bi; ci < h; ++ci) {
                    out.a.push_back(ai);
                    out.b.push_back(bi);
                    out.c.push_back(ci);

                    int n_same = (ai==bi ? 1:0) + (bi==ci ? 1:0);
                    float sf = (n_same == 0) ? 1.0f
                             : (n_same == 1) ? 0.5f
                             :                 1.0f/6.0f;
                    out.sym_factor.push_back(sf);

                    out.bc_factor.push_back((bi == ci) ? 1.0f : 2.0f);
                }
        out.n_unique = static_cast<int>(out.a.size());
        return out;
    }

    // Convert to LibTorch int64 tensors for use in index_select / scatter_add
    void toTensors(torch::Tensor& ta, torch::Tensor& tb, torch::Tensor& tc,
                   torch::Tensor& tsf, torch::Tensor& tbcf,
                   torch::Device dev = torch::kCPU) const {
        auto opts_i = torch::TensorOptions().dtype(torch::kLong).device(dev);
        auto opts_f = torch::TensorOptions().dtype(torch::kFloat).device(dev);

        ta  = torch::tensor(std::vector<int64_t>(a.begin(),  a.end()),  opts_i);
        tb  = torch::tensor(std::vector<int64_t>(b.begin(),  b.end()),  opts_i);
        tc  = torch::tensor(std::vector<int64_t>(c.begin(),  c.end()),  opts_i);
        tsf = torch::tensor(sym_factor,  opts_f);
        tbcf= torch::tensor(bc_factor,   opts_f);
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// CY output-dimension helper
//   output_dim = 2(h11,h21) + n_I(intersection) + h11(c2) + 5*h11(bundle) + h11(kahler)
// ─────────────────────────────────────────────────────────────────────────────
inline int cyOutputDim(int h11_max) {
    int n_I = h11_max * (h11_max + 1) * (h11_max + 2) / 6;
    return 2 + n_I + h11_max + 5 * h11_max + h11_max;
}

// ─────────────────────────────────────────────────────────────────────────────
// Slice offsets into the flat generator output vector
// ─────────────────────────────────────────────────────────────────────────────
struct CYSlices {
    int h11_start, h21_start;
    int I_start,   I_end;
    int c2_start,  c2_end;
    int bun_start, bun_end;
    int kah_start, kah_end;

    explicit CYSlices(int h11_max) {
        int n_I = h11_max * (h11_max+1) * (h11_max+2) / 6;
        h11_start = 0;  h21_start = 1;
        I_start   = 2;  I_end   = 2 + n_I;
        c2_start  = I_end;  c2_end  = c2_start + h11_max;
        bun_start = c2_end; bun_end = bun_start + 5 * h11_max;
        kah_start = bun_end; kah_end = kah_start + h11_max;
    }
};
