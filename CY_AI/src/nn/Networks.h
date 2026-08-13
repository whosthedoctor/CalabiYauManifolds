#pragma once
#include <torch/torch.h>
#include <vector>

// ─────────────────────────────────────────────────────────────────────────────
// Helper: build a dense block Linear → LayerNorm → LeakyReLU
// ─────────────────────────────────────────────────────────────────────────────
inline torch::nn::Sequential denseBlock(int in, int out, double neg_slope = 0.2) {
    return torch::nn::Sequential(
        torch::nn::Linear(torch::nn::LinearOptions(in, out).bias(true)),
        torch::nn::LayerNorm(torch::nn::LayerNormOptions({out}).elementwise_affine(true)),
        torch::nn::LeakyReLU(torch::nn::LeakyReLUOptions().negative_slope(neg_slope).inplace(true))
    );
}

// ─────────────────────────────────────────────────────────────────────────────
// Generator
//   z ∈ R^{latent_dim}  →  manifold ∈ R^{output_dim}  (tanh-bounded to [-1,1])
//
//   Architecture: 128 → 256 → 512 → 1024 → 512 → 256 → output_dim
//   Uses LayerNorm + LeakyReLU throughout; no BatchNorm (MPS issue).
// ─────────────────────────────────────────────────────────────────────────────
struct GeneratorImpl : torch::nn::Module {
    torch::nn::Sequential net{nullptr};
    torch::nn::Linear     head{nullptr};

    GeneratorImpl(int latent_dim, int output_dim) {
        net = register_module("net", torch::nn::Sequential(
            denseBlock(latent_dim, 256),
            denseBlock(256,  512),
            denseBlock(512, 1024),
            denseBlock(1024, 512),
            denseBlock(512,  256)
        ));
        head = register_module("head", torch::nn::Linear(256, output_dim));
        // Weight init: Xavier uniform for better gradient flow
        for (auto& p : parameters()) {
            if (p.dim() >= 2) torch::nn::init::xavier_uniform_(p);
        }
    }

    torch::Tensor forward(torch::Tensor z) {
        return torch::tanh(head->forward(net->forward(z)));
    }
};
TORCH_MODULE(Generator);

// ─────────────────────────────────────────────────────────────────────────────
// Discriminator  (WGAN-GP: NO normalisation layers — they interfere with GP)
//   manifold ∈ R^{output_dim}  →  scalar score (unconstrained real)
//
//   Architecture: output_dim → 256 → 512 → 512 → 256 → 128 → 1
// ─────────────────────────────────────────────────────────────────────────────
struct DiscriminatorImpl : torch::nn::Module {
    torch::nn::Sequential net{nullptr};
    torch::nn::Linear     head{nullptr};

    explicit DiscriminatorImpl(int input_dim) {
        // No LayerNorm here — WGAN-GP requires Lipschitz via gradient penalty only
        net = register_module("net", torch::nn::Sequential(
            torch::nn::Linear(input_dim, 256),
            torch::nn::LeakyReLU(torch::nn::LeakyReLUOptions().negative_slope(0.2).inplace(true)),
            torch::nn::Linear(256, 512),
            torch::nn::LeakyReLU(torch::nn::LeakyReLUOptions().negative_slope(0.2).inplace(true)),
            torch::nn::Linear(512, 512),
            torch::nn::LeakyReLU(torch::nn::LeakyReLUOptions().negative_slope(0.2).inplace(true)),
            torch::nn::Linear(512, 256),
            torch::nn::LeakyReLU(torch::nn::LeakyReLUOptions().negative_slope(0.2).inplace(true)),
            torch::nn::Linear(256, 128),
            torch::nn::LeakyReLU(torch::nn::LeakyReLUOptions().negative_slope(0.2).inplace(true))
        ));
        head = register_module("head", torch::nn::Linear(128, 1));
        for (auto& p : parameters()) {
            if (p.dim() >= 2) torch::nn::init::xavier_uniform_(p);
        }
    }

    torch::Tensor forward(torch::Tensor x) {
        return head->forward(net->forward(x));
    }
};
TORCH_MODULE(Discriminator);

// ─────────────────────────────────────────────────────────────────────────────
// Critic  (PPO baseline / value function)
//   z ∈ R^{latent_dim}  →  V(z) ∈ R  (expected reward)
// ─────────────────────────────────────────────────────────────────────────────
struct CriticImpl : torch::nn::Module {
    torch::nn::Sequential net{nullptr};
    torch::nn::Linear     head{nullptr};

    explicit CriticImpl(int latent_dim) {
        net = register_module("net", torch::nn::Sequential(
            denseBlock(latent_dim, 256, 0.01),
            denseBlock(256, 256,   0.01),
            denseBlock(256, 128,   0.01)
        ));
        head = register_module("head", torch::nn::Linear(128, 1));
        for (auto& p : parameters()) {
            if (p.dim() >= 2) torch::nn::init::xavier_uniform_(p);
        }
    }

    torch::Tensor forward(torch::Tensor z) {
        return head->forward(net->forward(z));
    }
};
TORCH_MODULE(Critic);

// ─────────────────────────────────────────────────────────────────────────────
// Device selection: prefer MPS (Apple Silicon) → CUDA → CPU
// ─────────────────────────────────────────────────────────────────────────────
inline torch::Device selectDevice() {
    // MPS: try to construct and run a small tensor; fall through on failure
    try {
        torch::Device mps(torch::kMPS);
        torch::zeros({1}, mps);          // will throw if MPS not available
        return mps;
    } catch (...) {}
    if (torch::cuda::is_available()) return {torch::kCUDA};
    return {torch::kCPU};
}

// ─────────────────────────────────────────────────────────────────────────────
// WGAN weight clipping (MPS-safe default)
//   Clips all Discriminator parameters to [-clip, clip] after each step.
//   Less stable than GP but works on every device.
// ─────────────────────────────────────────────────────────────────────────────
inline void applyWeightClipping(Discriminator& disc, float clip = 0.01f) {
    torch::NoGradGuard ng;
    for (auto& p : disc->parameters()) {
        p.data().clamp_(-clip, clip);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// WGAN-GP gradient penalty  (CUDA-only — requires create_graph autograd)
//   Call only when device.type() == torch::kCUDA.
//   On MPS / CPU, use applyWeightClipping instead.
// ─────────────────────────────────────────────────────────────────────────────
inline torch::Tensor gradientPenalty(Discriminator& disc,
                                     torch::Tensor   real,
                                     torch::Tensor   fake) {
    int batch = static_cast<int>(real.size(0));
    auto alpha = torch::rand({batch, 1}, real.options()).expand_as(real);
    auto interp = (alpha * real + (1.f - alpha) * fake.detach()).requires_grad_(true);

    auto d = disc->forward(interp);
    auto grads = torch::autograd::grad(
        {d}, {interp},
        {torch::ones_like(d)},
        /*retain_graph=*/true,
        /*create_graph=*/true
    )[0];

    return ((grads.view({batch, -1}).norm(2, 1) - 1.f).pow(2)).mean();
}
