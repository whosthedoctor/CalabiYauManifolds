#pragma once
#include <vector>
#include <string>
#include <cmath>
#include <nlohmann/json.hpp>

struct CYManifold {
    // ── Hodge numbers ────────────────────────────────────────────────────────
    int   h11 = 0;
    int   h21 = 0;
    int   euler = 0;
    int   chiral_index = 0;

    // ── Derived physics quantities ────────────────────────────────────────────
    float kahler_volume  = 0.f;
    float yukawa_top     = 0.f;
    float su5_violation  = 0.f;
    float anomaly_resid  = 0.f;

    // ── Reward breakdown ─────────────────────────────────────────────────────
    float r_chiral          = 0.f;
    float r_su5             = 0.f;
    float r_anomaly         = 0.f;
    float r_kahler          = 0.f;
    float r_yukawa          = 0.f;
    float r_euler           = 0.f;
    float r_bundle_spread   = 0.f;
    float r_hodge_diversity = 0.f;
    float reward            = 0.f;

    // ── Raw CY geometric data ─────────────────────────────────────────────────
    // The actual decoded network outputs in physical units.
    // Array length = h11_max_stored (not h11); only the first h11 entries are
    // physically active — the rest are the network's unused directions.
    //
    //   bundle_matrix[i * h11_max + a]  = B_{ia}   (5 line bundles × h11_max)
    //   kahler_moduli[a]                = t^a       (Kähler parameters)
    //   c2_class[a]                     = c₂(TX)_a  (second Chern class)
    //   intersection_diag[a]            = I_{aaa}   (diagonal triple intersections)
    int                h11_max_stored   = 0;
    std::vector<float> bundle_matrix;       // [5 * h11_max]  row-major: B[i][a]
    std::vector<float> kahler_moduli;       // [h11_max]
    std::vector<float> c2_class;            // [h11_max]
    std::vector<float> intersection_diag;   // [h11_max]  I_{aaa} only

    // ── Meta ─────────────────────────────────────────────────────────────────
    int64_t iteration = 0;

    bool sm_candidate() const {
        return chiral_index == 3
            && su5_violation < 0.5f
            && kahler_volume > 0.f
            && std::abs(yukawa_top) > 1e-3f;
    }

    nlohmann::json toJson() const {
        return {
            {"h11",              h11},
            {"h21",              h21},
            {"euler",            euler},
            {"chiral_index",     chiral_index},
            {"kahler_volume",    kahler_volume},
            {"yukawa_top",       yukawa_top},
            {"su5_violation",    su5_violation},
            {"anomaly_resid",    anomaly_resid},
            {"r_chiral",         r_chiral},
            {"r_su5",            r_su5},
            {"r_anomaly",        r_anomaly},
            {"r_kahler",         r_kahler},
            {"r_yukawa",         r_yukawa},
            {"r_euler",          r_euler},
            {"r_bundle_spread",  r_bundle_spread},
            {"r_hodge_diversity",r_hodge_diversity},
            {"reward",           reward},
            {"sm_candidate",     sm_candidate()},
            {"iteration",        iteration},
            {"h11_max_stored",   h11_max_stored},
            {"bundle_matrix",    bundle_matrix},
            {"kahler_moduli",    kahler_moduli},
            {"c2_class",         c2_class},
            {"intersection_diag",intersection_diag}
        };
    }
};
