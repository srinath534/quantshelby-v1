#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

// Fast thread-local Xoshiro256** PRNG for ultra-low-latency Monte Carlo & Markowitz
struct FastRng {
    uint64_t s[4];

    explicit FastRng(uint64_t seed) {
        for (int i = 0; i < 4; ++i) {
            seed += 0x9e3779b97f4a7c15ULL;
            uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            s[i] = z ^ (z >> 31);
        }
    }

    static inline uint64_t rotl(const uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    inline uint64_t next_u64() {
        const uint64_t result = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    inline double uniform01() {
        return (next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    inline double normal01() {
        double u1 = std::max(1e-12, uniform01());
        double u2 = uniform01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.2831853071795864769 * u2);
    }

    // Student-t with df=6 (variance-normalized to 1.0) via Chi-Square(6) = sum of 6 Z^2
    inline double student_t6_unit() {
        double z = normal01();
        double chi2 = 0.0;
        for (int i = 0; i < 6; ++i) {
            double g = normal01();
            chi2 += g * g;
        }
        // t = z / sqrt(chi2 / 6); unit variance scale = sqrt((6 - 2) / 6) = sqrt(2/3)
        return (z / std::sqrt(std::max(1e-12, chi2 / 6.0))) * 0.816496580927726;
    }
};

extern "C" {

/*
 * 1. ULTRA-LOW-LATENCY FAT-TAILED (STUDENT-T) GBM MONTE CARLO ENGINE
 *    Fuses path simulation + First-Passage TP/SL Barrier Race + Intra-Horizon Max DD
 *    Output layout:
 *      out_paths:       (horizon + 1) * n_sims doubles (row-major: step * n_sims + sim)
 *      out_summary[8]:  [mc_mean, mc_std, prob_profit, prob_touch_tp, prob_touch_sl,
 *                        tp_first_pct, sl_first_pct, med_intra_dd]
 */
EXPORT void mc_student_t_gbm(
    double spot,
    double drift,
    double daily_vol,
    double tp,
    double sl,
    int horizon,
    int n_sims,
    uint64_t seed,
    double* out_paths,
    double* out_summary
) {
    if (horizon <= 0 || n_sims <= 0 || spot <= 0.0) return;

    const bool is_long = (tp >= spot);
    std::vector<double> terminal(n_sims);
    std::vector<double> path_dds(n_sims);

    int profit_cnt = 0;
    int touch_tp_cnt = 0;
    int touch_sl_cnt = 0;
    int tp_first_cnt = 0;
    int sl_first_cnt = 0;

    #pragma omp parallel for reduction(+:profit_cnt,touch_tp_cnt,touch_sl_cnt,tp_first_cnt,sl_first_cnt) schedule(static)
    for (int sim = 0; sim < n_sims; ++sim) {
        FastRng rng(seed + static_cast<uint64_t>(sim) * 0x9e3779b97f4a7c15ULL);
        double px = spot;
        double peak = spot;
        double worst_dd = 0.0;
        int first_tp = horizon + 1;
        int first_sl = horizon + 1;

        out_paths[sim] = spot;  // step 0

        for (int t = 1; t <= horizon; ++t) {
            double shock = rng.student_t6_unit();
            px = px * std::exp(drift + daily_vol * shock);
            if (px < 0.01) px = 0.01;
            out_paths[static_cast<size_t>(t) * n_sims + sim] = px;

            if (px > peak) peak = px;
            double dd = (px - peak) / peak;
            if (dd < worst_dd) worst_dd = dd;

            if (is_long) {
                if (first_tp > horizon && px >= tp) first_tp = t;
                if (first_sl > horizon && px <= sl) first_sl = t;
            } else {
                if (first_tp > horizon && px <= tp) first_tp = t;
                if (first_sl > horizon && px >= sl) first_sl = t;
            }
        }

        terminal[sim] = px;
        path_dds[sim] = worst_dd * 100.0;

        if (px > spot) profit_cnt += 1;
        if (first_tp <= horizon) touch_tp_cnt += 1;
        if (first_sl <= horizon) touch_sl_cnt += 1;
        if (first_tp < first_sl && first_tp <= horizon) {
            tp_first_cnt += 1;
        } else if (first_sl < first_tp && first_sl <= horizon) {
            sl_first_cnt += 1;
        }
    }

    double sum = 0.0;
    for (int i = 0; i < n_sims; ++i) sum += terminal[i];
    double mean = sum / n_sims;

    double sq_diff = 0.0;
    for (int i = 0; i < n_sims; ++i) {
        double d = terminal[i] - mean;
        sq_diff += d * d;
    }
    double std_dev = std::sqrt(sq_diff / n_sims);

    std::nth_element(path_dds.begin(), path_dds.begin() + (n_sims / 2), path_dds.end());
    double med_dd = path_dds[n_sims / 2];

    out_summary[0] = mean;
    out_summary[1] = std_dev;
    out_summary[2] = (100.0 * profit_cnt) / n_sims;
    out_summary[3] = (100.0 * touch_tp_cnt) / n_sims;
    out_summary[4] = (100.0 * touch_sl_cnt) / n_sims;
    out_summary[5] = (100.0 * tp_first_cnt) / n_sims;
    out_summary[6] = (100.0 * sl_first_cnt) / n_sims;
    out_summary[7] = med_dd;
}

/*
 * 2. ULTRA-LOW-LATENCY MARKOWITZ EFFICIENT FRONTIER ENGINE (OPENMP PARALLEL)
 *    Simulates n_portfolios Dirichlet(1) concentration-capped allocations in C++.
 *    Outputs:
 *      out_rets[n_portfolios], out_vols[n_portfolios], out_sharpes[n_portfolios]
 *      out_best_sharpe_w[n_assets], out_min_vol_w[n_assets]
 */
EXPORT void markowitz_frontier(
    const double* mean_rets,
    const double* cov_mat,
    int n_assets,
    int n_portfolios,
    double rf_rate,
    double max_weight_cap,
    uint64_t seed,
    double* out_rets,
    double* out_vols,
    double* out_sharpes,
    double* out_best_sharpe_w,
    double* out_min_vol_w
) {
    if (n_assets < 2 || n_portfolios <= 0) return;

    double cap = std::max(max_weight_cap, (1.0 / n_assets) + 0.01);
    std::vector<double> all_weights(static_cast<size_t>(n_portfolios) * n_assets);

    #pragma omp parallel for schedule(static)
    for (int p = 0; p < n_portfolios; ++p) {
        FastRng rng(seed + static_cast<uint64_t>(p) * 0x517cc1b727220a95ULL);
        double* w = &all_weights[static_cast<size_t>(p) * n_assets];

        // Dirichlet(1) via Exponential(1) = -ln(U)
        double sum_w = 0.0;
        for (int i = 0; i < n_assets; ++i) {
            double u = std::max(1e-12, rng.uniform01());
            w[i] = -std::log(u);
            sum_w += w[i];
        }
        for (int i = 0; i < n_assets; ++i) w[i] /= sum_w;

        // Iterative concentration cap projection
        if (cap < 0.999) {
            for (int iter = 0; iter < 6; ++iter) {
                bool any_over = false;
                double s = 0.0;
                for (int i = 0; i < n_assets; ++i) {
                    if (w[i] > cap) {
                        w[i] = cap;
                        any_over = true;
                    }
                    s += w[i];
                }
                for (int i = 0; i < n_assets; ++i) w[i] /= s;
                if (!any_over) break;
            }
        }

        // Expected return & variance w^T * Cov * w
        double p_ret = 0.0;
        double p_var = 0.0;
        for (int i = 0; i < n_assets; ++i) {
            p_ret += w[i] * mean_rets[i];
            double cov_row_dot = 0.0;
            const double* cov_row = &cov_mat[static_cast<size_t>(i) * n_assets];
            for (int j = 0; j < n_assets; ++j) {
                cov_row_dot += cov_row[j] * w[j];
            }
            p_var += w[i] * cov_row_dot;
        }

        double p_vol = std::sqrt(std::max(1e-12, p_var));
        out_rets[p] = p_ret;
        out_vols[p] = p_vol;
        out_sharpes[p] = (p_ret - rf_rate) / p_vol;
    }

    int best_s_idx = 0;
    int min_v_idx = 0;
    for (int p = 1; p < n_portfolios; ++p) {
        if (out_sharpes[p] > out_sharpes[best_s_idx]) best_s_idx = p;
        if (out_vols[p] < out_vols[min_v_idx]) min_v_idx = p;
    }

    for (int i = 0; i < n_assets; ++i) {
        out_best_sharpe_w[i] = all_weights[static_cast<size_t>(best_s_idx) * n_assets + i];
        out_min_vol_w[i] = all_weights[static_cast<size_t>(min_v_idx) * n_assets + i];
    }
}

/*
 * 3. ULTRA-LOW-LATENCY WALL STREET RISK METRICS KERNEL
 *    Computes VaR95, VaR99, CVaR95, Skewness, Excess Kurtosis, Max DD, Ulcer Index
 *    in a single C++ pass.
 *    out_metrics[7]: [var95, var99, cvar95, skew, ex_kurt, max_dd_pct, ulcer_idx]
 */
EXPORT void compute_risk_metrics(
    const double* daily_rets,
    int n,
    double* out_dd_curve,
    double* out_metrics
) {
    if (n < 5) return;

    double sum = 0.0;
    double wealth = 1.0;
    double peak = 1.0;
    double max_dd = 0.0;
    double dd_sq_sum = 0.0;

    std::vector<double> sorted_r(daily_rets, daily_rets + n);
    for (int i = 0; i < n; ++i) {
        sum += daily_rets[i];
        wealth *= (1.0 + daily_rets[i]);
        if (wealth > peak) peak = wealth;
        double dd_pct = ((wealth / peak) - 1.0) * 100.0;
        out_dd_curve[i] = dd_pct;
        if (dd_pct < max_dd) max_dd = dd_pct;
        dd_sq_sum += dd_pct * dd_pct;
    }

    double mu = sum / n;
    double m2 = 0.0, m3 = 0.0, m4 = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = daily_rets[i] - mu;
        double d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    double var = std::max(1e-12, m2 / n);
    double sig = std::sqrt(var);
    double skew = (m3 / n) / (sig * sig * sig);
    double ex_kurt = (m4 / n) / (var * var) - 3.0;

    std::sort(sorted_r.begin(), sorted_r.end());
    int idx95 = std::max(0, static_cast<int>(std::floor(0.05 * (n - 1))));
    int idx99 = std::max(0, static_cast<int>(std::floor(0.01 * (n - 1))));
    double var95 = sorted_r[idx95];
    double var99 = sorted_r[idx99];

    double tail_sum = 0.0;
    int tail_cnt = 0;
    for (int i = 0; i <= idx95; ++i) {
        tail_sum += sorted_r[i];
        tail_cnt += 1;
    }
    double cvar95 = tail_sum / std::max(1, tail_cnt);

    out_metrics[0] = var95;
    out_metrics[1] = var99;
    out_metrics[2] = cvar95;
    out_metrics[3] = skew;
    out_metrics[4] = ex_kurt;
    out_metrics[5] = max_dd;
    out_metrics[6] = std::sqrt(dd_sq_sum / n);
}

}  // extern "C"
