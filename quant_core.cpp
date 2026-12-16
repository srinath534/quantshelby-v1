#include <cstring>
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


// ============================================================================
// HELPER MATH FOR 6-PILLAR QUANT ENGINE
// ============================================================================
namespace qs_math {
inline double norm_cdf(double x) {
    return 0.5 * std::erfc(-x * 0.70710678118654752440);
}
inline double norm_pdf(double x) {
    return 0.39894228040143267794 * std::exp(-0.5 * x * x);
}
inline double clamp_val(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}
inline double compute_hurst_rs(const double* rets, int n) {
    if (n < 20) return 0.5;
    double mean = 0.0;
    for (int i = 0; i < n; ++i) mean += rets[i];
    mean /= static_cast<double>(n);

    double cum = 0.0, max_c = -1e18, min_c = 1e18, var_sum = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = rets[i] - mean;
        cum += d;
        if (cum > max_c) max_c = cum;
        if (cum < min_c) min_c = cum;
        var_sum += d * d;
    }
    double r = max_c - min_c;
    double s = std::sqrt(var_sum / std::max(n - 1, 1));
    if (s <= 1e-12 || r <= 1e-12) return 0.5;
    double h = std::log(r / s) / std::log(static_cast<double>(n));
    return clamp_val(h, 0.05, 0.95);
}
}  // namespace qs_math

// ============================================================================
// 4. ZERO-COPY BATCH ALPHA SCAN ACROSS ALL 218+ F&O STOCKS (OHLCV MATRIX)
// Output per stock (8 doubles):
// [0] ema_ribbon_atr   [1] autocorr_lag1   [2] vol_breakout_z   [3] garch_ann_vol
// [4] hurst_60         [5] atr_14          [6] rvol_20          [7] momentum_score
// ============================================================================
EXPORT void qs_batch_alpha_scan(
    const double* close_mat,
    const double* high_mat,
    const double* low_mat,
    const double* vol_mat,
    int n_stocks,
    int t_bars,
    double* out_features
) {
    if (t_bars < 65 || n_stocks <= 0) return;

    #pragma omp parallel for schedule(static)
    for (int s = 0; s < n_stocks; ++s) {
        const double* c = close_mat + static_cast<size_t>(s) * t_bars;
        const double* h = high_mat  + static_cast<size_t>(s) * t_bars;
        const double* l = low_mat   + static_cast<size_t>(s) * t_bars;
        const double* v = vol_mat   + static_cast<size_t>(s) * t_bars;

        double ema9 = c[0], ema21 = c[0], ema50 = c[0];
        const double k9 = 2.0 / 10.0, k21 = 2.0 / 22.0, k50 = 2.0 / 51.0;

        // Recursive GARCH(1,1): omega=1e-6, alpha=0.09, beta=0.89
        double sigma2 = 0.00025;
        std::vector<double> rets(t_bars, 0.0);

        for (int t = 1; t < t_bars; ++t) {
            ema9  = c[t] * k9  + ema9  * (1.0 - k9);
            ema21 = c[t] * k21 + ema21 * (1.0 - k21);
            ema50 = c[t] * k50 + ema50 * (1.0 - k50);

            double r = (c[t - 1] > 1e-9 && c[t] > 1e-9) ? std::log(c[t] / c[t - 1]) : 0.0;
            rets[t] = r;
            sigma2 = 1e-6 + 0.09 * (r * r) + 0.89 * sigma2;
        }

        // Trailing ATR(14)
        double atr_sum = 0.0;
        for (int t = t_bars - 14; t < t_bars; ++t) {
            double tr1 = h[t] - l[t];
            double tr2 = std::fabs(h[t] - c[t - 1]);
            double tr3 = std::fabs(l[t] - c[t - 1]);
            atr_sum += std::max(tr1, std::max(tr2, tr3));
        }
        double atr14 = std::max(atr_sum / 14.0, 1e-9);

        // Trailing 20-bar Donchian Volatility Breakout Z-Score & RVOL(20)
        double sum_c = 0.0, sum_c2 = 0.0, sum_v = 0.0;
        for (int t = t_bars - 21; t < t_bars - 1; ++t) {
            sum_c  += c[t];
            sum_c2 += c[t] * c[t];
            sum_v  += v[t];
        }
        double mean_c = sum_c / 20.0;
        double std_c  = std::sqrt(std::max((sum_c2 / 20.0) - (mean_c * mean_c), 1e-12));
        double vol_breakout_z = (c[t_bars - 1] - mean_c) / std_c;
        double rvol20 = v[t_bars - 1] / std::max(sum_v / 20.0, 1e-9);

        // Lag-1 Autocorrelation over last 30 returns
        const int win_ac = 30;
        double mx = 0.0, my = 0.0;
        for (int t = t_bars - win_ac; t < t_bars; ++t) {
            mx += rets[t - 1];
            my += rets[t];
        }
        mx /= win_ac; my /= win_ac;
        double cov = 0.0, vx = 0.0, vy = 0.0;
        for (int t = t_bars - win_ac; t < t_bars; ++t) {
            double dx = rets[t - 1] - mx;
            double dy = rets[t] - my;
            cov += dx * dy;
            vx  += dx * dx;
            vy  += dy * dy;
        }
        double autocorr_lag1 = (vx > 1e-12 && vy > 1e-12) ? (cov / std::sqrt(vx * vy)) : 0.0;

        // Trailing 60-bar R/S Hurst Exponent
        double hurst60 = qs_math::compute_hurst_rs(rets.data() + (t_bars - 60), 60);

        double ema_ribbon_atr = ((ema9 - ema21) + (ema21 - ema50)) / atr14;
        double garch_ann_vol  = std::sqrt(std::max(sigma2, 1e-12)) * std::sqrt(252.0);
        double mom_score = qs_math::clamp_val(
            ema_ribbon_atr * 18.0 + vol_breakout_z * 15.0 + autocorr_lag1 * 25.0 + (hurst60 - 0.5) * 40.0,
            -100.0, 100.0
        );

        double* out = out_features + static_cast<size_t>(s) * 8;
        out[0] = ema_ribbon_atr;
        out[1] = autocorr_lag1;
        out[2] = vol_breakout_z;
        out[3] = garch_ann_vol;
        out[4] = hurst60;
        out[5] = atr14;
        out[6] = rvol20;
        out[7] = mom_score;
    }
}

// ============================================================================
// 5. SUB-MILLISECOND SNAPSHOT ALPHA SCORER FOR 218+ LIVE F&O QUOTES
// Output per stock (8 doubles):
// [0] buy_score   [1] sell_score   [2] swing_score   [3] lt_score
// [4] stat_arb_z  [5] est_vol_ann  [6] impact_bps    [7] liq_score
// ============================================================================
EXPORT void qs_batch_snapshot_alpha(
    const double* ltp,
    const double* open_px,
    const double* high_px,
    const double* low_px,
    const double* pchange,
    const double* value_cr,
    const double* year_high,
    const double* ret_30d,
    const double* ret_365d,
    int n_stocks,
    double capital_inr,
    double* out_scores
) {
    if (n_stocks <= 0) return;

    double sum_pc = 0.0, sum_pc2 = 0.0;
    for (int i = 0; i < n_stocks; ++i) {
        sum_pc  += pchange[i];
        sum_pc2 += pchange[i] * pchange[i];
    }
    double mean_pc = sum_pc / static_cast<double>(n_stocks);
    double std_pc  = std::sqrt(std::max((sum_pc2 / static_cast<double>(n_stocks)) - mean_pc * mean_pc, 1e-6));

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n_stocks; ++i) {
        double p  = std::max(ltp[i], 1e-6);
        double hi = std::max(high_px[i], p);
        double lo = std::min(low_px[i], p);
        double op = open_px[i] > 1e-6 ? open_px[i] : p;
        double yh = year_high[i] > 1e-6 ? year_high[i] : hi;
        double pc = pchange[i];
        double vc = std::max(value_cr[i], 0.0);

        double rng_pos   = (hi - lo) > 0.01 ? qs_math::clamp_val((p - lo) / (hi - lo), 0.0, 1.0) : 0.5;
        double open_drv  = ((p - op) / op) * 100.0;
        double dist_52h  = ((p - yh) / yh) * 100.0;
        double liq_sc    = qs_math::clamp_val(std::log1p(vc) / 7.0, 0.0, 1.0);
        double cs_z      = (pc - mean_pc) / std_pc;

        double parkinson_daily = (hi > lo && lo > 1e-6)
            ? std::log(hi / lo) / std::sqrt(4.0 * std::log(2.0))
            : 0.015;
        double est_vol_ann = qs_math::clamp_val(parkinson_daily * std::sqrt(252.0), 0.10, 1.20);

        double order_notional_cr = (capital_inr * 0.10) / 1e7;
        double part_rate = order_notional_cr / std::max(vc, 0.5);
        double impact_bps = 3.5 + (parkinson_daily * 100.0) * std::sqrt(std::max(part_rate, 1e-6)) * 100.0;
        impact_bps = qs_math::clamp_val(impact_bps, 3.5, 95.0);

        double buy_sc =
            qs_math::clamp_val(pc, -5.0, 8.0) * 6.5
            + qs_math::clamp_val(open_drv, -4.0, 6.0) * 5.0
            + rng_pos * 22.0
            + liq_sc * 18.0
            - impact_bps * 0.12;

        double sell_sc =
            qs_math::clamp_val(-pc, -5.0, 8.0) * 6.5
            + qs_math::clamp_val(-open_drv, -4.0, 6.0) * 5.0
            + (1.0 - rng_pos) * 22.0
            + liq_sc * 18.0
            - impact_bps * 0.12;

        double swing_sc =
            (100.0 + qs_math::clamp_val(dist_52h, -40.0, 0.0) * 2.2) * 0.45
            + qs_math::clamp_val(ret_30d[i], -15.0, 30.0) * 1.4
            + qs_math::clamp_val(pc, -3.0, 5.0) * 3.0
            + liq_sc * 18.0
            - impact_bps * 0.10;

        double lt_sc =
            qs_math::clamp_val(ret_365d[i], -20.0, 80.0) * 0.70
            + (100.0 + qs_math::clamp_val(dist_52h, -45.0, 0.0) * 1.6) * 0.35
            + liq_sc * 25.0
            - est_vol_ann * 12.0;

        double* out = out_scores + static_cast<size_t>(i) * 8;
        out[0] = buy_sc;
        out[1] = sell_sc;
        out[2] = swing_sc;
        out[3] = lt_sc;
        out[4] = cs_z;
        out[5] = est_vol_ann;
        out[6] = impact_bps;
        out[7] = liq_sc;
    }
}

// ============================================================================
// 6. STATISTICAL ARBITRAGE: 1D KALMAN FILTER HEDGE & ENGLE-GRANGER ADF
// Output (4 doubles): [0] beta_t  [1] alpha_t  [2] z_score  [3] adf_t_stat
// ============================================================================
EXPORT void qs_kalman_pairs_signal(
    const double* y_prices,
    const double* x_prices,
    int n,
    double delta_q,
    double obs_r,
    double* out_stats
) {
    if (n < 30) return;

    double beta = 1.0, alpha = 0.0;
    double P00 = 1.0, P01 = 0.0, P10 = 0.0, P11 = 1.0;
    const double vw = delta_q / std::max(1.0 - delta_q, 1e-6);

    std::vector<double> spreads(n, 0.0);
    double last_z = 0.0;

    for (int t = 0; t < n; ++t) {
        double lx = std::log(std::max(x_prices[t], 1e-9));
        double ly = std::log(std::max(y_prices[t], 1e-9));

        P00 += vw; P11 += vw;

        double e = ly - (beta * lx + alpha);
        spreads[t] = e;

        double S = lx * (P00 * lx + P01) + (P10 * lx + P11) + obs_r;
        double std_S = std::sqrt(std::max(S, 1e-12));
        last_z = e / std_S;

        double K0 = (P00 * lx + P01) / S;
        double K1 = (P10 * lx + P11) / S;

        beta  += K0 * e;
        alpha += K1 * e;

        double nP00 = (1.0 - K0 * lx) * P00 - K0 * P10;
        double nP01 = (1.0 - K0 * lx) * P01 - K0 * P11;
        double nP10 = -K1 * lx * P00 + (1.0 - K1) * P10;
        double nP11 = -K1 * lx * P01 + (1.0 - K1) * P11;
        P00 = nP00; P01 = nP01; P10 = nP10; P11 = nP11;
    }

    double sum_xy = 0.0, sum_x2 = 0.0;
    for (int t = 10; t < n; ++t) {
        double de = spreads[t] - spreads[t - 1];
        double ep = spreads[t - 1];
        sum_xy += ep * de;
        sum_x2 += ep * ep;
    }
    double gamma = (sum_x2 > 1e-12) ? (sum_xy / sum_x2) : 0.0;
    double rss = 0.0;
    for (int t = 10; t < n; ++t) {
        double resid = (spreads[t] - spreads[t - 1]) - gamma * spreads[t - 1];
        rss += resid * resid;
    }
    double se_gamma = std::sqrt((rss / std::max(n - 11, 1)) / std::max(sum_x2, 1e-12));
    double adf_t = (se_gamma > 1e-12) ? (gamma / se_gamma) : 0.0;

    out_stats[0] = beta;
    out_stats[1] = alpha;
    out_stats[2] = last_z;
    out_stats[3] = adf_t;
}

// ============================================================================
// 7. DERIVATIVES PRICING: BLACK-SCHOLES GREEKS + HESTON STOCHASTIC VOL MC
// Output (6 doubles): [0] bs_price [1] delta [2] gamma [3] vega [4] theta [5] heston_price
// ============================================================================
EXPORT void qs_derivatives_pricer(
    double S, double K, double T, double r, double sigma,
    int is_call,
    double kappa, double theta_v, double xi, double rho,
    int mc_paths,
    double* out_vals
) {
    double safe_S = std::max(S, 1e-6);
    double safe_K = std::max(K, 1e-6);
    double safe_T = std::max(T, 1e-5);
    double safe_sig = std::max(sigma, 1e-4);

    double sqrtT = std::sqrt(safe_T);
    double d1 = (std::log(safe_S / safe_K) + (r + 0.5 * safe_sig * safe_sig) * safe_T) / (safe_sig * sqrtT);
    double d2 = d1 - safe_sig * sqrtT;
    double pdf_d1 = qs_math::norm_pdf(d1);
    double disc = std::exp(-r * safe_T);

    double bs_price, delta, theta;
    if (is_call) {
        bs_price = safe_S * qs_math::norm_cdf(d1) - safe_K * disc * qs_math::norm_cdf(d2);
        delta    = qs_math::norm_cdf(d1);
        theta    = (-safe_S * pdf_d1 * safe_sig / (2.0 * sqrtT) - r * safe_K * disc * qs_math::norm_cdf(d2)) / 365.0;
    } else {
        bs_price = safe_K * disc * qs_math::norm_cdf(-d2) - safe_S * qs_math::norm_cdf(-d1);
        delta    = qs_math::norm_cdf(d1) - 1.0;
        theta    = (-safe_S * pdf_d1 * safe_sig / (2.0 * sqrtT) + r * safe_K * disc * qs_math::norm_cdf(-d2)) / 365.0;
    }
    double gamma = pdf_d1 / (safe_S * safe_sig * sqrtT);
    double vega  = (safe_S * pdf_d1 * sqrtT) / 100.0;

    const int steps = 40;
    const double dt = safe_T / steps;
    const double sqrt_dt = std::sqrt(dt);
    const double rho_comp = std::sqrt(std::max(1.0 - rho * rho, 0.0));
    double payoff_sum = 0.0;

    #pragma omp parallel reduction(+:payoff_sum)
    {
        uint64_t seed = 1337ULL;
        #ifdef _OPENMP
        seed += static_cast<uint64_t>(omp_get_thread_num()) * 999983ULL;
        #endif
        std::mt19937_64 rng(seed);
        std::normal_distribution<double> nd(0.0, 1.0);

        #pragma omp for schedule(static)
        for (int p = 0; p < mc_paths; ++p) {
            double st = safe_S;
            double vt = safe_sig * safe_sig;
            for (int step = 0; step < steps; ++step) {
                double z1 = nd(rng);
                double z2 = rho * z1 + rho_comp * nd(rng);
                double v_pos = std::max(vt, 0.0);
                st *= std::exp((r - 0.5 * v_pos) * dt + std::sqrt(v_pos) * sqrt_dt * z1);
                vt += kappa * (theta_v - v_pos) * dt + xi * std::sqrt(v_pos) * sqrt_dt * z2;
            }
            double payoff = is_call ? std::max(st - safe_K, 0.0) : std::max(safe_K - st, 0.0);
            payoff_sum += payoff;
        }
    }

    out_vals[0] = bs_price;
    out_vals[1] = delta;
    out_vals[2] = gamma;
    out_vals[3] = vega;
    out_vals[4] = theta;
    out_vals[5] = disc * (payoff_sum / std::max(mc_paths, 1));
}

// ============================================================================
// 8. EXECUTION MICROSTRUCTURE: ALMGREN-CHRISS OPTIMAL SLICING & IMPACT (BPS)
// ============================================================================
EXPORT double qs_almgren_chriss_schedule(
    double total_qty,
    double price,
    double adv_shares,
    double daily_vol,
    double risk_aversion_lambda,
    int n_slices,
    double* out_slice_qtys
) {
    if (n_slices <= 0 || total_qty <= 0.0) return 0.0;

    double safe_adv = std::max(adv_shares, 1.0);
    double safe_vol = std::max(daily_vol, 0.005);
    double eta   = 0.142 * safe_vol / safe_adv;
    double gamma = 0.050 * safe_vol / safe_adv;
    double kappa = std::sqrt(std::max((risk_aversion_lambda * safe_vol * safe_vol) / std::max(eta, 1e-12), 1e-8));
    double tau   = 1.0 / static_cast<double>(n_slices);
    double denom = std::sinh(kappa * 1.0);
    double allocated = 0.0;

    for (int j = 0; j < n_slices; ++j) {
        double t_curr = j * tau;
        double t_next = (j + 1) * tau;
        double x_curr = (denom > 1e-12) ? total_qty * std::sinh(kappa * (1.0 - t_curr)) / denom : total_qty * (1.0 - t_curr);
        double x_next = (denom > 1e-12) ? total_qty * std::sinh(kappa * (1.0 - t_next)) / denom : total_qty * (1.0 - t_next);
        double slice  = std::max(0.0, x_curr - x_next);
        out_slice_qtys[j] = slice;
        allocated += slice;
    }
    if (allocated > 0.0) {
        out_slice_qtys[n_slices - 1] += (total_qty - allocated);
    }

    double participation = total_qty / safe_adv;
    double impact_bps = 3.5 + (gamma * total_qty * 10000.0) + (safe_vol * 100.0 * std::sqrt(participation) * 100.0);
    return qs_math::clamp_val(impact_bps, 3.5, 150.0);
}

}  // extern "C"
