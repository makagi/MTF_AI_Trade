//+------------------------------------------------------------------+
//|                                                 ZlemaSrField.mqh |
//|     Pure-ZLEMA S/R Field, RW_Price_Filter, Reach Cone & Rules    |
//|     Reference Truth: src/zlema_sr_field.py, CS-32 F6, CS-35 V4/V1|
//+------------------------------------------------------------------+
#ifndef __MTF_AI_TRADE_ZLEMA_SR_FIELD_MQH__
#define __MTF_AI_TRADE_ZLEMA_SR_FIELD_MQH__

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>
#include <MTF_AI_Trade/Features/LogAtrAndHarRv.mqh>
#include <MTF_AI_Trade/Features/MtfBbField.mqh>

#define MTF_ZLEMA_LADDER_COUNT 18

// Exact Student-t (df=3.5, causal OOS mean 3.51) vs Gaussian tail cone ratios relative to 80% half-width
// Verified against scipy.stats.t(df=3.5) & BTCUSD 1H OOS B2..B6 (PIT chi2: 1019.0 -> 130.7, 99% Winkler: -16.2%)
#define MTF_STUDT_DF_DEFAULT       3.5
#define MTF_STUDT35_RATIO_90_VS_80 1.40966
#define MTF_STUDT35_RATIO_95_VS_80 1.86486
#define MTF_STUDT35_RATIO_99_VS_80 3.22579
#define MTF_GAUSS_RATIO_90_VS_80   1.28349
#define MTF_GAUSS_RATIO_95_VS_80   1.52937
#define MTF_GAUSS_RATIO_99_VS_80   2.00993

const int MTF_ZLEMA_LADDER_18[MTF_ZLEMA_LADDER_COUNT] =
  {
   5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597, 2584, 4181, 6765, 10946, 17711
  };

enum ENUM_ZLEMA_PAIR_STATE
  {
   ZLEMA_STATE_INVALID                = -1,
   ZLEMA_STATE_PARALLEL_TREND         = 0,
   ZLEMA_STATE_DIVERGING_TREND        = 1,
   ZLEMA_STATE_CONVERGING_PULLBACK    = 2,
   ZLEMA_STATE_COUNTER_CROSS_APPROACH = 3,
   ZLEMA_STATE_COUNTER_DIVERGING      = 4,
   ZLEMA_STATE_OSCILLATING_CHOP       = 5
  };

struct SZlemaPairSnapshot
  {
   int    order_sign;
   double gap_signed;
   double abs_gap;
   double d_abs_gap;
   double cross_cnt;
   double vel_flip_cnt;
   int    state_id;
   int    price_pos_id;
   bool   valid;
  };

struct SRwPriceRoomResult
  {
   double rw_parent_room;
   int    rw_wall_cross_tau;
   int    horizon_used;
   bool   valid;
  };

void ResetZlemaPairSnapshot(SZlemaPairSnapshot &out)
  {
   out.order_sign   = 0;
   out.gap_signed   = EMPTY_VALUE;
   out.abs_gap      = EMPTY_VALUE;
   out.d_abs_gap    = EMPTY_VALUE;
   out.cross_cnt    = 0.0;
   out.vel_flip_cnt = 0.0;
   out.state_id     = (int)ZLEMA_STATE_INVALID;
   out.price_pos_id = -1;
   out.valid        = false;
  }

void ResetRwPriceRoomResult(SRwPriceRoomResult &out)
  {
   out.rw_parent_room    = EMPTY_VALUE;
   out.rw_wall_cross_tau = -1;
   out.horizon_used      = 0;
   out.valid             = false;
  }

string ZlemaPairStateToString(const int state_id)
  {
   switch(state_id)
     {
      case ZLEMA_STATE_PARALLEL_TREND:         return "PARALLEL_TREND";
      case ZLEMA_STATE_DIVERGING_TREND:        return "DIVERGING_TREND";
      case ZLEMA_STATE_CONVERGING_PULLBACK:    return "CONVERGING_PB";
      case ZLEMA_STATE_COUNTER_CROSS_APPROACH: return "COUNTER_APPROACH";
      case ZLEMA_STATE_COUNTER_DIVERGING:      return "COUNTER_DIVERGE";
      case ZLEMA_STATE_OSCILLATING_CHOP:       return "OSCILLATING_CHOP";
      default:                                 return "INVALID";
     }
  }

//+------------------------------------------------------------------+
//| Exact ZLEMA parameters matching src/zlema_sr_field.py            |
//+------------------------------------------------------------------+
bool ZlemaGetParams(const int period, int &out_lag, double &out_alpha, int &out_warmup_end)
  {
   if(period < 1)
     {
      out_lag        = 0;
      out_alpha      = 0.0;
      out_warmup_end = 0;
      return false;
     }
   out_lag        = (period - 1) / 2;
   out_alpha      = 2.0 / ((double)period + 1.0);
   out_warmup_end = period + out_lag;
   return true;
  }

//+------------------------------------------------------------------+
//| Strictly causal, affine-equivariant EWM (_causal_ewm parity)     |
//+------------------------------------------------------------------+
void CalcCausalEwmSeries(const double &x[],
                         const double alpha,
                         const int warmup_end,
                         double &out[])
  {
   int n = ArraySize(x);
   ArrayResize(out, n);
   ArraySetAsSeries(out, false);
   for(int t = 0; t < n; t++)
      out[t] = EMPTY_VALUE;

   int i0 = -1;
   for(int t = 0; t < n; t++)
     {
      if(MtfIsValid(x[t]))
        {
         i0 = t;
         break;
        }
     }
   if(i0 < 0 || alpha <= 0.0 || alpha > 2.0)
      return;

   double prev = x[i0];
   double om   = 1.0 - alpha;
   int    cut  = MathMax(i0, warmup_end);
   for(int t = i0; t < n; t++)
     {
      if(MtfIsValid(x[t]))
        {
         prev = alpha * x[t] + om * prev;
         if(t >= cut)
            out[t] = prev;
        }
     }
  }

//+------------------------------------------------------------------+
//| Strictly causal, exact log-dual-symmetric ZLEMA (compute_zlema_log)|
//| Initialized at lc[start - 1] so D(lc) = 2*lp0 - lc maps exactly. |
//+------------------------------------------------------------------+
void CalcZlemaLogSeries(const double &lc[],
                        const int period,
                        double &out_z[],
                        const bool enforce_full_warmup = true)
  {
   int n = ArraySize(lc);
   ArrayResize(out_z, n);
   ArraySetAsSeries(out_z, false);
   for(int t = 0; t < n; t++)
      out_z[t] = EMPTY_VALUE;

   int lag = 0, warmup_end = 0;
   double alpha = 0.0;
   if(!ZlemaGetParams(period, lag, alpha, warmup_end))
      return;

   int start = lag + 1;
   if(start >= n)
      return;

   while(start < n && !(MtfIsValid(lc[start]) && MtfIsValid(lc[start - lag])))
      start++;
   if(start >= n)
      return;

   double init_val = MtfIsValid(lc[start - 1]) ? lc[start - 1] : lc[start];
   double prev     = init_val;
   double om       = 1.0 - alpha;
   int    cutoff   = enforce_full_warmup ? warmup_end : start;

   for(int t = start; t < n; t++)
     {
      if(MtfIsValid(lc[t]) && MtfIsValid(lc[t - lag]))
        {
         double z_in = 2.0 * lc[t] - lc[t - lag];
         prev = alpha * z_in + om * prev;
         if(t >= cutoff)
            out_z[t] = prev;
        }
     }
  }

//+------------------------------------------------------------------+
//| Log True Range matching compute_zlema_sr_ladder (tr[0]=EMPTY_VAL)|
//+------------------------------------------------------------------+
void CalcZlemaLogTrueRangeSeries(const MqlRates &rates[], double &out_tr[])
  {
   int n = ArraySize(rates);
   ArrayResize(out_tr, n);
   ArraySetAsSeries(out_tr, false);
   for(int t = 0; t < n; t++)
      out_tr[t] = EMPTY_VALUE;

   if(n == 1)
     {
      double lh = MtfSafeLog(rates[0].high);
      double ll = MtfSafeLog(rates[0].low);
      if(MtfIsValid(lh) && MtfIsValid(ll))
         out_tr[0] = lh - ll;
      return;
     }

   for(int t = 1; t < n; t++)
     {
      double lh = MtfSafeLog(rates[t].high);
      double ll = MtfSafeLog(rates[t].low);
      double pc = MtfSafeLog(rates[t - 1].close);
      if(MtfIsValid(lh) && MtfIsValid(ll) && MtfIsValid(pc))
         out_tr[t] = MathMax(lh - ll, MathMax(MathAbs(lh - pc), MathAbs(ll - pc)));
     }
  }

//+------------------------------------------------------------------+
//| Pure-ZLEMA scale arrays matching compute_zlema_sr_ladder         |
//+------------------------------------------------------------------+
void CalcZlemaScaleSeries(const double &lc[],
                          const double &tr_log[],
                          const int period,
                          double &out_z[],
                          double &out_atr_s[],
                          double &out_sigma[],
                          double &out_vel[],
                          double &out_acc[],
                          double &out_dist[])
  {
   int n = ArraySize(lc);
   ArrayResize(out_z, n);
   ArrayResize(out_atr_s, n);
   ArrayResize(out_sigma, n);
   ArrayResize(out_vel, n);
   ArrayResize(out_acc, n);
   ArrayResize(out_dist, n);
   ArraySetAsSeries(out_z, false);
   ArraySetAsSeries(out_atr_s, false);
   ArraySetAsSeries(out_sigma, false);
   ArraySetAsSeries(out_vel, false);
   ArraySetAsSeries(out_acc, false);
   ArraySetAsSeries(out_dist, false);

   for(int t = 0; t < n; t++)
     {
      out_sigma[t] = EMPTY_VALUE;
      out_vel[t]   = EMPTY_VALUE;
      out_acc[t]   = EMPTY_VALUE;
      out_dist[t]  = EMPTY_VALUE;
     }

   int lag = 0, warmup_end = 0;
   double alpha = 0.0;
   if(!ZlemaGetParams(period, lag, alpha, warmup_end))
      return;

   int    d_k       = MathMax(1, (int)MathRound((double)period / 5.0));
   double sqrt_p    = MathSqrt((double)period);
   double sqrt_dk   = MathSqrt((double)d_k);

   CalcZlemaLogSeries(lc, period, out_z, true);
   CalcCausalEwmSeries(tr_log, alpha, warmup_end, out_atr_s);

   for(int t = 0; t < n; t++)
     {
      if(MtfIsValid(out_atr_s[t]))
         out_sigma[t] = sqrt_p * MathMax(out_atr_s[t], MTF_EPS);

      if(MtfIsValid(out_z[t]) && MtfIsValid(out_sigma[t]) && out_sigma[t] > MTF_EPS && MtfIsValid(lc[t]))
         out_dist[t] = (lc[t] - out_z[t]) / out_sigma[t];

      if(t >= d_k && MtfIsValid(out_z[t]) && MtfIsValid(out_z[t - d_k]) && MtfIsValid(out_atr_s[t]))
        {
         double denom_v = sqrt_dk * MathMax(out_atr_s[t], MTF_EPS) + MTF_EPS;
         out_vel[t] = (out_z[t] - out_z[t - d_k]) / denom_v;
        }

      if(t >= d_k && MtfIsValid(out_vel[t]) && MtfIsValid(out_vel[t - d_k]))
         out_acc[t] = out_vel[t] - out_vel[t - d_k];
     }
  }

//+------------------------------------------------------------------+
//| Exact zero-drift martingale expectation E[Z_k(t+tau)|F_t]        |
//| Parity: src/zlema_sr_field.py:compute_rw_price_filter_zlema      |
//+------------------------------------------------------------------+
bool CalcRwPriceFilterZlema(const double &lc[],
                            const double &z_arr[],
                            const int t_idx,
                            const int period,
                            const int horizon_max,
                            double &out_rwp[])
  {
   int n = ArraySize(lc);
   if(t_idx < 0 || t_idx >= n || t_idx >= ArraySize(z_arr) || horizon_max < 0)
      return false;
   if(!MtfIsValid(lc[t_idx]) || !MtfIsValid(z_arr[t_idx]))
      return false;

   int lag = 0, warmup_end = 0;
   double alpha = 0.0;
   if(!ZlemaGetParams(period, lag, alpha, warmup_end))
      return false;

   ArrayResize(out_rwp, horizon_max + 1);
   ArraySetAsSeries(out_rwp, false);

   double om    = 1.0 - alpha;
   double p_now = lc[t_idx];
   double z_cur = z_arr[t_idx];
   out_rwp[0]   = z_cur;

   for(int tau = 1; tau <= horizon_max; tau++)
     {
      int    idx_lag = t_idx + tau - lag;
      double p_lag   = p_now;
      if(idx_lag <= t_idx)
        {
         if(idx_lag < 0 || !MtfIsValid(lc[idx_lag]))
            return false;
         p_lag = lc[idx_lag];
        }
      z_cur        = alpha * (2.0 * p_now - p_lag) + om * z_cur;
      out_rwp[tau] = z_cur;
     }
   return true;
  }

//+------------------------------------------------------------------+
//| Exact RW_Price_Filter parent-wall clearance & cross bar          |
//| Parity: src/zlema_sr_field.py:compute_rw_price_deterministic_lad |
//+------------------------------------------------------------------+
bool CalcRwPriceParentRoom(const double &lc[],
                           const double &z_child[],
                           const double &z_parent[],
                           const double sig_child,
                           const int order_sign,
                           const int t_idx,
                           const int child_period,
                           const int parent_period,
                           const int horizon_max,
                           const double room_horizon_frac,
                           SRwPriceRoomResult &out,
                           double &out_rwp_child[],
                           double &out_rwp_parent[])
  {
   ResetRwPriceRoomResult(out);
   if(horizon_max < 1)
      return false;
   if(!CalcRwPriceFilterZlema(lc, z_child, t_idx, child_period, horizon_max, out_rwp_child))
      return false;
   if(!CalcRwPriceFilterZlema(lc, z_parent, t_idx, parent_period, horizon_max, out_rwp_parent))
      return false;

   if(order_sign == 0 || !MtfIsValid(sig_child) || sig_child <= MTF_EPS)
      return false;

   int h_r = MathMin(horizon_max, MathMax(4, (int)MathRound(room_horizon_frac * (double)child_period)));
   double eps = 1e-11;
   double min_gap = 1e100;
   int    cross_tau = -1;

   for(int tau = 1; tau <= h_r; tau++)
     {
      double gap_tau = (double)order_sign * (out_rwp_child[tau] - out_rwp_parent[tau]) / sig_child;
      if(gap_tau < min_gap)
         min_gap = gap_tau;
      if(cross_tau < 0 && gap_tau <= -eps)
         cross_tau = tau;
     }

   out.rw_parent_room    = min_gap;
   out.rw_wall_cross_tau = cross_tau;
   out.horizon_used      = h_r;
   out.valid             = true;
   return true;
  }

//+------------------------------------------------------------------+
//| Exact 6-state (Z_k, Z_{k+1}) pair kinematics at bar t_idx        |
//| Parity: src/zlema_sr_field.py:compute_zlema_pair_geometry        |
//+------------------------------------------------------------------+
bool CalcZlemaPairStateAtBar(const double &lc[],
                             const double &z0[],
                             const double &sig0[],
                             const double &v0[],
                             const double &z1[],
                             const double &v1[],
                             const int child_period,
                             const int t_idx,
                             SZlemaPairSnapshot &out,
                             const double v_flat = 0.12,
                             const double dgap_thr = 0.035)
  {
   ResetZlemaPairSnapshot(out);
   int n = ArraySize(lc);
   if(t_idx < 0 || t_idx >= n || child_period < 1)
      return false;

   if(!MtfIsValid(z0[t_idx]) || !MtfIsValid(z1[t_idx]) ||
      !MtfIsValid(sig0[t_idx]) || sig0[t_idx] <= MTF_EPS ||
      !MtfIsValid(v0[t_idx]) || !MtfIsValid(v1[t_idx]))
      return false;

   double eps = 1e-11;
   double gap_cur = (z0[t_idx] - z1[t_idx]) / sig0[t_idx];
   double abs_cur = MathAbs(gap_cur);
   int    os_cur  = (gap_cur > eps) ? 1 : ((gap_cur < -eps) ? -1 : 0);

   int    d_k = MathMax(1, (int)MathRound((double)child_period / 5.0));
   double d_abs_gap = EMPTY_VALUE;
   if(t_idx >= d_k &&
      MtfIsValid(z0[t_idx - d_k]) && MtfIsValid(z1[t_idx - d_k]) &&
      MtfIsValid(sig0[t_idx - d_k]) && sig0[t_idx - d_k] > MTF_EPS)
     {
      double abs_prev = MathAbs((z0[t_idx - d_k] - z1[t_idx - d_k]) / sig0[t_idx - d_k]);
      d_abs_gap = abs_cur - abs_prev;
     }

   int win_cross = MathMax(4, child_period / 2);
   int c_start   = MathMax(1, t_idx - win_cross + 1);
   double cross_cnt = 0.0;
   for(int i = c_start; i <= t_idx; i++)
     {
      int os_i = 0, os_p = 0;
      if(MtfIsValid(z0[i]) && MtfIsValid(z1[i]) && MtfIsValid(sig0[i]) && sig0[i] > MTF_EPS &&
         MtfIsValid(v0[i]) && MtfIsValid(v1[i]))
        {
         double gi = (z0[i] - z1[i]) / sig0[i];
         os_i = (gi > eps) ? 1 : ((gi < -eps) ? -1 : 0);
        }
      if(MtfIsValid(z0[i - 1]) && MtfIsValid(z1[i - 1]) && MtfIsValid(sig0[i - 1]) && sig0[i - 1] > MTF_EPS &&
         MtfIsValid(v0[i - 1]) && MtfIsValid(v1[i - 1]))
        {
         double gp = (z0[i - 1] - z1[i - 1]) / sig0[i - 1];
         os_p = (gp > eps) ? 1 : ((gp < -eps) ? -1 : 0);
        }
      if(os_i * os_p < 0)
         cross_cnt += 1.0;
     }

   int v_start = MathMax(1, t_idx - child_period + 1);
   double vel_flip_cnt = 0.0;
   for(int i = v_start; i <= t_idx; i++)
     {
      if(MtfIsValid(v0[i]) && MtfIsValid(v0[i - 1]) && (v0[i] * v0[i - 1] < -1e-24))
         vel_flip_cnt += 1.0;
     }

   out.order_sign   = os_cur;
   out.gap_signed   = gap_cur;
   out.abs_gap      = abs_cur;
   out.d_abs_gap    = d_abs_gap;
   out.cross_cnt    = cross_cnt;
   out.vel_flip_cnt = vel_flip_cnt;

   if(os_cur != 0 && MtfIsValid(lc[t_idx]))
     {
      double d_lc_z0 = (double)os_cur * (lc[t_idx] - z0[t_idx]);
      double d_lc_z1 = (double)os_cur * (lc[t_idx] - z1[t_idx]);
      if(d_lc_z0 >= 0.0)
         out.price_pos_id = 0;
      else if(d_lc_z1 >= 0.0)
         out.price_pos_id = 1;
      else
         out.price_pos_id = 2;
     }

   if(!MtfIsValid(d_abs_gap))
      return false;

   bool same_dir  = (v0[t_idx] * v1[t_idx] > 1e-24);
   bool both_flat = (MathAbs(v0[t_idx]) < v_flat && MathAbs(v1[t_idx]) < v_flat);
   bool is_osc    = (cross_cnt >= 2.0 || (both_flat && abs_cur < 0.08) || os_cur == 0);

   if(is_osc)
      out.state_id = (int)ZLEMA_STATE_OSCILLATING_CHOP;
   else if(same_dir)
     {
      if(d_abs_gap > dgap_thr)
         out.state_id = (int)ZLEMA_STATE_DIVERGING_TREND;
      else if(d_abs_gap < -dgap_thr)
         out.state_id = (int)ZLEMA_STATE_CONVERGING_PULLBACK;
      else
         out.state_id = (int)ZLEMA_STATE_PARALLEL_TREND;
     }
   else
     {
      if(d_abs_gap <= 0.0)
         out.state_id = (int)ZLEMA_STATE_COUNTER_CROSS_APPROACH;
      else
         out.state_id = (int)ZLEMA_STATE_COUNTER_DIVERGING;
     }

   out.valid = true;
   return true;
  }

//+------------------------------------------------------------------+
//| Scale-covariant log-BB mean/std & causal sq_pct                  |
//| Parity: src/scale_relative.py:compute_scale_ladder_state         |
//|   win_sq = min(600, max(12, round(2.5 * period)))                |
//+------------------------------------------------------------------+
void CalcLogBbAndSqPctSeries(const double &lc[],
                             const int period,
                             double &out_mid[],
                             double &out_std[],
                             double &out_sq_pct[],
                             const double band_sigma = 2.0)
  {
   int n = ArraySize(lc);
   ArrayResize(out_mid, n);
   ArrayResize(out_std, n);
   ArrayResize(out_sq_pct, n);
   ArraySetAsSeries(out_mid, false);
   ArraySetAsSeries(out_std, false);
   ArraySetAsSeries(out_sq_pct, false);

   double width_raw[];
   ArrayResize(width_raw, n);
   ArraySetAsSeries(width_raw, false);

   for(int t = 0; t < n; t++)
     {
      out_mid[t]    = EMPTY_VALUE;
      out_std[t]    = EMPTY_VALUE;
      out_sq_pct[t] = EMPTY_VALUE;
      width_raw[t]  = EMPTY_VALUE;
     }
   if(period < 1 || n < period)
      return;

   for(int t = period - 1; t < n; t++)
     {
      int  w0 = t - period + 1;
      bool ok = true;
      double sum_v = 0.0;
      for(int j = w0; j <= t; j++)
        {
         if(!MtfIsValid(lc[j]))
           {
            ok = false;
            break;
           }
         sum_v += lc[j];
        }
      if(!ok)
         continue;

      double mu = sum_v / (double)period;
      double sq = 0.0;
      for(int j = w0; j <= t; j++)
        {
         double df = lc[j] - mu;
         sq += df * df;
        }
      double sd = MathMax(MathSqrt(sq / (double)period), MTF_EPS);
      out_mid[t]   = mu;
      out_std[t]   = sd;
      width_raw[t] = 2.0 * band_sigma * sd;
     }

   int win_sq = MathMin(600, MathMax(12, (int)MathRound(2.5 * (double)period)));
   if(n >= period + win_sq - 1)
      CalcRollingCausalPctRank(width_raw, win_sq, out_sq_pct);
  }

//+------------------------------------------------------------------+
//| Cancellation-free dual-odd centered Stoch_d in [-0.5, +0.5]      |
//| Parity: src/scale_relative.py:compute_scale_ladder_state         |
//+------------------------------------------------------------------+
void CalcStochDCausalSeries(const MqlRates &rates[],
                            const double &lc[],
                            const int period,
                            double &out_stoch_d[])
  {
   int n = ArraySize(lc);
   ArrayResize(out_stoch_d, n);
   ArraySetAsSeries(out_stoch_d, false);
   for(int t = 0; t < n; t++)
      out_stoch_d[t] = EMPTY_VALUE;

   if(period < 1 || n < period || ArraySize(rates) < n)
      return;

   double raw_st[];
   ArrayResize(raw_st, n);
   ArraySetAsSeries(raw_st, false);
   for(int t = 0; t < n; t++)
      raw_st[t] = EMPTY_VALUE;

   for(int t = period - 1; t < n; t++)
     {
      int w0 = t - period + 1;
      bool ok = MtfIsValid(lc[t]);
      double hi = -1e100;
      double lo = 1e100;
      if(ok)
        {
         for(int j = w0; j <= t; j++)
           {
            double lh = MtfSafeLog(rates[j].high);
            double ll = MtfSafeLog(rates[j].low);
            if(!MtfIsValid(lh) || !MtfIsValid(ll))
              {
               ok = false;
               break;
              }
            if(lh > hi) hi = lh;
            if(ll < lo) lo = ll;
           }
        }
      if(!ok)
         continue;

      double span = hi - lo;
      if(span > 1e-12)
        {
         double val = ((lc[t] - lo) - (hi - lc[t])) / (2.0 * span);
         raw_st[t] = MathMax(-0.5, MathMin(0.5, val));
        }
      else
        {
         raw_st[t] = 0.0;
        }
     }

   int sm_st = MathMax(1, (int)MathRound(0.10 * (double)period));
   for(int t = period - 1 + sm_st - 1; t < n; t++)
     {
      double s = 0.0;
      bool ok = true;
      for(int j = t - sm_st + 1; j <= t; j++)
        {
         if(!MtfIsValid(raw_st[j]))
           {
            ok = false;
            break;
           }
         s += raw_st[j];
        }
      if(ok)
         out_stoch_d[t] = s / (double)sm_st;
     }
  }

//+------------------------------------------------------------------+
//| ZLEMA position inside log-BB (strictly ODD)                      |
//+------------------------------------------------------------------+
double CalcZInBbRaw(const double z_val,
                    const double mid_val,
                    const double std_val,
                    const double band_sigma = 2.0)
  {
   if(!MtfIsValid(z_val) || !MtfIsValid(mid_val) || !MtfIsValid(std_val) || std_val <= MTF_EPS)
      return EMPTY_VALUE;
   return (z_val - mid_val) / (band_sigma * std_val);
  }

//+------------------------------------------------------------------+
//| CS32_F6: Exhaustion Damp (strictly EVEN under (x, d)->(-x, -d))  |
//| Parity: exp244 (z_in_bb_al > 0.50 && stoch_slp_al < 0.0 -> 0.65) |
//+------------------------------------------------------------------+
double CalcCs32F6ExhaustDamp(const int trade_dir,
                             const double z_in_bb_raw,
                             const double stoch_slope_raw,
                             const double z_thr = 0.50,
                             const double damp = 0.65)
  {
   if(trade_dir == 0 || !MtfIsValid(z_in_bb_raw) || !MtfIsValid(stoch_slope_raw))
      return 1.0;
   double z_al = (double)trade_dir * z_in_bb_raw;
   double s_al = (double)trade_dir * stoch_slope_raw;
   if(z_al > z_thr && s_al < 0.0)
      return damp;
   return 1.0;
  }

//+------------------------------------------------------------------+
//| CS35_V4: Vol-Regime Entry Role Switch (strictly EVEN)            |
//| Parity: exp250:compute_entry_role_mult                           |
//+------------------------------------------------------------------+
double CalcCs35V4RoleMult(const int trade_dir,
                          const double sq144,
                          const double v8,
                          const double os144,
                          const double lo_thr = 0.30,
                          const double hi_thr = 0.70,
                          const double boost = 1.15,
                          const double damp = 0.80)
  {
   if(trade_dir == 0 || !MtfIsValid(sq144))
      return 1.0;
   if(sq144 <= lo_thr && MtfIsValid(v8) && v8 != 0.0)
      return ((double)trade_dir * v8 > 0.0) ? boost : damp;
   if(sq144 > hi_thr && MtfIsValid(os144) && os144 != 0.0)
      return ((double)trade_dir * os144 > 0.0) ? boost : damp;
   return 1.0;
  }

//+------------------------------------------------------------------+
//| CS35_V1: Low-Vol RW_Price_Room < 0 Partial Lock Gate             |
//| Parity: exp250:replay_trade_1m_regime_exit                       |
//+------------------------------------------------------------------+
bool ShouldCs35V1LowVolRwLock(const double sq144,
                              const double unr_sigma,
                              const double rw_room_dir,
                              const double sq_thr = 0.50,
                              const double unr_gate = 1.50)
  {
   if(!MtfIsValid(sq144) || !MtfIsValid(unr_sigma) || !MtfIsValid(rw_room_dir))
      return false;
   return (sq144 <= sq_thr && unr_sigma >= unr_gate && rw_room_dir < 0.0);
  }

//+------------------------------------------------------------------+
//| Phase 5.1: Fat-Tail Student-t (df=3.5) vs Gaussian Cone Ratio    |
//| Relative to 80% cone half-width (supports 0.80/0.90/0.95/0.99)   |
//+------------------------------------------------------------------+
double CalcTailConeRatioVs80(const double nominal_level, const bool use_student_t = true)
  {
   if(nominal_level >= 0.985)
      return use_student_t ? MTF_STUDT35_RATIO_99_VS_80 : MTF_GAUSS_RATIO_99_VS_80;
   if(nominal_level >= 0.94)
      return use_student_t ? MTF_STUDT35_RATIO_95_VS_80 : MTF_GAUSS_RATIO_95_VS_80;
   if(nominal_level >= 0.89)
      return use_student_t ? MTF_STUDT35_RATIO_90_VS_80 : MTF_GAUSS_RATIO_90_VS_80;
   return 1.0;
  }

//+------------------------------------------------------------------+
//| Phase 5.1: Symmetric Reach Cone Half-Width in log-price space    |
//| Strictly EVEN under log-dual reflection D(lc) = 2 * lp0 - lc     |
//+------------------------------------------------------------------+
double CalcReachConeHalfWidth(const double q80_mult,
                              const double sig_k,
                              const int tau,
                              const int h_draw,
                              const double nominal_level = 0.80,
                              const bool use_student_t = true)
  {
   if(!MtfIsValid(q80_mult) || !MtfIsValid(sig_k) || q80_mult <= 0.0 || sig_k <= MTF_EPS ||
      tau <= 0 || h_draw <= 0)
      return 0.0;
   double ratio = CalcTailConeRatioVs80(nominal_level, use_student_t);
   return q80_mult * ratio * sig_k * MathSqrt((double)tau / (double)h_draw);
  }

//+------------------------------------------------------------------+
//| Phase 5.1: Causal Realized Log-Return Skewness (strictly ODD)    |
//| Maps skew(2*lp0 - lc) == -skew(lc) to machine precision          |
//+------------------------------------------------------------------+
double CalcRollingLogReturnSkewness(const double &lc[], const int t_idx, const int win)
  {
   int n = ArraySize(lc);
   if(win < 4 || t_idx < win || t_idx >= n)
      return EMPTY_VALUE;

   double sum_r = 0.0;
   for(int i = t_idx - win + 1; i <= t_idx; i++)
     {
      if(!MtfIsValid(lc[i]) || !MtfIsValid(lc[i - 1]))
         return EMPTY_VALUE;
      sum_r += (lc[i] - lc[i - 1]);
     }
   double mu = sum_r / (double)win;

   double m2 = 0.0;
   double m3 = 0.0;
   for(int i = t_idx - win + 1; i <= t_idx; i++)
     {
      double d  = (lc[i] - lc[i - 1]) - mu;
      double d2 = d * d;
      m2 += d2;
      m3 += d2 * d;
     }
   m2 /= (double)win;
   m3 /= (double)win;
   if(m2 <= 1e-18)
      return 0.0;
   return m3 / MathPow(m2, 1.5);
  }

//+------------------------------------------------------------------+
//| Phase 5.1: Vol-Regime Tail-Skew Prior Label (OOS < 2026-04-01)   |
//| LOW <=0.30: downside skew (-0.38) | HIGH >0.70: upside (+0.59)   |
//+------------------------------------------------------------------+
string CalcVolRegimeSkewTag(const double sq144,
                            const double lo_thr = 0.30,
                            const double hi_thr = 0.70)
  {
   if(!MtfIsValid(sq144))
      return "WARMING";
   if(sq144 <= lo_thr)
      return "DOWN_TAIL(-0.38)";
   if(sq144 > hi_thr)
      return "UP_TAIL(+0.59)";
   return "MILD_DOWN(-0.20)";
  }

//+------------------------------------------------------------------+
//| Phase 5.10: Pure-ZLEMA (k, k+1, k+2) Triad Cascade Lookahead     |
//| Parity: src/zlema_sr_field.py:compute_zlema_cascade_state (CS-30)|
//| Strictly causal & exact log-dual symmetric                       |
//+------------------------------------------------------------------+
struct SZlemaTriadForecast
  {
   int                p0;
   int                p1;
   int                p2;
   SZlemaPairSnapshot pair_01;
   SZlemaPairSnapshot pair_12;
   int                co_aligned;
   int                up_brk_level;
   bool               up_ignition;
   bool               collapse_trap;
   int                two_hop_stage;
   double             room_01;
   double             room_12;
   int                cross_tau_01;
   int                cross_tau_12;
   double             cross_px_01;
   double             cross_px_12;
   double             sym_target_px;
   double             sym_pos;
   int                forecast_dir;
   string             outlook_tag;
   bool               valid;
  };

void ResetZlemaTriadForecast(SZlemaTriadForecast &out)
  {
   out.p0            = 0;
   out.p1            = 0;
   out.p2            = 0;
   ResetZlemaPairSnapshot(out.pair_01);
   ResetZlemaPairSnapshot(out.pair_12);
   out.co_aligned    = 0;
   out.up_brk_level  = -1;
   out.up_ignition   = false;
   out.collapse_trap = false;
   out.two_hop_stage = -1;
   out.room_01       = EMPTY_VALUE;
   out.room_12       = EMPTY_VALUE;
   out.cross_tau_01  = -1;
   out.cross_tau_12  = -1;
   out.cross_px_01   = EMPTY_VALUE;
   out.cross_px_12   = EMPTY_VALUE;
   out.sym_target_px = EMPTY_VALUE;
   out.sym_pos       = EMPTY_VALUE;
   out.forecast_dir  = 0;
   out.outlook_tag   = "WARM";
   out.valid         = false;
  }

string CompactZlemaPairTag(const int state_id, const int order_sign)
  {
   string sgn = (order_sign > 0) ? "+" : ((order_sign < 0) ? "-" : "0");
   switch(state_id)
     {
      case ZLEMA_STATE_PARALLEL_TREND:         return "PAR" + sgn;
      case ZLEMA_STATE_DIVERGING_TREND:        return "DIV" + sgn;
      case ZLEMA_STATE_CONVERGING_PULLBACK:    return "PB"  + sgn;
      case ZLEMA_STATE_COUNTER_CROSS_APPROACH: return "XA"  + sgn;
      case ZLEMA_STATE_COUNTER_DIVERGING:      return "XD"  + sgn;
      case ZLEMA_STATE_OSCILLATING_CHOP:       return "CHP";
      default:                                 return "WRM";
     }
  }

bool CalcZlemaTriadForecast(const double &lc[],
                            const double &z0[],
                            const double &sig0[],
                            const double &v0[],
                            const double &z1[],
                            const double &sig1[],
                            const double &v1[],
                            const double &z2[],
                            const double &v2[],
                            const int p0,
                            const int p1,
                            const int p2,
                            const int t_idx,
                            const int h_proj,
                            const double room_frac,
                            SZlemaTriadForecast &out,
                            double &out_rwp0[],
                            double &out_rwp1[],
                            double &out_rwp2[])
  {
   ResetZlemaTriadForecast(out);
   out.p0 = p0;
   out.p1 = p1;
   out.p2 = p2;

   int n = ArraySize(lc);
   if(t_idx < 0 || t_idx >= n || h_proj < 1)
      return false;

   bool ok01 = CalcZlemaPairStateAtBar(lc, z0, sig0, v0, z1, v1, p0, t_idx, out.pair_01);
   bool ok12 = CalcZlemaPairStateAtBar(lc, z1, sig1, v1, z2, v2, p1, t_idx, out.pair_12);
   if(!ok01 || !ok12 || !out.pair_01.valid || !out.pair_12.valid)
      return false;

   int sk = out.pair_01.state_id;
   int sp = out.pair_12.state_id;
   int ok_s = out.pair_01.order_sign;
   int op_s = out.pair_12.order_sign;
   int prod = ok_s * op_s;
   out.co_aligned = (prod > 0) ? 1 : ((prod < 0) ? -1 : 0);

   // Exact parity with src/zlema_sr_field.py:compute_zlema_cascade_state
   if(out.co_aligned == 1)
     {
      if(sk == ZLEMA_STATE_PARALLEL_TREND || sk == ZLEMA_STATE_DIVERGING_TREND)
         out.up_brk_level = 0;
      else if(sk == ZLEMA_STATE_CONVERGING_PULLBACK || sk == ZLEMA_STATE_OSCILLATING_CHOP)
         out.up_brk_level = 1;
      else if(sk == ZLEMA_STATE_COUNTER_CROSS_APPROACH || sk == ZLEMA_STATE_COUNTER_DIVERGING)
         out.up_brk_level = 2;
     }
   else if(out.co_aligned == -1)
     {
      if(sk == ZLEMA_STATE_PARALLEL_TREND || sk == ZLEMA_STATE_DIVERGING_TREND ||
         sk == ZLEMA_STATE_OSCILLATING_CHOP)
         out.up_brk_level = 2;
      else if(sk == ZLEMA_STATE_CONVERGING_PULLBACK ||
              sk == ZLEMA_STATE_COUNTER_CROSS_APPROACH ||
              sk == ZLEMA_STATE_COUNTER_DIVERGING)
         out.up_brk_level = 3;
     }
   else
     {
      out.up_brk_level = 1;
     }

   out.up_ignition = (sk == ZLEMA_STATE_DIVERGING_TREND && out.co_aligned == 1 &&
                      (sp == ZLEMA_STATE_CONVERGING_PULLBACK ||
                       sp == ZLEMA_STATE_COUNTER_CROSS_APPROACH ||
                       sp == ZLEMA_STATE_OSCILLATING_CHOP));

   out.collapse_trap = ((sk == ZLEMA_STATE_COUNTER_CROSS_APPROACH && sp == ZLEMA_STATE_CONVERGING_PULLBACK) ||
                        (sk == ZLEMA_STATE_COUNTER_DIVERGING &&
                         (sp == ZLEMA_STATE_COUNTER_CROSS_APPROACH || sp == ZLEMA_STATE_COUNTER_DIVERGING)) ||
                        (sk == ZLEMA_STATE_OSCILLATING_CHOP && sp == ZLEMA_STATE_COUNTER_DIVERGING) ||
                        (sk == ZLEMA_STATE_COUNTER_CROSS_APPROACH && sp == ZLEMA_STATE_COUNTER_CROSS_APPROACH));

   if((sk == ZLEMA_STATE_PARALLEL_TREND || sk == ZLEMA_STATE_DIVERGING_TREND) &&
      (sp == ZLEMA_STATE_PARALLEL_TREND || sp == ZLEMA_STATE_DIVERGING_TREND))
      out.two_hop_stage = 0;
   else if((sk == ZLEMA_STATE_COUNTER_CROSS_APPROACH || sk == ZLEMA_STATE_COUNTER_DIVERGING) &&
           (sp == ZLEMA_STATE_PARALLEL_TREND || sp == ZLEMA_STATE_DIVERGING_TREND))
      out.two_hop_stage = 1;
   else if((sk == ZLEMA_STATE_CONVERGING_PULLBACK ||
            sk == ZLEMA_STATE_COUNTER_CROSS_APPROACH ||
            sk == ZLEMA_STATE_COUNTER_DIVERGING) &&
           sp == ZLEMA_STATE_CONVERGING_PULLBACK)
      out.two_hop_stage = 2;
   else if((sk == ZLEMA_STATE_COUNTER_CROSS_APPROACH || sk == ZLEMA_STATE_COUNTER_DIVERGING) &&
           (sp == ZLEMA_STATE_COUNTER_CROSS_APPROACH || sp == ZLEMA_STATE_COUNTER_DIVERGING))
      out.two_hop_stage = 3;

   // 3-line RW_Price_Filter forward projection: (k, k+1) and (k+1, k+2)
   double rwp1_tmp[];
   SRwPriceRoomResult rm01, rm12;
   bool has_rm01 = CalcRwPriceParentRoom(lc, z0, z1, sig0[t_idx], ok_s, t_idx, p0, p1, h_proj, room_frac, rm01, out_rwp0, rwp1_tmp);
   bool has_rm12 = CalcRwPriceParentRoom(lc, z1, z2, sig1[t_idx], op_s, t_idx, p1, p2, h_proj, room_frac, rm12, out_rwp1, out_rwp2);
   if(!has_rm12)
     {
      CalcRwPriceFilterZlema(lc, z1, t_idx, p1, h_proj, out_rwp1);
      CalcRwPriceFilterZlema(lc, z2, t_idx, p2, h_proj, out_rwp2);
     }
   if(!has_rm01)
      CalcRwPriceFilterZlema(lc, z0, t_idx, p0, h_proj, out_rwp0);

   if(has_rm01 && rm01.valid)
     {
      out.room_01      = rm01.rw_parent_room;
      out.cross_tau_01 = rm01.rw_wall_cross_tau;
      if(out.cross_tau_01 >= 1 && out.cross_tau_01 < ArraySize(out_rwp0) && out.cross_tau_01 < ArraySize(out_rwp1))
         out.cross_px_01 = MtfSafeExp(0.5 * (out_rwp0[out.cross_tau_01] + out_rwp1[out.cross_tau_01]));
     }
   if(has_rm12 && rm12.valid)
     {
      out.room_12      = rm12.rw_parent_room;
      out.cross_tau_12 = rm12.rw_wall_cross_tau;
      if(out.cross_tau_12 >= 1 && out.cross_tau_12 < ArraySize(out_rwp1) && out.cross_tau_12 < ArraySize(out_rwp2))
         out.cross_px_12 = MtfSafeExp(0.5 * (out_rwp1[out.cross_tau_12] + out_rwp2[out.cross_tau_12]));
     }

   // Exact log-dual symmetric mirror of Z_{k+2} across middle axis Z_{k+1}
   if(MtfIsValid(z1[t_idx]) && MtfIsValid(z2[t_idx]))
     {
      out.sym_target_px = MtfSafeExp(2.0 * z1[t_idx] - z2[t_idx]);
      double sp12 = MathAbs(z1[t_idx] - z2[t_idx]);
      if(sp12 > MTF_EPS && MtfIsValid(lc[t_idx]))
         out.sym_pos = MtfClip((lc[t_idx] - z1[t_idx]) / sp12, -3.0, 3.0);
     }

   // Synthesized forward outlook tag (strictly log-dual symmetric)
   if(out.two_hop_stage == 3)
     {
      out.outlook_tag  = "DOMINO_BRK";
      out.forecast_dir = -op_s;
     }
   else if(out.collapse_trap)
     {
      out.outlook_tag  = "SNAP_TRAP!";
      out.forecast_dir = -op_s;
     }
   else if(out.up_ignition)
     {
      out.outlook_tag  = (op_s > 0) ? "IGNITE_UP" : "IGNITE_DN";
      out.forecast_dir = op_s;
     }
   else if(out.cross_tau_01 >= 1 && out.cross_tau_12 >= 1)
     {
      out.outlook_tag  = "X_COUNTDN";
      out.forecast_dir = -op_s;
     }
   else if(out.up_brk_level >= 2)
     {
      out.outlook_tag  = "EROSION_1H";
      out.forecast_dir = -op_s;
     }
   else if(out.co_aligned == 1 && sk == ZLEMA_STATE_CONVERGING_PULLBACK &&
           (sp == ZLEMA_STATE_PARALLEL_TREND || sp == ZLEMA_STATE_DIVERGING_TREND))
     {
      out.outlook_tag  = (op_s > 0) ? "SPRING_UP" : "SPRING_DN";
      out.forecast_dir = op_s;
     }
   else if(out.co_aligned == 1 && out.two_hop_stage == 0)
     {
      out.outlook_tag  = (op_s > 0) ? "THRUST_UP" : "THRUST_DN";
      out.forecast_dir = op_s;
     }
   else
     {
      out.outlook_tag  = "CHOP_WAIT";
      out.forecast_dir = 0;
     }

   out.valid = true;
   return true;
  }

#endif // __MTF_AI_TRADE_ZLEMA_SR_FIELD_MQH__
//+------------------------------------------------------------------+
