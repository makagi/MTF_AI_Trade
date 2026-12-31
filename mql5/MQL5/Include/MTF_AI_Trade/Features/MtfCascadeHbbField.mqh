//+------------------------------------------------------------------+
//|                                          MtfCascadeHbbField.mqh  |
//|   Phase 5.6 (CS-38 / CS-39): H4 15-Scale ZLEMA Cascade Front,    |
//|   Ultra-Macro Tide/SymAxis, MTF AFS/Stoch_d & Horizontal BB Slam |
//|   Reference Truth: 268-cs38 & 270-cs39 run.py (Strict Causal)    |
//+------------------------------------------------------------------+
#ifndef __MTF_AI_TRADE_CASCADE_HBB_FIELD_MQH__
#define __MTF_AI_TRADE_CASCADE_HBB_FIELD_MQH__

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>
#include <MTF_AI_Trade/Features/ZlemaSrField.mqh>

#define MTF_H4_ZLEMA_COUNT 15
#define MTF_H4_BB_COUNT    12
#define MTF_HBB_START_IDX   2   // S = 55
#define MTF_HBB_END_IDX    10   // S = 2584
#define MTF_OSC_START_IDX   2   // S = 55
#define MTF_OSC_END_IDX     9   // S = 1597

const int MTF_H4_ZLEMA_SCALES[MTF_H4_ZLEMA_COUNT] =
  {
   21, 34, 55, 89, 144, 233, 377, 610, 987, 1597, 2584, 4181, 6765, 10946, 17711
  };

// Capped at 4181 on H4 (~13,692 bars) because AFS requires 2*S - 1 bars
const int MTF_H4_BB_SCALES[MTF_H4_BB_COUNT] =
  {
   21, 34, 55, 89, 144, 233, 377, 610, 987, 1597, 2584, 4181
  };

struct SH4CascadeHbbBar
  {
   int    bear_front_idx;
   int    bull_front_idx;
   int    bear_front_scale;
   int    bull_front_scale;
   int    net_front_idx;
   double um_tide;
   double um_sym_pos;
   double osc_mean_raw;
   int    hbb_slam_dir;
   int    hbb_slam_scale;
   bool   hbb_slam_osc;
   double hbb_band_px;
   bool   valid;
  };

double MtfSafeTanh(const double x)
  {
   if(!MtfIsValid(x))
      return 0.0;
   if(x >= 20.0)
      return 1.0;
   if(x <= -20.0)
      return -1.0;
   double e2 = MathExp(2.0 * x);
   return (e2 - 1.0) / (e2 + 1.0);
  }

void ResetH4CascadeHbbBar(SH4CascadeHbbBar &out)
  {
   out.bear_front_idx   = -1;
   out.bull_front_idx   = -1;
   out.bear_front_scale = 0;
   out.bull_front_scale = 0;
   out.net_front_idx    = 0;
   out.um_tide          = EMPTY_VALUE;
   out.um_sym_pos       = EMPTY_VALUE;
   out.osc_mean_raw     = EMPTY_VALUE;
   out.hbb_slam_dir     = 0;
   out.hbb_slam_scale   = 0;
   out.hbb_slam_osc     = false;
   out.hbb_band_px      = EMPTY_VALUE;
   out.valid            = false;
  }

//+------------------------------------------------------------------+
//| Fast O(N) causal rolling mean (requiring all win finite)         |
//+------------------------------------------------------------------+
void CalcCausalSmaExact(const double &x[], const int win, double &out[])
  {
   int n = ArraySize(x);
   ArrayResize(out, n);
   ArraySetAsSeries(out, false);
   for(int i = 0; i < n; i++)
      out[i] = EMPTY_VALUE;

   if(win < 1 || n < win)
      return;

   double sum = 0.0;
   int bad = 0;
   for(int i = 0; i < n; i++)
     {
      if(MtfIsValid(x[i]))
         sum += x[i];
      else
         bad++;

      if(i >= win)
        {
         double old = x[i - win];
         if(MtfIsValid(old))
            sum -= old;
         else
            bad--;
        }

      if(i >= win - 1 && bad == 0)
        {
         // Periodic exact resync to avoid cumulative floating drift
         if(((i - (win - 1)) % 512) == 0)
           {
            double s_re = 0.0;
            for(int j = i - win + 1; j <= i; j++)
               s_re += x[j];
            sum = s_re;
           }
         out[i] = sum / (double)win;
        }
     }
  }

//+------------------------------------------------------------------+
//| Fast O(N) causal log-BB + scale-covariant slope_mid              |
//| Parity: src/scale_relative.py (two-pass population std)          |
//+------------------------------------------------------------------+
void CalcO1LogBbSeries(const double &lc[],
                       const double &tr_log[],
                       const int period,
                       double &out_mid[],
                       double &out_std[],
                       double &out_slope_mid[])
  {
   int n = ArraySize(lc);
   ArrayResize(out_mid, n);
   ArrayResize(out_std, n);
   ArrayResize(out_slope_mid, n);
   ArraySetAsSeries(out_mid, false);
   ArraySetAsSeries(out_std, false);
   ArraySetAsSeries(out_slope_mid, false);
   for(int i = 0; i < n; i++)
     {
      out_mid[i]       = EMPTY_VALUE;
      out_std[i]       = EMPTY_VALUE;
      out_slope_mid[i] = EMPTY_VALUE;
     }

   if(period < 2 || n < period)
      return;

   double atr_s[];
   CalcCausalSmaExact(tr_log, period, atr_s);

   double sum = 0.0;
   double sum_sq = 0.0;
   int bad = 0;
   double inv_p = 1.0 / (double)period;

   for(int i = 0; i < n; i++)
     {
      double v = lc[i];
      if(MtfIsValid(v))
        {
         sum    += v;
         sum_sq += v * v;
        }
      else
         bad++;

      if(i >= period)
        {
         double old = lc[i - period];
         if(MtfIsValid(old))
           {
            sum    -= old;
            sum_sq -= old * old;
           }
         else
            bad--;
        }

      if(i >= period - 1 && bad == 0)
        {
         if(((i - (period - 1)) % 256) == 0)
           {
            double m_re = 0.0;
            for(int j = i - period + 1; j <= i; j++)
               m_re += lc[j];
            m_re *= inv_p;
            double v_re = 0.0;
            double s_re = 0.0;
            for(int j = i - period + 1; j <= i; j++)
              {
               double d = lc[j] - m_re;
               v_re += d * d;
               s_re += lc[j] * lc[j];
              }
            sum    = m_re * (double)period;
            sum_sq = s_re;
            out_mid[i] = m_re;
            out_std[i] = MathMax(MathSqrt(MathMax(v_re * inv_p, 0.0)), MTF_EPS);
           }
         else
           {
            double mu  = sum * inv_p;
            double var = MathMax(sum_sq * inv_p - mu * mu, 0.0);
            out_mid[i] = mu;
            out_std[i] = MathMax(MathSqrt(var), MTF_EPS);
           }
        }
     }

   int d_s = MathMax(1, (int)MathRound((double)period / 5.0));
   double sqrt_ds = MathSqrt((double)d_s);
   for(int i = d_s; i < n; i++)
     {
      if(MtfIsValid(out_mid[i]) && MtfIsValid(out_mid[i - d_s]) && MtfIsValid(atr_s[i]))
        {
         double denom = sqrt_ds * MathMax(atr_s[i], MTF_EPS) + MTF_EPS;
         out_slope_mid[i] = (out_mid[i] - out_mid[i - d_s]) / denom;
        }
     }
  }

//+------------------------------------------------------------------+
//| Fast O(N) causal AFS & Stoch_d (monotonic deque sliding min/max) |
//| Strictly odd-symmetric centered in [-0.5, +0.5]                  |
//+------------------------------------------------------------------+
void CalcAfsAndStochDCausalSeries(const double &lh[],
                                  const double &ll[],
                                  const double &lc[],
                                  const int period,
                                  double &out_stoch_d[],
                                  double &out_stoch_slope[],
                                  double &out_afs[],
                                  double &out_afs_curv[])
  {
   int n = ArraySize(lc);
   ArrayResize(out_stoch_d, n);
   ArrayResize(out_stoch_slope, n);
   ArrayResize(out_afs, n);
   ArrayResize(out_afs_curv, n);
   ArraySetAsSeries(out_stoch_d, false);
   ArraySetAsSeries(out_stoch_slope, false);
   ArraySetAsSeries(out_afs, false);
   ArraySetAsSeries(out_afs_curv, false);
   for(int i = 0; i < n; i++)
     {
      out_stoch_d[i]     = EMPTY_VALUE;
      out_stoch_slope[i] = EMPTY_VALUE;
      out_afs[i]         = EMPTY_VALUE;
      out_afs_curv[i]    = EMPTY_VALUE;
     }

   if(period < 2 || n < period)
      return;

   double raw_stoch[];
   ArrayResize(raw_stoch, n);
   for(int i = 0; i < n; i++)
      raw_stoch[i] = EMPTY_VALUE;

   // Monotonic deques storing chronological indices
   int dq_max[], dq_min[];
   ArrayResize(dq_max, n);
   ArrayResize(dq_min, n);
   int max_head = 0, max_tail = 0;
   int min_head = 0, min_tail = 0;

   for(int i = 0; i < n; i++)
     {
      int win_lo = i - period + 1;
      while(max_head < max_tail && dq_max[max_head] < win_lo)
         max_head++;
      while(min_head < min_tail && dq_min[min_head] < win_lo)
         min_head++;

      if(MtfIsValid(lh[i]))
        {
         while(max_head < max_tail && lh[dq_max[max_tail - 1]] <= lh[i])
            max_tail--;
         dq_max[max_tail++] = i;
        }
      if(MtfIsValid(ll[i]))
        {
         while(min_head < min_tail && ll[dq_min[min_tail - 1]] >= ll[i])
            min_tail--;
         dq_min[min_tail++] = i;
        }

      if(i >= period - 1 && MtfIsValid(lc[i]) && max_head < max_tail && min_head < min_tail)
        {
         double hi = lh[dq_max[max_head]];
         double lo = ll[dq_min[min_head]];
         double sp = hi - lo;
         if(sp > 1e-12)
            raw_stoch[i] = MtfClip(((lc[i] - lo) - (hi - lc[i])) / (2.0 * sp), -0.5, 0.5);
         else
            raw_stoch[i] = 0.0;
        }
     }

   int sm_st = MathMax(1, (int)MathRound(0.10 * (double)period));
   CalcCausalSmaExact(raw_stoch, sm_st, out_stoch_d);
   CalcCausalSmaExact(raw_stoch, period, out_afs);

   int d_bb = MathMax(1, (int)MathRound((double)period / 5.0));
   double sqrt_dbb = MathSqrt((double)d_bb);
   for(int i = d_bb; i < n; i++)
     {
      if(MtfIsValid(out_stoch_d[i]) && MtfIsValid(out_stoch_d[i - d_bb]))
         out_stoch_slope[i] = out_stoch_d[i] - out_stoch_d[i - d_bb];
     }
   for(int i = 2 * d_bb; i < n; i++)
     {
      if(MtfIsValid(out_afs[i]) && MtfIsValid(out_afs[i - d_bb]) && MtfIsValid(out_afs[i - 2 * d_bb]))
         out_afs_curv[i] = (out_afs[i] - 2.0 * out_afs[i - d_bb] + out_afs[i - 2 * d_bb]) / sqrt_dbb;
     }
  }

//+------------------------------------------------------------------+
//| Full H4 CS-38 / CS-39 Cascade + Osc + Horizontal BB Slam Engine  |
//+------------------------------------------------------------------+
bool ComputeH4CascadeHbbSeries(const MqlRates &h4_rates[],
                               const double flat_thr,
                               const double vel_thr,
                               SH4CascadeHbbBar &out_bars[],
                               double &out_latest_z_px[],
                               int &out_latest_scale_dir[])
  {
   int n = ArraySize(h4_rates);
   ArrayResize(out_bars, n);
   ArrayResize(out_latest_z_px, MTF_H4_ZLEMA_COUNT);
   ArrayResize(out_latest_scale_dir, MTF_H4_ZLEMA_COUNT);
   ArraySetAsSeries(out_bars, false);
   ArraySetAsSeries(out_latest_z_px, false);
   ArraySetAsSeries(out_latest_scale_dir, false);
   for(int i = 0; i < n; i++)
      ResetH4CascadeHbbBar(out_bars[i]);
   for(int k = 0; k < MTF_H4_ZLEMA_COUNT; k++)
     {
      out_latest_z_px[k]      = EMPTY_VALUE;
      out_latest_scale_dir[k] = 0;
     }
   if(n < 30)
      return false;

   double lc[], lh[], ll[], tr_log[], atr21[];
   ArrayResize(lc, n);
   ArrayResize(lh, n);
   ArrayResize(ll, n);
   ArrayResize(tr_log, n);
   for(int i = 0; i < n; i++)
     {
      lc[i] = MtfSafeLog(h4_rates[i].close);
      lh[i] = MtfSafeLog(h4_rates[i].high);
      ll[i] = MtfSafeLog(h4_rates[i].low);
      if(i == 0)
         tr_log[0] = (MtfIsValid(lh[0]) && MtfIsValid(ll[0])) ? MathMax(0.0, lh[0] - ll[0]) : EMPTY_VALUE;
      else if(MtfIsValid(lh[i]) && MtfIsValid(ll[i]) && MtfIsValid(lc[i - 1]))
         tr_log[i] = MathMax(lh[i] - ll[i], MathMax(MathAbs(lh[i] - lc[i - 1]), MathAbs(ll[i] - lc[i - 1])));
      else
         tr_log[i] = EMPTY_VALUE;
     }
   CalcCausalSmaExact(tr_log, 21, atr21);

   // Flat 2D storage [k * n + t] for speed and zero heap churn
   double z_flat[], vel_flat[], acc_flat[], rp_flat[];
   bool tdn_flat[], tup_flat[];
   ArrayResize(z_flat,   MTF_H4_ZLEMA_COUNT * n);
   ArrayResize(vel_flat, MTF_H4_ZLEMA_COUNT * n);
   ArrayResize(acc_flat, MTF_H4_ZLEMA_COUNT * n);
   ArrayResize(rp_flat,  MTF_H4_ZLEMA_COUNT * n);
   ArrayResize(tdn_flat, MTF_H4_ZLEMA_COUNT * n);
   ArrayResize(tup_flat, MTF_H4_ZLEMA_COUNT * n);
   ArrayInitialize(tdn_flat, false);
   ArrayInitialize(tup_flat, false);

   double z_tmp[];
   for(int k = 0; k < MTF_H4_ZLEMA_COUNT; k++)
     {
      int S = MTF_H4_ZLEMA_SCALES[k];
      int off = k * n;
      CalcZlemaLogSeries(lc, S, z_tmp, false);
      int d_k = MathMax(2, (int)MathRound((double)S / 20.0));
      double sqrt_dk = MathSqrt((double)d_k);
      for(int t = 0; t < n; t++)
        {
         z_flat[off + t]   = z_tmp[t];
         vel_flat[off + t] = EMPTY_VALUE;
         acc_flat[off + t] = EMPTY_VALUE;
         rp_flat[off + t]  = EMPTY_VALUE;
        }
      for(int t = d_k; t < n; t++)
        {
         if(MtfIsValid(z_tmp[t]) && MtfIsValid(z_tmp[t - d_k]) && MtfIsValid(atr21[t]) && atr21[t] > MTF_EPS)
            vel_flat[off + t] = (z_tmp[t] - z_tmp[t - d_k]) / (sqrt_dk * atr21[t]);
        }
      for(int t = 2 * d_k; t < n; t++)
        {
         double v0 = vel_flat[off + t];
         double v1 = vel_flat[off + t - d_k];
         if(MtfIsValid(v0) && MtfIsValid(v1))
            acc_flat[off + t] = (v0 - v1) / sqrt_dk;
        }
     }

   // Adjacent pair rel_pos & turnover flags
   double gap_sq[];
   ArrayResize(gap_sq, n);
   for(int k = 0; k < MTF_H4_ZLEMA_COUNT - 1; k++)
     {
      int S = MTF_H4_ZLEMA_SCALES[k];
      int off = k * n;
      int off_p = (k + 1) * n;
      int win_rms = MathMin(MathMax(120, 4 * S), 4000);
      int mp_rms  = MathMin(win_rms, MathMax(20, S));
      double sum_sq = 0.0;
      int cnt_sq = 0;
      int head = 0;
      for(int t = 0; t < n; t++)
        {
         double zk = z_flat[off + t];
         double zp = z_flat[off_p + t];
         double g  = (MtfIsValid(zk) && MtfIsValid(zp)) ? (zk - zp) : EMPTY_VALUE;
         gap_sq[t] = MtfIsValid(g) ? (g * g) : EMPTY_VALUE;
         if(MtfIsValid(gap_sq[t]))
           {
            sum_sq += gap_sq[t];
            cnt_sq++;
           }
         while(t - head + 1 > win_rms)
           {
            if(MtfIsValid(gap_sq[head]))
              {
               sum_sq -= gap_sq[head];
               cnt_sq--;
              }
            head++;
           }
         if(MtfIsValid(g) && MtfIsValid(atr21[t]) && atr21[t] > MTF_EPS && cnt_sq >= mp_rms)
           {
            double rms = MathSqrt(MathMax(sum_sq / (double)cnt_sq, 0.0));
            double amp = MathMax(rms, 0.5 * atr21[t]);
            double rp  = MtfClip(g / amp, -3.0, 3.0);
            rp_flat[off + t] = rp;
            double v = vel_flat[off + t];
            double a = acc_flat[off + t];
            if(MtfIsValid(v))
              {
               tdn_flat[off + t] = (v < 0.0) || (v > 0.0 && MtfIsValid(a) && a < -0.05 && rp >= 0.85);
               tup_flat[off + t] = (v > 0.0) || (v < 0.0 && MtfIsValid(a) && a > 0.05 && rp <= -0.85);
              }
           }
         else if(MtfIsValid(vel_flat[off + t]))
           {
            double v = vel_flat[off + t];
            tdn_flat[off + t] = (v < 0.0);
            tup_flat[off + t] = (v > 0.0);
           }
        }
     }
   // Last scale (17711) uses velocity sign
   int off_last = (MTF_H4_ZLEMA_COUNT - 1) * n;
   for(int t = 0; t < n; t++)
     {
      double v = vel_flat[off_last + t];
      if(MtfIsValid(v))
        {
         tdn_flat[off_last + t] = (v < 0.0);
         tup_flat[off_last + t] = (v > 0.0);
        }
     }

   // Contiguous bottom-up front starting at S=55 (idx=2) + UM tide + UM sym_pos
   int tide_idxs[6] = {9, 10, 11, 12, 13, 14}; // 1597..17711
   int axis_a[4]    = {8, 9, 10, 11};          // 987, 1597, 2584, 4181
   int axis_b[4]    = {9, 10, 11, 12};         // 1597, 2584, 4181, 6765

   for(int t = 0; t < n; t++)
     {
      int bf = -1, uf = -1;
      bool a_dn = true, a_up = true;
      for(int k = MTF_HBB_START_IDX; k < MTF_H4_ZLEMA_COUNT; k++)
        {
         if(a_dn && tdn_flat[k * n + t])
            bf = k;
         else
            a_dn = false;
         if(a_up && tup_flat[k * n + t])
            uf = k;
         else
            a_up = false;
        }
      out_bars[t].bear_front_idx   = bf;
      out_bars[t].bull_front_idx   = uf;
      out_bars[t].bear_front_scale = (bf >= 0) ? MTF_H4_ZLEMA_SCALES[bf] : 0;
      out_bars[t].bull_front_scale = (uf >= 0) ? MTF_H4_ZLEMA_SCALES[uf] : 0;
      out_bars[t].net_front_idx    = uf - bf;

      // Ultra-Macro Tide (1597..17711, fallback 610, 987)
      double t_sum = 0.0;
      int t_cnt = 0;
      for(int j = 0; j < 6; j++)
        {
         double vv = vel_flat[tide_idxs[j] * n + t];
         if(MtfIsValid(vv))
           {
            t_sum += MtfSafeTanh(vv);
            t_cnt++;
           }
        }
      if(t_cnt == 0)
        {
         for(int j = 7; j <= 8; j++) // 610, 987
           {
            double vv = vel_flat[j * n + t];
            if(MtfIsValid(vv))
              {
               t_sum += MtfSafeTanh(vv);
               t_cnt++;
              }
           }
        }
      if(t_cnt > 0)
         out_bars[t].um_tide = t_sum / (double)t_cnt;

      // Ultra-Macro Symmetric Axis Position (largest active pair)
      if(MtfIsValid(atr21[t]) && atr21[t] > MTF_EPS && MtfIsValid(lc[t]))
        {
         for(int j = 3; j >= 0; j--)
           {
            double za = z_flat[axis_a[j] * n + t];
            double zp = z_flat[axis_b[j] * n + t];
            if(MtfIsValid(za) && MtfIsValid(zp) && MathAbs(za - zp) >= atr21[t])
              {
               out_bars[t].um_sym_pos = MtfClip((lc[t] - za) / MathAbs(za - zp), -3.0, 3.0);
               break;
              }
           }
        }
      out_bars[t].valid = true;
     }

   // BB / AFS / Stoch_d across 21..4181 (capped at 4181!) + HBB Slam (55..2584)
   double osc_sum[];
   int    osc_cnt[];
   bool   bull_any[], bear_any[], bull_osc[], bear_osc[];
   int    bull_ms[], bear_ms[];
   double bull_bpx[], bear_bpx[];
   ArrayResize(osc_sum, n);   ArrayInitialize(osc_sum, 0.0);
   ArrayResize(osc_cnt, n);   ArrayInitialize(osc_cnt, 0);
   ArrayResize(bull_any, n);  ArrayInitialize(bull_any, false);
   ArrayResize(bear_any, n);  ArrayInitialize(bear_any, false);
   ArrayResize(bull_osc, n);  ArrayInitialize(bull_osc, false);
   ArrayResize(bear_osc, n);  ArrayInitialize(bear_osc, false);
   ArrayResize(bull_ms, n);   ArrayInitialize(bull_ms, 0);
   ArrayResize(bear_ms, n);   ArrayInitialize(bear_ms, 0);
   ArrayResize(bull_bpx, n);  ArrayResize(bear_bpx, n);
   for(int t = 0; t < n; t++)
     {
      bull_bpx[t] = EMPTY_VALUE;
      bear_bpx[t] = EMPTY_VALUE;
     }

   double b_mid[], b_std[], b_slp[], st_d[], st_sl[], afs[], afs_cv[];
   for(int kb = MTF_OSC_START_IDX; kb <= MTF_HBB_END_IDX; kb++)
     {
      int S = MTF_H4_BB_SCALES[kb];
      CalcO1LogBbSeries(lc, tr_log, S, b_mid, b_std, b_slp);
      CalcAfsAndStochDCausalSeries(lh, ll, lc, S, st_d, st_sl, afs, afs_cv);

      int d_imp = MathMax(3, MathMin(18, (int)MathRound((double)S / 10.0)));
      double sqrt_di = MathSqrt((double)d_imp);

      for(int t = 0; t < n; t++)
        {
         if(kb <= MTF_OSC_END_IDX && MtfIsValid(st_d[t]) && MtfIsValid(afs[t]))
           {
            osc_sum[t] += (st_d[t] + afs[t]);
            osc_cnt[t]++;
           }
         if(t < d_imp || !MtfIsValid(b_slp[t]) || !MtfIsValid(b_mid[t]) || !MtfIsValid(b_std[t]) || !MtfIsValid(atr21[t]) || atr21[t] <= MTF_EPS)
            continue;
         if(MathAbs(b_slp[t]) > flat_thr)
            continue;
         double denom = 2.0 * b_std[t] + MTF_EPS;
         double plo = (ll[t] - b_mid[t]) / denom;
         double phi = (lh[t] - b_mid[t]) / denom;
         double iv  = (lc[t] - lc[t - d_imp]) / (sqrt_di * atr21[t]);

         bool o_bot = MtfIsValid(st_d[t]) && (st_d[t] <= -0.30) &&
                      ((MtfIsValid(st_sl[t]) && st_sl[t] > 0.0) ||
                       (MtfIsValid(afs_cv[t]) && afs_cv[t] > 0.0) ||
                       (MtfIsValid(afs[t]) && afs[t] <= -0.25));
         bool o_top = MtfIsValid(st_d[t]) && (st_d[t] >= 0.30) &&
                      ((MtfIsValid(st_sl[t]) && st_sl[t] < 0.0) ||
                       (MtfIsValid(afs_cv[t]) && afs_cv[t] < 0.0) ||
                       (MtfIsValid(afs[t]) && afs[t] >= 0.25));

         if(plo <= -0.95 && iv <= -vel_thr)
           {
            bull_any[t] = true;
            if(o_bot) bull_osc[t] = true;
            bull_ms[t]  = S;
            bull_bpx[t] = MtfSafeExp(b_mid[t] - 2.0 * b_std[t]);
           }
         if(phi >= 0.95 && iv >= vel_thr)
           {
            bear_any[t] = true;
            if(o_top) bear_osc[t] = true;
            bear_ms[t]  = S;
            bear_bpx[t] = MtfSafeExp(b_mid[t] + 2.0 * b_std[t]);
           }
        }
     }

   for(int t = 0; t < n; t++)
     {
      if(osc_cnt[t] > 0)
         out_bars[t].osc_mean_raw = osc_sum[t] / (double)osc_cnt[t];
      // Strict odd symmetry: simultaneous bull & bear -> 0
      if(bull_any[t] && !bear_any[t])
        {
         out_bars[t].hbb_slam_dir   = 1;
         out_bars[t].hbb_slam_scale = bull_ms[t];
         out_bars[t].hbb_slam_osc   = bull_osc[t];
         out_bars[t].hbb_band_px    = bull_bpx[t];
        }
      else if(bear_any[t] && !bull_any[t])
        {
         out_bars[t].hbb_slam_dir   = -1;
         out_bars[t].hbb_slam_scale = bear_ms[t];
         out_bars[t].hbb_slam_osc   = bear_osc[t];
         out_bars[t].hbb_band_px    = bear_bpx[t];
        }
     }

   // Latest bar 15-scale ZLEMA price & compact state for overlay rendering
   int last_t = n - 1;
   for(int k = 0; k < MTF_H4_ZLEMA_COUNT; k++)
     {
      double zv = z_flat[k * n + last_t];
      if(MtfIsValid(zv))
         out_latest_z_px[k] = MtfSafeExp(zv);
      double v = vel_flat[k * n + last_t];
      double a = acc_flat[k * n + last_t];
      double r = rp_flat[k * n + last_t];
      if(MtfIsValid(v))
        {
         if(v > 0.0)
            out_latest_scale_dir[k] = (MtfIsValid(a) && a < -0.05 && MtfIsValid(r) && r >= 0.85) ? 2 : 1;
         else if(v < 0.0)
            out_latest_scale_dir[k] = (MtfIsValid(a) && a > 0.05 && MtfIsValid(r) && r <= -0.85) ? -2 : -1;
        }
     }
   return true;
  }

//+------------------------------------------------------------------+
//| CS-38 U2 / CS-39 M2 / CS-39 M3 Exit-Guard Helpers (Strict Dual)  |
//+------------------------------------------------------------------+
bool ShouldCs38U2SymAxisLock(const int trade_dir,
                             const double unr_sigma,
                             const double um_tide,
                             const double um_sym_pos,
                             const double unr_gate = 1.50,
                             const double sym_thr = 0.85)
  {
   if(trade_dir == 0 || !MtfIsValid(unr_sigma) || !MtfIsValid(um_tide) || !MtfIsValid(um_sym_pos))
      return false;
   return (unr_sigma >= unr_gate && ((double)trade_dir * um_tide < 0.0) && MathAbs(um_sym_pos) >= sym_thr);
  }

bool ShouldCs39M2CascadeFrontLock(const int trade_dir,
                                  const double unr_sigma,
                                  const int bear_front_scale,
                                  const int bull_front_scale,
                                  const int front_thr = 377,
                                  const double unr_gate = 1.50)
  {
   if(trade_dir == 0 || !MtfIsValid(unr_sigma) || unr_sigma < unr_gate)
      return false;
   int opp_front = (trade_dir > 0) ? bear_front_scale : bull_front_scale;
   return (opp_front >= front_thr);
  }

bool ShouldCs39M3HbbSlamLock(const int trade_dir,
                             const double unr_sigma,
                             const int hbb_slam_dir,
                             const double unr_gate = 1.50)
  {
   if(trade_dir == 0 || !MtfIsValid(unr_sigma) || unr_sigma < unr_gate)
      return false;
   return ((double)trade_dir * (double)hbb_slam_dir < 0.0);
  }

//+------------------------------------------------------------------+
//| Phase 5.7: Multi-Perspective Time-Series Range Bands & States    |
//+------------------------------------------------------------------+
struct SH4RangeBandPoint
  {
   double bb144_up;
   double bb144_lo;
   bool   bb144_flat;
   double bb610_up;
   double bb610_lo;
   bool   bb610_flat;
   double sym_mid;
   double sym_up;
   double sym_lo;
   int    sym_pair_a;
   int    sym_pair_b;
   bool   valid;
  };

struct SMtfPerspStateRow
  {
   string label;
   int    pair_state_id;
   int    order_sign;
   int    z_dir;
   double lo_px;
   double up_px;
   double pos_norm;
   double bb_slope;
   bool   bb_flat;
   double stoch_d;
   double afs;
   string wall_tag;
   bool   valid;
  };

void ResetH4RangeBandPoint(SH4RangeBandPoint &out)
  {
   out.bb144_up   = EMPTY_VALUE;
   out.bb144_lo   = EMPTY_VALUE;
   out.bb144_flat = false;
   out.bb610_up   = EMPTY_VALUE;
   out.bb610_lo   = EMPTY_VALUE;
   out.bb610_flat = false;
   out.sym_mid    = EMPTY_VALUE;
   out.sym_up     = EMPTY_VALUE;
   out.sym_lo     = EMPTY_VALUE;
   out.sym_pair_a = 0;
   out.sym_pair_b = 0;
   out.valid      = false;
  }

void ResetMtfPerspStateRow(SMtfPerspStateRow &out)
  {
   out.label         = "";
   out.pair_state_id = (int)ZLEMA_STATE_INVALID;
   out.order_sign    = 0;
   out.z_dir         = 0;
   out.lo_px         = EMPTY_VALUE;
   out.up_px         = EMPTY_VALUE;
   out.pos_norm      = EMPTY_VALUE;
   out.bb_slope      = EMPTY_VALUE;
   out.bb_flat       = false;
   out.stoch_d       = EMPTY_VALUE;
   out.afs           = EMPTY_VALUE;
   out.wall_tag      = "-";
   out.valid         = false;
  }

string CompactZlemaStateTag(const int state_id, const int order_sign)
  {
   switch(state_id)
     {
      case ZLEMA_STATE_PARALLEL_TREND:         return (order_sign >= 0) ? "PAR_UP" : "PAR_DN";
      case ZLEMA_STATE_DIVERGING_TREND:        return (order_sign >= 0) ? "DIV_UP" : "DIV_DN";
      case ZLEMA_STATE_CONVERGING_PULLBACK:    return (order_sign >= 0) ? "PB_UP"  : "PB_DN";
      case ZLEMA_STATE_COUNTER_CROSS_APPROACH: return "X_APPR";
      case ZLEMA_STATE_COUNTER_DIVERGING:      return "X_DIV";
      case ZLEMA_STATE_OSCILLATING_CHOP:       return "CHOP";
      default:                                 return "WARM";
     }
  }

string FormatRangeGauge(const double pos_norm)
  {
   if(!MtfIsValid(pos_norm))
      return "[----?----]";
   if(pos_norm < -1.0)
      return "<[----|----]";
   if(pos_norm > 1.0)
      return "[----|----]>";
   int idx = (int)MathRound((pos_norm + 1.0) * 4.0); // 0..8
   if(idx < 0) idx = 0;
   if(idx > 8) idx = 8;
   string g = "[";
   for(int i = 0; i <= 8; i++)
     {
      if(i == idx)
         g += "#";
      else if(i == 4)
         g += "|";
      else
         g += "-";
     }
   g += "]";
   return g;
  }

//+------------------------------------------------------------------+
//| Build H4 time-series BB144/BB610/SymAxis bands + 5-persp states  |
//| Perspectives: H4 (55, 144, 377, 610, 1597) paired with next Fib  |
//+------------------------------------------------------------------+
bool ComputeH4RangeBandsAndStates(const MqlRates &h4_rates[],
                                  const double flat_thr,
                                  SH4RangeBandPoint &out_bands[],
                                  SMtfPerspStateRow &out_rows[])
  {
   int n = ArraySize(h4_rates);
   ArrayResize(out_bands, n);
   ArraySetAsSeries(out_bands, false);
   for(int i = 0; i < n; i++)
      ResetH4RangeBandPoint(out_bands[i]);

   int persp_c[5] = {55, 144, 377, 610, 1597};
   int persp_p[5] = {89, 233, 610, 987, 2584};
   ArrayResize(out_rows, 5);
   ArraySetAsSeries(out_rows, false);
   for(int r = 0; r < 5; r++)
     {
      ResetMtfPerspStateRow(out_rows[r]);
      out_rows[r].label = StringFormat("4H %4d", persp_c[r]);
     }
   if(n < 30)
      return false;

   double lc[], lh[], ll[], tr_log[], atr21[];
   ArrayResize(lc, n);
   ArrayResize(lh, n);
   ArrayResize(ll, n);
   ArrayResize(tr_log, n);
   for(int i = 0; i < n; i++)
     {
      lc[i] = MtfSafeLog(h4_rates[i].close);
      lh[i] = MtfSafeLog(h4_rates[i].high);
      ll[i] = MtfSafeLog(h4_rates[i].low);
      if(i == 0)
         tr_log[0] = (MtfIsValid(lh[0]) && MtfIsValid(ll[0])) ? MathMax(0.0, lh[0] - ll[0]) : EMPTY_VALUE;
      else if(MtfIsValid(lh[i]) && MtfIsValid(ll[i]) && MtfIsValid(lc[i - 1]))
         tr_log[i] = MathMax(lh[i] - ll[i], MathMax(MathAbs(lh[i] - lc[i - 1]), MathAbs(ll[i] - lc[i - 1])));
      else
         tr_log[i] = EMPTY_VALUE;
     }
   CalcCausalSmaExact(tr_log, 21, atr21);

   // 1. Time-series BB144 & BB610
   double m144[], s144[], slp144[], m610[], s610[], slp610[];
   CalcO1LogBbSeries(lc, tr_log, 144, m144, s144, slp144);
   CalcO1LogBbSeries(lc, tr_log, 610, m610, s610, slp610);

   // 2. Time-series H4 Symmetric Axis Range for pairs (987,1597)..(4181,6765)
   int ax_a[4] = {987, 1597, 2584, 4181};
   int ax_b[4] = {1597, 2584, 4181, 6765};
   double z_ax_a[], z_ax_b[];
   ArrayResize(z_ax_a, 4 * n);
   ArrayResize(z_ax_b, 4 * n);
   double z_tmp[];
   for(int j = 0; j < 4; j++)
     {
      CalcZlemaLogSeries(lc, ax_a[j], z_tmp, false);
      for(int t = 0; t < n; t++) z_ax_a[j * n + t] = z_tmp[t];
      CalcZlemaLogSeries(lc, ax_b[j], z_tmp, false);
      for(int t = 0; t < n; t++) z_ax_b[j * n + t] = z_tmp[t];
     }

   for(int t = 0; t < n; t++)
     {
      if(MtfIsValid(m144[t]) && MtfIsValid(s144[t]))
        {
         out_bands[t].bb144_up   = MtfSafeExp(m144[t] + 2.0 * s144[t]);
         out_bands[t].bb144_lo   = MtfSafeExp(m144[t] - 2.0 * s144[t]);
         out_bands[t].bb144_flat = MtfIsValid(slp144[t]) && (MathAbs(slp144[t]) <= flat_thr);
        }
      if(MtfIsValid(m610[t]) && MtfIsValid(s610[t]))
        {
         out_bands[t].bb610_up   = MtfSafeExp(m610[t] + 2.0 * s610[t]);
         out_bands[t].bb610_lo   = MtfSafeExp(m610[t] - 2.0 * s610[t]);
         out_bands[t].bb610_flat = MtfIsValid(slp610[t]) && (MathAbs(slp610[t]) <= flat_thr);
        }
      if(MtfIsValid(atr21[t]) && atr21[t] > MTF_EPS)
        {
         for(int j = 3; j >= 0; j--)
           {
            double za = z_ax_a[j * n + t];
            double zb = z_ax_b[j * n + t];
            if(MtfIsValid(za) && MtfIsValid(zb))
              {
               double hw = MathAbs(za - zb);
               if(hw >= atr21[t])
                 {
                  out_bands[t].sym_mid    = MtfSafeExp(za);
                  out_bands[t].sym_up     = MtfSafeExp(za + hw);
                  out_bands[t].sym_lo     = MtfSafeExp(za - hw);
                  out_bands[t].sym_pair_a = ax_a[j];
                  out_bands[t].sym_pair_b = ax_b[j];
                  break;
                 }
              }
           }
        }
      out_bands[t].valid = true;
     }

   // 3. Latest closed-bar state rows across 5 key H4 perspectives
   int last_t = n - 1;
   double z0[], atr0[], sig0[], v0[], a0[], d0[];
   double z1[], atr1[], sig1[], v1[], a1[], d1[];
   double bm[], bs[], bsl[], std_arr[], stsl_arr[], afs_arr[], afsc_arr[];
   for(int r = 0; r < 5; r++)
     {
      int sc = persp_c[r];
      int sp = persp_p[r];
      CalcZlemaScaleSeries(lc, tr_log, sc, z0, atr0, sig0, v0, a0, d0);
      CalcZlemaScaleSeries(lc, tr_log, sp, z1, atr1, sig1, v1, a1, d1);
      SZlemaPairSnapshot ps;
      CalcZlemaPairStateAtBar(lc, z0, sig0, v0, z1, v1, sc, last_t, ps);

      CalcO1LogBbSeries(lc, tr_log, sc, bm, bs, bsl);
      CalcAfsAndStochDCausalSeries(lh, ll, lc, sc, std_arr, stsl_arr, afs_arr, afsc_arr);

      out_rows[r].pair_state_id = ps.state_id;
      out_rows[r].order_sign    = ps.order_sign;
      out_rows[r].z_dir         = MtfIsValid(v0[last_t]) ? ((v0[last_t] > 0.0) ? 1 : ((v0[last_t] < 0.0) ? -1 : 0)) : 0;
      if(MtfIsValid(bm[last_t]) && MtfIsValid(bs[last_t]) && bs[last_t] > MTF_EPS)
        {
         out_rows[r].lo_px    = MtfSafeExp(bm[last_t] - 2.0 * bs[last_t]);
         out_rows[r].up_px    = MtfSafeExp(bm[last_t] + 2.0 * bs[last_t]);
         out_rows[r].pos_norm = (lc[last_t] - bm[last_t]) / (2.0 * bs[last_t]);
         out_rows[r].bb_slope = bsl[last_t];
         out_rows[r].bb_flat  = MtfIsValid(bsl[last_t]) && (MathAbs(bsl[last_t]) <= flat_thr);
        }
      out_rows[r].stoch_d = std_arr[last_t];
      out_rows[r].afs     = afs_arr[last_t];

      string wt = "-";
      if(out_rows[r].bb_flat)
         wt = "FLAT_BB";
      else if(MtfIsValid(out_rows[r].pos_norm) && out_rows[r].pos_norm >= 0.90)
         wt = "TOP_RIM!";
      else if(MtfIsValid(out_rows[r].pos_norm) && out_rows[r].pos_norm <= -0.90)
         wt = "BOT_RIM*";
      else if(MtfIsValid(std_arr[last_t]) && std_arr[last_t] >= 0.30)
         wt = "OB";
      else if(MtfIsValid(std_arr[last_t]) && std_arr[last_t] <= -0.30)
         wt = "OS";
      out_rows[r].wall_tag = wt;
      out_rows[r].valid    = (MtfIsValid(out_rows[r].lo_px) || ps.valid);
     }
   return true;
  }

//+------------------------------------------------------------------+
//| Phase 5.9: Top-Down Parent -> Child Constrained Cascade Ranges   |
//| Strictly causal & exact log-dual symmetric (L0 -> L1 -> ... L4)  |
//+------------------------------------------------------------------+
struct SCascadeTierRange
  {
   string tier_id;
   string label;
   string state_tag;
   double raw_lo;
   double raw_hi;
   double eff_lo;
   double eff_hi;
   double pos_in_parent;
   double pos_cur_in_eff;
   double up_room_pct;
   double dn_room_pct;
   bool   cap_by_parent;
   bool   flr_by_parent;
   string cap_owner;
   string flr_owner;
   string relation_tag;
   bool   is_flat_wall;
   int    dir_sign;
   bool   valid;
  };

void ResetCascadeTierRange(SCascadeTierRange &out)
  {
   out.tier_id        = "";
   out.label          = "";
   out.state_tag      = "WARM";
   out.raw_lo         = EMPTY_VALUE;
   out.raw_hi         = EMPTY_VALUE;
   out.eff_lo         = EMPTY_VALUE;
   out.eff_hi         = EMPTY_VALUE;
   out.pos_in_parent  = EMPTY_VALUE;
   out.pos_cur_in_eff = EMPTY_VALUE;
   out.up_room_pct    = EMPTY_VALUE;
   out.dn_room_pct    = EMPTY_VALUE;
   out.cap_by_parent  = false;
   out.flr_by_parent  = false;
   out.cap_owner      = "-";
   out.flr_owner      = "-";
   out.relation_tag   = "WARM";
   out.is_flat_wall   = false;
   out.dir_sign       = 0;
   out.valid          = false;
  }

void ClampChildRangeToParent(const double raw_lo,
                             const double raw_hi,
                             const double p_lo,
                             const double p_hi,
                             double &out_lo,
                             double &out_hi)
  {
   if(!MtfIsValid(raw_lo) || !MtfIsValid(raw_hi) || raw_lo <= 0.0 || raw_hi <= raw_lo)
     {
      out_lo = raw_lo;
      out_hi = raw_hi;
      return;
     }
   if(MtfIsValid(p_lo) && MtfIsValid(p_hi) && p_lo > 0.0 && p_hi > p_lo &&
      raw_lo < p_hi && raw_hi > p_lo)
     {
      out_lo = MathMax(raw_lo, p_lo);
      out_hi = MathMin(raw_hi, p_hi);
      return;
     }
   out_lo = raw_lo;
   out_hi = raw_hi;
  }

void BuildRootCascadeTier(const string tier_id,
                          const string label,
                          const string state_tag,
                          const double raw_lo,
                          const double raw_hi,
                          const double cur_px,
                          const int dir_sign,
                          const bool is_flat_wall,
                          SCascadeTierRange &out)
  {
   ResetCascadeTierRange(out);
   out.tier_id      = tier_id;
   out.label        = label;
   out.state_tag    = state_tag;
   out.raw_lo       = raw_lo;
   out.raw_hi       = raw_hi;
   out.is_flat_wall = is_flat_wall;
   out.dir_sign     = dir_sign;

   if(!MtfIsValid(raw_lo) || !MtfIsValid(raw_hi) || raw_lo <= 0.0 || raw_hi <= raw_lo)
      return;

   out.eff_lo       = raw_lo;
   out.eff_hi       = raw_hi;
   out.cap_owner    = tier_id;
   out.flr_owner    = tier_id;
   out.relation_tag = "ROOT";

   if(MtfIsValid(cur_px) && cur_px > 0.0)
     {
      double l_cur = MtfSafeLog(cur_px);
      double l_lo  = MtfSafeLog(out.eff_lo);
      double l_hi  = MtfSafeLog(out.eff_hi);
      out.pos_cur_in_eff = 2.0 * (l_cur - l_lo) / MathMax(l_hi - l_lo, MTF_EPS) - 1.0;
      out.pos_in_parent  = out.pos_cur_in_eff;
      out.up_room_pct    = (out.eff_hi - cur_px) / cur_px * 100.0;
      out.dn_room_pct    = (cur_px - out.eff_lo) / cur_px * 100.0;
     }
   out.valid = true;
  }

void ApplyParentCascadeConstraint(const SCascadeTierRange &parent,
                                  const string tier_id,
                                  const string label,
                                  const string state_tag,
                                  const double raw_lo,
                                  const double raw_hi,
                                  const double cur_px,
                                  const int dir_sign,
                                  const bool is_flat_wall,
                                  SCascadeTierRange &out)
  {
   if(!parent.valid)
     {
      BuildRootCascadeTier(tier_id, label, state_tag, raw_lo, raw_hi, cur_px, dir_sign, is_flat_wall, out);
      if(out.valid)
         out.relation_tag = "NO_PAR";
      return;
     }

   ResetCascadeTierRange(out);
   out.tier_id      = tier_id;
   out.label        = label;
   out.state_tag    = state_tag;
   out.raw_lo       = raw_lo;
   out.raw_hi       = raw_hi;
   out.is_flat_wall = is_flat_wall;
   out.dir_sign     = dir_sign;

   if(!MtfIsValid(raw_lo) || !MtfIsValid(raw_hi) || raw_lo <= 0.0 || raw_hi <= raw_lo)
     {
      out.eff_lo       = parent.eff_lo;
      out.eff_hi       = parent.eff_hi;
      out.cap_owner    = parent.cap_owner;
      out.flr_owner    = parent.flr_owner;
      out.relation_tag = "WARM";
      out.valid        = false;
      return;
     }

   double l_plo  = MtfSafeLog(parent.eff_lo);
   double l_phi  = MtfSafeLog(parent.eff_hi);
   double p_span = MathMax(l_phi - l_plo, MTF_EPS);
   double l_rlo  = MtfSafeLog(raw_lo);
   double l_rhi  = MtfSafeLog(raw_hi);
   double l_rmid = 0.5 * (l_rlo + l_rhi);
   out.pos_in_parent = 2.0 * (l_rmid - l_plo) / p_span - 1.0;

   double pos_cur_in_parent = 0.0;
   bool cur_ok = (MtfIsValid(cur_px) && cur_px > 0.0);
   if(cur_ok)
     {
      double l_cur = MtfSafeLog(cur_px);
      pos_cur_in_parent = 2.0 * (l_cur - l_plo) / p_span - 1.0;
     }

   if(raw_lo >= parent.eff_hi)
     {
      out.eff_lo       = raw_lo;
      out.eff_hi       = raw_hi;
      out.cap_owner    = tier_id;
      out.flr_owner    = tier_id;
      out.relation_tag = "BRK_UP!";
     }
   else if(raw_hi <= parent.eff_lo)
     {
      out.eff_lo       = raw_lo;
      out.eff_hi       = raw_hi;
      out.cap_owner    = tier_id;
      out.flr_owner    = tier_id;
      out.relation_tag = "BRK_DN!";
     }
   else
     {
      out.cap_by_parent = (raw_hi > parent.eff_hi);
      out.flr_by_parent = (raw_lo < parent.eff_lo);
      out.eff_hi        = out.cap_by_parent ? parent.eff_hi : raw_hi;
      out.eff_lo        = out.flr_by_parent ? parent.eff_lo : raw_lo;
      out.cap_owner     = out.cap_by_parent ? parent.cap_owner : tier_id;
      out.flr_owner     = out.flr_by_parent ? parent.flr_owner : tier_id;

      if(dir_sign > 0 && (out.cap_by_parent || (cur_ok && pos_cur_in_parent >= 0.70)))
         out.relation_tag = "CAPPED_UP";
      else if(dir_sign < 0 && (out.flr_by_parent || (cur_ok && pos_cur_in_parent <= -0.70)))
         out.relation_tag = "FLOOR_DN";
      else if(cur_ok && ((dir_sign < 0 && parent.dir_sign > 0 && pos_cur_in_parent >= 0.50) ||
                         (dir_sign > 0 && parent.dir_sign < 0 && pos_cur_in_parent <= -0.50)))
         out.relation_tag = "DRAG_PAR";
      else if(dir_sign * parent.dir_sign < 0)
         out.relation_tag = "COUNTER";
      else if(dir_sign * parent.dir_sign > 0)
         out.relation_tag = "ALIGN_OPEN";
      else
         out.relation_tag = "INSIDE";
     }

   if(cur_ok && MtfIsValid(out.eff_lo) && MtfIsValid(out.eff_hi) && out.eff_lo > 0.0 && out.eff_hi > out.eff_lo)
     {
      double l_cur = MtfSafeLog(cur_px);
      double l_elo = MtfSafeLog(out.eff_lo);
      double l_ehi = MtfSafeLog(out.eff_hi);
      out.pos_cur_in_eff = 2.0 * (l_cur - l_elo) / MathMax(l_ehi - l_elo, MTF_EPS) - 1.0;
      out.up_room_pct    = (out.eff_hi - cur_px) / cur_px * 100.0;
      out.dn_room_pct    = (cur_px - out.eff_lo) / cur_px * 100.0;
     }
   out.valid = true;
  }

#endif // __MTF_AI_TRADE_CASCADE_HBB_FIELD_MQH__
//+------------------------------------------------------------------+
