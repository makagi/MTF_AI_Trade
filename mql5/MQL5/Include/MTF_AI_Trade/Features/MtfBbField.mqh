//+------------------------------------------------------------------+
//|                                                   MtfBbField.mqh |
//|   Fibonacci Multi-Scale (up to 17711) Log-BB Field & Pyramid     |
//|   Reference Truth: src/mtf_bb_field.py                           |
//+------------------------------------------------------------------+
#ifndef __MTF_AI_TRADE_MTF_BB_FIELD_MQH__
#define __MTF_AI_TRADE_MTF_BB_FIELD_MQH__

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>
#include <MTF_AI_Trade/Features/LogAtrAndHarRv.mqh>

#define MTF_BB_MAX_SCALES   MTF_FIB_PYRAMID_MAX_SCALES
#define MTF_BB_MAX_LAYERS   10
#define MTF_BB_NUM_CHANNELS 6
#define MTF_BB_RESYNC_STEP  512

enum ENUM_BB_PYRAMID_CHANNEL
  {
   BB_CH_WIDTH_NORM = 0,
   BB_CH_SQ_PCT     = 1,
   BB_CH_EXP_RATE   = 2,
   BB_CH_POS        = 3,
   BB_CH_SLOPE_MID  = 4,
   BB_CH_CURV_MID   = 5
  };

const double MTF_TRIAD_KERNEL[3] = {0.30, 0.40, 0.30};

struct SBbPyramidSummary
  {
   double continuum[MTF_BB_NUM_CHANNELS];
   double root[MTF_BB_NUM_CHANNELS];
   double fast[MTF_BB_NUM_CHANNELS];
   double meso[MTF_BB_NUM_CHANNELS];
   double macro[MTF_BB_NUM_CHANNELS];
   double shear[MTF_BB_NUM_CHANNELS];
   double effective_macro[MTF_BB_NUM_CHANNELS];
   double effective_shear[MTF_BB_NUM_CHANNELS];
   double mode_align;
   int    configured_scales;
   int    valid_scale_count;
   int    max_valid_scale;
   bool   is_data_insufficient;
   bool   valid;
  };

void ResetBbPyramidSummary(SBbPyramidSummary &out)
  {
   for(int ch = 0; ch < MTF_BB_NUM_CHANNELS; ch++)
     {
      out.continuum[ch]       = EMPTY_VALUE;
      out.root[ch]            = EMPTY_VALUE;
      out.fast[ch]            = EMPTY_VALUE;
      out.meso[ch]            = EMPTY_VALUE;
      out.macro[ch]           = EMPTY_VALUE;
      out.shear[ch]           = EMPTY_VALUE;
      out.effective_macro[ch] = EMPTY_VALUE;
      out.effective_shear[ch] = EMPTY_VALUE;
     }
   out.mode_align           = EMPTY_VALUE;
   out.configured_scales    = 0;
   out.valid_scale_count    = 0;
   out.max_valid_scale      = 0;
   out.is_data_insufficient = true;
   out.valid                = false;
  }

//+------------------------------------------------------------------+
//| Causal mid-rank percentile matching rolling_causal_pct_rank      |
//+------------------------------------------------------------------+
void CalcRollingCausalPctRank(const double &arr[], const int win, double &out[])
  {
   int n = ArraySize(arr);
   ArrayResize(out, n);
   ArraySetAsSeries(out, false);
   for(int i = 0; i < n; i++)
      out[i] = EMPTY_VALUE;

   if(win < 2 || n < win)
      return;

   double denom = (double)(win - 1);
   for(int t = win - 1; t < n; t++)
     {
      double cur = arr[t];
      if(!MtfIsValid(cur))
         continue;

      bool all_fin = true;
      int n_lt = 0;
      int n_eq = 0;
      int start = t - win + 1;
      for(int j = start; j < t; j++)
        {
         double v = arr[j];
         if(!MtfIsValid(v))
           {
            all_fin = false;
            break;
           }
         if(v < cur - MTF_RANK_TOL)
            n_lt++;
         else if(MathAbs(v - cur) <= MTF_RANK_TOL)
            n_eq++;
        }
      if(all_fin)
         out[t] = ((double)n_lt + 0.5 * (double)n_eq) / denom;
     }
  }

//+------------------------------------------------------------------+
//| Fibonacci (up to 17711) BB field & recursive triad pyramid engine|
//+------------------------------------------------------------------+
class CMtfBbFieldEngine
  {
private:
   int               m_n_bars;
   int               m_num_scales;
   int               m_scales[];
   SBbPyramidSummary m_bars[];

   void ComputeExactWindowMeanStd(const double &lc[],
                                  const int start_w,
                                  const int k,
                                  double &out_m,
                                  double &out_s) const
     {
      double sum_v = 0.0;
      for(int j = start_w; j < start_w + k; j++)
         sum_v += lc[j];
      double m = sum_v / (double)k;
      double sq = 0.0;
      for(int j = start_w; j < start_w + k; j++)
        {
         double diff = lc[j] - m;
         sq += diff * diff;
        }
      out_m = m;
      out_s = sq;
     }

   void ComputeRollingMeanStd(const double &lc[],
                              const int k,
                              double &mid[],
                              double &std_arr[]) const
     {
      int n = ArraySize(lc);
      for(int t = 0; t < n; t++)
        {
         mid[t]     = EMPTY_VALUE;
         std_arr[t] = EMPTY_VALUE;
        }
      if(k <= 0 || n < k)
         return;

      if(k <= 144)
        {
         for(int t = k - 1; t < n; t++)
           {
            bool ok_w = true;
            int start_w = t - k + 1;
            for(int j = start_w; j <= t; j++)
              {
               if(!MtfIsValid(lc[j])) { ok_w = false; break; }
              }
            if(!ok_w)
               continue;
            double m = 0.0, sq = 0.0;
            ComputeExactWindowMeanStd(lc, start_w, k, m, sq);
            mid[t]     = m;
            std_arr[t] = MathMax(MathSqrt(sq / (double)k), MTF_EPS);
           }
         return;
        }

      // O(N) sliding Welford add+remove with periodic two-pass resync for k > 144
      int bad_cnt = 0;
      for(int j = 0; j < k; j++)
        {
         if(!MtfIsValid(lc[j]))
            bad_cnt++;
        }

      bool   has_state = false;
      double cur_m     = 0.0;
      double cur_sq    = 0.0;
      int    since_sync = 0;

      if(bad_cnt == 0)
        {
         ComputeExactWindowMeanStd(lc, 0, k, cur_m, cur_sq);
         mid[k - 1]     = cur_m;
         std_arr[k - 1] = MathMax(MathSqrt(cur_sq / (double)k), MTF_EPS);
         has_state      = true;
         since_sync     = 0;
        }

      for(int t = k; t < n; t++)
        {
         if(!MtfIsValid(lc[t - k]))
            bad_cnt--;
         if(!MtfIsValid(lc[t]))
            bad_cnt++;

         if(bad_cnt > 0)
           {
            has_state = false;
            continue;
           }

         if(!has_state || since_sync >= MTF_BB_RESYNC_STEP)
           {
            ComputeExactWindowMeanStd(lc, t - k + 1, k, cur_m, cur_sq);
            has_state  = true;
            since_sync = 0;
           }
         else
           {
            double x_out = lc[t - k];
            double x_in  = lc[t];
            double m_new = cur_m + (x_in - x_out) / (double)k;
            double s_new = cur_sq + (x_in - x_out) * ((x_in - m_new) + (x_out - cur_m));
            if(s_new <= 1e-14 * (double)k)
               ComputeExactWindowMeanStd(lc, t - k + 1, k, m_new, s_new);
            if(s_new < 0.0)
               s_new = 0.0;
            cur_m  = m_new;
            cur_sq = s_new;
            since_sync++;
           }

         mid[t]     = cur_m;
         std_arr[t] = MathMax(MathSqrt(cur_sq / (double)k), MTF_EPS);
        }
     }

   void ConvolveRowTriad(const double &in_vec[], const int len_in, double &out_vec[]) const
     {
      int len_out = len_in - 2;
      for(int j = 0; j < len_out; j++)
        {
         double w_sum = 0.0;
         double num   = 0.0;
         for(int t = 0; t < 3; t++)
           {
            double val = in_vec[j + t];
            if(MtfIsValid(val))
              {
               w_sum += MTF_TRIAD_KERNEL[t];
               num   += val * MTF_TRIAD_KERNEL[t];
              }
           }
         out_vec[j] = (w_sum > 0.0 ? num / MathMax(w_sum, 1e-12) : EMPTY_VALUE);
        }
     }

public:
                     CMtfBbFieldEngine() : m_n_bars(0), m_num_scales(0) {}

   int               BarCount() const { return m_n_bars; }
   int               ConfiguredScaleCount() const { return m_num_scales; }
   int               MaxConfiguredScale() const { return (m_num_scales > 0 ? m_scales[m_num_scales - 1] : 0); }

   bool GetSummary(const int idx, SBbPyramidSummary &out) const
     {
      if(idx < 0 || idx >= m_n_bars)
        {
         ResetBbPyramidSummary(out);
         return false;
        }
      out = m_bars[idx];
      return out.valid;
     }

   double GetContinuum(const int idx, const ENUM_BB_PYRAMID_CHANNEL ch) const
     {
      if(idx < 0 || idx >= m_n_bars)
         return EMPTY_VALUE;
      return m_bars[idx].continuum[(int)ch];
     }

   double GetRoot(const int idx, const ENUM_BB_PYRAMID_CHANNEL ch) const
     {
      if(idx < 0 || idx >= m_n_bars)
         return EMPTY_VALUE;
      return m_bars[idx].root[(int)ch];
     }

   double GetMacro(const int idx, const ENUM_BB_PYRAMID_CHANNEL ch) const
     {
      if(idx < 0 || idx >= m_n_bars)
         return EMPTY_VALUE;
      return m_bars[idx].macro[(int)ch];
     }

   double GetShear(const int idx, const ENUM_BB_PYRAMID_CHANNEL ch) const
     {
      if(idx < 0 || idx >= m_n_bars)
         return EMPTY_VALUE;
      return m_bars[idx].shear[(int)ch];
     }

   double GetEffectiveMacro(const int idx, const ENUM_BB_PYRAMID_CHANNEL ch) const
     {
      if(idx < 0 || idx >= m_n_bars)
         return EMPTY_VALUE;
      return m_bars[idx].effective_macro[(int)ch];
     }

   double GetEffectiveShear(const int idx, const ENUM_BB_PYRAMID_CHANNEL ch) const
     {
      if(idx < 0 || idx >= m_n_bars)
         return EMPTY_VALUE;
      return m_bars[idx].effective_shear[(int)ch];
     }

   double GetModeAlign(const int idx) const
     {
      if(idx < 0 || idx >= m_n_bars)
         return EMPTY_VALUE;
      return m_bars[idx].mode_align;
     }

   int GetValidScaleCount(const int idx) const
     {
      if(idx < 0 || idx >= m_n_bars)
         return 0;
      return m_bars[idx].valid_scale_count;
     }

   int GetMaxValidScale(const int idx) const
     {
      if(idx < 0 || idx >= m_n_bars)
         return 0;
      return m_bars[idx].max_valid_scale;
     }

   bool IsDataInsufficient(const int idx) const
     {
      if(idx < 0 || idx >= m_n_bars)
         return true;
      return m_bars[idx].is_data_insufficient;
     }

   bool Compute(const MqlRates &rates[],
                const int atr_period = 20,
                const double band_sigma = 2.0,
                const bool compute_sq_pct = true,
                const int max_fib_scale = MTF_FIB_MAX_SCALE)
     {
      int scales_tmp[];
      MtfBuildOddFibPyramidScales(max_fib_scale, scales_tmp);
      return ComputeWithScales(rates, scales_tmp, atr_period, band_sigma, compute_sq_pct);
     }

   bool ComputeCustomScales(const MqlRates &rates[],
                            const int &custom_scales[],
                            const int atr_period = 20,
                            const double band_sigma = 2.0,
                            const bool compute_sq_pct = true)
     {
      return ComputeWithScales(rates, custom_scales, atr_period, band_sigma, compute_sq_pct);
     }

private:
   bool ComputeWithScales(const MqlRates &rates[],
                          const int &scales_in[],
                          const int atr_period,
                          const double band_sigma,
                          const bool compute_sq_pct)
     {
      int cnt = ArraySize(scales_in);
      if(cnt < 3 || cnt > MTF_BB_MAX_SCALES || (cnt % 2) == 0)
        {
         m_n_bars     = 0;
         m_num_scales = 0;
         return false;
        }
      ArrayResize(m_scales, cnt);
      ArraySetAsSeries(m_scales, false);
      for(int i = 0; i < cnt; i++)
        {
         if(scales_in[i] <= 0)
           {
            m_n_bars     = 0;
            m_num_scales = 0;
            return false;
           }
         m_scales[i] = scales_in[i];
        }
      m_num_scales = cnt;
      int n = ArraySize(rates);
      m_n_bars = n;
      if(ArrayResize(m_bars, n) < 0)
        {
         m_n_bars = 0;
         return false;
        }
      if(n <= 0)
         return false;

      for(int t = 0; t < n; t++)
        {
         ResetBbPyramidSummary(m_bars[t]);
         m_bars[t].configured_scales = m_num_scales;
        }

      double lc[];
      double atr20[];
      if(ArrayResize(lc, n) < 0)
         return false;
      for(int t = 0; t < n; t++)
         lc[t] = MtfSafeLog(rates[t].close);
      CalcLogAtrSeries(rates, atr_period, atr20);

      int total_l0 = MTF_BB_NUM_CHANNELS * m_num_scales * n;
      double l0[];
      double mode_sum[];
      int    mode_cnt[];
      int    val_sc_cnt[];
      int    max_val_sc[];
      if(ArrayResize(l0, total_l0) < 0 ||
         ArrayResize(mode_sum, n) < 0 ||
         ArrayResize(mode_cnt, n) < 0 ||
         ArrayResize(val_sc_cnt, n) < 0 ||
         ArrayResize(max_val_sc, n) < 0)
        {
         m_n_bars = 0;
         return false;
        }

      ArrayInitialize(l0, EMPTY_VALUE);
      ArrayInitialize(mode_sum, 0.0);
      ArrayInitialize(mode_cnt, 0);
      ArrayInitialize(val_sc_cnt, 0);
      ArrayInitialize(max_val_sc, 0);

      double mid[];
      double std_arr[];
      double up_log[];
      double lo_log[];
      double width_raw[];
      double sq_pct[];
      ArrayResize(mid, n);
      ArrayResize(std_arr, n);
      ArrayResize(up_log, n);
      ArrayResize(lo_log, n);
      ArrayResize(width_raw, n);
      ArrayResize(sq_pct, n);

      for(int s_idx = 0; s_idx < m_num_scales; s_idx++)
        {
         int k = m_scales[s_idx];
         if(n < k)
            continue;

         int d_k = MathMax(1, (int)MathRound((double)k / 5.0));
         int win_sq = MathMin(252, MathMax(60, 4 * k));
         double sqrt_k = MathSqrt((double)k);

         ComputeRollingMeanStd(lc, k, mid, std_arr);

         for(int t = 0; t < n; t++)
           {
            up_log[t]    = EMPTY_VALUE;
            lo_log[t]    = EMPTY_VALUE;
            width_raw[t] = EMPTY_VALUE;
            sq_pct[t]    = EMPTY_VALUE;
            if(MtfIsValid(mid[t]) && MtfIsValid(std_arr[t]))
              {
               up_log[t]    = mid[t] + band_sigma * std_arr[t];
               lo_log[t]    = mid[t] - band_sigma * std_arr[t];
               width_raw[t] = 2.0 * band_sigma * std_arr[t];
               val_sc_cnt[t]++;
               max_val_sc[t] = k;
              }
           }

         if(compute_sq_pct && n >= k + win_sq - 1)
            CalcRollingCausalPctRank(width_raw, win_sq, sq_pct);

         int off_w    = ((int)BB_CH_WIDTH_NORM * m_num_scales + s_idx) * n;
         int off_sq   = ((int)BB_CH_SQ_PCT     * m_num_scales + s_idx) * n;
         int off_exp  = ((int)BB_CH_EXP_RATE   * m_num_scales + s_idx) * n;
         int off_pos  = ((int)BB_CH_POS        * m_num_scales + s_idx) * n;
         int off_slp  = ((int)BB_CH_SLOPE_MID  * m_num_scales + s_idx) * n;
         int off_curv = ((int)BB_CH_CURV_MID   * m_num_scales + s_idx) * n;

         for(int t = k - 1; t < n; t++)
           {
            double a20 = atr20[t];
            if(MtfIsValid(width_raw[t]) && MtfIsValid(a20))
               l0[off_w + t] = width_raw[t] / (sqrt_k * a20 + MTF_EPS);

            l0[off_sq + t] = sq_pct[t];

            if(t >= k - 1 + d_k && MtfIsValid(width_raw[t]) && MtfIsValid(width_raw[t - d_k]))
               l0[off_exp + t] = (width_raw[t] - width_raw[t - d_k]) / (width_raw[t - d_k] + MTF_EPS);

            double pos_val = EMPTY_VALUE;
            if(MtfIsValid(lc[t]) && MtfIsValid(mid[t]) && MtfIsValid(std_arr[t]))
              {
               pos_val = (lc[t] - mid[t]) / (band_sigma * std_arr[t] + MTF_EPS);
               l0[off_pos + t] = pos_val;
              }

            if(t >= k - 1 + d_k && MtfIsValid(a20) && MtfIsValid(mid[t]) && MtfIsValid(mid[t - d_k]))
              {
               double denom_slope = (double)d_k * a20 + MTF_EPS;
               l0[off_slp + t] = (mid[t] - mid[t - d_k]) / denom_slope;

               if(t >= k - 1 + 2 * d_k && MtfIsValid(mid[t - 2 * d_k]))
                  l0[off_curv + t] = (mid[t] - 2.0 * mid[t - d_k] + mid[t - 2 * d_k]) / denom_slope;

               if(MtfIsValid(up_log[t]) && MtfIsValid(up_log[t - d_k]) &&
                  MtfIsValid(lo_log[t]) && MtfIsValid(lo_log[t - d_k]) &&
                  MtfIsValid(pos_val))
                 {
                  double slope_up = (up_log[t] - up_log[t - d_k]) / denom_slope;
                  double slope_lo = (lo_log[t] - lo_log[t - d_k]) / denom_slope;
                  double mode_val = 0.0;
                  if(slope_up > 0.0 && slope_lo > 0.0 && pos_val > 0.5)
                     mode_val = 2.0;
                  else if(slope_up < 0.0 && slope_lo < 0.0 && pos_val < -0.5)
                     mode_val = -2.0;
                  else if(slope_up > 0.0 && slope_lo < 0.0)
                     mode_val = 1.0;
                  else if(slope_up < 0.0 && slope_lo > 0.0)
                     mode_val = -1.0;
                  mode_sum[t] += mode_val;
                  mode_cnt[t] += 1;
                 }
              }
           }
        }

      // Recursive odd-length triad pyramid convolution: L0[M] -> ... -> L_last[1]
      int num_layers = (m_num_scales + 1) / 2;
      int mid_ly     = MathMax(1, (num_layers - 1) / 2);
      int mid_len    = m_num_scales - 2 * mid_ly;

      double pyr[MTF_BB_MAX_LAYERS][MTF_BB_MAX_SCALES];
      double row_in[MTF_BB_MAX_SCALES];
      double row_out[MTF_BB_MAX_SCALES];

      for(int t = 0; t < n; t++)
        {
         m_bars[t].valid_scale_count    = val_sc_cnt[t];
         m_bars[t].max_valid_scale      = max_val_sc[t];
         m_bars[t].is_data_insufficient = (val_sc_cnt[t] < m_num_scales);

         if(mode_cnt[t] > 0)
            m_bars[t].mode_align = mode_sum[t] / (double)mode_cnt[t];

         bool any_valid = false;
         for(int ch = 0; ch < MTF_BB_NUM_CHANNELS; ch++)
           {
            for(int s = 0; s < m_num_scales; s++)
              {
               double v0 = l0[(ch * m_num_scales + s) * n + t];
               pyr[0][s] = v0;
               row_in[s] = v0;
              }

            int cur_len = m_num_scales;
            for(int ly = 1; ly < num_layers; ly++)
              {
               ConvolveRowTriad(row_in, cur_len, row_out);
               int next_len = cur_len - 2;
               for(int j = 0; j < next_len; j++)
                 {
                  pyr[ly][j] = row_out[j];
                  row_in[j]  = row_out[j];
                 }
               cur_len = next_len;
              }

            double cont_sum = 0.0;
            int    cont_cnt = 0;
            for(int ly = 1; ly < num_layers; ly++)
              {
               int ly_len = m_num_scales - 2 * ly;
               for(int j = 0; j < ly_len; j++)
                 {
                  if(MtfIsValid(pyr[ly][j]))
                    {
                     cont_sum += pyr[ly][j];
                     cont_cnt++;
                    }
                 }
              }

            if(cont_cnt > 0)
              {
               m_bars[t].continuum[ch] = cont_sum / (double)cont_cnt;
               any_valid = true;
              }

            double v_fast  = pyr[1][0];
            double v_macro = pyr[1][m_num_scales - 3];
            m_bars[t].root[ch]  = pyr[num_layers - 1][0];
            m_bars[t].fast[ch]  = v_fast;
            m_bars[t].meso[ch]  = pyr[mid_ly][mid_len / 2];
            m_bars[t].macro[ch] = v_macro;
            if(MtfIsValid(v_fast) && MtfIsValid(v_macro))
               m_bars[t].shear[ch] = v_fast - v_macro;

            double eff_macro = EMPTY_VALUE;
            for(int j = m_num_scales - 3; j >= 0; j--)
              {
               if(MtfIsValid(pyr[1][j]))
                 {
                  eff_macro = pyr[1][j];
                  break;
                 }
              }
            m_bars[t].effective_macro[ch] = eff_macro;
            if(MtfIsValid(v_fast) && MtfIsValid(eff_macro))
               m_bars[t].effective_shear[ch] = v_fast - eff_macro;
           }
         m_bars[t].valid = any_valid;
        }
      return true;
     }
  };

#endif // __MTF_AI_TRADE_MTF_BB_FIELD_MQH__
//+------------------------------------------------------------------+
