//+------------------------------------------------------------------+
//|                                            ScaleFreeContext.mqh  |
//|   CS-08..CS-14 Causal Scale-Free Cliff Density, Opposing Wall &  |
//|   Ultra-Macro 1D Chop (sf_macro_chop_z)                          |
//|   Reference Truth: 186/194/196/run.py                            |
//+------------------------------------------------------------------+
#ifndef __MTF_AI_TRADE_SCALE_FREE_CONTEXT_MQH__
#define __MTF_AI_TRADE_SCALE_FREE_CONTEXT_MQH__

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>
#include <MTF_AI_Trade/Features/LogAtrAndHarRv.mqh>

#define MTF_CLIFF_1H_COUNT    8
#define MTF_CLIFF_4H_COUNT    5
#define MTF_WALL_1H_COUNT     8
#define MTF_MACRO_CHOP_COUNT  4

const int MTF_CLIFF_1H_SCALES[MTF_CLIFF_1H_COUNT]     = {55, 89, 144, 233, 377, 610, 987, 1597};
const int MTF_CLIFF_4H_SCALES[MTF_CLIFF_4H_COUNT]     = {21, 34, 55, 89, 144};
const int MTF_WALL_1H_SCALES[MTF_WALL_1H_COUNT]       = {55, 89, 144, 233, 377, 610, 987, 1597};
const int MTF_MACRO_CHOP_SCALES[MTF_MACRO_CHOP_COUNT] = {34, 55, 89, 144};

//+------------------------------------------------------------------+
//| Exact causal rolling SMA on log array (re-synced every 512 bars) |
//+------------------------------------------------------------------+
void CalcScaleFreeSmaSeries(const double &lc[], const int win, double &out_sma[])
  {
   int n = ArraySize(lc);
   ArrayResize(out_sma, n);
   ArraySetAsSeries(out_sma, false);
   for(int i = 0; i < n; i++)
      out_sma[i] = EMPTY_VALUE;

   if(win <= 0 || n < win)
      return;

   int    bad_cnt   = 0;
   double roll_sum  = 0.0;
   bool   has_state = false;
   int    since     = 0;

   for(int j = 0; j < win; j++)
     {
      if(!MtfIsValid(lc[j]))
         bad_cnt++;
      else
         roll_sum += lc[j];
     }
   if(bad_cnt == 0)
     {
      out_sma[win - 1] = roll_sum / (double)win;
      has_state = true;
     }

   for(int t = win; t < n; t++)
     {
      if(!MtfIsValid(lc[t - win]))
         bad_cnt--;
      if(!MtfIsValid(lc[t]))
         bad_cnt++;
      if(bad_cnt > 0)
        {
         has_state = false;
         continue;
        }
      if(!has_state || since >= 512)
        {
         double acc = 0.0;
         for(int k = t - win + 1; k <= t; k++)
            acc += lc[k];
         roll_sum  = acc;
         has_state = true;
         since     = 0;
        }
      else
        {
         roll_sum += lc[t] - lc[t - win];
         since++;
        }
      out_sma[t] = roll_sum / (double)win;
     }
  }

//+------------------------------------------------------------------+
//| Online Welford z-score matching 192/run.py:_expanding_causal_z   |
//| Returns 0.0 during warmup (< min_samples) or non-finite inputs.  |
//+------------------------------------------------------------------+
void ComputeExpandingCausalZ(const double &arr[],
                             const int min_samples,
                             const double clip_abs,
                             double &out_z[])
  {
   int n = ArraySize(arr);
   ArrayResize(out_z, n);
   ArraySetAsSeries(out_z, false);
   for(int i = 0; i < n; i++)
      out_z[i] = 0.0;

   int    cnt  = 0;
   double mean = 0.0;
   double m2   = 0.0;
   for(int i = 0; i < n; i++)
     {
      double v = arr[i];
      if(!MtfIsValid(v))
         continue;
      cnt++;
      double d1 = v - mean;
      mean += d1 / (double)cnt;
      double d2 = v - mean;
      m2 += d1 * d2;
      if(cnt >= min_samples)
        {
         double sd = (m2 > 1e-24) ? MathSqrt(m2 / (double)cnt) : 1.0;
         out_z[i]  = MtfClip((v - mean) / MathMax(sd, 1e-12), -clip_abs, clip_abs);
        }
     }
  }

//+------------------------------------------------------------------+
//| Multi-scale trailing-edge SMA cliff density (186/run.py)         |
//+------------------------------------------------------------------+
void ComputeMultiscaleCliffDensity(const double &lc[],
                                   const double &atr20[],
                                   const int &scales[],
                                   const double cliff_thresh_atr,
                                   double &out_density[],
                                   double &out_max_mag[])
  {
   int n = ArraySize(lc);
   int m = ArraySize(scales);
   ArrayResize(out_density, n);
   ArrayResize(out_max_mag, n);
   ArraySetAsSeries(out_density, false);
   ArraySetAsSeries(out_max_mag, false);

   for(int i = 0; i < n; i++)
     {
      out_density[i] = EMPTY_VALUE;
      out_max_mag[i] = EMPTY_VALUE;
     }
   if(n <= 0 || m <= 0 || ArraySize(atr20) < n)
      return;

   int    cnt[];
   int    hits[];
   double mx[];
   ArrayResize(cnt, n);
   ArrayResize(hits, n);
   ArrayResize(mx, n);
   ArrayInitialize(cnt, 0);
   ArrayInitialize(hits, 0);
   for(int i = 0; i < n; i++)
      mx[i] = -1.0;

   for(int j = 0; j < m; j++)
     {
      int sc = scales[j];
      int w  = MathMax(4, (int)MathRound(0.05 * (double)sc));
      int t_min = (sc - 1) + w;
      if(t_min >= n)
         continue;
      double sqrt_w = MathSqrt((double)w);
      for(int idx = t_min; idx < n; idx++)
        {
         if(!MtfIsValid(atr20[idx]))
            continue;
         int t_drop = idx - (sc - 1);
         if(!MtfIsValid(lc[t_drop]) || !MtfIsValid(lc[t_drop - w]) || !MtfIsValid(lc[t_drop + w]))
            continue;
         double pre   = MathAbs(lc[t_drop] - lc[t_drop - w]);
         double post  = MathAbs(lc[t_drop + w] - lc[t_drop]);
         double denom = sqrt_w * MathMax(atr20[idx], MTF_EPS);
         double val   = MathMax(pre, post) / denom;
         cnt[idx]++;
         if(val >= cliff_thresh_atr)
            hits[idx]++;
         if(val > mx[idx])
            mx[idx] = val;
        }
     }

   for(int i = 0; i < n; i++)
     {
      if(cnt[i] > 0)
        {
         out_density[i] = (double)hits[i] / (double)cnt[i];
         out_max_mag[i] = mx[i];
        }
     }
  }

//+------------------------------------------------------------------+
//| Scale-free opposing macro SMA wall density on 1H (194/run.py)    |
//+------------------------------------------------------------------+
void ComputeScaleFreeOpposingWall(const double &lc_1h[],
                                  const double &atr20_1h[],
                                  double &out_opp_long[],
                                  double &out_opp_short[],
                                  const double max_dist_atr = 2.5,
                                  const int slope_lag = 6)
  {
   int n = ArraySize(lc_1h);
   ArrayResize(out_opp_long, n);
   ArrayResize(out_opp_short, n);
   ArraySetAsSeries(out_opp_long, false);
   ArraySetAsSeries(out_opp_short, false);

   for(int i = 0; i < n; i++)
     {
      out_opp_long[i]  = EMPTY_VALUE;
      out_opp_short[i] = EMPTY_VALUE;
     }
   if(n <= 0 || ArraySize(atr20_1h) < n)
      return;

   int cnt[], h_lg[], h_sh[];
   ArrayResize(cnt, n);
   ArrayResize(h_lg, n);
   ArrayResize(h_sh, n);
   ArrayInitialize(cnt, 0);
   ArrayInitialize(h_lg, 0);
   ArrayInitialize(h_sh, 0);

   double sma[];
   for(int j = 0; j < MTF_WALL_1H_COUNT; j++)
     {
      int k = MTF_WALL_1H_SCALES[j];
      if(n < k + slope_lag)
         continue;
      CalcScaleFreeSmaSeries(lc_1h, k, sma);
      for(int t = slope_lag; t < n; t++)
        {
         if(!MtfIsValid(atr20_1h[t]) || atr20_1h[t] <= 0.0 ||
            !MtfIsValid(lc_1h[t]) || !MtfIsValid(sma[t]) || !MtfIsValid(sma[t - slope_lag]))
            continue;
         double a_safe = MathMax(atr20_1h[t], MTF_EPS);
         double dist   = (sma[t] - lc_1h[t]) / a_safe;
         double slp    = (sma[t] - sma[t - slope_lag]) / a_safe;
         cnt[t]++;
         if(dist >= 0.0 && dist <= max_dist_atr && slp < 0.0)
            h_lg[t]++;
         if(dist <= 0.0 && dist >= -max_dist_atr && slp > 0.0)
            h_sh[t]++;
        }
     }

   for(int t = 0; t < n; t++)
     {
      if(cnt[t] > 0)
        {
         out_opp_long[t]  = (double)h_lg[t] / (double)cnt[t];
         out_opp_short[t] = (double)h_sh[t] / (double)cnt[t];
        }
     }
  }

//+------------------------------------------------------------------+
//| Ultra-macro 1D box/whipsaw sf_macro_chop_z (196/run.py, K-141)   |
//+------------------------------------------------------------------+
void ComputeScaleFreeMacroChop1D(const MqlRates &rates_1d[],
                                 const double &slp_cont_1d[],
                                 double &out_ker[],
                                 double &out_box[],
                                 double &out_flip[],
                                 double &out_chop_z[],
                                 const int min_z_samples = 60)
  {
   int n = ArraySize(rates_1d);
   ArrayResize(out_ker, n);
   ArrayResize(out_box, n);
   ArrayResize(out_flip, n);
   ArrayResize(out_chop_z, n);
   ArraySetAsSeries(out_ker, false);
   ArraySetAsSeries(out_box, false);
   ArraySetAsSeries(out_flip, false);
   ArraySetAsSeries(out_chop_z, false);

   for(int i = 0; i < n; i++)
     {
      out_ker[i]    = EMPTY_VALUE;
      out_box[i]    = EMPTY_VALUE;
      out_flip[i]   = EMPTY_VALUE;
      out_chop_z[i] = 0.0;
     }
   if(n <= 1 || ArraySize(slp_cont_1d) < n)
      return;

   double lc[], lh[], ll[], abs_dlc[], flipped[];
   ArrayResize(lc, n);
   ArrayResize(lh, n);
   ArrayResize(ll, n);
   ArrayResize(abs_dlc, n);
   ArrayResize(flipped, n);
   for(int i = 0; i < n; i++)
     {
      lc[i]      = MtfSafeLog(rates_1d[i].close);
      lh[i]      = MtfSafeLog(rates_1d[i].high);
      ll[i]      = MtfSafeLog(rates_1d[i].low);
      abs_dlc[i] = (i >= 1 && MtfIsValid(lc[i]) && MtfIsValid(lc[i - 1])) ? MathAbs(lc[i] - lc[i - 1]) : EMPTY_VALUE;
      flipped[i] = (i >= 1 && MtfIsValid(slp_cont_1d[i]) && MtfIsValid(slp_cont_1d[i - 1]))
                   ? ((slp_cont_1d[i] * slp_cont_1d[i - 1] < 0.0) ? 1.0 : 0.0)
                   : EMPTY_VALUE;
     }

   double ker_sum[], box_sum[], flp_sum[];
   int    ker_cnt[], box_cnt[], flp_cnt[];
   ArrayResize(ker_sum, n); ArrayInitialize(ker_sum, 0.0);
   ArrayResize(box_sum, n); ArrayInitialize(box_sum, 0.0);
   ArrayResize(flp_sum, n); ArrayInitialize(flp_sum, 0.0);
   ArrayResize(ker_cnt, n); ArrayInitialize(ker_cnt, 0);
   ArrayResize(box_cnt, n); ArrayInitialize(box_cnt, 0);
   ArrayResize(flp_cnt, n); ArrayInitialize(flp_cnt, 0);

   for(int s_idx = 0; s_idx < MTF_MACRO_CHOP_COUNT; s_idx++)
     {
      int L     = MTF_MACRO_CHOP_SCALES[s_idx];
      int min_f = MathMax(10, L / 2);

      for(int t = 0; t < n; t++)
        {
         // KER & Box require full L bars [t - L + 1 .. t] and t >= L for diff(L)
         if(t >= L && MtfIsValid(lc[t]) && MtfIsValid(lc[t - L]))
           {
            double den_k = 0.0;
            bool   ok_k  = true;
            for(int j = t - L + 1; j <= t; j++)
              {
               if(!MtfIsValid(abs_dlc[j])) { ok_k = false; break; }
               den_k += abs_dlc[j];
              }
            if(ok_k)
              {
               ker_sum[t] += MathAbs(lc[t] - lc[t - L]) / MathMax(den_k, 1e-12);
               ker_cnt[t]++;
              }
           }

         if(t >= L - 1 && MtfIsValid(lc[t]))
           {
            double hi_l = -1e100, lo_l = 1e100;
            bool   ok_b = true;
            for(int j = t - L + 1; j <= t; j++)
              {
               if(!MtfIsValid(lh[j]) || !MtfIsValid(ll[j])) { ok_b = false; break; }
               if(lh[j] > hi_l) hi_l = lh[j];
               if(ll[j] < lo_l) lo_l = ll[j];
              }
            if(ok_b)
              {
               double span_l = MathMax(hi_l - lo_l, 1e-12);
               double u_pos  = MtfClip((lc[t] - lo_l) / span_l, 0.0, 1.0);
               box_sum[t] += 1.0 - MathAbs(2.0 * u_pos - 1.0);
               box_cnt[t]++;
              }
           }

         // Flip rate rolling mean over L bars with min_periods = max(10, L//2)
         int w_start = MathMax(0, t - L + 1);
         double fs = 0.0;
         int    fc = 0;
         for(int j = w_start; j <= t; j++)
           {
            if(MtfIsValid(flipped[j]))
              {
               fs += flipped[j];
               fc++;
              }
           }
         if(fc >= min_f)
           {
            flp_sum[t] += fs / (double)fc;
            flp_cnt[t]++;
           }
        }
     }

   for(int t = 0; t < n; t++)
     {
      if(ker_cnt[t] > 0) out_ker[t]  = ker_sum[t] / (double)ker_cnt[t];
      if(box_cnt[t] > 0) out_box[t]  = box_sum[t] / (double)box_cnt[t];
      if(flp_cnt[t] > 0) out_flip[t] = flp_sum[t] / (double)flp_cnt[t];
     }

   double z_ker[], z_box[], z_flp[];
   ComputeExpandingCausalZ(out_ker,  min_z_samples, 3.0, z_ker);
   ComputeExpandingCausalZ(out_box,  min_z_samples, 3.0, z_box);
   ComputeExpandingCausalZ(out_flip, min_z_samples, 3.0, z_flp);

   double sqrt3 = MathSqrt(3.0);
   for(int t = 0; t < n; t++)
     {
      if(MtfIsValid(out_ker[t]) && MtfIsValid(out_box[t]) && MtfIsValid(out_flip[t]))
         out_chop_z[t] = MtfClip((z_flp[t] + z_box[t] - z_ker[t]) / sqrt3, -3.0, 3.0);
      else
         out_chop_z[t] = 0.0;
     }
  }

//+------------------------------------------------------------------+
//| Closed-1D parent tide alignment check (cs14: tide_cond="slp")    |
//+------------------------------------------------------------------+
bool IsWith1DParentTide(const double d1_slp_cont, const int dir)
  {
   return ((dir == 1 || dir == -1) && MtfIsValid(d1_slp_cont) && ((double)dir * d1_slp_cont > 0.0));
  }

#endif // __MTF_AI_TRADE_SCALE_FREE_CONTEXT_MQH__
//+------------------------------------------------------------------+
