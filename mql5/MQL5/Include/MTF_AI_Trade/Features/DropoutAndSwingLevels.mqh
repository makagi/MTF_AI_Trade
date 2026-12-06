//+------------------------------------------------------------------+
//|                                       DropoutAndSwingLevels.mqh |
//|     4H N55 L_swing / L_sma, N21 L_dropout & 1H h1_vol_z Brake    |
//+------------------------------------------------------------------+
#ifndef __MTF_AI_TRADE_DROPOUT_AND_SWING_LEVELS_MQH__
#define __MTF_AI_TRADE_DROPOUT_AND_SWING_LEVELS_MQH__

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>
#include <MTF_AI_Trade/Features/LogAtrAndHarRv.mqh>

struct SReversalLevels4H
  {
   datetime time;
   double   lc;
   double   atr20;
   double   sma55;
   double   pers_sma_chg_norm;
   double   l_swing_up;
   double   l_swing_dn;
   double   n55_l_dropout;
   double   n55_d_dropout;
   double   n21_l_dropout;
   double   n21_d_dropout;
   bool     cand_long_swing;
   bool     cand_short_swing;
   bool     cand_long_sma;
   bool     cand_short_sma;
   int      cand_dir;
   double   active_l_swing;
   bool     valid;
  };

void ResetReversalLevels4H(SReversalLevels4H &out)
  {
   out.time              = 0;
   out.lc                = EMPTY_VALUE;
   out.atr20             = EMPTY_VALUE;
   out.sma55             = EMPTY_VALUE;
   out.pers_sma_chg_norm = EMPTY_VALUE;
   out.l_swing_up        = EMPTY_VALUE;
   out.l_swing_dn        = EMPTY_VALUE;
   out.n55_l_dropout     = EMPTY_VALUE;
   out.n55_d_dropout     = EMPTY_VALUE;
   out.n21_l_dropout     = EMPTY_VALUE;
   out.n21_d_dropout     = EMPTY_VALUE;
   out.cand_long_swing   = false;
   out.cand_short_swing  = false;
   out.cand_long_sma     = false;
   out.cand_short_sma    = false;
   out.cand_dir          = 0;
   out.active_l_swing    = EMPTY_VALUE;
   out.valid             = false;
  }

//+------------------------------------------------------------------+
//| Exact causal dropout level matching 175-cs05/run.py              |
//| For t >= window - 1: l_drop[t] = lc[t - window + 1]              |
//+------------------------------------------------------------------+
void ComputeDropoutLevelSeries(const double &lc[],
                               const int window,
                               double &l_drop[],
                               double &d_drop[])
  {
   int n = ArraySize(lc);
   ArrayResize(l_drop, n);
   ArrayResize(d_drop, n);
   ArraySetAsSeries(l_drop, false);
   ArraySetAsSeries(d_drop, false);

   for(int i = 0; i < n; i++)
     {
      l_drop[i] = EMPTY_VALUE;
      d_drop[i] = EMPTY_VALUE;
     }

   if(window < 2 || n < window)
      return;

   for(int t = window - 1; t < n; t++)
     {
      double prev = lc[t - window + 1];
      double cur  = lc[t];
      if(MtfIsValid(prev) && MtfIsValid(cur))
        {
         l_drop[t] = prev;
         d_drop[t] = cur - prev;
        }
     }
  }

//+------------------------------------------------------------------+
//| O(N) safe rolling SMA on log-price array with periodic resync    |
//+------------------------------------------------------------------+
void CalcLogSmaSeries(const double &lc[], const int window, double &out_sma[])
  {
   int n = ArraySize(lc);
   ArrayResize(out_sma, n);
   ArraySetAsSeries(out_sma, false);
   for(int i = 0; i < n; i++)
      out_sma[i] = EMPTY_VALUE;

   if(window <= 0 || n < window)
      return;

   int    bad_cnt    = 0;
   double roll_sum   = 0.0;
   bool   has_state  = false;
   int    since_sync = 0;

   for(int j = 0; j < window; j++)
     {
      if(!MtfIsValid(lc[j]))
         bad_cnt++;
      else
         roll_sum += lc[j];
     }
   if(bad_cnt == 0)
     {
      out_sma[window - 1] = roll_sum / (double)window;
      has_state = true;
     }

   for(int t = window; t < n; t++)
     {
      if(!MtfIsValid(lc[t - window]))
         bad_cnt--;
      if(!MtfIsValid(lc[t]))
         bad_cnt++;

      if(bad_cnt > 0)
        {
         has_state = false;
         continue;
        }

      if(!has_state || since_sync >= 512)
        {
         double s = 0.0;
         for(int j = t - window + 1; j <= t; j++)
            s += lc[j];
         roll_sum   = s;
         has_state  = true;
         since_sync = 0;
        }
      else
        {
         roll_sum += lc[t] - lc[t - window];
         since_sync++;
        }
      out_sma[t] = roll_sum / (double)window;
     }
  }

//+------------------------------------------------------------------+
//| 4H N55 L_swing, N55 L_sma, N55/N21 L_dropout & reversal flags    |
//+------------------------------------------------------------------+
void Compute4HLevelsSeries(const MqlRates &rates_4h[],
                           SReversalLevels4H &out[],
                           const int n_sma = 55,
                           const int h_swing = 13,
                           const int n_drop_ref = 21,
                           const int atr_period = 20)
  {
   int n = ArraySize(rates_4h);
   ArrayResize(out, n);
   ArraySetAsSeries(out, false);
   if(n <= 0)
      return;

   double lc[], lh[], ll[];
   ArrayResize(lc, n);
   ArrayResize(lh, n);
   ArrayResize(ll, n);
   for(int i = 0; i < n; i++)
     {
      ResetReversalLevels4H(out[i]);
      out[i].time = rates_4h[i].time;
      lc[i] = MtfSafeLog(rates_4h[i].close);
      lh[i] = MtfSafeLog(rates_4h[i].high);
      ll[i] = MtfSafeLog(rates_4h[i].low);
      out[i].lc = lc[i];
     }

   double atr20[];
   CalcLogAtrSeries(rates_4h, atr_period, atr20);

   double drop55[], dist55[], drop21[], dist21[];
   ComputeDropoutLevelSeries(lc, n_sma, drop55, dist55);
   ComputeDropoutLevelSeries(lc, n_drop_ref, drop21, dist21);

   double sma_arr[];
   CalcLogSmaSeries(lc, n_sma, sma_arr);

   for(int t = 0; t < n; t++)
     {
      out[t].atr20         = atr20[t];
      out[t].sma55         = sma_arr[t];
      out[t].n55_l_dropout = drop55[t];
      out[t].n55_d_dropout = dist55[t];
      out[t].n21_l_dropout = drop21[t];
      out[t].n21_d_dropout = dist21[t];

      if(h_swing > 0 && t >= h_swing - 1)
        {
         double max_h = -1e100;
         double min_l =  1e100;
         bool ok_hl = true;
         for(int j = t - h_swing + 1; j <= t; j++)
           {
            if(!MtfIsValid(lh[j]) || !MtfIsValid(ll[j])) { ok_hl = false; break; }
            if(lh[j] > max_h) max_h = lh[j];
            if(ll[j] < min_l) min_l = ll[j];
           }
         if(ok_hl)
           {
            out[t].l_swing_up = max_h;
            out[t].l_swing_dn = min_l;
           }
        }

      if(h_swing > 0 && t >= h_swing &&
         MtfIsValid(sma_arr[t]) && MtfIsValid(sma_arr[t - h_swing]) && MtfIsValid(atr20[t]))
        {
         double denom = (double)h_swing * atr20[t] + MTF_EPS;
         out[t].pers_sma_chg_norm = (sma_arr[t] - sma_arr[t - h_swing]) / denom;
        }

      if(MtfIsValid(out[t].pers_sma_chg_norm) && MtfIsValid(lc[t]) &&
         MtfIsValid(out[t].l_swing_up) && MtfIsValid(out[t].l_swing_dn) && MtfIsValid(out[t].sma55))
        {
         out[t].valid = true;
         double slope = out[t].pers_sma_chg_norm;
         out[t].cand_long_swing  = (slope < 0.0 && lc[t] < out[t].l_swing_up);
         out[t].cand_short_swing = (slope > 0.0 && lc[t] > out[t].l_swing_dn);
         out[t].cand_long_sma    = (slope < 0.0 && lc[t] < out[t].sma55);
         out[t].cand_short_sma   = (slope > 0.0 && lc[t] > out[t].sma55);

         if(out[t].cand_long_swing)
           {
            out[t].cand_dir       = 1;
            out[t].active_l_swing = out[t].l_swing_up;
           }
         else if(out[t].cand_short_swing)
           {
            out[t].cand_dir       = -1;
            out[t].active_l_swing = out[t].l_swing_dn;
           }
        }
     }
  }

//+------------------------------------------------------------------+
//| 1H h1_vol_z expanding-window log-ATR(20) z-score (K-124 / K-126) |
//| Uses Welford causal mean/population-std over lv=log(max(atr,1e-6)|
//+------------------------------------------------------------------+
void ComputeH1VolZSeries(const MqlRates &rates_1h[],
                         double &out_vol_z[],
                         const int atr_period = 20,
                         const int min_samples = 720,
                         const int fallback_min_samples = 48,
                         const double clip_abs = 3.0)
  {
   int n = ArraySize(rates_1h);
   ArrayResize(out_vol_z, n);
   ArraySetAsSeries(out_vol_z, false);
   for(int i = 0; i < n; i++)
      out_vol_z[i] = EMPTY_VALUE;

   if(n <= 0)
      return;

   double atr20[];
   CalcLogAtrSeries(rates_1h, atr_period, atr20);

   int total_valid = 0;
   for(int i = 0; i < n; i++)
     {
      if(MtfIsValid(atr20[i]))
         total_valid++;
     }

   int eff_min = (total_valid >= min_samples) ? min_samples : fallback_min_samples;
   if(eff_min < 2)
      eff_min = 2;

   int    count = 0;
   double mean  = 0.0;
   double m2    = 0.0;

   for(int i = 0; i < n; i++)
     {
      if(!MtfIsValid(atr20[i]))
         continue;

      double lv = MathLog(MathMax(atr20[i], 1e-6));
      count++;
      double delta = lv - mean;
      mean += delta / (double)count;
      double delta2 = lv - mean;
      m2 += delta * delta2;

      if(count >= eff_min)
        {
         double var = m2 / (double)count;
         double sd  = (var > 1e-24 ? MathSqrt(var) : 1.0);
         double z   = (lv - mean) / MathMax(sd, 1e-12);
         out_vol_z[i] = MtfClip(z, -clip_abs, clip_abs);
        }
     }
  }

bool IsKnifeBrakeActive(const double h1_vol_z, const double threshold = 0.50)
  {
   if(!MtfIsValid(h1_vol_z))
      return false;
   return (h1_vol_z > threshold);
  }

#endif // __MTF_AI_TRADE_DROPOUT_AND_SWING_LEVELS_MQH__
//+------------------------------------------------------------------+
