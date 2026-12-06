//+------------------------------------------------------------------+
//|                                               LogAtrAndHarRv.mqh |
//|         K-120 Log-Space ATR(20), HAR-RV 5 Features & Safe Boxes  |
//+------------------------------------------------------------------+
#ifndef __MTF_AI_TRADE_LOG_ATR_AND_HAR_RV_MQH__
#define __MTF_AI_TRADE_LOG_ATR_AND_HAR_RV_MQH__

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>

struct SHarRvFeatures
  {
   double rv_1;
   double rv_5;
   double rv_21;
   double parkinson_5;
   double atr_log_14;
   bool   valid;
  };

struct SSafeRangeBox
  {
   double mid_price;
   double upper_price;
   double lower_price;
   double half_width_log;
   bool   valid;
  };

void ResetHarRvFeatures(SHarRvFeatures &out)
  {
   out.rv_1        = EMPTY_VALUE;
   out.rv_5        = EMPTY_VALUE;
   out.rv_21       = EMPTY_VALUE;
   out.parkinson_5 = EMPTY_VALUE;
   out.atr_log_14  = EMPTY_VALUE;
   out.valid       = false;
  }

void ResetSafeRangeBox(SSafeRangeBox &out)
  {
   out.mid_price      = EMPTY_VALUE;
   out.upper_price    = EMPTY_VALUE;
   out.lower_price    = EMPTY_VALUE;
   out.half_width_log = EMPTY_VALUE;
   out.valid          = false;
  }

//+------------------------------------------------------------------+
//| Log True Range at chronological index idx                        |
//| allow_idx0_hl=true matches src/mtf_bb_field.py:calc_log_atr      |
//| allow_idx0_hl=false matches 175-cs05/run.py:build_har_rv_matrix  |
//+------------------------------------------------------------------+
double CalcLogTrueRange(const MqlRates &rates[],
                        const int idx,
                        const bool allow_idx0_hl = true)
  {
   int n = ArraySize(rates);
   if(idx < 0 || idx >= n)
      return EMPTY_VALUE;

   double lh = MtfSafeLog(rates[idx].high);
   double ll = MtfSafeLog(rates[idx].low);
   if(!MtfIsValid(lh) || !MtfIsValid(ll))
      return EMPTY_VALUE;

   if(idx == 0)
      return (allow_idx0_hl ? (lh - ll) : EMPTY_VALUE);

   double pc = MtfSafeLog(rates[idx - 1].close);
   if(!MtfIsValid(pc))
      return EMPTY_VALUE;

   return MathMax(lh - ll, MathMax(MathAbs(lh - pc), MathAbs(ll - pc)));
  }

//+------------------------------------------------------------------+
//| Simple moving average of log-TR over `period` bars at idx        |
//+------------------------------------------------------------------+
double CalcLogAtr(const MqlRates &rates[], const int idx, const int period = 20)
  {
   int n = ArraySize(rates);
   if(period <= 0 || idx < period - 1 || idx >= n)
      return EMPTY_VALUE;

   double sum_tr = 0.0;
   for(int j = idx - period + 1; j <= idx; j++)
     {
      double tr = CalcLogTrueRange(rates, j, true);
      if(!MtfIsValid(tr))
         return EMPTY_VALUE;
      sum_tr += tr;
     }
   return sum_tr / (double)period;
  }

//+------------------------------------------------------------------+
//| Series calculation matching pandas rolling(period).mean()        |
//+------------------------------------------------------------------+
void CalcLogAtrSeries(const MqlRates &rates[], const int period, double &out_atr[])
  {
   int n = ArraySize(rates);
   ArrayResize(out_atr, n);
   ArraySetAsSeries(out_atr, false);
   if(n <= 0 || period <= 0)
      return;

   double tr[];
   ArrayResize(tr, n);
   for(int i = 0; i < n; i++)
     {
      tr[i] = CalcLogTrueRange(rates, i, true);
      out_atr[i] = EMPTY_VALUE;
     }

   for(int i = period - 1; i < n; i++)
     {
      double s = 0.0;
      bool ok = true;
      for(int j = i - period + 1; j <= i; j++)
        {
         if(!MtfIsValid(tr[j]))
           {
            ok = false;
            break;
           }
         s += tr[j];
        }
      if(ok)
         out_atr[i] = s / (double)period;
     }
  }

//+------------------------------------------------------------------+
//| Single-bar HAR-RV 5 features matching 175-cs05/run.py            |
//+------------------------------------------------------------------+
void CalcHarRvFeatures(const MqlRates &rates[], const int idx, SHarRvFeatures &out)
  {
   ResetHarRvFeatures(out);
   int n = ArraySize(rates);
   if(idx < 0 || idx >= n)
      return;

   // rv_1 (requires idx >= 1)
   if(idx >= 1)
     {
      double lc_cur = MtfSafeLog(rates[idx].close);
      double lc_prv = MtfSafeLog(rates[idx - 1].close);
      if(MtfIsValid(lc_cur) && MtfIsValid(lc_prv))
         out.rv_1 = MathAbs(lc_cur - lc_prv);
     }

   // rv_5 (requires 5 consecutive valid returns: idx >= 5)
   if(idx >= 5)
     {
      double sum_sq5 = 0.0;
      bool ok5 = true;
      for(int i = idx - 4; i <= idx; i++)
        {
         double c1 = MtfSafeLog(rates[i].close);
         double c0 = MtfSafeLog(rates[i - 1].close);
         if(!MtfIsValid(c1) || !MtfIsValid(c0))
           {
            ok5 = false;
            break;
           }
         double r = c1 - c0;
         sum_sq5 += r * r;
        }
      if(ok5)
         out.rv_5 = MathSqrt(sum_sq5 / 5.0);
     }

   // rv_21 (requires 21 consecutive valid returns: idx >= 21)
   if(idx >= 21)
     {
      double sum_sq21 = 0.0;
      bool ok21 = true;
      for(int i = idx - 20; i <= idx; i++)
        {
         double c1 = MtfSafeLog(rates[i].close);
         double c0 = MtfSafeLog(rates[i - 1].close);
         if(!MtfIsValid(c1) || !MtfIsValid(c0))
           {
            ok21 = false;
            break;
           }
         double r = c1 - c0;
         sum_sq21 += r * r;
        }
      if(ok21)
         out.rv_21 = MathSqrt(sum_sq21 / 21.0);
     }

   // parkinson_5 (requires idx >= 4)
   if(idx >= 4)
     {
      double denom_pk = 4.0 * MathLog(2.0);
      double sum_pk = 0.0;
      bool ok_pk = true;
      for(int i = idx - 4; i <= idx; i++)
        {
         double lh = MtfSafeLog(rates[i].high);
         double ll = MtfSafeLog(rates[i].low);
         if(!MtfIsValid(lh) || !MtfIsValid(ll))
           {
            ok_pk = false;
            break;
           }
         double span = lh - ll;
         sum_pk += (span * span) / denom_pk;
        }
      if(ok_pk)
         out.parkinson_5 = MathSqrt(sum_pk / 5.0);
     }

   // atr_log_14 (build_har_rv_matrix leaves tr_log[0]=NaN, so valid at idx >= 14)
   if(idx >= 14)
     {
      double sum_tr14 = 0.0;
      bool ok_tr = true;
      for(int i = idx - 13; i <= idx; i++)
        {
         double tr = CalcLogTrueRange(rates, i, false);
         if(!MtfIsValid(tr))
           {
            ok_tr = false;
            break;
           }
         sum_tr14 += tr;
        }
      if(ok_tr)
         out.atr_log_14 = sum_tr14 / 14.0;
     }

   out.valid = (MtfIsValid(out.rv_1) && MtfIsValid(out.rv_5) && MtfIsValid(out.rv_21) &&
                MtfIsValid(out.parkinson_5) && MtfIsValid(out.atr_log_14));
  }

//+------------------------------------------------------------------+
//| Vectorized HAR-RV series calculation                             |
//+------------------------------------------------------------------+
void CalcHarRvSeries(const MqlRates &rates[],
                     double &out_rv1[],
                     double &out_rv5[],
                     double &out_rv21[],
                     double &out_park5[],
                     double &out_atr14[])
  {
   int n = ArraySize(rates);
   ArrayResize(out_rv1, n);
   ArrayResize(out_rv5, n);
   ArrayResize(out_rv21, n);
   ArrayResize(out_park5, n);
   ArrayResize(out_atr14, n);
   ArraySetAsSeries(out_rv1, false);
   ArraySetAsSeries(out_rv5, false);
   ArraySetAsSeries(out_rv21, false);
   ArraySetAsSeries(out_park5, false);
   ArraySetAsSeries(out_atr14, false);
   if(n <= 0)
      return;

   double sq_ret[];
   double pk_term[];
   double tr_har[];
   ArrayResize(sq_ret, n);
   ArrayResize(pk_term, n);
   ArrayResize(tr_har, n);

   double denom_pk = 4.0 * MathLog(2.0);
   double prev_lc = EMPTY_VALUE;

   for(int i = 0; i < n; i++)
     {
      out_rv1[i]   = EMPTY_VALUE;
      out_rv5[i]   = EMPTY_VALUE;
      out_rv21[i]  = EMPTY_VALUE;
      out_park5[i] = EMPTY_VALUE;
      out_atr14[i] = EMPTY_VALUE;
      sq_ret[i]    = EMPTY_VALUE;
      pk_term[i]   = EMPTY_VALUE;
      tr_har[i]    = EMPTY_VALUE;

      double lh = MtfSafeLog(rates[i].high);
      double ll = MtfSafeLog(rates[i].low);
      double lc = MtfSafeLog(rates[i].close);

      if(MtfIsValid(lh) && MtfIsValid(ll))
        {
         double span = lh - ll;
         pk_term[i] = (span * span) / denom_pk;
        }

      if(i >= 1 && MtfIsValid(lc) && MtfIsValid(prev_lc))
        {
         double r = lc - prev_lc;
         out_rv1[i] = MathSqrt(r * r);
         sq_ret[i]  = r * r;
        }

      if(i >= 1 && MtfIsValid(lh) && MtfIsValid(ll) && MtfIsValid(prev_lc))
         tr_har[i] = MathMax(lh - ll, MathMax(MathAbs(lh - prev_lc), MathAbs(ll - prev_lc)));

      prev_lc = lc;
     }

   for(int i = 4; i < n; i++)
     {
      double s_pk = 0.0;
      bool ok_pk = true;
      for(int j = i - 4; j <= i; j++)
        {
         if(!MtfIsValid(pk_term[j])) { ok_pk = false; break; }
         s_pk += pk_term[j];
        }
      if(ok_pk)
         out_park5[i] = MathSqrt(s_pk / 5.0);
     }

   for(int i = 5; i < n; i++)
     {
      double s5 = 0.0;
      bool ok5 = true;
      for(int j = i - 4; j <= i; j++)
        {
         if(!MtfIsValid(sq_ret[j])) { ok5 = false; break; }
         s5 += sq_ret[j];
        }
      if(ok5)
         out_rv5[i] = MathSqrt(s5 / 5.0);
     }

   for(int i = 14; i < n; i++)
     {
      double s14 = 0.0;
      bool ok14 = true;
      for(int j = i - 13; j <= i; j++)
        {
         if(!MtfIsValid(tr_har[j])) { ok14 = false; break; }
         s14 += tr_har[j];
        }
      if(ok14)
         out_atr14[i] = s14 / 14.0;
     }

   for(int i = 21; i < n; i++)
     {
      double s21 = 0.0;
      bool ok21 = true;
      for(int j = i - 20; j <= i; j++)
        {
         if(!MtfIsValid(sq_ret[j])) { ok21 = false; break; }
         s21 += sq_ret[j];
        }
      if(ok21)
         out_rv21[i] = MathSqrt(s21 / 21.0);
     }
  }

//+------------------------------------------------------------------+
//| Conformal safe range box around anchor close price               |
//| Uses predicted_scale_log if valid (>0), else fallback atr_log    |
//+------------------------------------------------------------------+
void CalcSafeRangeBox(const double close_px,
                      const double atr_log,
                      const double q_mult,
                      const double predicted_scale_log,
                      SSafeRangeBox &out)
  {
   ResetSafeRangeBox(out);
   double lc = MtfSafeLog(close_px);
   if(!MtfIsValid(lc) || q_mult <= 0.0)
      return;

   double scale = EMPTY_VALUE;
   if(MtfIsValid(predicted_scale_log) && predicted_scale_log > 0.0)
      scale = predicted_scale_log;
   else if(MtfIsValid(atr_log) && atr_log > 0.0)
      scale = atr_log;
   else
      return;

   double hw = scale * q_mult;
   double up = MtfSafeExp(lc + hw);
   double lo = MtfSafeExp(lc - hw);
   if(!MtfIsValid(up) || !MtfIsValid(lo))
      return;

   out.mid_price      = close_px;
   out.upper_price    = up;
   out.lower_price    = lo;
   out.half_width_log = hw;
   out.valid          = true;
  }

#endif // __MTF_AI_TRADE_LOG_ATR_AND_HAR_RV_MQH__
//+------------------------------------------------------------------+
