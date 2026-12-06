//+------------------------------------------------------------------+
//|                                                Micro1mTiming.mqh |
//|     K-124 1M Touch-Moment 14 Features & Declustering Tracker     |
//+------------------------------------------------------------------+
#ifndef __MTF_AI_TRADE_MICRO_1M_TIMING_MQH__
#define __MTF_AI_TRADE_MICRO_1M_TIMING_MQH__

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>
#include <MTF_AI_Trade/Execution/TrailRetraceState.mqh>

struct SMicro1mFeatures
  {
   double vel5;
   double vel13;
   double decel;
   double wick1;
   double wick3;
   double stoch13;
   double stoch34;
   double stoch_v13;
   double do_margin34;
   double do_margin89;
   double bb_width34;
   double bb_exp34;
   double pullback_log_mins;
   double pre_fill_impulse;
   bool   valid;
  };

void ResetMicro1mFeatures(SMicro1mFeatures &out)
  {
   out.vel5              = EMPTY_VALUE;
   out.vel13             = EMPTY_VALUE;
   out.decel             = EMPTY_VALUE;
   out.wick1             = EMPTY_VALUE;
   out.wick3             = EMPTY_VALUE;
   out.stoch13           = EMPTY_VALUE;
   out.stoch34           = EMPTY_VALUE;
   out.stoch_v13         = EMPTY_VALUE;
   out.do_margin34       = EMPTY_VALUE;
   out.do_margin89       = EMPTY_VALUE;
   out.bb_width34        = EMPTY_VALUE;
   out.bb_exp34          = EMPTY_VALUE;
   out.pullback_log_mins = EMPTY_VALUE;
   out.pre_fill_impulse  = EMPTY_VALUE;
   out.valid             = false;
  }

//+------------------------------------------------------------------+
//| Helper: 1M log-ATR(20) at index idx                              |
//+------------------------------------------------------------------+
double CalcM1LogAtr20(const MqlRates &rates_1m[], const int idx)
  {
   if(idx < 19 || idx >= ArraySize(rates_1m))
      return EMPTY_VALUE;
   double sum_tr = 0.0;
   for(int j = idx - 19; j <= idx; j++)
     {
      double lh = MtfSafeLog(rates_1m[j].high);
      double ll = MtfSafeLog(rates_1m[j].low);
      if(!MtfIsValid(lh) || !MtfIsValid(ll))
         return EMPTY_VALUE;
      double tr = lh - ll;
      if(j > 0)
        {
         double pc = MtfSafeLog(rates_1m[j - 1].close);
         if(!MtfIsValid(pc))
            return EMPTY_VALUE;
         tr = MathMax(tr, MathMax(MathAbs(lh - pc), MathAbs(ll - pc)));
        }
      sum_tr += tr;
     }
   return sum_tr / 20.0;
  }

//+------------------------------------------------------------------+
//| Helper: stochastic position in [0, 1] over lookback at idx       |
//+------------------------------------------------------------------+
double CalcM1LogStochPos(const MqlRates &rates_1m[], const int idx, const int lookback)
  {
   if(lookback < 1 || idx < lookback - 1 || idx >= ArraySize(rates_1m))
      return EMPTY_VALUE;
   double max_h = -1e100;
   double min_l =  1e100;
   for(int j = idx - lookback + 1; j <= idx; j++)
     {
      double lh = MtfSafeLog(rates_1m[j].high);
      double ll = MtfSafeLog(rates_1m[j].low);
      if(!MtfIsValid(lh) || !MtfIsValid(ll))
         return EMPTY_VALUE;
      if(lh > max_h) max_h = lh;
      if(ll < min_l) min_l = ll;
     }
   double lc = MtfSafeLog(rates_1m[idx].close);
   if(!MtfIsValid(lc))
      return EMPTY_VALUE;
   double span = max_h - min_l;
   if(span <= 1e-12)
      return 0.5;
   return MtfClip((lc - min_l) / span, 0.0, 1.0);
  }

//+------------------------------------------------------------------+
//| Compute K-124 14 touch-moment features at completed M1 bar idx   |
//| All features are direction-aligned (dir in {+1,-1}) & dual-even  |
//+------------------------------------------------------------------+
bool ComputeMicro1mFeatures(const MqlRates &rates_1m[],
                            const int touch_idx,
                            const STrailRetraceState &trail_state,
                            SMicro1mFeatures &out)
  {
   ResetMicro1mFeatures(out);
   int n = ArraySize(rates_1m);
   int dir = trail_state.dir;
   if((dir != 1 && dir != -1) || touch_idx < 96 || touch_idx >= n)
      return false;

   double atr1m = CalcM1LogAtr20(rates_1m, touch_idx);
   if(!MtfIsValid(atr1m))
      return false;
   double atr_safe = MathMax(atr1m, MTF_EPS);
   double d = (double)dir;

   double lc_u  = MtfSafeLog(rates_1m[touch_idx].close);
   double lc_5  = MtfSafeLog(rates_1m[touch_idx - 5].close);
   double lc_13 = MtfSafeLog(rates_1m[touch_idx - 13].close);
   if(!MtfIsValid(lc_u) || !MtfIsValid(lc_5) || !MtfIsValid(lc_13))
      return false;

   // Approach velocity toward support/resistance (positive = moving into level against dir, or signed along dir)
   // Direction-aligned return over 5m and 13m normalized by sqrt(k)*atr1m
   out.vel5  = d * (lc_u - lc_5) / (MathSqrt(5.0) * atr_safe);
   out.vel13 = d * (lc_u - lc_13) / (MathSqrt(13.0) * atr_safe);
   out.decel = out.vel5 - out.vel13;

   // Rejection wick ratio on 1-bar and 3-bar window
   double lh1 = MtfSafeLog(rates_1m[touch_idx].high);
   double ll1 = MtfSafeLog(rates_1m[touch_idx].low);
   double lo1 = MtfSafeLog(rates_1m[touch_idx].open);
   double rng1 = MathMax(lh1 - ll1, MTF_EPS);
   out.wick1 = (dir == 1)
               ? (MathMin(lo1, lc_u) - ll1) / rng1
               : (lh1 - MathMax(lo1, lc_u)) / rng1;

   double max_h3 = -1e100, min_l3 = 1e100;
   for(int j = touch_idx - 2; j <= touch_idx; j++)
     {
      double lh = MtfSafeLog(rates_1m[j].high);
      double ll = MtfSafeLog(rates_1m[j].low);
      if(lh > max_h3) max_h3 = lh;
      if(ll < min_l3) min_l3 = ll;
     }
   double lo3 = MtfSafeLog(rates_1m[touch_idx - 2].open);
   double rng3 = MathMax(max_h3 - min_l3, MTF_EPS);
   out.wick3 = (dir == 1)
               ? (MathMin(lo3, lc_u) - min_l3) / rng3
               : (max_h3 - MathMax(lo3, lc_u)) / rng3;

   // Stochastic positions & 5m velocity aligned to dir (dual-even: invert for dir=-1)
   double s13_raw      = CalcM1LogStochPos(rates_1m, touch_idx, 13);
   double s13_prev_raw = CalcM1LogStochPos(rates_1m, touch_idx - 5, 13);
   double s34_raw      = CalcM1LogStochPos(rates_1m, touch_idx, 34);
   if(!MtfIsValid(s13_raw) || !MtfIsValid(s13_prev_raw) || !MtfIsValid(s34_raw))
      return false;

   double s13      = (dir == 1) ? s13_raw      : (1.0 - s13_raw);
   double s13_prev = (dir == 1) ? s13_prev_raw : (1.0 - s13_prev_raw);
   double s34      = (dir == 1) ? s34_raw      : (1.0 - s34_raw);
   out.stoch13   = s13 - 0.5;
   out.stoch34   = s34 - 0.5;
   out.stoch_v13 = s13 - s13_prev;

   // Dropout margins at 34m and 89m
   double lc_do34 = MtfSafeLog(rates_1m[touch_idx - 33].close);
   double lc_do89 = MtfSafeLog(rates_1m[touch_idx - 88].close);
   if(!MtfIsValid(lc_do34) || !MtfIsValid(lc_do89))
      return false;
   out.do_margin34 = d * (lc_u - lc_do34) / (MathSqrt(34.0) * atr_safe);
   out.do_margin89 = d * (lc_u - lc_do89) / (MathSqrt(89.0) * atr_safe);

   // BB(34m) normalized width & expansion rate (d_k = round(34/5) = 7)
   double sum34 = 0.0, sq34 = 0.0;
   for(int j = touch_idx - 33; j <= touch_idx; j++)
      sum34 += MtfSafeLog(rates_1m[j].close);
   double mean34 = sum34 / 34.0;
   for(int j = touch_idx - 33; j <= touch_idx; j++)
     {
      double diff = MtfSafeLog(rates_1m[j].close) - mean34;
      sq34 += diff * diff;
     }
   double std34_now = MathMax(MathSqrt(sq34 / 34.0), MTF_EPS);
   double width34_now = 4.0 * std34_now;
   out.bb_width34 = width34_now / (MathSqrt(34.0) * atr_safe);

   int prev_idx = touch_idx - 7;
   double sum34_p = 0.0, sq34_p = 0.0;
   for(int j = prev_idx - 33; j <= prev_idx; j++)
      sum34_p += MtfSafeLog(rates_1m[j].close);
   double mean34_p = sum34_p / 34.0;
   for(int j = prev_idx - 33; j <= prev_idx; j++)
     {
      double diff = MtfSafeLog(rates_1m[j].close) - mean34_p;
      sq34_p += diff * diff;
     }
   double std34_prev = MathMax(MathSqrt(sq34_p / 34.0), MTF_EPS);
   double width34_prev = 4.0 * std34_prev;
   out.bb_exp34 = (width34_now - width34_prev) / (width34_prev + MTF_EPS);

   // Pullback duration & pre-fill impulse from trail state
   int mins = MathMax(1, trail_state.pullback_mins);
   out.pullback_log_mins = MathLog(1.0 + (double)mins);
   out.pre_fill_impulse  = MtfIsValid(trail_state.pre_fill_impulse_atr)
                           ? trail_state.pre_fill_impulse_atr
                           : 0.0;

   out.valid = true;
   return true;
  }

void MicroFeaturesToArray(const SMicro1mFeatures &f, double &out[])
  {
   ArrayResize(out, 14);
   out[0]  = f.vel5;
   out[1]  = f.vel13;
   out[2]  = f.decel;
   out[3]  = f.wick1;
   out[4]  = f.wick3;
   out[5]  = f.stoch13;
   out[6]  = f.stoch34;
   out[7]  = f.stoch_v13;
   out[8]  = f.do_margin34;
   out[9]  = f.do_margin89;
   out[10] = f.bb_width34;
   out[11] = f.bb_exp34;
   out[12] = f.pullback_log_mins;
   out[13] = f.pre_fill_impulse;
  }

//+------------------------------------------------------------------+
//| Event declustering tracker (deduplicate within cooldown minutes) |
//+------------------------------------------------------------------+
struct SDeclusterTracker
  {
   datetime last_event_time_long;
   datetime last_event_time_short;
   int      cooldown_minutes;
  };

void InitDeclusterTracker(SDeclusterTracker &trk, const int cooldown_minutes = 240)
  {
   trk.last_event_time_long  = 0;
   trk.last_event_time_short = 0;
   trk.cooldown_minutes      = MathMax(0, cooldown_minutes);
  }

bool CheckAndMarkDeclustered(SDeclusterTracker &trk, const int dir, const datetime event_time)
  {
   long cooldown_sec = (long)trk.cooldown_minutes * 60;
   if(dir == 1)
     {
      if(trk.last_event_time_long > 0 && ((long)event_time - (long)trk.last_event_time_long) < cooldown_sec)
         return false;
      trk.last_event_time_long = event_time;
      return true;
     }
   if(dir == -1)
     {
      if(trk.last_event_time_short > 0 && ((long)event_time - (long)trk.last_event_time_short) < cooldown_sec)
         return false;
      trk.last_event_time_short = event_time;
      return true;
     }
   return false;
  }

#endif // __MTF_AI_TRADE_MICRO_1M_TIMING_MQH__
//+------------------------------------------------------------------+
