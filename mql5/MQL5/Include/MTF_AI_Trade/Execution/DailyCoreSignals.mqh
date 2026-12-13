//+------------------------------------------------------------------+
//|                                             DailyCoreSignals.mqh |
//|   Causal 1D Core Engine: A3 (Donch 55/20), E3 (TSMOM 21/55/89),  |
//|   S1 (PyrShield), HAR-RV Inv-Vol Weight & CS6_P3 Portfolio Target|
//+------------------------------------------------------------------+
#ifndef __MTF_AI_TRADE_DAILY_CORE_SIGNALS_MQH__
#define __MTF_AI_TRADE_DAILY_CORE_SIGNALS_MQH__

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>
#include <MTF_AI_Trade/Features/LogAtrAndHarRv.mqh>
#include <MTF_AI_Trade/Features/MtfBbField.mqh>
#include <MTF_AI_Trade/Features/ScaleFreeContext.mqh>

struct SDailyCoreState
  {
   datetime time;
   double   atr20;
   double   har_vol_1d;
   double   w_har_1d;
   double   donch_hi55;
   double   donch_lo55;
   double   donch_hi20;
   double   donch_lo20;
   double   tsmom_score;
   double   pyr_curv_prev;
   double   slp_cont_1d;
   double   pos_cont_1d;
   double   sf_macro_chop_z;
   double   macro_chop_mult;
   int      pos_a3;
   int      pos_e3;
   bool     s1_shield_active;
   double   c1_exposure;
   double   s1_exposure;
   double   p3_core_exposure;
   double   c1_mc_exposure;
   double   s1_mc_exposure;
   double   cs14_core_exposure;
   bool     valid;
  };

void ResetDailyCoreState(SDailyCoreState &out)
  {
   out.time               = 0;
   out.atr20              = EMPTY_VALUE;
   out.har_vol_1d         = EMPTY_VALUE;
   out.w_har_1d           = 1.0;
   out.donch_hi55         = EMPTY_VALUE;
   out.donch_lo55         = EMPTY_VALUE;
   out.donch_hi20         = EMPTY_VALUE;
   out.donch_lo20         = EMPTY_VALUE;
   out.tsmom_score        = EMPTY_VALUE;
   out.pyr_curv_prev      = EMPTY_VALUE;
   out.slp_cont_1d        = EMPTY_VALUE;
   out.pos_cont_1d        = EMPTY_VALUE;
   out.sf_macro_chop_z    = 0.0;
   out.macro_chop_mult    = 1.0;
   out.pos_a3             = 0;
   out.pos_e3             = 0;
   out.s1_shield_active   = false;
   out.c1_exposure        = 0.0;
   out.s1_exposure        = 0.0;
   out.p3_core_exposure   = 0.0;
   out.c1_mc_exposure     = 0.0;
   out.s1_mc_exposure     = 0.0;
   out.cs14_core_exposure = 0.0;
   out.valid              = false;
  }

double _MtfDailySign(const double x)
  {
   if(!MtfIsValid(x))
      return 0.0;
   if(x > 0.0)
      return 1.0;
   if(x < 0.0)
      return -1.0;
   return 0.0;
  }

//+------------------------------------------------------------------+
//| Compute strictly causal 1D CS6_C1/S1/P3 state series             |
//| Input rates_1d[] MUST be chronological (0=oldest .. n-1=newest)  |
//+------------------------------------------------------------------+
void ComputeDailyCoreSeries(const MqlRates &rates_1d[], SDailyCoreState &out[])
  {
   int n = ArraySize(rates_1d);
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
      ResetDailyCoreState(out[i]);
      out[i].time = rates_1d[i].time;
      lc[i] = MtfSafeLog(rates_1d[i].close);
      lh[i] = MtfSafeLog(rates_1d[i].high);
      ll[i] = MtfSafeLog(rates_1d[i].low);
     }

   double atr20[];
   CalcLogAtrSeries(rates_1d, 20, atr20);

   double rv1[], rv5[], rv21[], pk5[], atr14[];
   CalcHarRvSeries(rates_1d, rv1, rv5, rv21, pk5, atr14);

   CMtfBbFieldEngine pyr_1d;
   pyr_1d.Compute(rates_1d, 20, 2.0, false, 144);

   double slp_1d_arr[];
   ArrayResize(slp_1d_arr, n);
   ArraySetAsSeries(slp_1d_arr, false);
   for(int i = 0; i < n; i++)
      slp_1d_arr[i] = pyr_1d.GetContinuum(i, BB_CH_SLOPE_MID);

   double mc_ker[], mc_box[], mc_flip[], mc_z[];
   ComputeScaleFreeMacroChop1D(rates_1d, slp_1d_arr, mc_ker, mc_box, mc_flip, mc_z, 60);

   double sqrt365 = MathSqrt(365.0);
   int pos_a3 = 0;
   int pos_e3 = 0;

   for(int t = 0; t < n; t++)
     {
      out[t].atr20 = atr20[t];

      if(t < ArraySize(rv5) && t < ArraySize(rv21) && t < ArraySize(pk5) &&
         MtfIsValid(rv5[t]) && MtfIsValid(rv21[t]) && MtfIsValid(pk5[t]))
        {
         double hv = (0.25 * rv5[t] + 0.50 * rv21[t] + 0.25 * pk5[t]) * sqrt365;
         out[t].har_vol_1d = hv;
         out[t].w_har_1d   = MtfClip(0.45 / MathMax(hv, 1e-6), 0.50, 1.25);
        }
      else
        {
         out[t].w_har_1d = 1.0;
        }

      // Causal Donchian 55/20 levels (shift(1): strictly [t-w .. t-1])
      if(t >= 55)
        {
         double hi55 = -1e100, lo55 = 1e100;
         bool ok55 = true;
         for(int j = t - 55; j <= t - 1; j++)
           {
            if(!MtfIsValid(lh[j]) || !MtfIsValid(ll[j])) { ok55 = false; break; }
            if(lh[j] > hi55) hi55 = lh[j];
            if(ll[j] < lo55) lo55 = ll[j];
           }
         if(ok55)
           {
            out[t].donch_hi55 = hi55;
            out[t].donch_lo55 = lo55;
           }
        }
      if(t >= 20)
        {
         double hi20 = -1e100, lo20 = 1e100;
         bool ok20 = true;
         for(int j = t - 20; j <= t - 1; j++)
           {
            if(!MtfIsValid(lh[j]) || !MtfIsValid(ll[j])) { ok20 = false; break; }
            if(lh[j] > hi20) hi20 = lh[j];
            if(ll[j] < lo20) lo20 = ll[j];
           }
         if(ok20)
           {
            out[t].donch_hi20 = hi20;
            out[t].donch_lo20 = lo20;
           }
        }

      // Update A3 (Donchian 55/20) close-based directional state
      if(t >= 56 && MtfIsValid(lc[t]))
        {
         if(pos_a3 == 1)
           {
            bool ex = MtfIsValid(out[t].donch_lo20) && (lc[t] < out[t].donch_lo20);
            bool fl = MtfIsValid(out[t].donch_lo55) && (lc[t] < out[t].donch_lo55);
            if(ex || fl)
               pos_a3 = (fl && MtfIsValid(atr20[t])) ? -1 : 0;
           }
         else if(pos_a3 == -1)
           {
            bool ex = MtfIsValid(out[t].donch_hi20) && (lc[t] > out[t].donch_hi20);
            bool fl = MtfIsValid(out[t].donch_hi55) && (lc[t] > out[t].donch_hi55);
            if(ex || fl)
               pos_a3 = (fl && MtfIsValid(atr20[t])) ? 1 : 0;
           }
         else if(MtfIsValid(atr20[t]))
           {
            if(MtfIsValid(out[t].donch_hi55) && (lc[t] > out[t].donch_hi55))
               pos_a3 = 1;
            else if(MtfIsValid(out[t].donch_lo55) && (lc[t] < out[t].donch_lo55))
               pos_a3 = -1;
           }
        }

      // Causal TSMOM [21, 55, 89] consensus & Deadzone state (E3 / S1)
      if(t >= 89 && MtfIsValid(lc[t]) &&
         MtfIsValid(lc[t - 21]) && MtfIsValid(lc[t - 55]) && MtfIsValid(lc[t - 89]))
        {
         double s21 = _MtfDailySign(lc[t] - lc[t - 21]);
         double s55 = _MtfDailySign(lc[t] - lc[t - 55]);
         double s89 = _MtfDailySign(lc[t] - lc[t - 89]);
         out[t].tsmom_score = (s21 + s55 + s89) / 3.0;
        }

      if(t >= 90 && MtfIsValid(out[t].tsmom_score))
        {
         double sc = out[t].tsmom_score;
         if(pos_e3 == 1 && sc <= 0.0)
            pos_e3 = 0;
         else if(pos_e3 == -1 && sc >= 0.0)
            pos_e3 = 0;

         if(pos_e3 == 0 && MtfIsValid(atr20[t]))
           {
            if(sc >= 0.999)
               pos_e3 = 1;
            else if(sc <= -0.999)
               pos_e3 = -1;
           }
        }

      double curv_prev   = (t >= 1) ? pyr_1d.GetContinuum(t - 1, BB_CH_CURV_MID) : EMPTY_VALUE;
      double slp_1d_cur  = pyr_1d.GetContinuum(t, BB_CH_SLOPE_MID);
      double pos_1d_cur  = pyr_1d.GetContinuum(t, BB_CH_POS);
      double chop_z_cur  = (t < ArraySize(mc_z) && MtfIsValid(mc_z[t])) ? mc_z[t] : 0.0;
      double mc_mult_cur = MtfClip(1.0 - 0.25 * MathMax(0.0, chop_z_cur), 0.45, 1.00);

      out[t].pyr_curv_prev      = curv_prev;
      out[t].slp_cont_1d        = slp_1d_cur;
      out[t].pos_cont_1d        = pos_1d_cur;
      out[t].sf_macro_chop_z    = chop_z_cur;
      out[t].macro_chop_mult    = mc_mult_cur;
      out[t].pos_a3             = pos_a3;
      out[t].pos_e3             = pos_e3;
      out[t].s1_shield_active   = (pos_e3 != 0 && MtfIsValid(curv_prev) && ((double)pos_e3 * curv_prev > 0.0));
      out[t].c1_exposure        = 0.5 * (double)(pos_a3 + pos_e3) * out[t].w_har_1d;
      out[t].s1_exposure        = (double)pos_e3;
      out[t].p3_core_exposure   = 0.40 * out[t].c1_exposure + 0.35 * out[t].s1_exposure;
      out[t].c1_mc_exposure     = out[t].c1_exposure * mc_mult_cur;
      out[t].s1_mc_exposure     = out[t].s1_exposure * mc_mult_cur;
      out[t].cs14_core_exposure = 0.40 * out[t].c1_mc_exposure + 0.35 * out[t].s1_mc_exposure;
      out[t].valid              = MtfIsValid(atr20[t]);
     }
  }

//+------------------------------------------------------------------+
//| CS6_P3_4Layer_Unified portfolio target exposure:                 |
//| 0.40 * C1 + 0.35 * S1 + 0.25 * R3                                |
//+------------------------------------------------------------------+
double CalcCs6P3TargetExposure(const SDailyCoreState &d1_st, const int r3_dir)
  {
   double core = d1_st.valid ? d1_st.p3_core_exposure : 0.0;
   double r3   = (r3_dir == 1 || r3_dir == -1) ? (0.25 * (double)r3_dir) : 0.0;
   return core + r3;
  }

//+------------------------------------------------------------------+
//| CS-14 Clean MacroBox portfolio target exposure (ZERO SA_1DShield)|
//| i4i5_mult * (0.40 * C1_MC + 0.35 * S1_MC) + 0.25 * r3_dir * r3_w |
//+------------------------------------------------------------------+
double CalcCs14TargetExposure(const SDailyCoreState &d1_st,
                              const double z_i4_haz,
                              const double z_i5_eff,
                              const int r3_dir,
                              const double r3_weight)
  {
   double z4   = MtfIsValid(z_i4_haz) ? z_i4_haz : 0.0;
   double z5   = MtfIsValid(z_i5_eff) ? z_i5_eff : 0.0;
   double i45  = MtfClip((1.0 - 0.25 * MathMax(0.0, z4)) * (1.0 + 0.20 * z5), 0.45, 1.25);
   double core = d1_st.valid ? (d1_st.cs14_core_exposure * i45) : 0.0;
   double r3   = (r3_dir == 1 || r3_dir == -1) ? (0.25 * (double)r3_dir * r3_weight) : 0.0;
   return core + r3;
  }

#endif // __MTF_AI_TRADE_DAILY_CORE_SIGNALS_MQH__
//+------------------------------------------------------------------+
