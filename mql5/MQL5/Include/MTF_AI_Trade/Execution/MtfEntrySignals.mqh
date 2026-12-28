//+------------------------------------------------------------------+
//|                                              MtfEntrySignals.mqh |
//|   Phase 5.3 (方式B): Causal Multi-Perspective Entry Signal Rules |
//|   Exact log-dual symmetry across 1D Core, 4H Confirm & 1H ZLEMA  |
//+------------------------------------------------------------------+
#ifndef __MTF_AI_TRADE_MTF_ENTRY_SIGNALS_MQH__
#define __MTF_AI_TRADE_MTF_ENTRY_SIGNALS_MQH__

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>
#include <MTF_AI_Trade/Features/DropoutAndSwingLevels.mqh>
#include <MTF_AI_Trade/Features/ZlemaSrField.mqh>
#include <MTF_AI_Trade/Execution/DailyCoreSignals.mqh>
#include <MTF_AI_Trade/Features/MtfTradeLevels.mqh>

//+------------------------------------------------------------------+
//| 1D Core Entry Transition (Donchian A3 / TSMOM E3 aligned)        |
//| Strictly causal & exact ODD under log-dual reflection            |
//+------------------------------------------------------------------+
int Eval1DCoreEntrySignal(const SDailyCoreState &prev_d1,
                          const SDailyCoreState &cur_d1)
  {
   if(!cur_d1.valid || !prev_d1.valid)
      return 0;

   bool long_a3  = (cur_d1.pos_a3 == 1 && prev_d1.pos_a3 != 1);
   bool long_e3  = (cur_d1.pos_e3 == 1 && prev_d1.pos_e3 != 1 && cur_d1.pos_a3 >= 0);
   bool short_a3 = (cur_d1.pos_a3 == -1 && prev_d1.pos_a3 != -1);
   bool short_e3 = (cur_d1.pos_e3 == -1 && prev_d1.pos_e3 != -1 && cur_d1.pos_a3 <= 0);

   bool is_long  = (long_a3 || long_e3);
   bool is_short = (short_a3 || short_e3);
   if(is_long && is_short)
      return 0;
   if(is_long)
      return 1;
   if(is_short)
      return -1;
   return 0;
  }

//+------------------------------------------------------------------+
//| 4H Confirm Breakout Entry (L_swing +/- confirm_atr * ATR20)      |
//| Strictly causal & exact ODD under log-dual reflection            |
//+------------------------------------------------------------------+
int Eval4HConfirmEntrySignal(const SReversalLevels4H &h4_lv,
                             const double prev_lc,
                             const double cur_lc,
                             const double confirm_atr = 0.75)
  {
   if(!h4_lv.valid || !MtfIsValid(h4_lv.atr20) ||
      !MtfIsValid(prev_lc) || !MtfIsValid(cur_lc) || confirm_atr < 0.0)
      return 0;

   if(h4_lv.cand_dir == 1 && MtfIsValid(h4_lv.l_swing_up))
     {
      double thr = h4_lv.l_swing_up + confirm_atr * h4_lv.atr20;
      if(prev_lc <= thr && cur_lc > thr)
         return 1;
     }
   else if(h4_lv.cand_dir == -1 && MtfIsValid(h4_lv.l_swing_dn))
     {
      double thr = h4_lv.l_swing_dn - confirm_atr * h4_lv.atr20;
      if(prev_lc >= thr && cur_lc < thr)
         return -1;
     }
   return 0;
  }

//+------------------------------------------------------------------+
//| 1H Pure-ZLEMA Tactical Reclaim (Z_55 in trend-aligned Z_55/Z_89) |
//| Gated by 8x round-trip friction viability; strictly ODD          |
//+------------------------------------------------------------------+
int Eval1HZlemaTacticalEntrySignal(const double prev_lc,
                                   const double cur_lc,
                                   const double z55_prev,
                                   const double z55_cur,
                                   const double sig55,
                                   const int pair_os_55_89,
                                   const int pair_state_55_89,
                                   const double rt_fee = 0.0040,
                                   const double min_fric_mult = 8.0)
  {
   if(!IsScaleFrictionViable(sig55, rt_fee, min_fric_mult))
      return 0;
   if(!MtfIsValid(prev_lc) || !MtfIsValid(cur_lc) ||
      !MtfIsValid(z55_prev) || !MtfIsValid(z55_cur))
      return 0;

   bool trend_ok = (pair_state_55_89 == (int)ZLEMA_STATE_PARALLEL_TREND ||
                    pair_state_55_89 == (int)ZLEMA_STATE_DIVERGING_TREND);
   if(!trend_ok)
      return 0;

   if(pair_os_55_89 == 1 && prev_lc <= z55_prev && cur_lc > z55_cur)
      return 1;
   if(pair_os_55_89 == -1 && prev_lc >= z55_prev && cur_lc < z55_cur)
      return -1;
   return 0;
  }

//+------------------------------------------------------------------+
//| Combined CS35_V4 * CS32_F6 Live Entry Effective Multiplier       |
//| Strictly EVEN under (ohlc, sig_dir) -> (log_dual(ohlc), -sig_dir)|
//+------------------------------------------------------------------+
double CalcLiveEntryEffectiveMult(const int sig_dir,
                                  const double sq144,
                                  const double v8,
                                  const double os144,
                                  const double z_in_bb_raw,
                                  const double d_stoch_raw,
                                  const double lo_thr = 0.30,
                                  const double hi_thr = 0.70)
  {
   if(sig_dir == 0)
      return 1.0;
   double v4 = CalcCs35V4RoleMult(sig_dir, sq144, v8, os144, lo_thr, hi_thr);
   double f6 = CalcCs32F6ExhaustDamp(sig_dir, z_in_bb_raw, d_stoch_raw);
   return v4 * f6;
  }

#endif // __MTF_AI_TRADE_MTF_ENTRY_SIGNALS_MQH__
//+------------------------------------------------------------------+
