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

//+------------------------------------------------------------------+
//| CS-36 (K-219): Directional 1H BB144 Position                     |
//| Strictly causal & EVEN under (ohlc, sig_dir) -> (dual, -sig_dir) |
//+------------------------------------------------------------------+
double Calc1HPos144Dir(const int sig_dir,
                       const double lc,
                       const double bb_mid,
                       const double bb_std,
                       const double band_sigma = 2.0)
  {
   if(sig_dir == 0 || band_sigma <= 0.0 ||
      !MtfIsValid(lc) || !MtfIsValid(bb_mid) || !MtfIsValid(bb_std))
      return EMPTY_VALUE;

   double half_w = band_sigma * MathMax(bb_std, 1e-8) + 1e-8;
   return (double)sig_dir * (lc - bb_mid) / half_w;
  }

//+------------------------------------------------------------------+
//| CS-36 (K-219): Directional 1H 24h Pre-Entry Move (ATR21_1H units)|
//| Strictly causal & EVEN under (ohlc, sig_dir) -> (dual, -sig_dir) |
//+------------------------------------------------------------------+
double Calc1HPre24AtrDir(const int sig_dir,
                          const double lc_cur,
                          const double lc_24ago,
                          const double atr21_1h)
  {
   if(sig_dir == 0 || !MtfIsValid(lc_cur) ||
      !MtfIsValid(lc_24ago) || !MtfIsValid(atr21_1h) || atr21_1h <= 1e-8)
      return EMPTY_VALUE;

   return (double)sig_dir * (lc_cur - lc_24ago) / MathMax(atr21_1h, 1e-8);
  }

//+------------------------------------------------------------------+
//| CS-36 (K-219): Chased 1D Entry Gate (EVEN under log-dual)        |
//+------------------------------------------------------------------+
bool Is1DChasedEntry(const double pos144_dir,
                     const double pre24_atr_dir,
                     const double pos_thr = 1.0,
                     const double pre_thr = 3.0)
  {
   return (MtfIsValid(pos144_dir) && MtfIsValid(pre24_atr_dir) &&
           pos144_dir >= pos_thr && pre24_atr_dir >= pre_thr);
  }

//+------------------------------------------------------------------+
//| CS-36 (K-219): D5 48h Early-Invalidation Stop Price              |
//| Log-dual invariant: ln(stop_long) + ln(stop_short) == 2*ln(p0)   |
//+------------------------------------------------------------------+
double CalcD5EarlyStopPrice(const int sig_dir,
                            const double entry_px,
                            const double atr21_1h,
                            const double stop_atr = 2.5)
  {
   if(sig_dir == 0 || entry_px <= 0.0 ||
      !MtfIsValid(atr21_1h) || atr21_1h <= 1e-8 || stop_atr <= 0.0)
      return EMPTY_VALUE;

   return MathExp(MathLog(entry_px) - (double)sig_dir * stop_atr * atr21_1h);
  }

//+------------------------------------------------------------------+
//| CS-37 (K-222): Scale-Covariant Sigma_s = sqrt(S) * ATR_s         |
//+------------------------------------------------------------------+
double CalcScaleCovSigma(const double atr_s, const int scale_bars)
  {
   if(!MtfIsValid(atr_s) || atr_s <= 1e-8 || scale_bars <= 0)
      return EMPTY_VALUE;

   return MathSqrt((double)scale_bars) * atr_s;
  }

//+------------------------------------------------------------------+
//| CS-37 (K-222): Directional Pre-Entry Move in sigma(S0) units     |
//| Strictly causal & EVEN under (ohlc, sig_dir) -> (dual, -sig_dir) |
//+------------------------------------------------------------------+
double CalcScaleCovPreMoveSigmaDir(const int sig_dir,
                                   const double lc_cur,
                                   const double lc_prev_s,
                                   const double sigma_s)
  {
   if(sig_dir == 0 || !MtfIsValid(lc_cur) || !MtfIsValid(lc_prev_s) ||
      !MtfIsValid(sigma_s) || sigma_s <= 1e-8)
      return EMPTY_VALUE;

   return (double)sig_dir * (lc_cur - lc_prev_s) / MathMax(sigma_s, 1e-8);
  }

//+------------------------------------------------------------------+
//| CS-37 (K-222): Dimensionless Scale-Covariant Chase Gate          |
//| Applied identically across 1D (S0=21,parent=144) & 4H (5,34)     |
//+------------------------------------------------------------------+
bool IsScaleCovChasedEntry(const double parent_pos_dir,
                           const double pre_move_sigma_dir,
                           const double pos_thr = 1.0,
                           const double pre_sig_thr = 0.65)
  {
   return (MtfIsValid(parent_pos_dir) && MtfIsValid(pre_move_sigma_dir) &&
           parent_pos_dir >= pos_thr && pre_move_sigma_dir >= pre_sig_thr);
  }

//+------------------------------------------------------------------+
//| CS-37 (K-222): Scale-Covariant Early-Invalidation Stop Price     |
//| Log-dual invariant: ln(stop_L) + ln(stop_S) == 2 * ln(p0)        |
//+------------------------------------------------------------------+
double CalcScaleCovEarlyStopPrice(const int sig_dir,
                                  const double entry_px,
                                  const double sigma_s,
                                  const double c_sig = 0.55)
  {
   if(sig_dir == 0 || entry_px <= 0.0 ||
      !MtfIsValid(sigma_s) || sigma_s <= 1e-8 || c_sig <= 0.0)
      return EMPTY_VALUE;

   return MathExp(MathLog(entry_px) - (double)sig_dir * c_sig * sigma_s);
  }

//+------------------------------------------------------------------+
//| CS-37 (K-222): Scale-Relative Active Window (seconds)            |
//+------------------------------------------------------------------+
long CalcScaleCovWindowSeconds(const int scale_bars,
                               const double c_t = 1.0,
                               const int base_bar_sec = 3600)
  {
   if(scale_bars <= 0 || c_t <= 0.0 || base_bar_sec <= 0)
      return 60;

   return (long)MathMax(60.0, MathRound((double)scale_bars * c_t * (double)base_bar_sec));
  }

#endif // __MTF_AI_TRADE_MTF_ENTRY_SIGNALS_MQH__
//+------------------------------------------------------------------+
