//+------------------------------------------------------------------+
//|                                               MtfTradeLevels.mqh |
//|   Phase 5.2: MTF Multi-Perspective Buy/Sell/Stop/Warning Ladder  |
//|   1D MacroBox + 4H Swing/Confirm + 1H Pure-ZLEMA + Student-t     |
//+------------------------------------------------------------------+
#ifndef __MTF_AI_TRADE_MTF_TRADE_LEVELS_MQH__
#define __MTF_AI_TRADE_MTF_TRADE_LEVELS_MQH__

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>
#include <MTF_AI_Trade/Features/DropoutAndSwingLevels.mqh>
#include <MTF_AI_Trade/Features/ZlemaSrField.mqh>
#include <MTF_AI_Trade/Execution/DailyCoreSignals.mqh>

enum ENUM_MTF_PERSPECTIVE
  {
   MTF_PERSP_D1       = 0,
   MTF_PERSP_H4       = 1,
   MTF_PERSP_H1_MACRO = 2,   // Z_144 / Z_233
   MTF_PERSP_H1_TACT  = 3,   // Z_55 / Z_89
   MTF_PERSP_H1_CONE  = 4    // RW_Price_Filter + Student-t (df=3.5) 80%/95% TP/Warning rails
  };

enum ENUM_MTF_LEVEL_ROLE
  {
   MTF_ROLE_BUY_TRIGGER  = 0,
   MTF_ROLE_SELL_TRIGGER = 1,
   MTF_ROLE_SUPPORT      = 2,
   MTF_ROLE_RESISTANCE   = 3,
   MTF_ROLE_STOP_EXIT    = 4,
   MTF_ROLE_WARN_TP_UP   = 5,
   MTF_ROLE_WARN_TP_DN   = 6
  };

struct SMtfTradeLevel
  {
   int    perspective;
   int    role;
   int    side;              // +1 bullish/buy/sup/up-warn, -1 bearish/sell/res/dn-warn, 0 neutral
   int    priority;          // 2 = PRIMARY, 1 = SECONDARY, 0 = MUTED
   int    confluence_count;  // distinct structural perspectives within tolerance (>=1)
   double log_price;
   double price;
   double dist_pct;          // 100.0 * (exp(log_price - ref_lc) - 1.0)
   string tag;
   bool   friction_viable;
   bool   valid;
  };

void ResetMtfTradeLevel(SMtfTradeLevel &lv)
  {
   lv.perspective      = (int)MTF_PERSP_H1_MACRO;
   lv.role             = (int)MTF_ROLE_SUPPORT;
   lv.side             = 0;
   lv.priority         = 1;
   lv.confluence_count = 1;
   lv.log_price        = EMPTY_VALUE;
   lv.price            = EMPTY_VALUE;
   lv.dist_pct         = EMPTY_VALUE;
   lv.tag              = "";
   lv.friction_viable  = false;
   lv.valid            = false;
  }

string MtfPerspectiveToString(const int persp)
  {
   switch(persp)
     {
      case MTF_PERSP_D1:       return "1D";
      case MTF_PERSP_H4:       return "4H";
      case MTF_PERSP_H1_MACRO: return "1H_MACRO";
      case MTF_PERSP_H1_TACT:  return "1H_TACT";
      case MTF_PERSP_H1_CONE:  return "1H_CONE";
      default:                 return "UNKNOWN";
     }
  }

string MtfLevelRoleToString(const int role)
  {
   switch(role)
     {
      case MTF_ROLE_BUY_TRIGGER:  return "BUY";
      case MTF_ROLE_SELL_TRIGGER: return "SELL";
      case MTF_ROLE_SUPPORT:      return "SUP";
      case MTF_ROLE_RESISTANCE:   return "RES";
      case MTF_ROLE_STOP_EXIT:    return "STOP";
      case MTF_ROLE_WARN_TP_UP:   return "WARN+";
      case MTF_ROLE_WARN_TP_DN:   return "WARN-";
      default:                    return "UNK";
     }
  }

//+------------------------------------------------------------------+
//| 8x round-trip friction viability gate (default 8 * 0.40% = 3.2%) |
//+------------------------------------------------------------------+
bool IsScaleFrictionViable(const double sig_k,
                           const double rt_fee = 0.0040,
                           const double min_mult = 8.0)
  {
   return (MtfIsValid(sig_k) && rt_fee >= 0.0 && min_mult >= 0.0 &&
           sig_k >= min_mult * rt_fee);
  }

//+------------------------------------------------------------------+
//| CS35_V4 Vol-Regime Perspective Emphasis                          |
//| LOW <=0.30: 1H_TACT & 4H primary, 1D muted                       |
//| HIGH >0.70: 1D & 1H_MACRO & 4H primary, 1H_TACT muted            |
//| MID: 4H & 1H_MACRO primary, others secondary                     |
//+------------------------------------------------------------------+
int CalcMtfLevelPriority(const int persp,
                         const double sq144,
                         const double lo_thr = 0.30,
                         const double hi_thr = 0.70)
  {
   if(!MtfIsValid(sq144))
      return 1;

   if(sq144 <= lo_thr)
     {
      if(persp == MTF_PERSP_H1_TACT || persp == MTF_PERSP_H4)
         return 2;
      if(persp == MTF_PERSP_D1)
         return 0;
      return 1;
     }

   if(sq144 > hi_thr)
     {
      if(persp == MTF_PERSP_D1 || persp == MTF_PERSP_H1_MACRO || persp == MTF_PERSP_H4)
         return 2;
      if(persp == MTF_PERSP_H1_TACT)
         return 0;
      return 1;
     }

   if(persp == MTF_PERSP_H4 || persp == MTF_PERSP_H1_MACRO)
      return 2;
   return 1;
  }

//+------------------------------------------------------------------+
//| Validate and append one trade level into dynamic array           |
//+------------------------------------------------------------------+
bool AppendMtfLevel(SMtfTradeLevel &levels[],
                    int &count,
                    const int persp,
                    const int role,
                    const int side,
                    const double log_px,
                    const double ref_lc,
                    const double sq144,
                    const string tag,
                    const bool friction_ok,
                    const double lo_thr = 0.30,
                    const double hi_thr = 0.70)
  {
   if(!MtfIsValid(log_px) || !MtfIsValid(ref_lc))
      return false;

   double px = MtfSafeExp(log_px);
   if(!MtfIsValid(px))
      return false;

   double dp = MathExp(log_px - ref_lc);
   if(!MtfIsValid(dp))
      return false;

   SMtfTradeLevel lv;
   ResetMtfTradeLevel(lv);
   lv.perspective      = persp;
   lv.role             = role;
   lv.side             = side;
   lv.priority         = CalcMtfLevelPriority(persp, sq144, lo_thr, hi_thr);
   lv.confluence_count = 1;
   lv.log_price        = log_px;
   lv.price            = px;
   lv.dist_pct         = 100.0 * (dp - 1.0);
   lv.tag              = tag;
   lv.friction_viable  = friction_ok;
   lv.valid            = true;

   int new_sz = count + 1;
   if(ArrayResize(levels, new_sz) < new_sz)
      return false;
   levels[count] = lv;
   count = new_sz;
   return true;
  }

//+------------------------------------------------------------------+
//| Distinct-perspective confluence count within tol_log             |
//| Strictly EVEN under log-dual reflection D(lc) = 2 * lp0 - lc.    |
//| Only structural roles (role <= MTF_ROLE_STOP_EXIT) cluster.      |
//+------------------------------------------------------------------+
void ComputeMtfLevelConfluence(SMtfTradeLevel &levels[],
                               const int count,
                               const double tol_log)
  {
   if(count <= 0)
      return;

   double tol = (MtfIsValid(tol_log) && tol_log >= 0.0) ? tol_log : 0.0;

   for(int i = 0; i < count; i++)
     {
      levels[i].confluence_count = 1;
      if(!levels[i].valid || levels[i].role > (int)MTF_ROLE_STOP_EXIT)
         continue;

      bool seen[5];
      for(int s = 0; s < 5; s++)
         seen[s] = false;

      if(levels[i].perspective >= 0 && levels[i].perspective < 5)
         seen[levels[i].perspective] = true;

      for(int j = 0; j < count; j++)
        {
         if(!levels[j].valid || levels[j].role > (int)MTF_ROLE_STOP_EXIT)
            continue;
         if(MathAbs(levels[j].log_price - levels[i].log_price) <= tol + 1e-12)
           {
            int pj = levels[j].perspective;
            if(pj >= 0 && pj < 5)
               seen[pj] = true;
           }
        }

      int distinct_cnt = 0;
      for(int s = 0; s < 5; s++)
        {
         if(seen[s])
            distinct_cnt++;
        }
      levels[i].confluence_count = MathMax(1, distinct_cnt);
     }
  }

//+------------------------------------------------------------------+
//| Closest structural level for a given side (+1 buy/sup, -1 sell)  |
//+------------------------------------------------------------------+
bool FindNearestDirectionalLevel(const SMtfTradeLevel &levels[],
                                 const int count,
                                 const double ref_lc,
                                 const int want_side,
                                 SMtfTradeLevel &out)
  {
   ResetMtfTradeLevel(out);
   if(count <= 0 || !MtfIsValid(ref_lc) || want_side == 0)
      return false;

   double best_dist = 1e100;
   bool   found     = false;
   for(int i = 0; i < count; i++)
     {
      if(!levels[i].valid || levels[i].role > (int)MTF_ROLE_STOP_EXIT)
         continue;
      if(levels[i].side != want_side)
         continue;
      double d = MathAbs(levels[i].log_price - ref_lc);
      if(d < best_dist)
        {
         best_dist = d;
         out       = levels[i];
         found     = true;
        }
     }
   return found;
  }

//+------------------------------------------------------------------+
//| Build complete MTF multi-perspective trade-line ladder           |
//+------------------------------------------------------------------+
int BuildMtfTradeLevelLadder(const double ref_lc,
                             const SDailyCoreState &d1_st,
                             const SReversalLevels4H &h4_lv,
                             const double h4_confirm_atr,
                             const double z55,
                             const double z89,
                             const double z144,
                             const double z233,
                             const double sig55,
                             const double sig89,
                             const double sig144,
                             const double sig233,
                             const double rwp144_end,
                             const double cone_w80,
                             const double cone_w95,
                             const double sq144,
                             const double rt_fee,
                             const double min_fric_mult,
                             const double conf_tol_log,
                             const bool show_1d,
                             const bool show_4h,
                             const bool show_1h_sr,
                             const bool show_cones,
                             SMtfTradeLevel &out_levels[],
                             const double lo_thr = 0.30,
                             const double hi_thr = 0.70)
  {
   ArrayResize(out_levels, 0);
   int cnt = 0;
   if(!MtfIsValid(ref_lc))
      return 0;

   // --- 1D MacroBox Core (Donchian 55/20) ---
   if(show_1d && d1_st.valid)
     {
      AppendMtfLevel(out_levels, cnt, (int)MTF_PERSP_D1, (int)MTF_ROLE_BUY_TRIGGER, 1,
                     d1_st.donch_hi55, ref_lc, sq144, "1D BUY", true, lo_thr, hi_thr);
      AppendMtfLevel(out_levels, cnt, (int)MTF_PERSP_D1, (int)MTF_ROLE_SELL_TRIGGER, -1,
                     d1_st.donch_lo55, ref_lc, sq144, "1D SELL", true, lo_thr, hi_thr);
      if(d1_st.pos_a3 > 0)
         AppendMtfLevel(out_levels, cnt, (int)MTF_PERSP_D1, (int)MTF_ROLE_STOP_EXIT, -1,
                        d1_st.donch_lo20, ref_lc, sq144, "1D EX20-L", true, lo_thr, hi_thr);
      else if(d1_st.pos_a3 < 0)
         AppendMtfLevel(out_levels, cnt, (int)MTF_PERSP_D1, (int)MTF_ROLE_STOP_EXIT, 1,
                        d1_st.donch_hi20, ref_lc, sq144, "1D EX20-S", true, lo_thr, hi_thr);
     }

   // --- 4H Swing / Confirm / SMA55 ---
   if(show_4h && h4_lv.valid)
     {
      AppendMtfLevel(out_levels, cnt, (int)MTF_PERSP_H4, (int)MTF_ROLE_BUY_TRIGGER, 1,
                     h4_lv.l_swing_up, ref_lc, sq144, "4H BUY", true, lo_thr, hi_thr);
      AppendMtfLevel(out_levels, cnt, (int)MTF_PERSP_H4, (int)MTF_ROLE_SELL_TRIGGER, -1,
                     h4_lv.l_swing_dn, ref_lc, sq144, "4H SELL", true, lo_thr, hi_thr);
      if(MtfIsValid(h4_lv.atr20) && h4_confirm_atr > 0.0)
        {
         if(h4_lv.cand_dir == 1 && MtfIsValid(h4_lv.l_swing_up))
            AppendMtfLevel(out_levels, cnt, (int)MTF_PERSP_H4, (int)MTF_ROLE_BUY_TRIGGER, 1,
                           h4_lv.l_swing_up + h4_confirm_atr * h4_lv.atr20, ref_lc, sq144,
                           "4H CONF-BUY", true, lo_thr, hi_thr);
         else if(h4_lv.cand_dir == -1 && MtfIsValid(h4_lv.l_swing_dn))
            AppendMtfLevel(out_levels, cnt, (int)MTF_PERSP_H4, (int)MTF_ROLE_SELL_TRIGGER, -1,
                           h4_lv.l_swing_dn - h4_confirm_atr * h4_lv.atr20, ref_lc, sq144,
                           "4H CONF-SELL", true, lo_thr, hi_thr);
        }
      if(MtfIsValid(h4_lv.sma55))
        {
         bool is_sup = (ref_lc >= h4_lv.sma55);
         AppendMtfLevel(out_levels, cnt, (int)MTF_PERSP_H4,
                        is_sup ? (int)MTF_ROLE_SUPPORT : (int)MTF_ROLE_RESISTANCE,
                        is_sup ? 1 : -1,
                        h4_lv.sma55, ref_lc, sq144,
                        is_sup ? "4H SMA55 SUP" : "4H SMA55 RES", true, lo_thr, hi_thr);
        }
     }

   // --- 1H Pure-ZLEMA Tactical (55/89) & Macro (144/233 Wall) ---
   if(show_1h_sr)
     {
      if(MtfIsValid(z55))
        {
         bool is_sup = (ref_lc >= z55);
         AppendMtfLevel(out_levels, cnt, (int)MTF_PERSP_H1_TACT,
                        is_sup ? (int)MTF_ROLE_SUPPORT : (int)MTF_ROLE_RESISTANCE,
                        is_sup ? 1 : -1,
                        z55, ref_lc, sq144,
                        is_sup ? "1H Z55 SUP" : "1H Z55 RES",
                        IsScaleFrictionViable(sig55, rt_fee, min_fric_mult), lo_thr, hi_thr);
        }
      if(MtfIsValid(z89))
        {
         bool is_sup = (ref_lc >= z89);
         AppendMtfLevel(out_levels, cnt, (int)MTF_PERSP_H1_TACT,
                        is_sup ? (int)MTF_ROLE_SUPPORT : (int)MTF_ROLE_RESISTANCE,
                        is_sup ? 1 : -1,
                        z89, ref_lc, sq144,
                        is_sup ? "1H Z89 SUP" : "1H Z89 RES",
                        IsScaleFrictionViable(sig89, rt_fee, min_fric_mult), lo_thr, hi_thr);
        }
      if(MtfIsValid(z144))
        {
         bool is_sup = (ref_lc >= z144);
         AppendMtfLevel(out_levels, cnt, (int)MTF_PERSP_H1_MACRO,
                        is_sup ? (int)MTF_ROLE_SUPPORT : (int)MTF_ROLE_RESISTANCE,
                        is_sup ? 1 : -1,
                        z144, ref_lc, sq144,
                        is_sup ? "1H Z144 SUP" : "1H Z144 RES",
                        IsScaleFrictionViable(sig144, rt_fee, min_fric_mult), lo_thr, hi_thr);
        }
      if(MtfIsValid(z233))
        {
         bool is_sup = (ref_lc >= z233);
         AppendMtfLevel(out_levels, cnt, (int)MTF_PERSP_H1_MACRO,
                        (int)MTF_ROLE_STOP_EXIT,
                        is_sup ? 1 : -1,
                        z233, ref_lc, sq144,
                        is_sup ? "1H W233 SUP" : "1H W233 RES",
                        IsScaleFrictionViable(sig233, rt_fee, min_fric_mult), lo_thr, hi_thr);
        }
     }

   // --- 1H RW_Price_Filter + Student-t (df=3.5) TP/Warning Cones (NO FADE!) ---
   if(show_cones && MtfIsValid(rwp144_end))
     {
      bool ok_cone = IsScaleFrictionViable(sig144, rt_fee, min_fric_mult);
      if(MtfIsValid(cone_w80) && cone_w80 > 0.0)
        {
         AppendMtfLevel(out_levels, cnt, (int)MTF_PERSP_H1_CONE, (int)MTF_ROLE_WARN_TP_UP, 1,
                        rwp144_end + cone_w80, ref_lc, sq144, "1H TP80+", ok_cone, lo_thr, hi_thr);
         AppendMtfLevel(out_levels, cnt, (int)MTF_PERSP_H1_CONE, (int)MTF_ROLE_WARN_TP_DN, -1,
                        rwp144_end - cone_w80, ref_lc, sq144, "1H TP80-", ok_cone, lo_thr, hi_thr);
        }
      if(MtfIsValid(cone_w95) && cone_w95 > 0.0)
        {
         AppendMtfLevel(out_levels, cnt, (int)MTF_PERSP_H1_CONE, (int)MTF_ROLE_WARN_TP_UP, 1,
                        rwp144_end + cone_w95, ref_lc, sq144, "1H TAIL95+", ok_cone, lo_thr, hi_thr);
         AppendMtfLevel(out_levels, cnt, (int)MTF_PERSP_H1_CONE, (int)MTF_ROLE_WARN_TP_DN, -1,
                        rwp144_end - cone_w95, ref_lc, sq144, "1H TAIL95-", ok_cone, lo_thr, hi_thr);
        }
     }

   ComputeMtfLevelConfluence(out_levels, cnt, conf_tol_log);
   return cnt;
  }

#endif // __MTF_AI_TRADE_MTF_TRADE_LEVELS_MQH__
//+------------------------------------------------------------------+
