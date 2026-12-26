//+------------------------------------------------------------------+
//|                                    MTF_SA_TradeLines_Overlay.mq5 |
//|   Phase 5.2: MTF Multi-Perspective Buy/Sell/Stop/Warning Ladder  |
//|   1D MacroBox + 4H Swing/Confirm + 1H ZLEMA + Student-t 80/95%   |
//+------------------------------------------------------------------+
#property copyright "MTF_AI_Trade"
#property version   "1.00"
#property description "Phase 5.2: Right-side MTF Buy/Sell/Support/Resistance/Stop/Warning price ladder across 1D, 4H, and 1H Pure-ZLEMA (55/89/144/233) + Student-t (df=3.5) 80%/95% TP/Tail warning rails (NO FADE)."
#property description "CS35_V4 vol-regime emphasis, 8x RT friction viability gate, distinct-perspective confluence bands, non-repainting closed-bar updates."
#property indicator_chart_window
#property indicator_buffers 0
#property indicator_plots   0

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>
#include <MTF_AI_Trade/Core/CausalSync.mqh>
#include <MTF_AI_Trade/Features/LogAtrAndHarRv.mqh>
#include <MTF_AI_Trade/Features/DropoutAndSwingLevels.mqh>
#include <MTF_AI_Trade/Features/ZlemaSrField.mqh>
#include <MTF_AI_Trade/Execution/DailyCoreSignals.mqh>
#include <MTF_AI_Trade/Features/MtfTradeLevels.mqh>

input int              InpBrokerUtcOffsetHours = 0;                 // Broker Server Time - UTC (hours)
input bool             InpShow1DLevels         = true;              // Show 1D MacroBox Core Levels (Donchian 55/20)
input bool             InpShow4HLevels         = true;              // Show 4H Swing / Confirm / SMA55 Levels
input bool             InpShow1HZlemaLevels    = true;              // Show 1H Pure-ZLEMA 55/89/144/233 Levels
input bool             InpShow1HConeWarn       = true;              // Show 1H Student-t 80%/95% TP/Warning Rails (No Fade)
input double           Inp4HConfirmAtr         = 0.75;              // 4H Confirm Breakout Distance (4H ATR units)
input int              InpConeHorizonBars      = 72;                // 1H RW_Price_Filter Horizon Bars (<=144)
input double           InpConeQ80Mult          = 0.48;              // Causal S2-C Student-t 80% Base Half-Width
input bool             InpConeUseStudentT      = true;              // Use Student-t (df=3.5) Fat-Tail Scaling
input double           InpFrictionRtFee        = 0.0040;            // Round-Trip Friction Fee (0.0040 = 40bps)
input double           InpFrictionMinMult      = 8.0;               // Minimum Volatility/Friction Multiple (8x)
input double           InpConfluenceTolAtr1H   = 0.75;              // Confluence Cluster Tolerance (1H ATR20 units)
input int              InpLookbackBars         = 18;                // Ladder Line Bars Left of Closed Bar t0
input int              InpRightExtendBars      = 16;                // Ladder Line Bars Right of Closed Bar t0
input bool             InpShowConfluenceBands  = true;              // Draw Subtle Highlight Band at Confluence Levels
input bool             InpShowHud              = true;              // Show Compact Phase 5.2 Summary HUD
input ENUM_BASE_CORNER InpHudCorner            = CORNER_LEFT_LOWER; // HUD Corner (default avoids top-right overlays)
input double           InpV4LowSqThr           = 0.30;              // CS35_V4 Low-Vol Regime Threshold (sq_pct_144)
input double           InpV4HighSqThr          = 0.70;              // CS35_V4 High-Vol Regime Threshold (sq_pct_144)
input double           InpV1LowVolSqThr        = 0.50;              // CS35_V1 Low-Vol RW-Wall Lock Threshold

#define MTFSA_TL_PREFIX "MTFSA_TL_"

//--- Cached HTF arrays & closed-bar gate
MqlRates          g_d1_rates[];
SDailyCoreState   g_d1_core[];
MqlRates          g_h4_rates[];
SReversalLevels4H g_h4_levels[];
MqlRates          g_h1_rates[];
datetime          g_last_closed_bar_time = 0;

//+------------------------------------------------------------------+
void ClearTradeLineObjects()
  {
   ObjectsDeleteAll(0, MTFSA_TL_PREFIX);
  }

void ClearLadderObjectsOnly()
  {
   ObjectsDeleteAll(0, MTFSA_TL_PREFIX + "L_");
   ObjectsDeleteAll(0, MTFSA_TL_PREFIX + "CF_");
  }

void SetHudLine(const int row, const string text, const color clr)
  {
   string name = MTFSA_TL_PREFIX + StringFormat("HUD_%02d", row);
   bool is_lower = (InpHudCorner == CORNER_LEFT_LOWER || InpHudCorner == CORNER_RIGHT_LOWER);
   bool is_right = (InpHudCorner == CORNER_RIGHT_LOWER || InpHudCorner == CORNER_RIGHT_UPPER);

   ENUM_ANCHOR_POINT anchor = ANCHOR_LEFT_UPPER;
   if(is_lower && !is_right)      anchor = ANCHOR_LEFT_LOWER;
   else if(is_lower && is_right)  anchor = ANCHOR_RIGHT_LOWER;
   else if(!is_lower && is_right) anchor = ANCHOR_RIGHT_UPPER;

   if(ObjectFind(0, name) < 0)
     {
      ObjectCreate(0, name, OBJ_LABEL, 0, 0, 0);
      ObjectSetString(0, name, OBJPROP_FONT, "Consolas");
      ObjectSetInteger(0, name, OBJPROP_FONTSIZE, 8);
      ObjectSetInteger(0, name, OBJPROP_SELECTABLE, false);
      ObjectSetInteger(0, name, OBJPROP_HIDDEN, true);
     }
   ObjectSetInteger(0, name, OBJPROP_CORNER, InpHudCorner);
   ObjectSetInteger(0, name, OBJPROP_ANCHOR, anchor);
   ObjectSetInteger(0, name, OBJPROP_XDISTANCE, 12);
   // Display line 0 at top of block regardless of upper vs lower corner
   int y_dist = is_lower ? (14 + (7 - row) * 14) : (16 + row * 14);
   ObjectSetInteger(0, name, OBJPROP_YDISTANCE, y_dist);
   ObjectSetInteger(0, name, OBJPROP_COLOR, clr);
   ObjectSetString(0, name, OBJPROP_TEXT, text);
  }

color GetLevelColor(const SMtfTradeLevel &lv)
  {
   bool muted = (lv.priority == 0 || !lv.friction_viable);
   switch(lv.role)
     {
      case MTF_ROLE_BUY_TRIGGER:  return muted ? clrMediumSeaGreen : clrLimeGreen;
      case MTF_ROLE_SELL_TRIGGER: return muted ? clrIndianRed      : clrTomato;
      case MTF_ROLE_SUPPORT:      return muted ? clrSteelBlue      : clrDeepSkyBlue;
      case MTF_ROLE_RESISTANCE:   return muted ? clrSandyBrown     : clrOrange;
      case MTF_ROLE_STOP_EXIT:    return muted ? clrMediumOrchid   : clrMagenta;
      case MTF_ROLE_WARN_TP_UP:
      case MTF_ROLE_WARN_TP_DN:
         return (StringFind(lv.tag, "95") >= 0) ? clrCrimson : clrGold;
      default:
         return clrSilver;
     }
  }

void SortLevelsByPriceAsc(SMtfTradeLevel &levels[], const int count)
  {
   for(int i = 0; i < count - 1; i++)
     {
      for(int j = i + 1; j < count; j++)
        {
         if(levels[j].log_price < levels[i].log_price)
           {
            SMtfTradeLevel tmp = levels[i];
            levels[i]          = levels[j];
            levels[j]          = tmp;
           }
        }
     }
  }

void RenderTradeLineLadder(const datetime t0_time,
                           const int bar_sec,
                           const double ref_px,
                           const double tol_log,
                           SMtfTradeLevel &levels[],
                           const int count)
  {
   ClearLadderObjectsOnly();
   if(count <= 0 || bar_sec <= 0)
      return;

   SortLevelsByPriceAsc(levels, count);

   datetime t_left  = t0_time - (datetime)((long)MathMax(2, InpLookbackBars) * (long)bar_sec);
   datetime t_right = t0_time + (datetime)((long)MathMax(4, InpRightExtendBars) * (long)bar_sec);

   // Subtle background confluence bands (merge nearby confluence levels)
   if(InpShowConfluenceBands && tol_log > 0.0)
     {
      int cf_idx = 0;
      int i = 0;
      while(i < count)
        {
         if(levels[i].role <= (int)MTF_ROLE_STOP_EXIT && levels[i].confluence_count >= 2)
           {
            double lo_lp = levels[i].log_price;
            double hi_lp = levels[i].log_price;
            int j = i + 1;
            while(j < count && levels[j].role <= (int)MTF_ROLE_STOP_EXIT &&
                  levels[j].confluence_count >= 2 &&
                  (levels[j].log_price - hi_lp) <= tol_log)
              {
               hi_lp = levels[j].log_price;
               j++;
              }
            double pad = MathMax(0.0012, 0.25 * tol_log);
            double p_lo = MtfSafeExp(lo_lp - pad);
            double p_hi = MtfSafeExp(hi_lp + pad);
            if(MtfIsValid(p_lo) && MtfIsValid(p_hi))
              {
               string rname = MTFSA_TL_PREFIX + StringFormat("CF_%02d", cf_idx++);
               if(ObjectCreate(0, rname, OBJ_RECTANGLE, 0, t_left, p_hi, t_right, p_lo))
                 {
                  ObjectSetInteger(0, rname, OBJPROP_COLOR, clrDarkSlateGray);
                  ObjectSetInteger(0, rname, OBJPROP_FILL, true);
                  ObjectSetInteger(0, rname, OBJPROP_BACK, true);
                  ObjectSetInteger(0, rname, OBJPROP_SELECTABLE, false);
                  ObjectSetInteger(0, rname, OBJPROP_HIDDEN, true);
                 }
              }
            i = j;
           }
         else
           {
            i++;
           }
        }
     }

   // Render lines and staggered right-edge labels
   int slot = 0;
   double prev_lp = -1e100;
   int digits = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);
   if(digits < 0) digits = 2;

   for(int i = 0; i < count; i++)
     {
      SMtfTradeLevel lv = levels[i];
      if(!lv.valid || !MtfIsValid(lv.price))
         continue;

      color clr = GetLevelColor(lv);
      bool is_warn = (lv.role == (int)MTF_ROLE_WARN_TP_UP || lv.role == (int)MTF_ROLE_WARN_TP_DN);

      ENUM_LINE_STYLE style = STYLE_DASH;
      int width = 1;
      if(is_warn)
        {
         style = STYLE_DASHDOT;
         width = 1;
        }
      else if(lv.priority == 2 && lv.friction_viable)
        {
         style = STYLE_SOLID;
         width = (lv.confluence_count >= 2) ? 3 : 2;
        }
      else if(lv.priority == 1 && lv.friction_viable)
        {
         style = STYLE_DASH;
         width = (lv.confluence_count >= 2) ? 2 : 1;
        }
      else
        {
         style = STYLE_DOT;
         width = 1;
        }

      string lname = MTFSA_TL_PREFIX + StringFormat("L_SEG_%02d", i);
      if(ObjectCreate(0, lname, OBJ_TREND, 0, t_left, lv.price, t_right, lv.price))
        {
         ObjectSetInteger(0, lname, OBJPROP_RAY_RIGHT, false);
         ObjectSetInteger(0, lname, OBJPROP_RAY_LEFT, false);
         ObjectSetInteger(0, lname, OBJPROP_COLOR, clr);
         ObjectSetInteger(0, lname, OBJPROP_STYLE, style);
         ObjectSetInteger(0, lname, OBJPROP_WIDTH, width);
         ObjectSetInteger(0, lname, OBJPROP_SELECTABLE, false);
         ObjectSetInteger(0, lname, OBJPROP_HIDDEN, true);
         ObjectSetInteger(0, lname, OBJPROP_BACK, false);
        }

      // Stagger labels horizontally when adjacent levels are within 0.4% log-price
      if((lv.log_price - prev_lp) <= 0.004)
         slot = (slot + 1) % 2;
      else
         slot = 0;
      prev_lp = lv.log_price;

      datetime t_lbl = t_right + (datetime)((long)(slot * 6 + 1) * (long)bar_sec);
      string p_mark = (lv.priority == 2 && !is_warn) ? "*" : "";
      string c_mark = (lv.confluence_count >= 2) ? StringFormat(" [x%d]", lv.confluence_count) : "";
      string f_mark = lv.friction_viable ? "" : " (!F)";
      string lbl_txt = StringFormat("%s%s %s (%+.1f%%)%s%s",
                                    p_mark, lv.tag,
                                    DoubleToString(lv.price, digits),
                                    lv.dist_pct, c_mark, f_mark);

      string tname = MTFSA_TL_PREFIX + StringFormat("L_TXT_%02d", i);
      if(ObjectCreate(0, tname, OBJ_TEXT, 0, t_lbl, lv.price))
        {
         ObjectSetString(0, tname, OBJPROP_TEXT, lbl_txt);
         ObjectSetString(0, tname, OBJPROP_FONT, "Consolas");
         ObjectSetInteger(0, tname, OBJPROP_FONTSIZE, (lv.priority == 2 || lv.confluence_count >= 2) ? 8 : 7);
         ObjectSetInteger(0, tname, OBJPROP_COLOR, clr);
         ObjectSetInteger(0, tname, OBJPROP_ANCHOR, ANCHOR_LEFT);
         ObjectSetInteger(0, tname, OBJPROP_SELECTABLE, false);
         ObjectSetInteger(0, tname, OBJPROP_HIDDEN, true);
        }
     }
  }

string _DirLabel(const int d)
  {
   if(d > 0) return "L";
   if(d < 0) return "S";
   return "-";
  }

//+------------------------------------------------------------------+
int OnInit()
  {
   if(InpConeHorizonBars < 4 || InpLookbackBars < 2 || InpRightExtendBars < 4)
      return(INIT_PARAMETERS_INCORRECT);
   g_last_closed_bar_time = 0;
   IndicatorSetString(INDICATOR_SHORTNAME, "MTF_SA_TradeLines_Overlay(v1.00)");
   return(INIT_SUCCEEDED);
  }

//+------------------------------------------------------------------+
void OnDeinit(const int reason)
  {
   ClearTradeLineObjects();
  }

//+------------------------------------------------------------------+
int OnCalculate(const int rates_total,
                const int prev_calculated,
                const datetime &time[],
                const double &open[],
                const double &high[],
                const double &low[],
                const double &close[],
                const long &tick_volume[],
                const long &volume[],
                const int &spread[])
  {
   if(rates_total < 20)
      return(0);

   ArraySetAsSeries(time, false);
   ArraySetAsSeries(close, false);

   int t0 = rates_total - 2; // strictly closed chart bar (non-repainting)
   if(prev_calculated > 0 && time[t0] == g_last_closed_bar_time)
      return(rates_total);

   int bar_sec = PeriodSeconds((ENUM_TIMEFRAMES)_Period);
   if(bar_sec <= 0)
      bar_sec = 3600;

   // Exact close timestamp of bar t0 (matches forming bar open time time[rates_total - 1])
   datetime closed_cutoff = time[t0] + (datetime)bar_sec;
   double   ref_px        = close[t0];
   double   ref_lc        = MtfSafeLog(ref_px);
   if(!MtfIsValid(ref_lc))
      return(rates_total);

   // Copy strictly chronological HTF series (cap sizes for speed & full Z_233/D1 warmup)
   int d1_avail = Bars(_Symbol, PERIOD_D1);
   int h4_avail = Bars(_Symbol, PERIOD_H4);
   int h1_avail = Bars(_Symbol, PERIOD_H1);

   int n_d1 = (d1_avail > 0) ? CopyRatesChronological(_Symbol, PERIOD_D1, 0, MathMin(400, d1_avail), g_d1_rates) : 0;
   int n_h4 = (h4_avail > 0) ? CopyRatesChronological(_Symbol, PERIOD_H4, 0, MathMin(600, h4_avail), g_h4_rates) : 0;
   int n_h1 = (h1_avail > 0) ? CopyRatesChronological(_Symbol, PERIOD_H1, 0, MathMin(2400, h1_avail), g_h1_rates) : 0;

   int d1_idx = (n_d1 > 0) ? FindLastClosedBarIndex(g_d1_rates, PERIOD_D1, closed_cutoff) : -1;
   int h4_idx = (n_h4 > 0) ? FindLastClosedBarIndex(g_h4_rates, PERIOD_H4, closed_cutoff) : -1;
   int h1_idx = (n_h1 > 0) ? FindLastClosedBarIndex(g_h1_rates, PERIOD_H1, closed_cutoff) : -1;

   // --- 1D MacroBox Core ---
   SDailyCoreState d1_st;
   ResetDailyCoreState(d1_st);
   if(d1_idx >= 0)
     {
      ComputeDailyCoreSeries(g_d1_rates, g_d1_core);
      if(d1_idx < ArraySize(g_d1_core))
         d1_st = g_d1_core[d1_idx];
     }

   // --- 4H Swing / Confirm / SMA55 ---
   SReversalLevels4H h4_lv;
   ResetReversalLevels4H(h4_lv);
   if(h4_idx >= 0)
     {
      Compute4HLevelsSeries(g_h4_rates, g_h4_levels, 55, 13, 21, 20);
      if(h4_idx < ArraySize(g_h4_levels))
         h4_lv = g_h4_levels[h4_idx];
     }

   // --- 1H Pure-ZLEMA 55/89/144/233 + Student-t 80/95% Cone + CS32_F6 / CS35_V4 / V1 ---
   double z55 = EMPTY_VALUE, z89 = EMPTY_VALUE, z144 = EMPTY_VALUE, z233 = EMPTY_VALUE;
   double sig55 = EMPTY_VALUE, sig89 = EMPTY_VALUE, sig144 = EMPTY_VALUE, sig233 = EMPTY_VALUE;
   double sq144 = EMPTY_VALUE, atr20_h1 = EMPTY_VALUE;
   double rwp144_end = EMPTY_VALUE, cone_w80 = 0.0, cone_w95 = 0.0;
   double f6_l = 1.0, f6_s = 1.0, v4_l = 1.0, v4_s = 1.0;
   bool   has_room = false;
   SZlemaPairSnapshot pair_pm;
   ResetZlemaPairSnapshot(pair_pm);
   SRwPriceRoomResult room_pm;
   ResetRwPriceRoomResult(room_pm);

   if(h1_idx >= 0 && n_h1 > 20)
     {
      double lc_h1[], tr_h1[], atr_arr_h1[];
      ArrayResize(lc_h1, n_h1);
      ArraySetAsSeries(lc_h1, false);
      for(int i = 0; i < n_h1; i++)
         lc_h1[i] = MtfSafeLog(g_h1_rates[i].close);

      CalcZlemaLogTrueRangeSeries(g_h1_rates, tr_h1);
      CalcLogAtrSeries(g_h1_rates, 20, atr_arr_h1);
      atr20_h1 = atr_arr_h1[h1_idx];

      double z8_arr[];
      double z55_a[], a55[], s55[], v55[], ac55[], d55[];
      double z89_a[], a89[], s89[], v89[], ac89[], d89[];
      double z144_a[], a144[], s144[], v144[], ac144[], d144[];
      double z233_a[], a233[], s233[], v233[], ac233[], d233[];

      CalcZlemaLogSeries(lc_h1, 8, z8_arr, true);
      CalcZlemaScaleSeries(lc_h1, tr_h1, 55,  z55_a,  a55,  s55,  v55,  ac55,  d55);
      CalcZlemaScaleSeries(lc_h1, tr_h1, 89,  z89_a,  a89,  s89,  v89,  ac89,  d89);
      CalcZlemaScaleSeries(lc_h1, tr_h1, 144, z144_a, a144, s144, v144, ac144, d144);
      CalcZlemaScaleSeries(lc_h1, tr_h1, 233, z233_a, a233, s233, v233, ac233, d233);

      z55    = z55_a[h1_idx];   sig55  = s55[h1_idx];
      z89    = z89_a[h1_idx];   sig89  = s89[h1_idx];
      z144   = z144_a[h1_idx];  sig144 = s144[h1_idx];
      z233   = z233_a[h1_idx];  sig233 = s233[h1_idx];

      CalcZlemaPairStateAtBar(lc_h1, z144_a, s144, v144, z233_a, v233, 144, h1_idx, pair_pm);

      int h_proj = MathMax(4, MathMin(144, InpConeHorizonBars));
      double rwp_c[], rwp_p[];
      has_room = CalcRwPriceParentRoom(lc_h1, z144_a, z233_a, sig144, pair_pm.order_sign,
                                       h1_idx, 144, 233, h_proj, 0.50, room_pm, rwp_c, rwp_p);
      if(has_room && ArraySize(rwp_c) > h_proj)
        {
         rwp144_end = rwp_c[h_proj];
         cone_w80   = CalcReachConeHalfWidth(InpConeQ80Mult, sig144, h_proj, h_proj, 0.80, InpConeUseStudentT);
         cone_w95   = CalcReachConeHalfWidth(InpConeQ80Mult, sig144, h_proj, h_proj, 0.95, InpConeUseStudentT);
        }

      double bb_mid[], bb_std[], sq_pct_arr[], stoch_d[];
      CalcLogBbAndSqPctSeries(lc_h1, 144, bb_mid, bb_std, sq_pct_arr, 2.0);
      CalcStochDCausalSeries(g_h1_rates, lc_h1, 144, stoch_d);
      sq144 = sq_pct_arr[h1_idx];

      int d144_lag = MathMax(1, (int)MathRound(144.0 / 5.0));
      double z_in_bb = CalcZInBbRaw(z144, bb_mid[h1_idx], bb_std[h1_idx], 2.0);
      double d_stoch = (h1_idx >= d144_lag && MtfIsValid(stoch_d[h1_idx]) && MtfIsValid(stoch_d[h1_idx - d144_lag]))
                       ? (stoch_d[h1_idx] - stoch_d[h1_idx - d144_lag]) : EMPTY_VALUE;
      double v8      = (h1_idx >= 1 && MtfIsValid(z8_arr[h1_idx]) && MtfIsValid(z8_arr[h1_idx - 1]))
                       ? (z8_arr[h1_idx] - z8_arr[h1_idx - 1]) : EMPTY_VALUE;

      f6_l = CalcCs32F6ExhaustDamp( 1, z_in_bb, d_stoch);
      f6_s = CalcCs32F6ExhaustDamp(-1, z_in_bb, d_stoch);
      v4_l = CalcCs35V4RoleMult( 1, sq144, v8, (double)pair_pm.order_sign, InpV4LowSqThr, InpV4HighSqThr);
      v4_s = CalcCs35V4RoleMult(-1, sq144, v8, (double)pair_pm.order_sign, InpV4LowSqThr, InpV4HighSqThr);
     }

   double tol_log = (MtfIsValid(atr20_h1) && atr20_h1 > MTF_EPS)
                    ? (InpConfluenceTolAtr1H * atr20_h1)
                    : (0.005 * MathMax(InpConfluenceTolAtr1H, 0.1));

   SMtfTradeLevel levels[];
   int n_levels = BuildMtfTradeLevelLadder(ref_lc, d1_st, h4_lv, Inp4HConfirmAtr,
                                           z55, z89, z144, z233,
                                           sig55, sig89, sig144, sig233,
                                           rwp144_end, cone_w80, cone_w95,
                                           sq144, InpFrictionRtFee, InpFrictionMinMult,
                                           tol_log,
                                           InpShow1DLevels, InpShow4HLevels,
                                           InpShow1HZlemaLevels, InpShow1HConeWarn,
                                           levels,
                                           InpV4LowSqThr, InpV4HighSqThr);

   RenderTradeLineLadder(time[t0], bar_sec, ref_px, tol_log, levels, n_levels);

   if(InpShowHud)
     {
      int conf_hits = 0;
      for(int i = 0; i < n_levels; i++)
        {
         if(levels[i].role <= (int)MTF_ROLE_STOP_EXIT && levels[i].confluence_count >= 2)
            conf_hits++;
        }

      SMtfTradeLevel near_buy, near_sell;
      bool has_buy  = FindNearestDirectionalLevel(levels, n_levels, ref_lc,  1, near_buy);
      bool has_sell = FindNearestDirectionalLevel(levels, n_levels, ref_lc, -1, near_sell);

      string reg_str = "WARMING";
      color  reg_clr = clrSilver;
      if(MtfIsValid(sq144))
        {
         if(sq144 <= InpV4LowSqThr)
           { reg_str = "LOW (Primary: 1H_TACT/4H | 1D Muted)"; reg_clr = clrGold; }
         else if(sq144 > InpV4HighSqThr)
           { reg_str = "HIGH (Primary: 1D/1H_MAC/4H | NO FADE!)"; reg_clr = clrTomato; }
         else
           { reg_str = "MID (Primary: 4H/1H_MACRO)"; reg_clr = clrDeepSkyBlue; }
        }

      datetime utc_t0 = MtfBrokerToUtc(time[t0], InpBrokerUtcOffsetHours);
      int digits = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);
      if(digits < 0) digits = 2;

      SetHudLine(0, StringFormat("MTF TradeLines v1.00 | %s/%s | UTC %s | %d lvls",
                                 MtfFormatSymbolLabel(_Symbol),
                                 MtfTimeframeToString((ENUM_TIMEFRAMES)_Period),
                                 MtfFormatUtcIso(utc_t0), n_levels), clrWhite);
      SetHudLine(1, StringFormat("Regime sq144=%s : %s",
                                 MtfIsValid(sq144) ? StringFormat("%.2f", sq144) : "n/a", reg_str), reg_clr);
      SetHudLine(2, StringFormat("1D Core: A3=%s E3=%s Exp=%+.2f | 4H Cand=%s",
                                 _DirLabel(d1_st.pos_a3), _DirLabel(d1_st.pos_e3), d1_st.cs14_core_exposure,
                                 _DirLabel(h4_lv.cand_dir)), clrSilver);
      SetHudLine(3, StringFormat("1H Z144/233: %s os=%+d | RW_Room=%s",
                                 ZlemaPairStateToString(pair_pm.state_id), pair_pm.order_sign,
                                 has_room ? StringFormat("%+.2fs", room_pm.rw_parent_room) : "n/a"),
                 pair_pm.order_sign > 0 ? clrLimeGreen : (pair_pm.order_sign < 0 ? clrTomato : clrSilver));
      SetHudLine(4, StringFormat("Nearest BUY/SUP : %s",
                                 has_buy ? StringFormat("%s @ %s (%+.2f%%) [x%d]",
                                                        near_buy.tag, DoubleToString(near_buy.price, digits),
                                                        near_buy.dist_pct, near_buy.confluence_count) : "none"),
                 clrLimeGreen);
      SetHudLine(5, StringFormat("Nearest SELL/RES: %s",
                                 has_sell ? StringFormat("%s @ %s (%+.2f%%) [x%d]",
                                                         near_sell.tag, DoubleToString(near_sell.price, digits),
                                                         near_sell.dist_pct, near_sell.confluence_count) : "none"),
                 clrTomato);
      SetHudLine(6, StringFormat("Rules: V4(L=x%.2f S=x%.2f) F6(L=x%.2f S=x%.2f) | ConfLvls=%d",
                                 v4_l, v4_s, f6_l, f6_s, conf_hits),
                 conf_hits > 0 ? clrAqua : clrSilver);

      bool v1_neg = has_room && ShouldCs35V1LowVolRwLock(sq144, 1.50, room_pm.rw_parent_room, InpV1LowVolSqThr, 1.50);
      string tail_note = (MtfIsValid(sq144) && sq144 > InpV4HighSqThr)
                         ? "WARN: HighVol 81.6% cont. -> Use TP80/95 as EXIT only"
                         : StringFormat("SkewPrior=%s | V1=%s",
                                        CalcVolRegimeSkewTag(sq144, InpV4LowSqThr, InpV4HighSqThr),
                                        (MtfIsValid(sq144) && sq144 > InpV1LowVolSqThr) ? "HANDS-OFF"
                                        : (v1_neg ? "WALL_NEG" : "ARMED"));
      SetHudLine(7, tail_note, (MtfIsValid(sq144) && sq144 > InpV4HighSqThr) ? clrDarkOrange : clrGold);
     }

   g_last_closed_bar_time = time[t0];
   return(rates_total);
  }
//+------------------------------------------------------------------+
