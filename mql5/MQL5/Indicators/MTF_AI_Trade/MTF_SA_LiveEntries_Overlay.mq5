//+------------------------------------------------------------------+
//|                                   MTF_SA_LiveEntries_Overlay.mq5 |
//|   Phase 5.3 (方式B): Real-Time Multi-Perspective Entry Arrows    |
//|   1D Core + 4H Confirm + 1H Pure-ZLEMA 55/89 + V4/F6 Multipliers |
//+------------------------------------------------------------------+
#property copyright "MTF_AI_Trade"
#property version   "1.20"
#property description "Phase 5.5 (方式B v1.20): Non-repainting causal entry arrows across 1D Core, 4H Confirm, and 1H Pure-ZLEMA 55/89 tactical reclaim."
#property description "Upgrades early-stop overlay to CS-37 universal scale-covariant E1/E5a (0.55*sigma(S0), c_T*S0) across 1D (S21/144) and 4H (S5/34) (HUD: CORNER_LEFT_UPPER)."
#property indicator_chart_window
#property indicator_buffers 6
#property indicator_plots   6

//--- Plot 1: 1D Core BUY
#property indicator_label1  "1D Core BUY"
#property indicator_type1   DRAW_ARROW
#property indicator_color1  clrLime
#property indicator_width1  2

//--- Plot 2: 1D Core SELL
#property indicator_label2  "1D Core SELL"
#property indicator_type2   DRAW_ARROW
#property indicator_color2  clrTomato
#property indicator_width2  2

//--- Plot 3: 4H Confirm BUY
#property indicator_label3  "4H Confirm BUY"
#property indicator_type3   DRAW_ARROW
#property indicator_color3  clrSpringGreen
#property indicator_width3  2

//--- Plot 4: 4H Confirm SELL
#property indicator_label4  "4H Confirm SELL"
#property indicator_type4   DRAW_ARROW
#property indicator_color4  clrOrangeRed
#property indicator_width4  2

//--- Plot 5: 1H ZLEMA BUY
#property indicator_label5  "1H ZLEMA BUY"
#property indicator_type5   DRAW_ARROW
#property indicator_color5  clrAqua
#property indicator_width5  1

//--- Plot 6: 1H ZLEMA SELL
#property indicator_label6  "1H ZLEMA SELL"
#property indicator_type6   DRAW_ARROW
#property indicator_color6  clrGold
#property indicator_width6  1

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>
#include <MTF_AI_Trade/Core/CausalSync.mqh>
#include <MTF_AI_Trade/Features/LogAtrAndHarRv.mqh>
#include <MTF_AI_Trade/Features/DropoutAndSwingLevels.mqh>
#include <MTF_AI_Trade/Features/ZlemaSrField.mqh>
#include <MTF_AI_Trade/Execution/DailyCoreSignals.mqh>
#include <MTF_AI_Trade/Features/MtfTradeLevels.mqh>
#include <MTF_AI_Trade/Execution/MtfEntrySignals.mqh>

input int              InpBrokerUtcOffsetHours = 0;                 // Broker Server Time - UTC (hours)
input bool             InpShow1DEntries        = true;              // Plot 1D Core BUY/SELL Arrows
input bool             InpShow4HEntries        = true;              // Plot 4H Confirm BUY/SELL Arrows
input bool             InpShow1HEntries        = true;              // Plot 1H Pure-ZLEMA 55/89 BUY/SELL Arrows
input double           Inp4HConfirmAtr         = 0.75;              // 4H Confirm Distance (4H ATR20 units)
input bool             InpFilterByV4F6         = false;             // Hide Entries Where V4*F6 < 0.99
input int              InpMinGapBars1H         = 12;                // Cooldown Between 1H Signals (H1 bars)
input int              InpMinGapBars4H         = 6;                 // Cooldown Between 4H Signals (chart bars)
input double           InpFrictionRtFee        = 0.0040;            // Round-Trip Friction Fee (0.0040 = 40bps)
input double           InpFrictionMinMult      = 8.0;               // Minimum Volatility/Friction Multiple (8x)
input int              InpMaxBarsToProcess     = 4000;              // Max Chart Bars to Scan
input bool             InpShowRecentLabels     = true;              // Draw Multiplier Tags on Recent Signals
input int              InpMaxRecentLabels      = 30;                // Max Recent Signal Labels
input bool             InpShowHud              = true;              // Show Compact Summary HUD
input ENUM_BASE_CORNER InpHudCorner            = CORNER_LEFT_UPPER; // HUD Corner (avoids other overlays)
input double           InpV4LowSqThr           = 0.30;              // CS35_V4 Low-Vol Regime Threshold
input double           InpV4HighSqThr          = 0.70;              // CS35_V4 High-Vol Regime Threshold
input bool             InpShowScaleCovStop     = true;              // Draw CS-37 Scale-Covariant Stop (1D S21)
input bool             InpShowScaleCov4HStop   = true;              // Draw CS-37 Scale-Covariant Stop (4H S5)
input double           InpChaseParentPosThr    = 1.00;              // Chase Gate: Parent BB pos >= (144h / 34h)
input double           InpChasePreSigThr       = 0.65;              // Chase Gate: Pre-Move / sigma(S0) >=
input double           InpScaleCovSigmaMult    = 0.55;              // Early-Stop Distance (c_sig * sigma(S0))
input double           InpScaleCovWinMult      = 1.00;              // Active Window Mult (1.0=E5a 21h/5h, 1.5=31.5h)

#define MTFSA_LE_PREFIX "MTFSA_LE_"

struct SRecentEntryLabel
  {
   datetime time;
   double   price;
   string   text;
   color    clr;
   bool     is_buy;
  };

struct SScaleCovStopSegment
  {
   datetime t_start;
   datetime t_end;
   double   stop_px;
   int      sig_dir;
   int      scale_h;
   bool     hit;
   datetime hit_time;
   double   parent_pos;
   double   pre_sig;
  };

//--- Indicator buffers (chronological)
double Buf1DBuy[];
double Buf1DSell[];
double Buf4HBuy[];
double Buf4HSell[];
double Buf1HBuy[];
double Buf1HSell[];

//--- Cached HTF arrays
MqlRates          g_d1_rates[];
SDailyCoreState   g_d1_core[];
MqlRates          g_h4_rates[];
SReversalLevels4H g_h4_levels[];
MqlRates          g_h1_rates[];
datetime          g_last_closed_bar_time = 0;

//+------------------------------------------------------------------+
void ClearLiveEntryObjects()
  {
   ObjectsDeleteAll(0, MTFSA_LE_PREFIX);
  }

void ClearEntryLabelsOnly()
  {
   ObjectsDeleteAll(0, MTFSA_LE_PREFIX + "LBL_");
   ObjectsDeleteAll(0, MTFSA_LE_PREFIX + "SC_");
  }

void PushScaleCovSegment(SScaleCovStopSegment &ring[],
                         int &ring_cnt,
                         const datetime t_start,
                         const datetime t_end,
                         const double stop_px,
                         const int sig_dir,
                         const int scale_h,
                         const bool hit,
                         const datetime hit_time,
                         const double parent_pos,
                         const double pre_sig)
  {
   int cap = MathMax(1, InpMaxRecentLabels);
   int dst = ring_cnt;
   if(ring_cnt < cap)
     {
      ArrayResize(ring, ring_cnt + 1);
      ring_cnt++;
     }
   else
     {
      for(int k = 1; k < cap; k++)
         ring[k - 1] = ring[k];
      dst = cap - 1;
     }
   ring[dst].t_start    = t_start;
   ring[dst].t_end      = t_end;
   ring[dst].stop_px    = stop_px;
   ring[dst].sig_dir    = sig_dir;
   ring[dst].scale_h    = scale_h;
   ring[dst].hit        = hit;
   ring[dst].hit_time   = hit_time;
   ring[dst].parent_pos = parent_pos;
   ring[dst].pre_sig    = pre_sig;
  }

void SetHudLine(const int row, const string text, const color clr)
  {
   string name = MTFSA_LE_PREFIX + StringFormat("HUD_%02d", row);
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
   int y_dist = is_lower ? (14 + (4 - row) * 14) : (22 + row * 14);
   ObjectSetInteger(0, name, OBJPROP_YDISTANCE, y_dist);
   ObjectSetInteger(0, name, OBJPROP_COLOR, clr);
   ObjectSetString(0, name, OBJPROP_TEXT, text);
  }

void PushRecentLabel(SRecentEntryLabel &ring[],
                     int &ring_cnt,
                     const datetime tm,
                     const double px,
                     const string txt,
                     const color clr,
                     const bool is_buy)
  {
   int cap = MathMax(1, InpMaxRecentLabels);
   if(ring_cnt < cap)
     {
      ArrayResize(ring, ring_cnt + 1);
      ring[ring_cnt].time   = tm;
      ring[ring_cnt].price  = px;
      ring[ring_cnt].text   = txt;
      ring[ring_cnt].clr    = clr;
      ring[ring_cnt].is_buy = is_buy;
      ring_cnt++;
      return;
     }
   for(int k = 1; k < cap; k++)
      ring[k - 1] = ring[k];
   ring[cap - 1].time   = tm;
   ring[cap - 1].price  = px;
   ring[cap - 1].text   = txt;
   ring[cap - 1].clr    = clr;
   ring[cap - 1].is_buy = is_buy;
  }

void ClearAllBuffersAt(const int idx)
  {
   Buf1DBuy[idx]  = EMPTY_VALUE;
   Buf1DSell[idx] = EMPTY_VALUE;
   Buf4HBuy[idx]  = EMPTY_VALUE;
   Buf4HSell[idx] = EMPTY_VALUE;
   Buf1HBuy[idx]  = EMPTY_VALUE;
   Buf1HSell[idx] = EMPTY_VALUE;
  }

//+------------------------------------------------------------------+
int OnInit()
  {
   SetIndexBuffer(0, Buf1DBuy,  INDICATOR_DATA);
   SetIndexBuffer(1, Buf1DSell, INDICATOR_DATA);
   SetIndexBuffer(2, Buf4HBuy,  INDICATOR_DATA);
   SetIndexBuffer(3, Buf4HSell, INDICATOR_DATA);
   SetIndexBuffer(4, Buf1HBuy,  INDICATOR_DATA);
   SetIndexBuffer(5, Buf1HSell, INDICATOR_DATA);

   for(int p = 0; p < 6; p++)
      PlotIndexSetDouble(p, PLOT_EMPTY_VALUE, EMPTY_VALUE);

   PlotIndexSetInteger(0, PLOT_ARROW, 233);
   PlotIndexSetInteger(1, PLOT_ARROW, 234);
   PlotIndexSetInteger(2, PLOT_ARROW, 241);
   PlotIndexSetInteger(3, PLOT_ARROW, 242);
   PlotIndexSetInteger(4, PLOT_ARROW, 225);
   PlotIndexSetInteger(5, PLOT_ARROW, 226);

   ArraySetAsSeries(Buf1DBuy,  false);
   ArraySetAsSeries(Buf1DSell, false);
   ArraySetAsSeries(Buf4HBuy,  false);
   ArraySetAsSeries(Buf4HSell, false);
   ArraySetAsSeries(Buf1HBuy,  false);
   ArraySetAsSeries(Buf1HSell, false);

   g_last_closed_bar_time = 0;
   IndicatorSetString(INDICATOR_SHORTNAME, "MTF_SA_LiveEntries_Overlay(v1.20)");
   return(INIT_SUCCEEDED);
  }

//+------------------------------------------------------------------+
void OnDeinit(const int reason)
  {
   ClearLiveEntryObjects();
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
   ArraySetAsSeries(high, false);
   ArraySetAsSeries(low, false);
   ArraySetAsSeries(close, false);

   int t0 = rates_total - 2; // strictly closed bar (non-repainting)
   if(prev_calculated > 0 && time[t0] == g_last_closed_bar_time)
     {
      ClearAllBuffersAt(rates_total - 1);
      return(rates_total);
     }

   int bar_sec = PeriodSeconds((ENUM_TIMEFRAMES)_Period);
   if(bar_sec <= 0)
      bar_sec = 3600;

   int start_i = MathMax(1, rates_total - MathMax(200, InpMaxBarsToProcess));
   for(int i = 0; i < rates_total; i++)
      ClearAllBuffersAt(i);

   int d1_avail = Bars(_Symbol, PERIOD_D1);
   int h4_avail = Bars(_Symbol, PERIOD_H4);
   int h1_avail = Bars(_Symbol, PERIOD_H1);

   int n_d1 = (d1_avail > 0) ? CopyRatesChronological(_Symbol, PERIOD_D1, 0, MathMin(800, d1_avail), g_d1_rates) : 0;
   int n_h4 = (h4_avail > 0) ? CopyRatesChronological(_Symbol, PERIOD_H4, 0, MathMin(2000, h4_avail), g_h4_rates) : 0;
   int n_h1 = (h1_avail > 0) ? CopyRatesChronological(_Symbol, PERIOD_H1, 0, MathMin(6000, h1_avail), g_h1_rates) : 0;

   if(n_d1 > 2) ComputeDailyCoreSeries(g_d1_rates, g_d1_core);
   else         ArrayResize(g_d1_core, 0);

   if(n_h4 > 2) Compute4HLevelsSeries(g_h4_rates, g_h4_levels, 55, 13, 21, 20);
   else         ArrayResize(g_h4_levels, 0);

   double lc_h1[], tr_h1[], atr5_h1[], atr20_h1[], atr21_h1[];
   double z8_a[];
   double z55_a[], a55[], s55[], v55[], ac55[], d55[];
   double z89_a[], a89[], s89[], v89[], ac89[], d89[];
   double z144_a[], a144[], s144[], v144[], ac144[], d144[];
   double z233_a[], a233[], s233[], v233[], ac233[], d233[];
   double bb_mid[], bb_std[], sq144_a[], stoch_d[];
   double bb34_mid[], bb34_std[], sq34_a[];

   if(n_h1 > 20)
     {
      ArrayResize(lc_h1, n_h1);
      ArraySetAsSeries(lc_h1, false);
      for(int i = 0; i < n_h1; i++)
         lc_h1[i] = MtfSafeLog(g_h1_rates[i].close);

      CalcZlemaLogTrueRangeSeries(g_h1_rates, tr_h1);
      CalcLogAtrSeries(g_h1_rates, 5, atr5_h1);
      CalcLogAtrSeries(g_h1_rates, 20, atr20_h1);
      CalcLogAtrSeries(g_h1_rates, 21, atr21_h1);
      CalcZlemaLogSeries(lc_h1, 8, z8_a, true);
      CalcZlemaScaleSeries(lc_h1, tr_h1, 55,  z55_a,  a55,  s55,  v55,  ac55,  d55);
      CalcZlemaScaleSeries(lc_h1, tr_h1, 89,  z89_a,  a89,  s89,  v89,  ac89,  d89);
      CalcZlemaScaleSeries(lc_h1, tr_h1, 144, z144_a, a144, s144, v144, ac144, d144);
      CalcZlemaScaleSeries(lc_h1, tr_h1, 233, z233_a, a233, s233, v233, ac233, d233);
      CalcLogBbAndSqPctSeries(lc_h1, 34,  bb34_mid, bb34_std, sq34_a,  2.0);
      CalcLogBbAndSqPctSeries(lc_h1, 144, bb_mid,   bb_std,   sq144_a, 2.0);
      CalcStochDCausalSeries(g_h1_rates, lc_h1, 144, stoch_d);
     }

   long d1_sec = (long)PeriodSeconds(PERIOD_D1);
   long h4_sec = (long)PeriodSeconds(PERIOD_H4);
   long h1_sec = (long)PeriodSeconds(PERIOD_H1);

   datetime init_cutoff = time[start_i] + (datetime)bar_sec;
   int d1_p = (ArraySize(g_d1_core)   > 0) ? FindLastClosedBarIndex(g_d1_rates, PERIOD_D1, init_cutoff) : -1;
   int h4_p = (ArraySize(g_h4_levels) > 0) ? FindLastClosedBarIndex(g_h4_rates, PERIOD_H4, init_cutoff) : -1;
   int h1_p = (n_h1 > 20)                  ? FindLastClosedBarIndex(g_h1_rates, PERIOD_H1, init_cutoff) : -1;

   int prev_d1_p = d1_p;
   int prev_h1_p = h1_p;
   int last_h4_sig_bar = -100000;
   int last_h1_sig_idx = -100000;
   int d144_lag = MathMax(1, (int)MathRound(144.0 / 5.0));

   int cnt_1d = 0, cnt_1d_ch = 0, cnt_4h = 0, cnt_4h_ch = 0, cnt_1h = 0;
   string last_sig_desc = "none";
   SRecentEntryLabel ring[];
   int ring_cnt = 0;
   SScaleCovStopSegment sc_ring[];
   int sc_cnt = 0;

   SZlemaPairSnapshot pair_55_89, pair_144_233;
   ResetZlemaPairSnapshot(pair_55_89);
   ResetZlemaPairSnapshot(pair_144_233);
   if(h1_p >= 1)
     {
      CalcZlemaPairStateAtBar(lc_h1, z55_a,  s55,  v55,  z89_a,  v89,  55,  h1_p, pair_55_89);
      CalcZlemaPairStateAtBar(lc_h1, z144_a, s144, v144, z233_a, v233, 144, h1_p, pair_144_233);
     }

   for(int i = start_i; i <= t0; i++)
     {
      long bar_end = (long)time[i] + (long)bar_sec;
      while(d1_p + 1 < ArraySize(g_d1_core) && (long)g_d1_rates[d1_p + 1].time + d1_sec <= bar_end)
         d1_p++;
      while(h4_p + 1 < ArraySize(g_h4_levels) && (long)g_h4_rates[h4_p + 1].time + h4_sec <= bar_end)
         h4_p++;
      while(n_h1 > 20 && h1_p + 1 < n_h1 && (long)g_h1_rates[h1_p + 1].time + h1_sec <= bar_end)
         h1_p++;

      bool new_d1 = (d1_p != prev_d1_p);
      bool new_h1 = (h1_p != prev_h1_p);
      if(new_h1 && h1_p >= 1)
        {
         CalcZlemaPairStateAtBar(lc_h1, z55_a,  s55,  v55,  z89_a,  v89,  55,  h1_p, pair_55_89);
         CalcZlemaPairStateAtBar(lc_h1, z144_a, s144, v144, z233_a, v233, 144, h1_p, pair_144_233);
        }

      double atr_ref = (h1_p >= 0 && h1_p < ArraySize(atr20_h1) && MtfIsValid(atr20_h1[h1_p]))
                       ? MathMax(atr20_h1[h1_p], 0.002) : 0.005;
      double sq144_v = (h1_p >= 0 && h1_p < ArraySize(sq144_a)) ? sq144_a[h1_p] : EMPTY_VALUE;
      double v8_v    = (h1_p >= 1 && MtfIsValid(z8_a[h1_p]) && MtfIsValid(z8_a[h1_p - 1]))
                       ? (z8_a[h1_p] - z8_a[h1_p - 1]) : EMPTY_VALUE;
      double z_bb_v  = (h1_p >= 0 && h1_p < ArraySize(bb_mid))
                       ? CalcZInBbRaw(z144_a[h1_p], bb_mid[h1_p], bb_std[h1_p], 2.0) : EMPTY_VALUE;
      double d_st_v  = (h1_p >= d144_lag && MtfIsValid(stoch_d[h1_p]) && MtfIsValid(stoch_d[h1_p - d144_lag]))
                       ? (stoch_d[h1_p] - stoch_d[h1_p - d144_lag]) : EMPTY_VALUE;
      double os144_v = (double)pair_144_233.order_sign;

      double cur_lc  = MtfSafeLog(close[i]);
      double prev_lc = MtfSafeLog(close[i - 1]);

      // --- 1D Core Entry (fires once on new closed D1 bar) ---
      if(InpShow1DEntries && new_d1 && d1_p >= 1 && prev_d1_p >= 0)
        {
         int s1d = Eval1DCoreEntrySignal(g_d1_core[d1_p - 1], g_d1_core[d1_p]);
         if(s1d != 0)
           {
            double mult = CalcLiveEntryEffectiveMult(s1d, sq144_v, v8_v, os144_v, z_bb_v, d_st_v, InpV4LowSqThr, InpV4HighSqThr);
            if(!InpFilterByV4F6 || mult >= 0.99)
              {
               double y_px = (s1d > 0) ? (low[i] * MathExp(-0.65 * atr_ref)) : (high[i] * MathExp(0.65 * atr_ref));
               if(s1d > 0) Buf1DBuy[i]  = y_px;
               else        Buf1DSell[i] = y_px;
               cnt_1d++;
               double sig21 = (h1_p >= 0 && h1_p < ArraySize(atr21_h1))
                              ? CalcScaleCovSigma(atr21_h1[h1_p], 21) : EMPTY_VALUE;
               double pos144_dir = (h1_p >= 0 && h1_p < ArraySize(bb_mid))
                                   ? Calc1HPos144Dir(s1d, lc_h1[h1_p], bb_mid[h1_p], bb_std[h1_p], 2.0) : EMPTY_VALUE;
               double pre_sig21  = (h1_p >= 21)
                                   ? CalcScaleCovPreMoveSigmaDir(s1d, lc_h1[h1_p], lc_h1[h1_p - 21], sig21) : EMPTY_VALUE;
               bool is_chased_1d = IsScaleCovChasedEntry(pos144_dir, pre_sig21, InpChaseParentPosThr, InpChasePreSigThr);
               if(is_chased_1d)
                  cnt_1d_ch++;
               string tag = StringFormat("1D-%s x%.2f%s", s1d > 0 ? "L" : "S", mult, is_chased_1d ? " [CH]" : "");
               last_sig_desc = tag + " @ " + MtfFormatUtcIso(MtfBrokerToUtc(time[i], InpBrokerUtcOffsetHours));
               if(InpShowRecentLabels)
                  PushRecentLabel(ring, ring_cnt, time[i], y_px, tag, s1d > 0 ? clrLime : clrTomato, s1d > 0);
               if(is_chased_1d && InpShowScaleCovStop)
                 {
                  double stp_px = CalcScaleCovEarlyStopPrice(s1d, close[i], sig21, InpScaleCovSigmaMult);
                  if(MtfIsValid(stp_px) && stp_px > 0.0)
                    {
                     long win_sec = CalcScaleCovWindowSeconds(21, InpScaleCovWinMult, 3600);
                     datetime t_end = (datetime)((long)time[i] + win_sec);
                     bool hit = false;
                     datetime hit_t = 0;
                     for(int j = i + 1; j <= t0 && time[j] <= t_end; j++)
                       {
                        bool touched = (s1d > 0 && low[j] <= stp_px) || (s1d < 0 && high[j] >= stp_px);
                        if(touched)
                          {
                           hit = true;
                           hit_t = time[j];
                           break;
                          }
                       }
                     PushScaleCovSegment(sc_ring, sc_cnt, time[i], t_end, stp_px, s1d, 21, hit, hit_t, pos144_dir, pre_sig21);
                    }
                 }
              }
           }
        }

      // --- 4H Confirm Entry ---
      if(InpShow4HEntries && h4_p >= 0 && (i - last_h4_sig_bar) >= InpMinGapBars4H)
        {
         int s4h = Eval4HConfirmEntrySignal(g_h4_levels[h4_p], prev_lc, cur_lc, Inp4HConfirmAtr);
         if(s4h != 0)
           {
            double mult = CalcLiveEntryEffectiveMult(s4h, sq144_v, v8_v, os144_v, z_bb_v, d_st_v, InpV4LowSqThr, InpV4HighSqThr);
            if(!InpFilterByV4F6 || mult >= 0.99)
              {
               double y_px = (s4h > 0) ? (low[i] * MathExp(-0.42 * atr_ref)) : (high[i] * MathExp(0.42 * atr_ref));
               if(s4h > 0) Buf4HBuy[i]  = y_px;
               else        Buf4HSell[i] = y_px;
               last_h4_sig_bar = i;
               cnt_4h++;
               double sig5 = (h1_p >= 0 && h1_p < ArraySize(atr5_h1))
                             ? CalcScaleCovSigma(atr5_h1[h1_p], 5) : EMPTY_VALUE;
               double pos34_dir = (h1_p >= 0 && h1_p < ArraySize(bb34_mid))
                                  ? Calc1HPos144Dir(s4h, lc_h1[h1_p], bb34_mid[h1_p], bb34_std[h1_p], 2.0) : EMPTY_VALUE;
               double pre_sig5  = (h1_p >= 5)
                                  ? CalcScaleCovPreMoveSigmaDir(s4h, lc_h1[h1_p], lc_h1[h1_p - 5], sig5) : EMPTY_VALUE;
               bool is_chased_4h = IsScaleCovChasedEntry(pos34_dir, pre_sig5, InpChaseParentPosThr, InpChasePreSigThr);
               if(is_chased_4h)
                  cnt_4h_ch++;
               string tag = StringFormat("4H-%s x%.2f%s", s4h > 0 ? "L" : "S", mult, is_chased_4h ? " [CH]" : "");
               last_sig_desc = tag + " @ " + MtfFormatUtcIso(MtfBrokerToUtc(time[i], InpBrokerUtcOffsetHours));
               if(InpShowRecentLabels)
                  PushRecentLabel(ring, ring_cnt, time[i], y_px, tag, s4h > 0 ? clrSpringGreen : clrOrangeRed, s4h > 0);
               if(is_chased_4h && InpShowScaleCov4HStop)
                 {
                  double stp_px = CalcScaleCovEarlyStopPrice(s4h, close[i], sig5, InpScaleCovSigmaMult);
                  if(MtfIsValid(stp_px) && stp_px > 0.0)
                    {
                     long win_sec = CalcScaleCovWindowSeconds(5, InpScaleCovWinMult, 3600);
                     datetime t_end = (datetime)((long)time[i] + win_sec);
                     bool hit = false;
                     datetime hit_t = 0;
                     for(int j = i + 1; j <= t0 && time[j] <= t_end; j++)
                       {
                        bool touched = (s4h > 0 && low[j] <= stp_px) || (s4h < 0 && high[j] >= stp_px);
                        if(touched)
                          {
                           hit = true;
                           hit_t = time[j];
                           break;
                          }
                       }
                     PushScaleCovSegment(sc_ring, sc_cnt, time[i], t_end, stp_px, s4h, 5, hit, hit_t, pos34_dir, pre_sig5);
                    }
                 }
              }
           }
        }

      // --- 1H Pure-ZLEMA 55/89 Tactical Reclaim (fires once on new closed H1 bar) ---
      if(InpShow1HEntries && new_h1 && h1_p >= 1 && (h1_p - last_h1_sig_idx) >= InpMinGapBars1H)
        {
         int s1h = Eval1HZlemaTacticalEntrySignal(lc_h1[h1_p - 1], lc_h1[h1_p],
                                                  z55_a[h1_p - 1], z55_a[h1_p], s55[h1_p],
                                                  pair_55_89.order_sign, pair_55_89.state_id,
                                                  InpFrictionRtFee, InpFrictionMinMult);
         if(s1h != 0)
           {
            double mult = CalcLiveEntryEffectiveMult(s1h, sq144_v, v8_v, os144_v, z_bb_v, d_st_v, InpV4LowSqThr, InpV4HighSqThr);
            if(!InpFilterByV4F6 || mult >= 0.99)
              {
               double y_px = (s1h > 0) ? (low[i] * MathExp(-0.22 * atr_ref)) : (high[i] * MathExp(0.22 * atr_ref));
               if(s1h > 0) Buf1HBuy[i]  = y_px;
               else        Buf1HSell[i] = y_px;
               last_h1_sig_idx = h1_p;
               cnt_1h++;
               string tag = StringFormat("1H-%s x%.2f", s1h > 0 ? "L" : "S", mult);
               last_sig_desc = tag + " @ " + MtfFormatUtcIso(MtfBrokerToUtc(time[i], InpBrokerUtcOffsetHours));
               if(InpShowRecentLabels)
                  PushRecentLabel(ring, ring_cnt, time[i], y_px, tag, s1h > 0 ? clrAqua : clrGold, s1h > 0);
              }
           }
        }

      prev_d1_p = d1_p;
      prev_h1_p = h1_p;
     }

   ClearEntryLabelsOnly();
   if(InpShowRecentLabels && ring_cnt > 0)
     {
      for(int k = 0; k < ring_cnt; k++)
        {
         string nm = MTFSA_LE_PREFIX + StringFormat("LBL_%02d", k);
         if(ObjectCreate(0, nm, OBJ_TEXT, 0, ring[k].time, ring[k].price))
           {
            ObjectSetString(0, nm, OBJPROP_TEXT, ring[k].text);
            ObjectSetString(0, nm, OBJPROP_FONT, "Consolas");
            ObjectSetInteger(0, nm, OBJPROP_FONTSIZE, 7);
            ObjectSetInteger(0, nm, OBJPROP_COLOR, ring[k].clr);
            ObjectSetInteger(0, nm, OBJPROP_ANCHOR, ring[k].is_buy ? ANCHOR_UPPER : ANCHOR_LOWER);
            ObjectSetInteger(0, nm, OBJPROP_SELECTABLE, false);
            ObjectSetInteger(0, nm, OBJPROP_HIDDEN, true);
           }
        }
     }

   if((InpShowScaleCovStop || InpShowScaleCov4HStop) && sc_cnt > 0)
     {
      for(int k = 0; k < sc_cnt; k++)
        {
         SScaleCovStopSegment sg = sc_ring[k];
         bool is_1d_sg = (sg.scale_h == 21);
         datetime t2 = (sg.hit && sg.hit_time > sg.t_start) ? sg.hit_time : sg.t_end;
         color sclr = is_1d_sg ? (sg.hit ? clrMagenta : clrOrchid) : (sg.hit ? clrDeepPink : clrViolet);
         int   lwid = is_1d_sg ? 2 : (sg.hit ? 2 : 1);
         string tag_k = is_1d_sg ? "E1" : "E5-4H";
         string lnm = MTFSA_LE_PREFIX + StringFormat("SC_LN_%02d", k);
         string tip = StringFormat("CS-37 %s (S0=%dh, %.2fS0=%.1fh) (%s) | stop=%.2f (%.2fs) | %s | pos=%+.2f preSig=%+.2f",
                                   tag_k, sg.scale_h, InpScaleCovWinMult, (double)sg.scale_h * InpScaleCovWinMult,
                                   sg.sig_dir > 0 ? "LONG" : "SHORT",
                                   sg.stop_px, InpScaleCovSigmaMult,
                                   sg.hit ? ("HIT @ " + MtfFormatUtcIso(MtfBrokerToUtc(sg.hit_time, InpBrokerUtcOffsetHours))) : "ACTIVE/NOT HIT",
                                   sg.parent_pos, sg.pre_sig);
         if(ObjectCreate(0, lnm, OBJ_TREND, 0, sg.t_start, sg.stop_px, t2, sg.stop_px))
           {
            ObjectSetInteger(0, lnm, OBJPROP_RAY_RIGHT, false);
            ObjectSetInteger(0, lnm, OBJPROP_RAY_LEFT, false);
            ObjectSetInteger(0, lnm, OBJPROP_COLOR, sclr);
            ObjectSetInteger(0, lnm, OBJPROP_STYLE, sg.hit ? STYLE_SOLID : STYLE_DASHDOT);
            ObjectSetInteger(0, lnm, OBJPROP_WIDTH, lwid);
            ObjectSetInteger(0, lnm, OBJPROP_SELECTABLE, false);
            ObjectSetInteger(0, lnm, OBJPROP_HIDDEN, true);
            ObjectSetString(0, lnm, OBJPROP_TOOLTIP, tip);
           }
         if(InpShowRecentLabels)
           {
            string tnm = MTFSA_LE_PREFIX + StringFormat("SC_TX_%02d", k);
            string txt = sg.hit ? (tag_k + " HIT") : StringFormat("%s %.2fs", is_1d_sg ? "E1" : "E5", InpScaleCovSigmaMult);
            if(ObjectCreate(0, tnm, OBJ_TEXT, 0, t2, sg.stop_px))
              {
               ObjectSetString(0, tnm, OBJPROP_TEXT, txt);
               ObjectSetString(0, tnm, OBJPROP_FONT, "Consolas");
               ObjectSetInteger(0, tnm, OBJPROP_FONTSIZE, 7);
               ObjectSetInteger(0, tnm, OBJPROP_COLOR, sclr);
               ObjectSetInteger(0, tnm, OBJPROP_ANCHOR, sg.sig_dir > 0 ? ANCHOR_UPPER : ANCHOR_LOWER);
               ObjectSetInteger(0, tnm, OBJPROP_SELECTABLE, false);
               ObjectSetInteger(0, tnm, OBJPROP_HIDDEN, true);
               ObjectSetString(0, tnm, OBJPROP_TOOLTIP, tip);
              }
           }
        }
     }

   if(InpShowHud)
     {
      datetime utc_t0 = MtfBrokerToUtc(time[t0], InpBrokerUtcOffsetHours);
      SetHudLine(0, StringFormat("LiveEntries v1.20 | %s/%s | UTC %s",
                                 MtfFormatSymbolLabel(_Symbol),
                                 MtfTimeframeToString((ENUM_TIMEFRAMES)_Period),
                                 MtfFormatUtcIso(utc_t0)), clrWhite);
      SetHudLine(1, StringFormat("Signals: 1D=%d(CH=%d) | 4H=%d(CH=%d) | 1H=%d", cnt_1d, cnt_1d_ch, cnt_4h, cnt_4h_ch, cnt_1h), clrSilver);
      SetHudLine(2, StringFormat("CS37 E5a: %.2fs x %.2fS0 | V4*F6>=0.99: %s",
                                 InpScaleCovSigmaMult, InpScaleCovWinMult,
                                 InpFilterByV4F6 ? "ON" : "OFF"),
                 clrMagenta);
      SetHudLine(3, "Last: " + last_sig_desc, clrAqua);
      SetHudLine(4, "Non-repainting (closed bar t0) | Causal Live", clrLightGreen);
     }

   g_last_closed_bar_time = time[t0];
   return(rates_total);
  }
//+------------------------------------------------------------------+
