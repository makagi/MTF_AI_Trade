//+------------------------------------------------------------------+
//|                                     MTF_SA_Micro1m_Subwindow.mq5 |
//|   Phase 5.8 (K-124/K-128/K-166/K-196/K-221): Live 1m Flow,       |
//|   Eff60 Chop, Eff15 Retest/Knife, Net Wick3 & H1 Knife Brake     |
//+------------------------------------------------------------------+
#property copyright "MTF_AI_Trade"
#property version   "1.00"
#property description "Phase 5.8: Non-repainting 1m microstructure subwindow (native on M1 or causally synced on M5/M15/H1/H4)."
#property description "Visualizes CS-22 Eff60 chop damper (<0.15), CS-37 Eff15 normal retest vs one-way knife, 3-bar rejection wick, 1m micro-cascade (13m..610m) & H1 VolZ knife brake."
#property indicator_separate_window
#property indicator_buffers 7
#property indicator_plots   5
#property indicator_minimum -1.05
#property indicator_maximum  1.05

#property indicator_level1 -0.45
#property indicator_level2 -0.15
#property indicator_level3  0.00
#property indicator_level4  0.15
#property indicator_level5  0.45
#property indicator_levelcolor clrDimGray
#property indicator_levelstyle STYLE_DOT

//--- Plot 1: 1m Eff60 (CS-22 Chop<0.15 = Tomato, Clean>=0.15 = Aqua)
#property indicator_label1  "1m Eff60 (CS-22 Chop<0.15)"
#property indicator_type1   DRAW_COLOR_LINE
#property indicator_color1  clrTomato,clrAqua
#property indicator_style1  STYLE_SOLID
#property indicator_width1  2

//--- Plot 2: 1m Eff15 Signed (Quiet/CleanUp/CleanDn/Knife)
#property indicator_label2  "1m Eff15 Signed (Retest/Knife)"
#property indicator_type2   DRAW_COLOR_HISTOGRAM
#property indicator_color2  clrDimGray,clrLimeGreen,clrTomato,clrMagenta
#property indicator_style2  STYLE_SOLID
#property indicator_width2  2

//--- Plot 3: 1m Net Wick3 (Absorb/Reject)
#property indicator_label3  "1m Net Wick3"
#property indicator_type3   DRAW_LINE
#property indicator_color3  clrGold
#property indicator_style3  STYLE_SOLID
#property indicator_width3  1

//--- Plot 4: 1m Buy Absorb Arrow
#property indicator_label4  "1m Buy Absorb"
#property indicator_type4   DRAW_ARROW
#property indicator_color4  clrLime
#property indicator_width4  2

//--- Plot 5: 1m Sell Reject Arrow
#property indicator_label5  "1m Sell Reject"
#property indicator_type5   DRAW_ARROW
#property indicator_color5  clrOrangeRed
#property indicator_width5  2

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>
#include <MTF_AI_Trade/Core/CausalSync.mqh>
#include <MTF_AI_Trade/Features/DropoutAndSwingLevels.mqh>
#include <MTF_AI_Trade/Features/Micro1mTiming.mqh>

input int    InpM1HistoryBars    = 3000;   // M1 History Bars to Load
input int    InpMaxBarsToProcess = 2500;   // Max Chart Bars to Populate
input double InpChopEff60Thr     = 0.15;   // CS-22 Eff60 Chop Threshold
input double InpChopDampMult     = 0.65;   // CS-22 Chop Size Multiplier
input double InpKnifeEff15Thr    = 0.15;   // CS-37 Eff15 One-Way Knife Threshold
input double InpWickArrowThr     = 0.35;   // Buy Absorb / Sell Reject Wick3 Threshold
input double InpH1KnifeBrakeVolZ = 0.50;   // K-128 H1 VolZ Knife Brake Threshold
input double InpFrictionRtFee    = 0.0040; // Round-Trip Friction Fee (40bps)
input double InpFrictionMinMult  = 8.0;    // 8x Friction Viability Multiple
input bool   InpShowHud          = true;   // Show Subwindow 1m HUD
input bool   InpShowHudBackdrop  = true;   // Draw Dark Backdrop Behind HUD

#define MTFSA_M1_PREFIX "MTFSA_M1_"

double BufEff60[], BufEff60C[];
double BufEff15[], BufEff15C[];
double BufWick3[];
double BufBuyAbs[];
double BufSellRej[];

MqlRates        g_m1_rates[];
SMicro1mLiveBar g_m1_bars[];
datetime        g_last_m1_closed = 0;

MqlRates        g_h1_rates[];
double          g_h1_vol_z[];
datetime        g_last_h1_closed = 0;

datetime        g_last_chart_closed = 0;

//+------------------------------------------------------------------+
void ClearM1Objects()
  {
   ObjectsDeleteAll(0, MTFSA_M1_PREFIX);
  }

string M1DirGlyph(const int d)
  {
   return (d > 0) ? "^" : ((d < 0) ? "v" : ".");
  }

void SetM1Backdrop(const int sub_win, const int width, const int height)
  {
   string name = MTFSA_M1_PREFIX + "HUD_BG";
   if(!InpShowHudBackdrop || sub_win < 0)
     {
      if(ObjectFind(0, name) >= 0) ObjectDelete(0, name);
      return;
     }
   if(ObjectFind(0, name) < 0)
     {
      ObjectCreate(0, name, OBJ_RECTANGLE_LABEL, sub_win, 0, 0);
      ObjectSetInteger(0, name, OBJPROP_CORNER, CORNER_LEFT_UPPER);
      ObjectSetInteger(0, name, OBJPROP_BORDER_TYPE, BORDER_FLAT);
      ObjectSetInteger(0, name, OBJPROP_SELECTABLE, false);
      ObjectSetInteger(0, name, OBJPROP_HIDDEN, true);
      ObjectSetInteger(0, name, OBJPROP_BACK, false);
      ObjectSetInteger(0, name, OBJPROP_ZORDER, 0);
     }
   ObjectSetInteger(0, name, OBJPROP_XDISTANCE, 6);
   ObjectSetInteger(0, name, OBJPROP_YDISTANCE, 12);
   ObjectSetInteger(0, name, OBJPROP_XSIZE, width);
   ObjectSetInteger(0, name, OBJPROP_YSIZE, height);
   ObjectSetInteger(0, name, OBJPROP_BGCOLOR, C'14,18,26');
   ObjectSetInteger(0, name, OBJPROP_COLOR, C'50,60,76');
  }

void SetM1HudLine(const int sub_win, const int row, const string text, const color clr)
  {
   if(sub_win < 0) return;
   string name = MTFSA_M1_PREFIX + StringFormat("HUD_%02d", row);
   if(ObjectFind(0, name) < 0)
     {
      ObjectCreate(0, name, OBJ_LABEL, sub_win, 0, 0);
      ObjectSetInteger(0, name, OBJPROP_CORNER, CORNER_LEFT_UPPER);
      ObjectSetInteger(0, name, OBJPROP_ANCHOR, ANCHOR_LEFT_UPPER);
      ObjectSetString(0, name, OBJPROP_FONT, "Consolas");
      ObjectSetInteger(0, name, OBJPROP_FONTSIZE, 8);
      ObjectSetInteger(0, name, OBJPROP_SELECTABLE, false);
      ObjectSetInteger(0, name, OBJPROP_HIDDEN, true);
      ObjectSetInteger(0, name, OBJPROP_ZORDER, 1);
     }
   ObjectSetInteger(0, name, OBJPROP_XDISTANCE, 12);
   ObjectSetInteger(0, name, OBJPROP_YDISTANCE, 16 + row * 14);
   ObjectSetInteger(0, name, OBJPROP_COLOR, clr);
   ObjectSetString(0, name, OBJPROP_TEXT, text);
  }

//+------------------------------------------------------------------+
int OnInit()
  {
   SetIndexBuffer(0, BufEff60,  INDICATOR_DATA);
   SetIndexBuffer(1, BufEff60C, INDICATOR_COLOR_INDEX);
   SetIndexBuffer(2, BufEff15,  INDICATOR_DATA);
   SetIndexBuffer(3, BufEff15C, INDICATOR_COLOR_INDEX);
   SetIndexBuffer(4, BufWick3,  INDICATOR_DATA);
   SetIndexBuffer(5, BufBuyAbs, INDICATOR_DATA);
   SetIndexBuffer(6, BufSellRej,INDICATOR_DATA);

   ArraySetAsSeries(BufEff60,   false); ArraySetAsSeries(BufEff60C,  false);
   ArraySetAsSeries(BufEff15,   false); ArraySetAsSeries(BufEff15C,  false);
   ArraySetAsSeries(BufWick3,   false);
   ArraySetAsSeries(BufBuyAbs,  false); ArraySetAsSeries(BufSellRej, false);

   PlotIndexSetInteger(3, PLOT_ARROW, 233);
   PlotIndexSetInteger(4, PLOT_ARROW, 234);
   for(int p = 0; p < 5; p++)
      PlotIndexSetDouble(p, PLOT_EMPTY_VALUE, EMPTY_VALUE);

   IndicatorSetString(INDICATOR_SHORTNAME, "MTF_SA Micro1m v1.00 (Phase 5.8)");
   IndicatorSetInteger(INDICATOR_DIGITS, 3);
   return(INIT_SUCCEEDED);
  }

void OnDeinit(const int reason)
  {
   ClearM1Objects();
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
   if(rates_total < 30)
      return(0);

   ArraySetAsSeries(time, false);
   int t0 = rates_total - 2; // Strictly closed bar (non-repainting)
   datetime cur_closed = time[t0];

   bool updated = false;

   // Refresh M1 series (always chronological closed bars)
   if(_Period == PERIOD_M1)
     {
      if(prev_calculated == 0 || cur_closed != g_last_chart_closed)
        {
         int req_n = MathMin(rates_total - 1, MathMax(120, InpM1HistoryBars));
         int base  = (rates_total - 1) - req_n;
         ArrayResize(g_m1_rates, req_n);
         ArraySetAsSeries(g_m1_rates, false);
         for(int i = 0; i < req_n; i++)
           {
            int src = base + i;
            g_m1_rates[i].time  = time[src];
            g_m1_rates[i].open  = open[src];
            g_m1_rates[i].high  = high[src];
            g_m1_rates[i].low   = low[src];
            g_m1_rates[i].close = close[src];
           }
         if(ComputeMicro1mLiveSeries(g_m1_rates, InpFrictionRtFee, InpFrictionMinMult, g_m1_bars))
           {
            g_last_m1_closed = g_m1_rates[req_n - 1].time;
            updated = true;
           }
        }
     }
   else
     {
      int m1_avail = Bars(_Symbol, PERIOD_M1);
      if(m1_avail >= 30)
        {
         datetime m1_last = iTime(_Symbol, PERIOD_M1, 1);
         if(ArraySize(g_m1_bars) == 0 || m1_last != g_last_m1_closed)
           {
            int req1 = MathMax(120, MathMin(InpM1HistoryBars, m1_avail - 1));
            MqlRates tmp1[];
            int c1 = CopyRatesChronological(_Symbol, PERIOD_M1, 1, req1, tmp1);
            if(c1 >= 30)
              {
               ArrayCopy(g_m1_rates, tmp1);
               ArraySetAsSeries(g_m1_rates, false);
               if(ComputeMicro1mLiveSeries(g_m1_rates, InpFrictionRtFee, InpFrictionMinMult, g_m1_bars))
                 {
                  g_last_m1_closed = m1_last;
                  updated = true;
                 }
              }
           }
        }
     }

   // Refresh H1 h1_vol_z for K-128 Knife Brake
   int h1_avail = Bars(_Symbol, PERIOD_H1);
   if(h1_avail >= 60)
     {
      datetime h1_last = iTime(_Symbol, PERIOD_H1, 1);
      if(ArraySize(g_h1_vol_z) == 0 || h1_last != g_last_h1_closed)
        {
         int reqh = MathMax(120, MathMin(2400, h1_avail - 1));
         MqlRates tmph[];
         int ch = CopyRatesChronological(_Symbol, PERIOD_H1, 1, reqh, tmph);
         if(ch >= 60)
           {
            ArrayCopy(g_h1_rates, tmph);
            ArraySetAsSeries(g_h1_rates, false);
            ComputeH1VolZSeries(g_h1_rates, g_h1_vol_z, 20, 720, 48, 3.0);
            g_last_h1_closed = h1_last;
            updated = true;
           }
        }
     }

   if(!updated && prev_calculated > 0 && cur_closed == g_last_chart_closed)
      return(rates_total);

   int n1 = ArraySize(g_m1_bars);
   if(n1 <= 0)
      return(rates_total);

   int start_i = MathMax(0, rates_total - MathMax(100, InpMaxBarsToProcess));
   for(int i = 0; i < start_i; i++)
     {
      BufEff60[i]   = EMPTY_VALUE; BufEff60C[i]  = 0.0;
      BufEff15[i]   = EMPTY_VALUE; BufEff15C[i]  = 0.0;
      BufWick3[i]   = EMPTY_VALUE;
      BufBuyAbs[i]  = EMPTY_VALUE; BufSellRej[i] = EMPTY_VALUE;
     }

   int m1_base = (_Period == PERIOD_M1) ? ((rates_total - 1) - n1) : 0;
   for(int i = start_i; i <= t0; i++)
     {
      int idx1 = (_Period == PERIOD_M1) ? (i - m1_base)
                                        : FindLastClosedBarIndex(g_m1_rates, PERIOD_M1, time[i]);
      if(idx1 < 0 || idx1 >= n1 || !g_m1_bars[idx1].valid)
        {
         BufEff60[i]   = EMPTY_VALUE; BufEff60C[i]  = 0.0;
         BufEff15[i]   = EMPTY_VALUE; BufEff15C[i]  = 0.0;
         BufWick3[i]   = EMPTY_VALUE;
         BufBuyAbs[i]  = EMPTY_VALUE; BufSellRej[i] = EMPTY_VALUE;
         continue;
        }

      SMicro1mLiveBar b = g_m1_bars[idx1];
      BufEff60[i]  = b.eff60;
      BufEff60C[i] = (MtfIsValid(b.eff60) && b.eff60 < InpChopEff60Thr) ? 0.0 : 1.0;

      BufEff15[i] = b.eff15_signed;
      if(MtfIsValid(b.eff15_signed))
        {
         if(MathAbs(b.eff15_signed) >= InpKnifeEff15Thr)
            BufEff15C[i] = 3.0; // Magenta one-way knife
         else if(b.eff15_signed >= 0.08)
            BufEff15C[i] = 1.0; // LimeGreen clean up
         else if(b.eff15_signed <= -0.08)
            BufEff15C[i] = 2.0; // Tomato clean dn
         else
            BufEff15C[i] = 0.0; // DimGray chop/retest
        }
      else
         BufEff15C[i] = 0.0;

      BufWick3[i]   = b.net_wick3;
      BufBuyAbs[i]  = (MtfIsValid(b.net_wick3) && b.net_wick3 >= InpWickArrowThr &&
                       MtfIsValid(b.eff15_signed) && b.eff15_signed <= 0.05) ? -0.90 : EMPTY_VALUE;
      BufSellRej[i] = (MtfIsValid(b.net_wick3) && b.net_wick3 <= -InpWickArrowThr &&
                       MtfIsValid(b.eff15_signed) && b.eff15_signed >= -0.05) ? 0.90 : EMPTY_VALUE;
     }

   int fi = rates_total - 1;
   BufEff60[fi]   = EMPTY_VALUE; BufEff60C[fi]  = 0.0;
   BufEff15[fi]   = EMPTY_VALUE; BufEff15C[fi]  = 0.0;
   BufWick3[fi]   = EMPTY_VALUE;
   BufBuyAbs[fi]  = EMPTY_VALUE; BufSellRej[fi] = EMPTY_VALUE;

   if(InpShowHud)
     {
      int sub_win = ChartWindowFind();
      SetM1Backdrop(sub_win, 600, 70);

      SMicro1mLiveBar bn = g_m1_bars[n1 - 1];
      double c_mult = CalcCs22M1ChopMult(bn.eff60, InpChopEff60Thr, InpChopDampMult);
      string e60_tag = !MtfIsValid(bn.eff60) ? "WARM" : ((bn.eff60 < InpChopEff60Thr) ? "CHOP" : "CLEAN");
      string r_tag = ClassifyM1RetestTag(bn.eff15_signed, bn.eff60, bn.net_wick3, InpChopEff60Thr, InpKnifeEff15Thr);
      SetM1HudLine(sub_win, 0,
                   StringFormat("1m Flow: Eff60=%s [%s x%.2f] | Eff15=%s [%s] | Wick3=%s",
                                MtfIsValid(bn.eff60) ? StringFormat("%.2f", bn.eff60) : "n/a",
                                e60_tag, c_mult,
                                MtfIsValid(bn.eff15_signed) ? StringFormat("%+.2f", bn.eff15_signed) : "n/a",
                                r_tag,
                                MtfIsValid(bn.net_wick3) ? StringFormat("%+.2f", bn.net_wick3) : "n/a"),
                   (c_mult < 1.0) ? clrTomato : clrAqua);

      string hint = !MtfIsValid(bn.eff15_signed) ? "WARM" :
                    ((MathAbs(bn.eff15_signed) >= InpKnifeEff15Thr) ? "ONE_WAY_KNIFE!" :
                    ((MathAbs(bn.eff15_signed) < 0.08) ? "NORMAL_CHOP_RETEST" : "STEADY_MOVE"));
      color c1 = (hint == "ONE_WAY_KNIFE!") ? clrMagenta : ((hint == "NORMAL_CHOP_RETEST") ? clrLightGreen : clrSilver);
      SetM1HudLine(sub_win, 1,
                   StringFormat("1m Retest(CS-37): %-18s | Vel13=%s Decel=%s",
                                hint,
                                MtfIsValid(bn.vel13_signed) ? StringFormat("%+.2f", bn.vel13_signed) : "n/a",
                                MtfIsValid(bn.decel_signed) ? StringFormat("%+.2f", bn.decel_signed) : "n/a"),
                   c1);

      SetM1HudLine(sub_win, 2,
                   StringFormat("1m MicroWave: 13m%s 34m%s 89m%s 233m%s 610m%s | Up=%dm Dn=%dm",
                                M1DirGlyph(bn.micro_dir[0]), M1DirGlyph(bn.micro_dir[1]),
                                M1DirGlyph(bn.micro_dir[2]), M1DirGlyph(bn.micro_dir[3]),
                                M1DirGlyph(bn.micro_dir[4]),
                                bn.micro_bull_front, bn.micro_bear_front),
                   (bn.micro_bear_front >= 89) ? clrTomato : ((bn.micro_bull_front >= 89) ? clrLimeGreen : clrLightGray));

      double hvz = EMPTY_VALUE;
      if(ArraySize(g_h1_vol_z) > 0)
        {
         int ih = FindLastClosedBarIndex(g_h1_rates, PERIOD_H1, time[t0]);
         if(ih < 0) ih = ArraySize(g_h1_vol_z) - 1;
         hvz = g_h1_vol_z[ih];
        }
      bool k_brake = MtfIsValid(hvz) && (hvz > InpH1KnifeBrakeVolZ);
      SetM1HudLine(sub_win, 3,
                   StringFormat("1m Gate: Vol60m=%s [%s] | H1_VolZ=%s [%s]",
                                MtfIsValid(bn.m1_vol_60m) ? StringFormat("%.2f%%", bn.m1_vol_60m * 100.0) : "n/a",
                                bn.friction_ok_60m ? "VIABLE>=8x" : "FILTER_ONLY<8x",
                                MtfIsValid(hvz) ? StringFormat("%+.2f", hvz) : "n/a",
                                k_brake ? "KNIFE_BRAKE!" : "OK"),
                   k_brake ? clrOrangeRed : (bn.friction_ok_60m ? clrLightGreen : clrGold));
     }

   g_last_chart_closed = cur_closed;
   return(rates_total);
  }
//+------------------------------------------------------------------+
