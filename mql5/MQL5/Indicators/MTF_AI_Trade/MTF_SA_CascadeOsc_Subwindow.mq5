//+------------------------------------------------------------------+
//|                                  MTF_SA_CascadeOsc_Subwindow.mq5 |
//|   Phase 5.6 (CS-38 / CS-39): H4 Cascade Front, MTF AFS/Stoch_d   |
//|   Exhaustion, Ultra-Macro Tide & Horizontal BB Slam Subwindow    |
//+------------------------------------------------------------------+
#property copyright "MTF_AI_Trade"
#property version   "1.00"
#property description "Phase 5.6 (CS-38/CS-39): Non-repainting H4 15-scale ZLEMA cascade propagation front (21..17711), MTF AFS+Stoch_d exhaustion (55..1597), Ultra-Macro H4 Tide & Horizontal BB Slam arrows."
#property description "Displays live 15-scale propagation bar and M2/M3/U2 exit-guard status inside subwindow HUD."
#property indicator_separate_window
#property indicator_buffers 6
#property indicator_plots   5
#property indicator_minimum -1.05
#property indicator_maximum  1.05

#property indicator_level1 -0.45
#property indicator_level2 -0.25
#property indicator_level3  0.00
#property indicator_level4  0.25
#property indicator_level5  0.45
#property indicator_levelcolor clrDimGray
#property indicator_levelstyle STYLE_DOT

//--- Plot 1: MTF Osc (AFS+Stoch_d 55..1597)
#property indicator_label1  "MTF Osc (AFS+Stoch 55..1597)"
#property indicator_type1   DRAW_LINE
#property indicator_color1  clrGold
#property indicator_style1  STYLE_SOLID
#property indicator_width1  2

//--- Plot 2: H4 Cascade Front (Net) 4-color histogram
#property indicator_label2  "H4 Cascade Front (Net)"
#property indicator_type2   DRAW_COLOR_HISTOGRAM
#property indicator_color2  clrDimGray,clrLimeGreen,clrTomato,clrOrangeRed
#property indicator_style2  STYLE_SOLID
#property indicator_width2  2

//--- Plot 3: Ultra-Macro H4 Tide (1597..17711)
#property indicator_label3  "Ultra-Macro H4 Tide"
#property indicator_type3   DRAW_LINE
#property indicator_color3  clrDeepSkyBlue
#property indicator_style3  STYLE_SOLID
#property indicator_width3  1

//--- Plot 4: HBB Slam BULL Arrow
#property indicator_label4  "HBB Slam BULL"
#property indicator_type4   DRAW_ARROW
#property indicator_color4  clrLime
#property indicator_width4  2

//--- Plot 5: HBB Slam BEAR Arrow
#property indicator_label5  "HBB Slam BEAR"
#property indicator_type5   DRAW_ARROW
#property indicator_color5  clrTomato
#property indicator_width5  2

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>
#include <MTF_AI_Trade/Core/CausalSync.mqh>
#include <MTF_AI_Trade/Features/MtfCascadeHbbField.mqh>

input int    InpBrokerUtcOffsetHours = 0;     // Broker Server Time - UTC (hours)
input int    InpH4HistoryBars        = 14000; // H4 History Bars to Load (max for 17711)
input int    InpMaxBarsToProcess     = 6000;  // Max Chart Bars to Populate
input double InpHbbFlatThr           = 0.25;  // Horizontal BB |slope_mid| Threshold
input double InpHbbVelThr            = 1.25;  // Slam Impact Velocity Threshold
input int    InpM2FrontScaleThr      = 377;   // CS-39 M2 Cascade Front Guard Scale
input double InpU2SymThr             = 0.85;  // CS-38 U2 Symmetric Outer Rim Threshold
input bool   InpShowHud              = true;  // Show Subwindow Cascade/Guard HUD

#define MTFSA_CO_PREFIX "MTFSA_CO_"

double BufOsc[];
double BufFrontHist[];
double BufFrontColor[];
double BufUmTide[];
double BufHbbBull[];
double BufHbbBear[];

MqlRates         g_h4_rates[];
SH4CascadeHbbBar g_h4_bars[];
double           g_latest_z_px[];
int              g_latest_scale_dir[];
datetime         g_last_h4_closed_time = 0;
datetime         g_last_chart_closed_time = 0;

//+------------------------------------------------------------------+
void ClearHudObjects()
  {
   ObjectsDeleteAll(0, MTFSA_CO_PREFIX);
  }

void SetSubHudLine(const int sub_win, const int row, const string text, const color clr)
  {
   if(sub_win < 0)
      return;
   string name = MTFSA_CO_PREFIX + StringFormat("HUD_%02d", row);
   if(ObjectFind(0, name) < 0)
     {
      ObjectCreate(0, name, OBJ_LABEL, sub_win, 0, 0);
      ObjectSetInteger(0, name, OBJPROP_CORNER, CORNER_LEFT_UPPER);
      ObjectSetInteger(0, name, OBJPROP_ANCHOR, ANCHOR_LEFT_UPPER);
      ObjectSetString(0, name, OBJPROP_FONT, "Consolas");
      ObjectSetInteger(0, name, OBJPROP_FONTSIZE, 8);
      ObjectSetInteger(0, name, OBJPROP_SELECTABLE, false);
      ObjectSetInteger(0, name, OBJPROP_HIDDEN, true);
     }
   ObjectSetInteger(0, name, OBJPROP_XDISTANCE, 10);
   ObjectSetInteger(0, name, OBJPROP_YDISTANCE, 16 + row * 14);
   ObjectSetInteger(0, name, OBJPROP_COLOR, clr);
   ObjectSetString(0, name, OBJPROP_TEXT, text);
  }

//+------------------------------------------------------------------+
int OnInit()
  {
   SetIndexBuffer(0, BufOsc,        INDICATOR_DATA);
   SetIndexBuffer(1, BufFrontHist,  INDICATOR_DATA);
   SetIndexBuffer(2, BufFrontColor, INDICATOR_COLOR_INDEX);
   SetIndexBuffer(3, BufUmTide,     INDICATOR_DATA);
   SetIndexBuffer(4, BufHbbBull,    INDICATOR_DATA);
   SetIndexBuffer(5, BufHbbBear,    INDICATOR_DATA);

   ArraySetAsSeries(BufOsc,        false);
   ArraySetAsSeries(BufFrontHist,  false);
   ArraySetAsSeries(BufFrontColor, false);
   ArraySetAsSeries(BufUmTide,     false);
   ArraySetAsSeries(BufHbbBull,    false);
   ArraySetAsSeries(BufHbbBear,    false);

   PlotIndexSetInteger(3, PLOT_ARROW, 233);
   PlotIndexSetInteger(4, PLOT_ARROW, 234);

   for(int p = 0; p < 5; p++)
      PlotIndexSetDouble(p, PLOT_EMPTY_VALUE, EMPTY_VALUE);

   IndicatorSetString(INDICATOR_SHORTNAME, "MTF_SA CascadeOsc v1.00 (CS-38/39)");
   IndicatorSetInteger(INDICATOR_DIGITS, 3);
   return(INIT_SUCCEEDED);
  }

void OnDeinit(const int reason)
  {
   ClearHudObjects();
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
   if(rates_total < 50)
      return(0);

   ArraySetAsSeries(time, false);
   int t0 = rates_total - 2; // Strictly closed bar (non-repainting)
   datetime cur_closed = time[t0];

   int h4_avail = Bars(_Symbol, PERIOD_H4);
   if(h4_avail < 30)
      return(rates_total);
   datetime latest_h4_closed = iTime(_Symbol, PERIOD_H4, 1);

   bool h4_updated = false;
   if(ArraySize(g_h4_bars) == 0 || latest_h4_closed != g_last_h4_closed_time)
     {
      int req = MathMax(60, MathMin(InpH4HistoryBars, h4_avail - 1));
      MqlRates tmp4[];
      int c4 = CopyRatesChronological(_Symbol, PERIOD_H4, 1, req, tmp4);
      if(c4 >= 30)
        {
         ArrayCopy(g_h4_rates, tmp4);
         ArraySetAsSeries(g_h4_rates, false);
         if(ComputeH4CascadeHbbSeries(g_h4_rates, InpHbbFlatThr, InpHbbVelThr,
                                       g_h4_bars, g_latest_z_px, g_latest_scale_dir))
           {
            g_last_h4_closed_time = latest_h4_closed;
            h4_updated = true;
           }
        }
     }

   if(!h4_updated && prev_calculated > 0 && cur_closed == g_last_chart_closed_time)
      return(rates_total);

   int n4 = ArraySize(g_h4_bars);
   if(n4 <= 0)
      return(rates_total);

   int start_i = MathMax(0, rates_total - MathMax(100, InpMaxBarsToProcess));
   if(prev_calculated == 0 || h4_updated)
     {
      for(int i = 0; i < start_i; i++)
        {
         BufOsc[i]        = EMPTY_VALUE;
         BufFrontHist[i]  = EMPTY_VALUE;
         BufFrontColor[i] = 0.0;
         BufUmTide[i]     = EMPTY_VALUE;
         BufHbbBull[i]    = EMPTY_VALUE;
         BufHbbBear[i]    = EMPTY_VALUE;
        }
     }

   int prev_hbb_dir = 0;
   for(int i = start_i; i <= t0; i++)
     {
      int h4i = FindLastClosedBarIndex(g_h4_rates, PERIOD_H4, time[i]);
      if(h4i < 0 || h4i >= n4 || !g_h4_bars[h4i].valid)
        {
         BufOsc[i]        = EMPTY_VALUE;
         BufFrontHist[i]  = EMPTY_VALUE;
         BufFrontColor[i] = 0.0;
         BufUmTide[i]     = EMPTY_VALUE;
         BufHbbBull[i]    = EMPTY_VALUE;
         BufHbbBear[i]    = EMPTY_VALUE;
         continue;
        }

      SH4CascadeHbbBar b = g_h4_bars[h4i];
      BufOsc[i]    = b.osc_mean_raw;
      BufUmTide[i] = b.um_tide;

      double nf = (double)b.net_front_idx / 12.0;
      BufFrontHist[i] = nf;
      if(b.bear_front_scale >= InpM2FrontScaleThr)
         BufFrontColor[i] = 3.0; // OrangeRed alarm
      else if(nf > 0.0)
         BufFrontColor[i] = 1.0; // LimeGreen
      else if(nf < 0.0)
         BufFrontColor[i] = 2.0; // Tomato
      else
         BufFrontColor[i] = 0.0; // DimGray

      // Show arrow on transition bars (or H4 chart bars) to avoid visual clutter on M1/H1
      bool emit_arrow = (_Period >= PERIOD_H4) || (b.hbb_slam_dir != prev_hbb_dir);
      BufHbbBull[i] = (emit_arrow && b.hbb_slam_dir == 1)  ? (b.hbb_slam_osc ? -0.82 : -0.92) : EMPTY_VALUE;
      BufHbbBear[i] = (emit_arrow && b.hbb_slam_dir == -1) ? (b.hbb_slam_osc ?  0.82 :  0.92) : EMPTY_VALUE;
      prev_hbb_dir  = b.hbb_slam_dir;
     }

   BufOsc[rates_total - 1]        = EMPTY_VALUE;
   BufFrontHist[rates_total - 1]  = EMPTY_VALUE;
   BufFrontColor[rates_total - 1] = 0.0;
   BufUmTide[rates_total - 1]     = EMPTY_VALUE;
   BufHbbBull[rates_total - 1]    = EMPTY_VALUE;
   BufHbbBear[rates_total - 1]    = EMPTY_VALUE;

   if(InpShowHud)
     {
      int sub_win = ChartWindowFind();
      int h4_now  = FindLastClosedBarIndex(g_h4_rates, PERIOD_H4, time[t0]);
      if(h4_now < 0)
         h4_now = n4 - 1;
      SH4CascadeHbbBar bn = g_h4_bars[h4_now];

      string s_tide = MtfIsValid(bn.um_tide)    ? StringFormat("%+.2f", bn.um_tide)    : "n/a";
      string s_sym  = MtfIsValid(bn.um_sym_pos) ? StringFormat("%+.2f", bn.um_sym_pos) : "n/a";
      SetSubHudLine(sub_win, 0,
                    StringFormat("H4 Cascade: BearF=%d BullF=%d | UM_Tide=%s | SymPos=%s | nH4=%d",
                                 bn.bear_front_scale, bn.bull_front_scale, s_tide, s_sym, n4),
                    (bn.bear_front_scale >= InpM2FrontScaleThr) ? clrTomato :
                    ((bn.bull_front_scale >= InpM2FrontScaleThr) ? clrLimeGreen : clrSilver));

      string o_tag = "NEUTRAL";
      color  o_clr = clrSilver;
      if(MtfIsValid(bn.osc_mean_raw))
        {
         if(bn.osc_mean_raw >= 0.25)      { o_tag = "OVERBOUGHT"; o_clr = clrOrangeRed; }
         else if(bn.osc_mean_raw <= -0.25){ o_tag = "OVERSOLD";   o_clr = clrLime; }
        }
      string h_tag = (bn.hbb_slam_dir == 1)  ? StringFormat("BULL S=%d%s", bn.hbb_slam_scale, bn.hbb_slam_osc ? " +OSC" : "") :
                     (bn.hbb_slam_dir == -1) ? StringFormat("BEAR S=%d%s", bn.hbb_slam_scale, bn.hbb_slam_osc ? " +OSC" : "") :
                     "NONE";
      SetSubHudLine(sub_win, 1,
                    StringFormat("MTF Osc(55..1597): %s [%s] | HBB Slam: %s",
                                 MtfIsValid(bn.osc_mean_raw) ? StringFormat("%+.2f", bn.osc_mean_raw) : "n/a",
                                 o_tag, h_tag),
                    (bn.hbb_slam_dir != 0) ? clrAqua : o_clr);

      // Compact 15-scale propagation strip (21..17711)
      string strip = "Scales(21..17k): ";
      for(int k = 0; k < MTF_H4_ZLEMA_COUNT; k++)
        {
         int sd = g_latest_scale_dir[k];
         string ch = (sd == 1) ? "^" : (sd == 2) ? "!" : (sd == -1) ? "v" : (sd == -2) ? "*" : ".";
         strip += ch;
         if(k == 1 || k == 6 || k == 10)
            strip += "|";
        }
      SetSubHudLine(sub_win, 2, strip + "  (^up vdn !top *bot)", clrLightGray);

      string g_m2 = (bn.bear_front_scale >= InpM2FrontScaleThr) ? "LK_L" :
                    (bn.bull_front_scale >= InpM2FrontScaleThr) ? "LK_S" : "OK";
      string g_m3 = (bn.hbb_slam_dir == -1) ? "LK_L" : (bn.hbb_slam_dir == 1) ? "LK_S" : "OK";
      string g_u2 = (MtfIsValid(bn.um_tide) && MtfIsValid(bn.um_sym_pos) && MathAbs(bn.um_sym_pos) >= InpU2SymThr)
                    ? ((bn.um_tide > 0.0) ? "LK_S" : "LK_L") : "OK";
      SetSubHudLine(sub_win, 3,
                    StringFormat("ExitGuards(@1.5s): M2[Front>=%d]=%s | M3[HBB]=%s | U2[Sym>=%.2f]=%s",
                                 InpM2FrontScaleThr, g_m2, g_m3, InpU2SymThr, g_u2),
                    (g_m2 != "OK" || g_m3 != "OK" || g_u2 != "OK") ? clrGold : clrSilver);
     }

   g_last_chart_closed_time = cur_closed;
   return(rates_total);
  }
//+------------------------------------------------------------------+
