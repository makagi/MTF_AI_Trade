//+------------------------------------------------------------------+
//|                                    MTF_SA_RangeBands_Overlay.mq5 |
//|   Phase 5.7: Multi-Perspective Time-Series Range Bands & Unified |
//|   Range + State Matrix HUD (1H / 4H 55..1597 / 1D D55 / H4 Axis) |
//+------------------------------------------------------------------+
#property copyright "MTF_AI_Trade"
#property version   "1.00"
#property description "Phase 5.7: Scrollable time-series upper/lower range bands (1H BB144, 4H BB144, 4H BB610 with flat-wall highlight + H4 Symmetric Axis range)."
#property description "Unified Range & State Matrix HUD displaying ZLEMA 6-state, Lo..Up range, width%, position gauge, Stoch_d/AFS, 1D MacroBox & Wall/Rim side-by-side."
#property indicator_chart_window
#property indicator_buffers 15
#property indicator_plots   9

//--- Plot 1: 1H BB144 Upper (color: trending / horizontal wall)
#property indicator_label1  "1H BB144 Upper"
#property indicator_type1   DRAW_COLOR_LINE
#property indicator_color1  clrSteelBlue,clrAqua
#property indicator_style1  STYLE_SOLID
#property indicator_width1  1

//--- Plot 2: 1H BB144 Lower
#property indicator_label2  "1H BB144 Lower"
#property indicator_type2   DRAW_COLOR_LINE
#property indicator_color2  clrSteelBlue,clrAqua
#property indicator_style2  STYLE_SOLID
#property indicator_width2  1

//--- Plot 3: 4H BB144 Upper
#property indicator_label3  "4H BB144 Upper"
#property indicator_type3   DRAW_COLOR_LINE
#property indicator_color3  clrDarkGoldenrod,clrGold
#property indicator_style3  STYLE_SOLID
#property indicator_width3  1

//--- Plot 4: 4H BB144 Lower
#property indicator_label4  "4H BB144 Lower"
#property indicator_type4   DRAW_COLOR_LINE
#property indicator_color4  clrDarkGoldenrod,clrGold
#property indicator_style4  STYLE_SOLID
#property indicator_width4  1

//--- Plot 5: 4H BB610 Upper
#property indicator_label5  "4H BB610 Upper"
#property indicator_type5   DRAW_COLOR_LINE
#property indicator_color5  clrMediumPurple,clrMagenta
#property indicator_style5  STYLE_SOLID
#property indicator_width5  2

//--- Plot 6: 4H BB610 Lower
#property indicator_label6  "4H BB610 Lower"
#property indicator_type6   DRAW_COLOR_LINE
#property indicator_color6  clrMediumPurple,clrMagenta
#property indicator_style6  STYLE_SOLID
#property indicator_width6  2

//--- Plot 7: H4 SymAxis Upper
#property indicator_label7  "H4 SymAxis Upper"
#property indicator_type7   DRAW_LINE
#property indicator_color7  clrIndianRed
#property indicator_style7  STYLE_DASH
#property indicator_width7  1

//--- Plot 8: H4 SymAxis Lower
#property indicator_label8  "H4 SymAxis Lower"
#property indicator_type8   DRAW_LINE
#property indicator_color8  clrMediumSeaGreen
#property indicator_style8  STYLE_DASH
#property indicator_width8  1

//--- Plot 9: H4 SymAxis Center
#property indicator_label9  "H4 SymAxis Center"
#property indicator_type9   DRAW_LINE
#property indicator_color9  clrSilver
#property indicator_style9  STYLE_DOT
#property indicator_width9  1

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>
#include <MTF_AI_Trade/Core/CausalSync.mqh>
#include <MTF_AI_Trade/Features/LogAtrAndHarRv.mqh>
#include <MTF_AI_Trade/Features/MtfBbField.mqh>
#include <MTF_AI_Trade/Features/ScaleFreeContext.mqh>
#include <MTF_AI_Trade/Execution/DailyCoreSignals.mqh>
#include <MTF_AI_Trade/Features/ZlemaSrField.mqh>
#include <MTF_AI_Trade/Features/MtfCascadeHbbField.mqh>

input int              InpBrokerUtcOffsetHours = 0;                 // Broker Server Time - UTC (hours)
input bool             InpShow1HBb144          = true;              // Plot 1H BB(144) Upper/Lower (Aqua=Flat)
input bool             InpShow4HBb144          = true;              // Plot 4H BB(144) Upper/Lower (Gold=Flat)
input bool             InpShow4HBb610          = true;              // Plot 4H BB(610) Upper/Lower (Magenta=Flat)
input bool             InpShowH4SymRange       = true;              // Plot H4 Symmetric Axis Range (Z_a +- |Z_a-Z_p|)
input double           InpFlatSlopeThr         = 0.25;              // Horizontal BB Wall |slope_mid| Threshold
input int              InpH4HistoryBars        = 14000;             // H4 History Bars to Load
input int              InpH1HistoryBars        = 3000;              // H1 History Bars to Load
input int              InpMaxBarsToProcess     = 4000;              // Max Chart Bars to Populate
input bool             InpShowMatrixHud        = true;              // Show Unified Range & State Matrix HUD
input bool             InpShowHudBackdrop      = true;              // Draw Dark Backdrop Behind HUD
input ENUM_BASE_CORNER InpHudCorner            = CORNER_LEFT_LOWER; // HUD Corner (avoids ZlemaField/LiveEntries)

#define MTFSA_RB_PREFIX "MTFSA_RB_"
#define MTFSA_RB_ROWS   9  // Header + 8 rows

//--- Indicator buffers
double Buf1HUp[],  Buf1HUpC[],  Buf1HLo[],  Buf1HLoC[];
double Buf4H1Up[], Buf4H1UpC[], Buf4H1Lo[], Buf4H1LoC[];
double Buf4H6Up[], Buf4H6UpC[], Buf4H6Lo[], Buf4H6LoC[];
double BufSymUp[], BufSymLo[],  BufSymMid[];

//--- Caches
MqlRates          g_h4_rates[];
SH4RangeBandPoint g_h4_bands[];
SMtfPerspStateRow g_h4_rows[];
SH4CascadeHbbBar  g_h4_casc[];
double            g_h4_zpx[];
int               g_h4_sdir[];
datetime          g_last_h4_closed = 0;

MqlRates          g_h1_rates[];
double            g_h1_mid144[], g_h1_std144[], g_h1_slp144[];
double            g_h1_st144[], g_h1_stsl144[], g_h1_afs144[], g_h1_afsc144[];
SZlemaPairSnapshot g_h1_pair144;
datetime          g_last_h1_closed = 0;

MqlRates          g_d1_rates[];
SDailyCoreState   g_d1_core[];
datetime          g_last_d1_closed = 0;

datetime          g_last_chart_closed = 0;

//+------------------------------------------------------------------+
void ClearRangeBandObjects()
  {
   ObjectsDeleteAll(0, MTFSA_RB_PREFIX);
  }

void SetRbBackdrop(const int width, const int height)
  {
   string name = MTFSA_RB_PREFIX + "HUD_BG";
   if(!InpShowHudBackdrop)
     {
      if(ObjectFind(0, name) >= 0)
         ObjectDelete(0, name);
      return;
     }
   bool is_lower = (InpHudCorner == CORNER_LEFT_LOWER || InpHudCorner == CORNER_RIGHT_LOWER);
   if(ObjectFind(0, name) < 0)
     {
      ObjectCreate(0, name, OBJ_RECTANGLE_LABEL, 0, 0, 0);
      ObjectSetInteger(0, name, OBJPROP_BORDER_TYPE, BORDER_FLAT);
      ObjectSetInteger(0, name, OBJPROP_SELECTABLE, false);
      ObjectSetInteger(0, name, OBJPROP_HIDDEN, true);
      ObjectSetInteger(0, name, OBJPROP_BACK, false);
      ObjectSetInteger(0, name, OBJPROP_ZORDER, 0);
     }
   ObjectSetInteger(0, name, OBJPROP_CORNER, InpHudCorner);
   ObjectSetInteger(0, name, OBJPROP_XDISTANCE, 8);
   ObjectSetInteger(0, name, OBJPROP_YDISTANCE, is_lower ? (10 + height) : 12);
   ObjectSetInteger(0, name, OBJPROP_XSIZE, width);
   ObjectSetInteger(0, name, OBJPROP_YSIZE, height);
   ObjectSetInteger(0, name, OBJPROP_BGCOLOR, C'14,18,26');
   ObjectSetInteger(0, name, OBJPROP_COLOR, C'50,60,76');
  }

void SetRbHudLine(const int row, const string text, const color clr)
  {
   string name = MTFSA_RB_PREFIX + StringFormat("HUD_%02d", row);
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
      ObjectSetInteger(0, name, OBJPROP_ZORDER, 1);
     }
   ObjectSetInteger(0, name, OBJPROP_CORNER, InpHudCorner);
   ObjectSetInteger(0, name, OBJPROP_ANCHOR, anchor);
   ObjectSetInteger(0, name, OBJPROP_XDISTANCE, 14);
   int y_dist = is_lower ? (15 + (MTFSA_RB_ROWS - 1 - row) * 14) : (16 + row * 14);
   ObjectSetInteger(0, name, OBJPROP_YDISTANCE, y_dist);
   ObjectSetInteger(0, name, OBJPROP_COLOR, clr);
   ObjectSetString(0, name, OBJPROP_TEXT, text);
  }

string FormatPxCompact(const double px)
  {
   if(!MtfIsValid(px) || px <= 0.0)
      return "     n/a";
   if(px >= 1000.0)
      return StringFormat("%8.0f", px);
   return StringFormat("%8.2f", px);
  }

color StateRowColor(const SMtfPerspStateRow &r)
  {
   if(!r.valid)
      return clrDimGray;
   if(r.bb_flat)
      return clrGold;
   if(r.wall_tag == "TOP_RIM!" || r.wall_tag == "OB")
      return clrTomato;
   if(r.wall_tag == "BOT_RIM*" || r.wall_tag == "OS")
      return clrLimeGreen;
   return (r.order_sign > 0) ? clrLightGreen : ((r.order_sign < 0) ? clrLightSalmon : clrSilver);
  }

string BuildMatrixRowText(const SMtfPerspStateRow &r)
  {
   string st_tag = CompactZlemaStateTag(r.pair_state_id, r.order_sign);
   string rng_s  = StringFormat("%s..%s", FormatPxCompact(r.lo_px), FormatPxCompact(r.up_px));
   string w_pct  = (MtfIsValid(r.lo_px) && MtfIsValid(r.up_px) && r.lo_px > 0.0)
                   ? StringFormat("%5.1f%%", (r.up_px - r.lo_px) / r.lo_px * 100.0) : "  n/a";
   string gauge  = FormatRangeGauge(r.pos_norm);
   string osc_s  = StringFormat("St%s A%s",
                                MtfIsValid(r.stoch_d) ? StringFormat("%+.2f", r.stoch_d) : " n/a",
                                MtfIsValid(r.afs)     ? StringFormat("%+.2f", r.afs)     : " n/a");
   return StringFormat("%-6s | %-6s | %s | %s | %-11s | %-13s | %s",
                       r.label, st_tag, rng_s, w_pct, gauge, osc_s, r.wall_tag);
  }

//+------------------------------------------------------------------+
int OnInit()
  {
   SetIndexBuffer(0,  Buf1HUp,   INDICATOR_DATA);
   SetIndexBuffer(1,  Buf1HUpC,  INDICATOR_COLOR_INDEX);
   SetIndexBuffer(2,  Buf1HLo,   INDICATOR_DATA);
   SetIndexBuffer(3,  Buf1HLoC,  INDICATOR_COLOR_INDEX);
   SetIndexBuffer(4,  Buf4H1Up,  INDICATOR_DATA);
   SetIndexBuffer(5,  Buf4H1UpC, INDICATOR_COLOR_INDEX);
   SetIndexBuffer(6,  Buf4H1Lo,  INDICATOR_DATA);
   SetIndexBuffer(7,  Buf4H1LoC, INDICATOR_COLOR_INDEX);
   SetIndexBuffer(8,  Buf4H6Up,  INDICATOR_DATA);
   SetIndexBuffer(9,  Buf4H6UpC, INDICATOR_COLOR_INDEX);
   SetIndexBuffer(10, Buf4H6Lo,  INDICATOR_DATA);
   SetIndexBuffer(11, Buf4H6LoC, INDICATOR_COLOR_INDEX);
   SetIndexBuffer(12, BufSymUp,  INDICATOR_DATA);
   SetIndexBuffer(13, BufSymLo,  INDICATOR_DATA);
   SetIndexBuffer(14, BufSymMid, INDICATOR_DATA);

   ArraySetAsSeries(Buf1HUp,   false); ArraySetAsSeries(Buf1HUpC,  false);
   ArraySetAsSeries(Buf1HLo,   false); ArraySetAsSeries(Buf1HLoC,  false);
   ArraySetAsSeries(Buf4H1Up,  false); ArraySetAsSeries(Buf4H1UpC, false);
   ArraySetAsSeries(Buf4H1Lo,  false); ArraySetAsSeries(Buf4H1LoC, false);
   ArraySetAsSeries(Buf4H6Up,  false); ArraySetAsSeries(Buf4H6UpC, false);
   ArraySetAsSeries(Buf4H6Lo,  false); ArraySetAsSeries(Buf4H6LoC, false);
   ArraySetAsSeries(BufSymUp,  false); ArraySetAsSeries(BufSymLo,  false);
   ArraySetAsSeries(BufSymMid, false);

   for(int p = 0; p < 9; p++)
      PlotIndexSetDouble(p, PLOT_EMPTY_VALUE, EMPTY_VALUE);

   ResetZlemaPairSnapshot(g_h1_pair144);
   IndicatorSetString(INDICATOR_SHORTNAME, "MTF_SA RangeBands v1.00 (Phase 5.7)");
   return(INIT_SUCCEEDED);
  }

void OnDeinit(const int reason)
  {
   ClearRangeBandObjects();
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
   ArraySetAsSeries(close, false);
   int t0 = rates_total - 2; // Strictly closed bar (non-repainting)
   datetime cur_closed = time[t0];

   bool any_htf_updated = false;

   // Refresh H4 bands + 5-perspective state rows + cascade context
   int h4_avail = Bars(_Symbol, PERIOD_H4);
   if(h4_avail >= 30)
     {
      datetime h4_last = iTime(_Symbol, PERIOD_H4, 1);
      if(ArraySize(g_h4_bands) == 0 || h4_last != g_last_h4_closed)
        {
         int req4 = MathMax(60, MathMin(InpH4HistoryBars, h4_avail - 1));
         MqlRates tmp4[];
         int c4 = CopyRatesChronological(_Symbol, PERIOD_H4, 1, req4, tmp4);
         if(c4 >= 30)
           {
            ArrayCopy(g_h4_rates, tmp4);
            ArraySetAsSeries(g_h4_rates, false);
            ComputeH4RangeBandsAndStates(g_h4_rates, InpFlatSlopeThr, g_h4_bands, g_h4_rows);
            ComputeH4CascadeHbbSeries(g_h4_rates, InpFlatSlopeThr, 1.25, g_h4_casc, g_h4_zpx, g_h4_sdir);
            g_last_h4_closed = h4_last;
            any_htf_updated = true;
           }
        }
     }

   // Refresh H1 BB144 + ZLEMA(144,233) state
   int h1_avail = Bars(_Symbol, PERIOD_H1);
   if(h1_avail >= 160)
     {
      datetime h1_last = iTime(_Symbol, PERIOD_H1, 1);
      if(ArraySize(g_h1_mid144) == 0 || h1_last != g_last_h1_closed)
        {
         int req1 = MathMax(300, MathMin(InpH1HistoryBars, h1_avail - 1));
         MqlRates tmp1[];
         int c1 = CopyRatesChronological(_Symbol, PERIOD_H1, 1, req1, tmp1);
         if(c1 >= 160)
           {
            ArrayCopy(g_h1_rates, tmp1);
            ArraySetAsSeries(g_h1_rates, false);
            double lc1[], lh1[], ll1[], tr1[];
            ArrayResize(lc1, c1); ArrayResize(lh1, c1); ArrayResize(ll1, c1); ArrayResize(tr1, c1);
            for(int i = 0; i < c1; i++)
              {
               lc1[i] = MtfSafeLog(g_h1_rates[i].close);
               lh1[i] = MtfSafeLog(g_h1_rates[i].high);
               ll1[i] = MtfSafeLog(g_h1_rates[i].low);
               if(i == 0) tr1[0] = MathMax(0.0, lh1[0] - ll1[0]);
               else tr1[i] = MathMax(lh1[i] - ll1[i], MathMax(MathAbs(lh1[i] - lc1[i - 1]), MathAbs(ll1[i] - lc1[i - 1])));
              }
            CalcO1LogBbSeries(lc1, tr1, 144, g_h1_mid144, g_h1_std144, g_h1_slp144);
            CalcAfsAndStochDCausalSeries(lh1, ll1, lc1, 144, g_h1_st144, g_h1_stsl144, g_h1_afs144, g_h1_afsc144);
            double z0[], a0[], s0[], v0[], ac0[], d0[], z1[], a1[], s1[], v1[], ac1[], d1[];
            CalcZlemaScaleSeries(lc1, tr1, 144, z0, a0, s0, v0, ac0, d0);
            CalcZlemaScaleSeries(lc1, tr1, 233, z1, a1, s1, v1, ac1, d1);
            CalcZlemaPairStateAtBar(lc1, z0, s0, v0, z1, v1, 144, c1 - 1, g_h1_pair144);
            g_last_h1_closed = h1_last;
            any_htf_updated = true;
           }
        }
     }

   // Refresh 1D MacroBox Core
   int d1_avail = Bars(_Symbol, PERIOD_D1);
   if(d1_avail >= 60)
     {
      datetime d1_last = iTime(_Symbol, PERIOD_D1, 1);
      if(ArraySize(g_d1_core) == 0 || d1_last != g_last_d1_closed)
        {
         int reqd = MathMax(120, MathMin(600, d1_avail - 1));
         MqlRates tmpd[];
         int cd = CopyRatesChronological(_Symbol, PERIOD_D1, 1, reqd, tmpd);
         if(cd >= 60)
           {
            ArrayCopy(g_d1_rates, tmpd);
            ArraySetAsSeries(g_d1_rates, false);
            ComputeDailyCoreSeries(g_d1_rates, g_d1_core);
            g_last_d1_closed = d1_last;
            any_htf_updated = true;
           }
        }
     }

   if(!any_htf_updated && prev_calculated > 0 && cur_closed == g_last_chart_closed)
      return(rates_total);

   int start_i = MathMax(0, rates_total - MathMax(100, InpMaxBarsToProcess));
   for(int i = 0; i < start_i; i++)
     {
      Buf1HUp[i]   = EMPTY_VALUE; Buf1HUpC[i]  = 0.0;
      Buf1HLo[i]   = EMPTY_VALUE; Buf1HLoC[i]  = 0.0;
      Buf4H1Up[i]  = EMPTY_VALUE; Buf4H1UpC[i] = 0.0;
      Buf4H1Lo[i]  = EMPTY_VALUE; Buf4H1LoC[i] = 0.0;
      Buf4H6Up[i]  = EMPTY_VALUE; Buf4H6UpC[i] = 0.0;
      Buf4H6Lo[i]  = EMPTY_VALUE; Buf4H6LoC[i] = 0.0;
      BufSymUp[i]  = EMPTY_VALUE; BufSymLo[i]  = EMPTY_VALUE; BufSymMid[i] = EMPTY_VALUE;
     }

   int n1 = ArraySize(g_h1_mid144);
   int n4 = ArraySize(g_h4_bands);
   for(int i = start_i; i <= t0; i++)
     {
      // 1H BB144
      if(InpShow1HBb144 && n1 > 0)
        {
         int h1i = FindLastClosedBarIndex(g_h1_rates, PERIOD_H1, time[i]);
         if(h1i >= 0 && h1i < n1 && MtfIsValid(g_h1_mid144[h1i]) && MtfIsValid(g_h1_std144[h1i]))
           {
            bool fl1 = MtfIsValid(g_h1_slp144[h1i]) && (MathAbs(g_h1_slp144[h1i]) <= InpFlatSlopeThr);
            Buf1HUp[i]  = MtfSafeExp(g_h1_mid144[h1i] + 2.0 * g_h1_std144[h1i]);
            Buf1HLo[i]  = MtfSafeExp(g_h1_mid144[h1i] - 2.0 * g_h1_std144[h1i]);
            Buf1HUpC[i] = fl1 ? 1.0 : 0.0;
            Buf1HLoC[i] = fl1 ? 1.0 : 0.0;
           }
         else { Buf1HUp[i] = EMPTY_VALUE; Buf1HLo[i] = EMPTY_VALUE; }
        }
      else { Buf1HUp[i] = EMPTY_VALUE; Buf1HLo[i] = EMPTY_VALUE; }

      // 4H BB144 / BB610 / SymAxis
      int h4i = (n4 > 0) ? FindLastClosedBarIndex(g_h4_rates, PERIOD_H4, time[i]) : -1;
      if(h4i >= 0 && h4i < n4 && g_h4_bands[h4i].valid)
        {
         SH4RangeBandPoint bp = g_h4_bands[h4i];
         if(InpShow4HBb144 && MtfIsValid(bp.bb144_up))
           {
            Buf4H1Up[i]  = bp.bb144_up;  Buf4H1Lo[i]  = bp.bb144_lo;
            Buf4H1UpC[i] = bp.bb144_flat ? 1.0 : 0.0;
            Buf4H1LoC[i] = bp.bb144_flat ? 1.0 : 0.0;
           }
         else { Buf4H1Up[i] = EMPTY_VALUE; Buf4H1Lo[i] = EMPTY_VALUE; }

         if(InpShow4HBb610 && MtfIsValid(bp.bb610_up))
           {
            Buf4H6Up[i]  = bp.bb610_up;  Buf4H6Lo[i]  = bp.bb610_lo;
            Buf4H6UpC[i] = bp.bb610_flat ? 1.0 : 0.0;
            Buf4H6LoC[i] = bp.bb610_flat ? 1.0 : 0.0;
           }
         else { Buf4H6Up[i] = EMPTY_VALUE; Buf4H6Lo[i] = EMPTY_VALUE; }

         if(InpShowH4SymRange && MtfIsValid(bp.sym_up))
           {
            BufSymUp[i]  = bp.sym_up;
            BufSymLo[i]  = bp.sym_lo;
            BufSymMid[i] = bp.sym_mid;
           }
         else { BufSymUp[i] = EMPTY_VALUE; BufSymLo[i] = EMPTY_VALUE; BufSymMid[i] = EMPTY_VALUE; }
        }
      else
        {
         Buf4H1Up[i] = EMPTY_VALUE; Buf4H1Lo[i] = EMPTY_VALUE;
         Buf4H6Up[i] = EMPTY_VALUE; Buf4H6Lo[i] = EMPTY_VALUE;
         BufSymUp[i] = EMPTY_VALUE; BufSymLo[i] = EMPTY_VALUE; BufSymMid[i] = EMPTY_VALUE;
        }
     }

   int f_i = rates_total - 1;
   Buf1HUp[f_i]  = EMPTY_VALUE; Buf1HLo[f_i]  = EMPTY_VALUE;
   Buf4H1Up[f_i] = EMPTY_VALUE; Buf4H1Lo[f_i] = EMPTY_VALUE;
   Buf4H6Up[f_i] = EMPTY_VALUE; Buf4H6Lo[f_i] = EMPTY_VALUE;
   BufSymUp[f_i] = EMPTY_VALUE; BufSymLo[f_i] = EMPTY_VALUE; BufSymMid[f_i] = EMPTY_VALUE;

   // Unified Range & State Matrix HUD
   if(InpShowMatrixHud)
     {
      SetRbBackdrop(735, 140);
      SetRbHudLine(0, "Persp  | State  | Range (Lo .. Up)   | Width  | Pos Gauge   | Osc / Ctx     | Wall/Rim", clrAqua);

      // Row 1: 1H 144
      SMtfPerspStateRow r1h;
      ResetMtfPerspStateRow(r1h);
      r1h.label = "1H  144";
      if(n1 > 0)
        {
         int i1 = FindLastClosedBarIndex(g_h1_rates, PERIOD_H1, time[t0]);
         if(i1 < 0) i1 = n1 - 1;
         r1h.pair_state_id = g_h1_pair144.state_id;
         r1h.order_sign    = g_h1_pair144.order_sign;
         if(MtfIsValid(g_h1_mid144[i1]) && MtfIsValid(g_h1_std144[i1]) && g_h1_std144[i1] > MTF_EPS)
           {
            double lcur = MtfSafeLog(close[t0]);
            r1h.lo_px    = MtfSafeExp(g_h1_mid144[i1] - 2.0 * g_h1_std144[i1]);
            r1h.up_px    = MtfSafeExp(g_h1_mid144[i1] + 2.0 * g_h1_std144[i1]);
            r1h.pos_norm = (lcur - g_h1_mid144[i1]) / (2.0 * g_h1_std144[i1]);
            r1h.bb_slope = g_h1_slp144[i1];
            r1h.bb_flat  = MtfIsValid(g_h1_slp144[i1]) && (MathAbs(g_h1_slp144[i1]) <= InpFlatSlopeThr);
           }
         r1h.stoch_d  = g_h1_st144[i1];
         r1h.afs      = g_h1_afs144[i1];
         r1h.wall_tag = r1h.bb_flat ? "FLAT_BB" :
                        ((MtfIsValid(r1h.pos_norm) && r1h.pos_norm >= 0.90) ? "TOP_RIM!" :
                        ((MtfIsValid(r1h.pos_norm) && r1h.pos_norm <= -0.90) ? "BOT_RIM*" : "-"));
         r1h.valid    = MtfIsValid(r1h.lo_px);
        }
      SetRbHudLine(1, BuildMatrixRowText(r1h), StateRowColor(r1h));

      // Rows 2..6: H4 55, 144, 377, 610, 1597
      for(int r = 0; r < 5 && r < ArraySize(g_h4_rows); r++)
         SetRbHudLine(2 + r, BuildMatrixRowText(g_h4_rows[r]), StateRowColor(g_h4_rows[r]));

      // Row 7: 1D Donch55 MacroBox
      int nd = ArraySize(g_d1_core);
      if(nd > 0)
        {
         int id = FindLastClosedBarIndex(g_d1_rates, PERIOD_D1, time[t0]);
         if(id < 0) id = nd - 1;
         SDailyCoreState dc = g_d1_core[id];
         double d_lo = MtfSafeExp(dc.donch_lo55);
         double d_hi = MtfSafeExp(dc.donch_hi55);
         double d_pos = (MtfIsValid(dc.donch_lo55) && MtfIsValid(dc.donch_hi55) && dc.donch_hi55 > dc.donch_lo55)
                        ? (2.0 * (MtfSafeLog(close[t0]) - dc.donch_lo55) / (dc.donch_hi55 - dc.donch_lo55) - 1.0)
                        : EMPTY_VALUE;
         string d_st = (dc.pos_a3 > 0) ? "BULL  " : ((dc.pos_a3 < 0) ? "BEAR  " : "FLAT  ");
         string d_w  = (MtfIsValid(d_lo) && MtfIsValid(d_hi) && d_lo > 0.0) ? StringFormat("%5.1f%%", (d_hi - d_lo) / d_lo * 100.0) : "  n/a";
         string d_wt = (dc.sf_macro_chop_z >= 0.5) ? "CHOP_BOX" : "TREND";
         SetRbHudLine(7, StringFormat("1D  D55 | %s | %s..%s | %s | %-11s | ChopZ %+.2f    | %s",
                                      d_st, FormatPxCompact(d_lo), FormatPxCompact(d_hi), d_w,
                                      FormatRangeGauge(d_pos), dc.sf_macro_chop_z, d_wt),
                      (dc.pos_a3 > 0) ? clrLimeGreen : ((dc.pos_a3 < 0) ? clrTomato : clrSilver));
        }
      else
         SetRbHudLine(7, "1D  D55 | WARM   | warming...", clrDimGray);

      // Row 8: H4 Symmetric Axis Range
      if(n4 > 0 && ArraySize(g_h4_casc) > 0)
        {
         int h4_now = FindLastClosedBarIndex(g_h4_rates, PERIOD_H4, time[t0]);
         if(h4_now < 0) h4_now = n4 - 1;
         SH4RangeBandPoint bn = g_h4_bands[h4_now];
         SH4CascadeHbbBar  bc = g_h4_casc[h4_now];
         string a_st  = (bn.sym_pair_a > 0) ? StringFormat("%d/%d", bn.sym_pair_a / 100, bn.sym_pair_b / 100) : "WARM";
         double a_pos = bc.um_sym_pos;
         string a_w   = (MtfIsValid(bn.sym_lo) && MtfIsValid(bn.sym_up) && bn.sym_lo > 0.0) ? StringFormat("%5.1f%%", (bn.sym_up - bn.sym_lo) / bn.sym_lo * 100.0) : "  n/a";
         string a_wt  = !MtfIsValid(a_pos) ? "-" : ((a_pos >= 0.85) ? "TOP_RIM!" : ((a_pos <= -0.85) ? "BOT_RIM*" : "MID"));
         SetRbHudLine(8, StringFormat("H4 Axis | %-6s | %s..%s | %s | %-11s | Tide %+.2f     | %s",
                                      a_st, FormatPxCompact(bn.sym_lo), FormatPxCompact(bn.sym_up), a_w,
                                      FormatRangeGauge(a_pos), MtfIsValid(bc.um_tide) ? bc.um_tide : 0.0, a_wt),
                      (a_wt == "TOP_RIM!") ? clrTomato : ((a_wt == "BOT_RIM*") ? clrLimeGreen : clrAqua));
        }
      else
         SetRbHudLine(8, "H4 Axis | WARM   | warming...", clrDimGray);
     }

   g_last_chart_closed = cur_closed;
   return(rates_total);
  }
//+------------------------------------------------------------------+
