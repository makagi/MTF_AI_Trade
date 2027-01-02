//+------------------------------------------------------------------+
//|                                   MTF_SA_ZlemaField_Overlay.mq5  |
//|   Phase 5.10 Overlay: Pure-ZLEMA 55/89/144/233 + (k,k+1,k+2)    |
//|   Triad Cascade Lookahead, 3-Rail RW Projection & X1->X2 Markers |
//+------------------------------------------------------------------+
#property copyright "MTF_AI_Trade"
#property version   "1.30"
#property description "Phase 5.10 (CS-29..CS-39): Pure-ZLEMA 55/89/144/233 S/R lines, 3-rail (k,k+1,k+2) RW_Price_Filter projection, X1->X2 sequential cross markers, SymTgt mirror line & Student-t Reach Cones."
#property description "HUD: ZLEMA Pair State, 4-Triad Cascade Lookahead Strip (55/89/144..233/377/610), RW_Price_Room, CS32_F6, CS35_V4/V1 & CS-38/39 H4 summary."
#property description "Strictly causal (closed bar t0 = rates_total - 2, non-repainting) & exact log-dual symmetric."
#property indicator_chart_window
#property indicator_buffers 4
#property indicator_plots   4

//--- Plot 1: Z_55 (Cyan)
#property indicator_label1  "ZLEMA 55"
#property indicator_type1   DRAW_LINE
#property indicator_color1  clrCyan
#property indicator_style1  STYLE_SOLID
#property indicator_width1  1

//--- Plot 2: Z_89 (Gold)
#property indicator_label2  "ZLEMA 89"
#property indicator_type2   DRAW_LINE
#property indicator_color2  clrGold
#property indicator_style2  STYLE_SOLID
#property indicator_width2  2

//--- Plot 3: Z_144 (DeepSkyBlue)
#property indicator_label3  "ZLEMA 144"
#property indicator_type3   DRAW_LINE
#property indicator_color3  clrDeepSkyBlue
#property indicator_style3  STYLE_SOLID
#property indicator_width3  2

//--- Plot 4: Z_233 (OrangeRed)
#property indicator_label4  "ZLEMA 233"
#property indicator_type4   DRAW_LINE
#property indicator_color4  clrOrangeRed
#property indicator_style4  STYLE_SOLID
#property indicator_width4  2

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>
#include <MTF_AI_Trade/Core/CausalSync.mqh>
#include <MTF_AI_Trade/Features/ZlemaSrField.mqh>
#include <MTF_AI_Trade/Features/MtfCascadeHbbField.mqh>

input int    InpBrokerUtcOffsetHours = 0;      // Broker Server Time - UTC (hours)
input int    InpSensorPeriod         = 8;      // Fast Low-Vol Lead Sensor ZLEMA Period (Z_8)
input int    InpFastPeriod           = 55;     // Plot 1 ZLEMA Period (Z_55)
input int    InpChildPeriod          = 89;     // Plot 2 ZLEMA Period / Cone Child (Z_89)
input int    InpParentPeriod         = 144;    // Plot 3 ZLEMA Period / Cone Parent & Vol Regime (Z_144)
input int    InpMacroPeriod          = 233;    // Plot 4 ZLEMA Period / Macro Anchor (Z_233)
input int    InpConeHorizonBars      = 72;     // RW_Price_Filter Forward Projection Bars (<=144)
input double InpRoomHorizonFrac      = 0.50;   // RW_Price_Room Fraction of Parent Period
input double InpConeQ80Mult          = 0.48;   // Causal S2-C Student-t 80% Base Half-Width (sigma_k units)
input bool   InpConeUseStudentT      = true;   // Use Student-t (df=3.5) Fat-Tail Scaling vs Gaussian
input bool   InpShowOuter95Cone      = true;   // Draw 95% Outer Warning Cone (x1.86 Student-t / x1.53 Gauss)
input bool   InpShowOuter99Cone      = true;   // Draw 99% Extreme Tail Cone (x3.23 Student-t / x2.01 Gauss)
input int    InpMaxBarsToProcess     = 6000;   // Max Historical Bars to Compute (performance cap)
input bool   InpShowForwardCone      = true;   // Draw RW_Price_Filter Rails & 80%/95%/99% Reach Cones
input bool   InpShowWallCrossMarker  = true;   // Mark Predicted Parent-Wall Crossing Bar
input bool   InpShowHud              = true;   // Show Top-Right Phase 5 Status HUD
input bool   InpShowHudBackdrop      = true;   // Draw Dark Backdrop Behind Top-Right HUD
input double InpF6ZInBbThr           = 0.50;   // CS32_F6 ZLEMA-in-BB Overextension Threshold
input double InpF6DampMult           = 0.65;   // CS32_F6 Exhaustion Size Multiplier
input double InpV4LowSqThr           = 0.30;   // CS35_V4 Low-Vol Regime Threshold (sq_pct_144)
input double InpV4HighSqThr          = 0.70;   // CS35_V4 High-Vol Regime Threshold (sq_pct_144)
input double InpV4BoostMult          = 1.15;   // CS35_V4 Aligned Role Boost Multiplier
input double InpV4DampMult           = 0.80;   // CS35_V4 Opposed Role Damp Multiplier
input double InpV1LowVolSqThr        = 0.50;   // CS35_V1 Low-Vol RW-Wall Lock Threshold (sq_pct_144)
input double InpV1UnrSigmaGate       = 1.50;   // CS35_V1 Unrealized Profit Gate (sigma_k units)
input bool   InpShowH4UltraMacroLines = true;  // CS-38/39: Draw Right-Side H4 ZLEMA 610..17711 Lines
input int    InpH4UltraMacroMaxBars  = 14000;  // CS-38/39: H4 History Bars for 610..17711
input double InpH4HbbFlatThr         = 0.25;   // CS-39: Horizontal BB |slope_mid| Threshold
input double InpH4HbbVelThr          = 1.25;   // CS-39: Slam Impact Velocity Threshold
input bool   InpShowTriadForecast    = true;   // Phase 5.10: Project 3-Rail Triad (k,k+1,k+2), X1->X2 & SymTgt
input bool   InpShowTriadLadderHud   = true;   // Phase 5.10: Show 4-Triad Lookahead Strip in HUD

#define MTFSA_ZL_PREFIX "MTFSA_ZL_"

//--- Indicator buffers (chronological: 0 = oldest .. rates_total - 1 = newest)
double BufZFast[];
double BufZChild[];
double BufZParent[];
double BufZMacro[];

//--- Closed-bar state cache to avoid recomputing objects/HUD on every intrabar tick
datetime         g_last_closed_bar_time = 0;
MqlRates         g_h4_um_rates[];
SH4CascadeHbbBar g_h4_um_bars[];
double           g_h4_um_z_px[];
int              g_h4_um_dir[];
datetime         g_last_h4_um_closed_time = 0;

void DrawH4UltraMacroLines(const datetime t0_time, const int h_draw, const double cur_close)
  {
   ObjectsDeleteAll(0, MTFSA_ZL_PREFIX + "UM_");
   if(!InpShowH4UltraMacroLines || ArraySize(g_h4_um_z_px) < MTF_H4_ZLEMA_COUNT || cur_close <= 0.0)
      return;
   int bar_sec = PeriodSeconds((ENUM_TIMEFRAMES)_Period);
   if(bar_sec <= 0)
      bar_sec = 3600;
   datetime t_end = t0_time + (datetime)((long)MathMax(12, h_draw) * (long)bar_sec);
   datetime t_beg = t0_time - (datetime)((long)MathMax(6, h_draw / 2) * (long)bar_sec);

   // Collect active scales 610..17711 and sort ascending by price for stagger layout
   int    idx_s[8];
   double px_s[8];
   int    dir_s[8];
   int    cnt = 0;
   for(int k = 7; k < MTF_H4_ZLEMA_COUNT; k++)
     {
      double px = g_h4_um_z_px[k];
      if(!MtfIsValid(px) || px <= 0.0)
         continue;
      idx_s[cnt] = MTF_H4_ZLEMA_SCALES[k];
      px_s[cnt]  = px;
      dir_s[cnt] = g_h4_um_dir[k];
      cnt++;
     }
   for(int i = 1; i < cnt; i++)
     {
      int    ti = idx_s[i];
      double tp = px_s[i];
      int    td = dir_s[i];
      int j = i - 1;
      while(j >= 0 && px_s[j] > tp)
        {
         idx_s[j + 1] = idx_s[j];
         px_s[j + 1]  = px_s[j];
         dir_s[j + 1] = dir_s[j];
         j--;
        }
      idx_s[j + 1] = ti;
      px_s[j + 1]  = tp;
      dir_s[j + 1] = td;
     }

   int    slot    = 0;
   double prev_lp = -1e100;
   for(int i = 0; i < cnt; i++)
     {
      int    S        = idx_s[i];
      double px       = px_s[i];
      int    sd       = dir_s[i];
      double lp       = MathLog(px);
      double dist_pct = (px - cur_close) / cur_close * 100.0;
      string role     = (px <= cur_close) ? "SUP" : "RES";
      string arrow    = (sd == 2) ? "!" : ((sd == -2) ? "*" : ((sd > 0) ? "^" : ((sd < 0) ? "v" : ".")));
      color  clr      = (sd > 0) ? clrMediumSeaGreen : ((sd < 0) ? clrIndianRed : clrDimGray);

      string lnm = MTFSA_ZL_PREFIX + StringFormat("UM_L_%d", S);
      ObjectCreate(0, lnm, OBJ_TREND, 0, t_beg, px, t_end, px);
      ObjectSetInteger(0, lnm, OBJPROP_RAY_RIGHT, false);
      ObjectSetInteger(0, lnm, OBJPROP_RAY_LEFT, false);
      ObjectSetInteger(0, lnm, OBJPROP_SELECTABLE, false);
      ObjectSetInteger(0, lnm, OBJPROP_HIDDEN, true);
      ObjectSetInteger(0, lnm, OBJPROP_COLOR, clr);
      ObjectSetInteger(0, lnm, OBJPROP_STYLE, (S >= 4181) ? STYLE_DASHDOT : STYLE_DOT);
      ObjectSetInteger(0, lnm, OBJPROP_WIDTH, (S >= 6765) ? 2 : 1);

      if(lp - prev_lp <= 0.006)
         slot = (slot + 1) % 3;
      else
         slot = 0;
      prev_lp = lp;
      datetime t_lbl = t_end + (datetime)((long)(slot * 10) * (long)bar_sec);

      string tnm = MTFSA_ZL_PREFIX + StringFormat("UM_T_%d", S);
      ObjectCreate(0, tnm, OBJ_TEXT, 0, t_lbl, px);
      ObjectSetString(0, tnm, OBJPROP_TEXT, StringFormat(" H4 Z%d %s %s (%+.1f%%)", S, role, arrow, dist_pct));
      ObjectSetString(0, tnm, OBJPROP_FONT, "Consolas");
      ObjectSetInteger(0, tnm, OBJPROP_FONTSIZE, 7);
      ObjectSetInteger(0, tnm, OBJPROP_COLOR, clr);
      ObjectSetInteger(0, tnm, OBJPROP_ANCHOR, ANCHOR_LEFT);
      ObjectSetInteger(0, tnm, OBJPROP_SELECTABLE, false);
      ObjectSetInteger(0, tnm, OBJPROP_HIDDEN, true);
     }
  }

//+------------------------------------------------------------------+
void ClearZlemaObjects()
  {
   ObjectsDeleteAll(0, MTFSA_ZL_PREFIX);
  }

void ClearProjectionObjects()
  {
   ObjectsDeleteAll(0, MTFSA_ZL_PREFIX + "PRJ_");
  }

void SetHudBackdrop(const int width, const int height)
  {
   string name = MTFSA_ZL_PREFIX + "HUD_BG";
   if(!InpShowHudBackdrop)
     {
      if(ObjectFind(0, name) >= 0)
         ObjectDelete(0, name);
      return;
     }
   if(ObjectFind(0, name) < 0)
     {
      ObjectCreate(0, name, OBJ_RECTANGLE_LABEL, 0, 0, 0);
      ObjectSetInteger(0, name, OBJPROP_CORNER, CORNER_RIGHT_UPPER);
      ObjectSetInteger(0, name, OBJPROP_BORDER_TYPE, BORDER_FLAT);
      ObjectSetInteger(0, name, OBJPROP_SELECTABLE, false);
      ObjectSetInteger(0, name, OBJPROP_HIDDEN, true);
      ObjectSetInteger(0, name, OBJPROP_BACK, false);
      ObjectSetInteger(0, name, OBJPROP_ZORDER, 0);
     }
   ObjectSetInteger(0, name, OBJPROP_XDISTANCE, 8);
   ObjectSetInteger(0, name, OBJPROP_YDISTANCE, 12);
   ObjectSetInteger(0, name, OBJPROP_XSIZE, width);
   ObjectSetInteger(0, name, OBJPROP_YSIZE, height);
   ObjectSetInteger(0, name, OBJPROP_BGCOLOR, C'14,18,26');
   ObjectSetInteger(0, name, OBJPROP_COLOR, C'50,60,76');
  }

void SetHudLine(const int row, const string text, const color clr)
  {
   string name = MTFSA_ZL_PREFIX + StringFormat("HUD_%02d", row);
   if(ObjectFind(0, name) < 0)
     {
      ObjectCreate(0, name, OBJ_LABEL, 0, 0, 0);
      ObjectSetInteger(0, name, OBJPROP_CORNER, CORNER_RIGHT_UPPER);
      ObjectSetInteger(0, name, OBJPROP_ANCHOR, ANCHOR_RIGHT_UPPER);
      ObjectSetString(0, name, OBJPROP_FONT, "Consolas");
      ObjectSetInteger(0, name, OBJPROP_FONTSIZE, 9);
      ObjectSetInteger(0, name, OBJPROP_SELECTABLE, false);
      ObjectSetInteger(0, name, OBJPROP_HIDDEN, true);
      ObjectSetInteger(0, name, OBJPROP_ZORDER, 1);
     }
   ObjectSetInteger(0, name, OBJPROP_XDISTANCE, 14);
   ObjectSetInteger(0, name, OBJPROP_YDISTANCE, 18 + row * 16);
   ObjectSetInteger(0, name, OBJPROP_COLOR, clr);
   ObjectSetString(0, name, OBJPROP_TEXT, text);
  }

void DrawTrendSeg(const string name,
                  const datetime t1,
                  const double p1,
                  const datetime t2,
                  const double p2,
                  const color clr,
                  const ENUM_LINE_STYLE style,
                  const int width)
  {
   if(!MtfIsValid(p1) || !MtfIsValid(p2) || t2 <= t1)
      return;
   if(ObjectFind(0, name) < 0)
     {
      ObjectCreate(0, name, OBJ_TREND, 0, t1, p1, t2, p2);
      ObjectSetInteger(0, name, OBJPROP_RAY_RIGHT, false);
      ObjectSetInteger(0, name, OBJPROP_RAY_LEFT, false);
      ObjectSetInteger(0, name, OBJPROP_SELECTABLE, false);
      ObjectSetInteger(0, name, OBJPROP_HIDDEN, true);
      ObjectSetInteger(0, name, OBJPROP_BACK, false);
     }
   else
     {
      ObjectMove(0, name, 0, t1, p1);
      ObjectMove(0, name, 1, t2, p2);
     }
   ObjectSetInteger(0, name, OBJPROP_COLOR, clr);
   ObjectSetInteger(0, name, OBJPROP_STYLE, style);
   ObjectSetInteger(0, name, OBJPROP_WIDTH, width);
  }

void DrawForwardConeAndCross(const datetime t0_time,
                             const int h_draw,
                             const double sig_child,
                             const double &rwp_child[],
                             const double &rwp_parent[],
                             const SRwPriceRoomResult &room)
  {
   ClearProjectionObjects();
   if(!InpShowForwardCone || h_draw < 2)
      return;

   int bar_sec = PeriodSeconds((ENUM_TIMEFRAMES)_Period);
   if(bar_sec <= 0)
      bar_sec = 3600;

   int step = MathMax(1, h_draw / 12);
   int seg_idx = 0;
   for(int tau = 0; tau < h_draw; tau += step)
     {
      int tau_next = MathMin(h_draw, tau + step);
      datetime ts1 = t0_time + (datetime)((long)tau * (long)bar_sec);
      datetime ts2 = t0_time + (datetime)((long)tau_next * (long)bar_sec);

      DrawTrendSeg(MTFSA_ZL_PREFIX + StringFormat("PRJ_RC_%02d", seg_idx),
                   ts1, MtfSafeExp(rwp_child[tau]),
                   ts2, MtfSafeExp(rwp_child[tau_next]),
                   clrDeepSkyBlue, STYLE_DASH, 1);

      DrawTrendSeg(MTFSA_ZL_PREFIX + StringFormat("PRJ_RP_%02d", seg_idx),
                   ts1, MtfSafeExp(rwp_parent[tau]),
                   ts2, MtfSafeExp(rwp_parent[tau_next]),
                   clrOrangeRed, STYLE_DASH, 1);

      if(MtfIsValid(sig_child) && sig_child > MTF_EPS && InpConeQ80Mult > 0.0)
        {
         double w80_1 = CalcReachConeHalfWidth(InpConeQ80Mult, sig_child, tau,      h_draw, 0.80, InpConeUseStudentT);
         double w80_2 = CalcReachConeHalfWidth(InpConeQ80Mult, sig_child, tau_next, h_draw, 0.80, InpConeUseStudentT);
         DrawTrendSeg(MTFSA_ZL_PREFIX + StringFormat("PRJ_CU_%02d", seg_idx),
                      ts1, MtfSafeExp(rwp_child[tau] + w80_1),
                      ts2, MtfSafeExp(rwp_child[tau_next] + w80_2),
                      clrAqua, STYLE_DOT, 1);
         DrawTrendSeg(MTFSA_ZL_PREFIX + StringFormat("PRJ_CL_%02d", seg_idx),
                      ts1, MtfSafeExp(rwp_child[tau] - w80_1),
                      ts2, MtfSafeExp(rwp_child[tau_next] - w80_2),
                      clrAqua, STYLE_DOT, 1);

         if(InpShowOuter95Cone)
           {
            double w95_1 = CalcReachConeHalfWidth(InpConeQ80Mult, sig_child, tau,      h_draw, 0.95, InpConeUseStudentT);
            double w95_2 = CalcReachConeHalfWidth(InpConeQ80Mult, sig_child, tau_next, h_draw, 0.95, InpConeUseStudentT);
            DrawTrendSeg(MTFSA_ZL_PREFIX + StringFormat("PRJ_C95U_%02d", seg_idx),
                         ts1, MtfSafeExp(rwp_child[tau] + w95_1),
                         ts2, MtfSafeExp(rwp_child[tau_next] + w95_2),
                         clrDarkOrange, STYLE_DOT, 1);
            DrawTrendSeg(MTFSA_ZL_PREFIX + StringFormat("PRJ_C95L_%02d", seg_idx),
                         ts1, MtfSafeExp(rwp_child[tau] - w95_1),
                         ts2, MtfSafeExp(rwp_child[tau_next] - w95_2),
                         clrDarkOrange, STYLE_DOT, 1);
           }

         if(InpShowOuter99Cone)
           {
            double w99_1 = CalcReachConeHalfWidth(InpConeQ80Mult, sig_child, tau,      h_draw, 0.99, InpConeUseStudentT);
            double w99_2 = CalcReachConeHalfWidth(InpConeQ80Mult, sig_child, tau_next, h_draw, 0.99, InpConeUseStudentT);
            DrawTrendSeg(MTFSA_ZL_PREFIX + StringFormat("PRJ_C99U_%02d", seg_idx),
                         ts1, MtfSafeExp(rwp_child[tau] + w99_1),
                         ts2, MtfSafeExp(rwp_child[tau_next] + w99_2),
                         clrTomato, STYLE_DASHDOTDOT, 1);
            DrawTrendSeg(MTFSA_ZL_PREFIX + StringFormat("PRJ_C99L_%02d", seg_idx),
                         ts1, MtfSafeExp(rwp_child[tau] - w99_1),
                         ts2, MtfSafeExp(rwp_child[tau_next] - w99_2),
                         clrTomato, STYLE_DASHDOTDOT, 1);
           }
        }
      seg_idx++;
     }

   if(InpShowWallCrossMarker && !InpShowTriadForecast && room.valid && room.rw_wall_cross_tau >= 1 && room.rw_wall_cross_tau <= h_draw)
     {
      int ct = room.rw_wall_cross_tau;
      datetime tc = t0_time + (datetime)((long)ct * (long)bar_sec);
      double   pc = MtfSafeExp(rwp_child[ct]);

      string vname = MTFSA_ZL_PREFIX + "PRJ_XLINE";
      if(ObjectCreate(0, vname, OBJ_VLINE, 0, tc, 0))
        {
         ObjectSetInteger(0, vname, OBJPROP_COLOR, clrTomato);
         ObjectSetInteger(0, vname, OBJPROP_STYLE, STYLE_DOT);
         ObjectSetInteger(0, vname, OBJPROP_WIDTH, 1);
         ObjectSetInteger(0, vname, OBJPROP_SELECTABLE, false);
         ObjectSetInteger(0, vname, OBJPROP_HIDDEN, true);
        }

      if(MtfIsValid(pc))
        {
         string tname = MTFSA_ZL_PREFIX + "PRJ_XTXT";
         if(ObjectCreate(0, tname, OBJ_TEXT, 0, tc, pc))
           {
            ObjectSetString(0, tname, OBJPROP_TEXT, StringFormat(" RW_X +%db", ct));
            ObjectSetString(0, tname, OBJPROP_FONT, "Consolas");
            ObjectSetInteger(0, tname, OBJPROP_FONTSIZE, 8);
            ObjectSetInteger(0, tname, OBJPROP_COLOR, clrTomato);
            ObjectSetInteger(0, tname, OBJPROP_SELECTABLE, false);
            ObjectSetInteger(0, tname, OBJPROP_HIDDEN, true);
           }
        }
     }
  }

void DrawTriadForwardOverlay(const datetime t0_time,
                             const int h_draw,
                             const double cur_close,
                             const SZlemaTriadForecast &tr,
                             const double &rwp0[])
  {
   ObjectsDeleteAll(0, MTFSA_ZL_PREFIX + "PRJ_TR_");
   if(!InpShowTriadForecast || !InpShowForwardCone || !tr.valid || h_draw < 2)
      return;

   int bar_sec = PeriodSeconds((ENUM_TIMEFRAMES)_Period);
   if(bar_sec <= 0)
      bar_sec = 3600;

   // 1. Third forward rail: Z_k (Gold dash, matching Plot 2 Z_Child)
   int n0 = ArraySize(rwp0);
   if(n0 > h_draw)
     {
      int step = MathMax(1, h_draw / 12);
      int seg_idx = 0;
      for(int tau = 0; tau < h_draw; tau += step)
        {
         int tau_next = MathMin(h_draw, tau + step);
         datetime ts1 = t0_time + (datetime)((long)tau * (long)bar_sec);
         datetime ts2 = t0_time + (datetime)((long)tau_next * (long)bar_sec);
         DrawTrendSeg(MTFSA_ZL_PREFIX + StringFormat("PRJ_TR_R0_%02d", seg_idx),
                      ts1, MtfSafeExp(rwp0[tau]),
                      ts2, MtfSafeExp(rwp0[tau_next]),
                      clrGold, STYLE_DASH, 1);
         seg_idx++;
        }
     }

   // 2. Sequential crossing timeline markers: X1 (k x k+1) & X2 (k+1 x k+2)
   if(InpShowWallCrossMarker)
     {
      if(tr.cross_tau_01 >= 1 && tr.cross_tau_01 <= h_draw)
        {
         datetime tc1 = t0_time + (datetime)((long)tr.cross_tau_01 * (long)bar_sec);
         string vn1 = MTFSA_ZL_PREFIX + "PRJ_TR_X1L";
         if(ObjectCreate(0, vn1, OBJ_VLINE, 0, tc1, 0))
           {
            ObjectSetInteger(0, vn1, OBJPROP_COLOR, clrGold);
            ObjectSetInteger(0, vn1, OBJPROP_STYLE, STYLE_DOT);
            ObjectSetInteger(0, vn1, OBJPROP_WIDTH, 1);
            ObjectSetInteger(0, vn1, OBJPROP_SELECTABLE, false);
            ObjectSetInteger(0, vn1, OBJPROP_HIDDEN, true);
           }
         if(MtfIsValid(tr.cross_px_01) && tr.cross_px_01 > 0.0)
           {
            string tn1 = MTFSA_ZL_PREFIX + "PRJ_TR_X1T";
            if(ObjectCreate(0, tn1, OBJ_TEXT, 0, tc1, tr.cross_px_01))
              {
               ObjectSetString(0, tn1, OBJPROP_TEXT, StringFormat(" X1(%d/%d) +%db", tr.p0, tr.p1, tr.cross_tau_01));
               ObjectSetString(0, tn1, OBJPROP_FONT, "Consolas");
               ObjectSetInteger(0, tn1, OBJPROP_FONTSIZE, 8);
               ObjectSetInteger(0, tn1, OBJPROP_COLOR, clrGold);
               ObjectSetInteger(0, tn1, OBJPROP_ANCHOR, ANCHOR_LEFT_LOWER);
               ObjectSetInteger(0, tn1, OBJPROP_SELECTABLE, false);
               ObjectSetInteger(0, tn1, OBJPROP_HIDDEN, true);
              }
           }
        }

      if(tr.cross_tau_12 >= 1 && tr.cross_tau_12 <= h_draw)
        {
         datetime tc2 = t0_time + (datetime)((long)tr.cross_tau_12 * (long)bar_sec);
         string vn2 = MTFSA_ZL_PREFIX + "PRJ_TR_X2L";
         if(ObjectCreate(0, vn2, OBJ_VLINE, 0, tc2, 0))
           {
            ObjectSetInteger(0, vn2, OBJPROP_COLOR, clrTomato);
            ObjectSetInteger(0, vn2, OBJPROP_STYLE, STYLE_DOT);
            ObjectSetInteger(0, vn2, OBJPROP_WIDTH, 1);
            ObjectSetInteger(0, vn2, OBJPROP_SELECTABLE, false);
            ObjectSetInteger(0, vn2, OBJPROP_HIDDEN, true);
           }
         if(MtfIsValid(tr.cross_px_12) && tr.cross_px_12 > 0.0)
           {
            string tn2 = MTFSA_ZL_PREFIX + "PRJ_TR_X2T";
            if(ObjectCreate(0, tn2, OBJ_TEXT, 0, tc2, tr.cross_px_12))
              {
               ObjectSetString(0, tn2, OBJPROP_TEXT, StringFormat(" X2(%d/%d) +%db", tr.p1, tr.p2, tr.cross_tau_12));
               ObjectSetString(0, tn2, OBJPROP_FONT, "Consolas");
               ObjectSetInteger(0, tn2, OBJPROP_FONTSIZE, 8);
               ObjectSetInteger(0, tn2, OBJPROP_COLOR, clrTomato);
               ObjectSetInteger(0, tn2, OBJPROP_ANCHOR, ANCHOR_LEFT_UPPER);
               ObjectSetInteger(0, tn2, OBJPROP_SELECTABLE, false);
               ObjectSetInteger(0, tn2, OBJPROP_HIDDEN, true);
              }
           }
        }
     }

   // 3. Exact symmetric axis mirror target: exp(2*z_{k+1} - z_{k+2})
   if(MtfIsValid(tr.sym_target_px) && tr.sym_target_px > 0.0 && cur_close > 0.0)
     {
      datetime t_end = t0_time + (datetime)((long)h_draw * (long)bar_sec);
      DrawTrendSeg(MTFSA_ZL_PREFIX + "PRJ_TR_SYM_L", t0_time, tr.sym_target_px, t_end, tr.sym_target_px,
                   clrViolet, STYLE_DASHDOT, 1);
      double dp = (tr.sym_target_px - cur_close) / cur_close * 100.0;
      string sn = MTFSA_ZL_PREFIX + "PRJ_TR_SYM_T";
      if(ObjectCreate(0, sn, OBJ_TEXT, 0, t_end, tr.sym_target_px))
        {
         ObjectSetString(0, sn, OBJPROP_TEXT, StringFormat(" SymTgt(%d/%d) %+.1f%%", tr.p1, tr.p2, dp));
         ObjectSetString(0, sn, OBJPROP_FONT, "Consolas");
         ObjectSetInteger(0, sn, OBJPROP_FONTSIZE, 8);
         ObjectSetInteger(0, sn, OBJPROP_COLOR, clrViolet);
         ObjectSetInteger(0, sn, OBJPROP_ANCHOR, ANCHOR_LEFT);
         ObjectSetInteger(0, sn, OBJPROP_SELECTABLE, false);
         ObjectSetInteger(0, sn, OBJPROP_HIDDEN, true);
        }
     }
  }

color TriadOutlookColor(const SZlemaTriadForecast &tr)
  {
   if(!tr.valid)
      return clrDimGray;
   if(tr.outlook_tag == "DOMINO_BRK" || tr.outlook_tag == "SNAP_TRAP!")
      return clrTomato;
   if(tr.outlook_tag == "IGNITE_UP" || tr.outlook_tag == "IGNITE_DN")
      return clrAqua;
   if(tr.outlook_tag == "X_COUNTDN" || tr.outlook_tag == "EROSION_1H")
      return clrOrange;
   if(tr.outlook_tag == "THRUST_UP" || tr.outlook_tag == "SPRING_UP")
      return clrLimeGreen;
   if(tr.outlook_tag == "THRUST_DN" || tr.outlook_tag == "SPRING_DN")
      return clrLightSalmon;
   return clrSilver;
  }

string FormatTriadHudRow(const SZlemaTriadForecast &tr, const double cur_close)
  {
   string k_lbl = StringFormat("%3d/%3d/%3d", tr.p0, tr.p1, tr.p2);
   if(!tr.valid)
      return StringFormat("%-11s | WARM        | WARM       | -/- |  -- -> --  |   n/a", k_lbl);
   string p01 = CompactZlemaPairTag(tr.pair_01.state_id, tr.pair_01.order_sign);
   string p12 = CompactZlemaPairTag(tr.pair_12.state_id, tr.pair_12.order_sign);
   string b2h = StringFormat("%d/%s", tr.up_brk_level, (tr.two_hop_stage >= 0) ? IntegerToString(tr.two_hop_stage) : "-");
   string x1s = (tr.cross_tau_01 >= 1) ? StringFormat("+%2db", tr.cross_tau_01) : "  --";
   string x2s = (tr.cross_tau_12 >= 1) ? StringFormat("+%2db", tr.cross_tau_12) : "  --";
   string sym_s = (MtfIsValid(tr.sym_target_px) && tr.sym_target_px > 0.0 && cur_close > 0.0)
                  ? StringFormat("%+5.1f%%", (tr.sym_target_px - cur_close) / cur_close * 100.0)
                  : "  n/a";
   return StringFormat("%-11s | %-4s x %-4s | %-10s | %3s | %4s->%4s | %6s",
                       k_lbl, p01, p12, tr.outlook_tag, b2h, x1s, x2s, sym_s);
  }

//+------------------------------------------------------------------+
int OnInit()
  {
   if(InpSensorPeriod < 1 || InpFastPeriod < 2 || InpChildPeriod < 2 ||
      InpParentPeriod < 2 || InpMacroPeriod < 2)
      return(INIT_PARAMETERS_INCORRECT);

   SetIndexBuffer(0, BufZFast, INDICATOR_DATA);
   SetIndexBuffer(1, BufZChild, INDICATOR_DATA);
   SetIndexBuffer(2, BufZParent, INDICATOR_DATA);
   SetIndexBuffer(3, BufZMacro, INDICATOR_DATA);

   for(int p = 0; p < 4; p++)
      PlotIndexSetDouble(p, PLOT_EMPTY_VALUE, EMPTY_VALUE);

   PlotIndexSetString(0, PLOT_LABEL, StringFormat("ZLEMA %d", InpFastPeriod));
   PlotIndexSetString(1, PLOT_LABEL, StringFormat("ZLEMA %d", InpChildPeriod));
   PlotIndexSetString(2, PLOT_LABEL, StringFormat("ZLEMA %d", InpParentPeriod));
   PlotIndexSetString(3, PLOT_LABEL, StringFormat("ZLEMA %d", InpMacroPeriod));

   ArraySetAsSeries(BufZFast, false);
   ArraySetAsSeries(BufZChild, false);
   ArraySetAsSeries(BufZParent, false);
   ArraySetAsSeries(BufZMacro, false);

   g_last_closed_bar_time = 0;
   IndicatorSetString(INDICATOR_SHORTNAME,
                      StringFormat("MTF_SA_ZlemaField(%d/%d/%d/%d)",
                                   InpFastPeriod, InpChildPeriod, InpParentPeriod, InpMacroPeriod));
   return(INIT_SUCCEEDED);
  }

//+------------------------------------------------------------------+
void OnDeinit(const int reason)
  {
   ClearZlemaObjects();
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

   // Enforce chronological indexing on input arrays
   ArraySetAsSeries(time, false);
   ArraySetAsSeries(open, false);
   ArraySetAsSeries(high, false);
   ArraySetAsSeries(low, false);
   ArraySetAsSeries(close, false);

   int t0 = rates_total - 2; // strictly closed bar (non-repainting)
   if(prev_calculated > 0 && time[t0] == g_last_closed_bar_time)
     {
      // Keep forming bar empty (zero repainting)
      BufZFast[rates_total - 1]   = EMPTY_VALUE;
      BufZChild[rates_total - 1]  = EMPTY_VALUE;
      BufZParent[rates_total - 1] = EMPTY_VALUE;
      BufZMacro[rates_total - 1]  = EMPTY_VALUE;
      return(rates_total);
     }

   int cap_bars = MathMax(InpMacroPeriod * 4, InpMaxBarsToProcess);
   int start_i  = MathMax(0, rates_total - cap_bars);
   int n_win    = rates_total - start_i;
   int t0_rel   = t0 - start_i;
   if(t0_rel < 5)
      return(rates_total);

   for(int i = 0; i < start_i; i++)
     {
      BufZFast[i]   = EMPTY_VALUE;
      BufZChild[i]  = EMPTY_VALUE;
      BufZParent[i] = EMPTY_VALUE;
      BufZMacro[i]  = EMPTY_VALUE;
     }

   MqlRates sub_rates[];
   double   lc[];
   ArrayResize(sub_rates, n_win);
   ArrayResize(lc, n_win);
   ArraySetAsSeries(sub_rates, false);
   ArraySetAsSeries(lc, false);

   for(int i = 0; i < n_win; i++)
     {
      int idx = start_i + i;
      sub_rates[i].time  = time[idx];
      sub_rates[i].open  = open[idx];
      sub_rates[i].high  = high[idx];
      sub_rates[i].low   = low[idx];
      sub_rates[i].close = close[idx];
      sub_rates[i].tick_volume = tick_volume[idx];
      sub_rates[i].spread      = spread[idx];
      sub_rates[i].real_volume = volume[idx];
      lc[i] = MtfSafeLog(close[idx]);
     }

   double tr_log[];
   CalcZlemaLogTrueRangeSeries(sub_rates, tr_log);

   double z_sens[];
   double z_fast[], atr_fast[], sig_fast[], vel_fast[], acc_fast[], dist_fast[];
   double z_ch[], atr_ch[], sig_ch[], vel_ch[], acc_ch[], dist_ch[];
   double z_pa[], atr_pa[], sig_pa[], vel_pa[], acc_pa[], dist_pa[];
   double z_ma[], atr_ma[], sig_ma[], vel_ma[], acc_ma[], dist_ma[];

   CalcZlemaLogSeries(lc, InpSensorPeriod, z_sens, true);
   CalcZlemaScaleSeries(lc, tr_log, InpFastPeriod,   z_fast, atr_fast, sig_fast, vel_fast, acc_fast, dist_fast);
   CalcZlemaScaleSeries(lc, tr_log, InpChildPeriod,  z_ch,   atr_ch,   sig_ch,   vel_ch,   acc_ch,   dist_ch);
   CalcZlemaScaleSeries(lc, tr_log, InpParentPeriod, z_pa,   atr_pa,   sig_pa,   vel_pa,   acc_pa,   dist_pa);
   CalcZlemaScaleSeries(lc, tr_log, InpMacroPeriod,  z_ma,   atr_ma,   sig_ma,   vel_ma,   acc_ma,   dist_ma);

   // Copy strictly up to closed bar t0_rel (keep forming bar EMPTY_VALUE -> non-repainting)
   for(int i = 0; i <= t0_rel; i++)
     {
      int idx = start_i + i;
      BufZFast[idx]   = MtfIsValid(z_fast[i]) ? MtfSafeExp(z_fast[i]) : EMPTY_VALUE;
      BufZChild[idx]  = MtfIsValid(z_ch[i])   ? MtfSafeExp(z_ch[i])   : EMPTY_VALUE;
      BufZParent[idx] = MtfIsValid(z_pa[i])   ? MtfSafeExp(z_pa[i])   : EMPTY_VALUE;
      BufZMacro[idx]  = MtfIsValid(z_ma[i])   ? MtfSafeExp(z_ma[i])   : EMPTY_VALUE;
     }
   BufZFast[rates_total - 1]   = EMPTY_VALUE;
   BufZChild[rates_total - 1]  = EMPTY_VALUE;
   BufZParent[rates_total - 1] = EMPTY_VALUE;
   BufZMacro[rates_total - 1]  = EMPTY_VALUE;

   // Pair states at closed bar t0_rel
   SZlemaPairSnapshot pair_cp, pair_pm;
   CalcZlemaPairStateAtBar(lc, z_ch, sig_ch, vel_ch, z_pa, vel_pa, InpChildPeriod,  t0_rel, pair_cp);
   CalcZlemaPairStateAtBar(lc, z_pa, sig_pa, vel_pa, z_ma, vel_ma, InpParentPeriod, t0_rel, pair_pm);

   // Exact RW_Price_Filter cone & parent-wall clearance (Z_parent vs Z_macro -> Z_144/Z_233)
   int h_proj = MathMax(4, MathMin(144, InpConeHorizonBars));
   double rwp_child[], rwp_parent[];
   SRwPriceRoomResult room_pm;
   bool has_room = CalcRwPriceParentRoom(lc, z_pa, z_ma, sig_pa[t0_rel], pair_pm.order_sign,
                                         t0_rel, InpParentPeriod, InpMacroPeriod,
                                         h_proj, InpRoomHorizonFrac, room_pm, rwp_child, rwp_parent);

   // Phase 5.10: Focal (k, k+1, k+2) Triad Cascade Lookahead & 3-Rail Projection
   SZlemaTriadForecast triad_focal;
   double tr_rwp0[], tr_rwp1[], tr_rwp2[];
   CalcZlemaTriadForecast(lc, z_ch, sig_ch, vel_ch, z_pa, sig_pa, vel_pa, z_ma, vel_ma,
                          InpChildPeriod, InpParentPeriod, InpMacroPeriod,
                          t0_rel, h_proj, InpRoomHorizonFrac,
                          triad_focal, tr_rwp0, tr_rwp1, tr_rwp2);

   if(has_room)
     {
      DrawForwardConeAndCross(time[t0], h_proj, sig_pa[t0_rel], rwp_child, rwp_parent, room_pm);
      DrawTriadForwardOverlay(time[t0], h_proj, close[t0], triad_focal, tr_rwp0);
     }
   else
      ClearProjectionObjects();

   // CS-38 / CS-39: Refresh cached H4 15-scale cascade + AFS/Stoch + HBB slam field
   int h4_avail = Bars(_Symbol, PERIOD_H4);
   if(h4_avail >= 30)
     {
      datetime latest_h4_closed = iTime(_Symbol, PERIOD_H4, 1);
      if(ArraySize(g_h4_um_bars) == 0 || latest_h4_closed != g_last_h4_um_closed_time)
        {
         int req4 = MathMax(60, MathMin(InpH4UltraMacroMaxBars, h4_avail - 1));
         MqlRates tmp4[];
         int c4 = CopyRatesChronological(_Symbol, PERIOD_H4, 1, req4, tmp4);
         if(c4 >= 30)
           {
            ArrayCopy(g_h4_um_rates, tmp4);
            ArraySetAsSeries(g_h4_um_rates, false);
            if(ComputeH4CascadeHbbSeries(g_h4_um_rates, InpH4HbbFlatThr, InpH4HbbVelThr,
                                          g_h4_um_bars, g_h4_um_z_px, g_h4_um_dir))
               g_last_h4_um_closed_time = latest_h4_closed;
           }
        }
     }
   DrawH4UltraMacroLines(time[t0], h_proj, close[t0]);

   // Vol regime sq_pct_144, CS32_F6, CS35_V4 & CS35_V1 live diagnostics
   if(InpShowHud)
     {
      SetHudBackdrop(InpShowTriadLadderHud ? 655 : 575, InpShowTriadLadderHud ? 268 : 186);
      double bb_mid_pa[], bb_std_pa[], sq_pct_pa[], stoch_d_pa[];
      CalcLogBbAndSqPctSeries(lc, InpParentPeriod, bb_mid_pa, bb_std_pa, sq_pct_pa, 2.0);
      CalcStochDCausalSeries(sub_rates, lc, InpParentPeriod, stoch_d_pa);

      int d_pa = MathMax(1, (int)MathRound((double)InpParentPeriod / 5.0));
      double sq144 = sq_pct_pa[t0_rel];
      double z_in_bb = CalcZInBbRaw(z_pa[t0_rel], bb_mid_pa[t0_rel], bb_std_pa[t0_rel], 2.0);
      double d_stoch = (t0_rel >= d_pa && MtfIsValid(stoch_d_pa[t0_rel]) && MtfIsValid(stoch_d_pa[t0_rel - d_pa]))
                       ? (stoch_d_pa[t0_rel] - stoch_d_pa[t0_rel - d_pa])
                       : EMPTY_VALUE;
      double v_sens  = (t0_rel >= 1 && MtfIsValid(z_sens[t0_rel]) && MtfIsValid(z_sens[t0_rel - 1]))
                       ? (z_sens[t0_rel] - z_sens[t0_rel - 1])
                       : EMPTY_VALUE;
      double os_pm   = (double)pair_pm.order_sign;

      double f6_l = CalcCs32F6ExhaustDamp( 1, z_in_bb, d_stoch, InpF6ZInBbThr, InpF6DampMult);
      double f6_s = CalcCs32F6ExhaustDamp(-1, z_in_bb, d_stoch, InpF6ZInBbThr, InpF6DampMult);
      double v4_l = CalcCs35V4RoleMult( 1, sq144, v_sens, os_pm, InpV4LowSqThr, InpV4HighSqThr, InpV4BoostMult, InpV4DampMult);
      double v4_s = CalcCs35V4RoleMult(-1, sq144, v_sens, os_pm, InpV4LowSqThr, InpV4HighSqThr, InpV4BoostMult, InpV4DampMult);

      datetime utc_t0 = MtfBrokerToUtc(time[t0], InpBrokerUtcOffsetHours);
      SetHudLine(0, StringFormat("%s / %s | UTC %s | ZLEMA(%d/%d/%d/%d) s=%d",
                                 MtfFormatSymbolLabel(_Symbol),
                                 MtfTimeframeToString((ENUM_TIMEFRAMES)_Period),
                                 MtfFormatUtcIso(utc_t0),
                                 InpFastPeriod, InpChildPeriod, InpParentPeriod, InpMacroPeriod, InpSensorPeriod),
                 clrWhite);

      string line1 = StringFormat("Pair %d/%d: %s os=%+d gap=%s | %d/%d: %s",
                                  InpParentPeriod, InpMacroPeriod,
                                  ZlemaPairStateToString(pair_pm.state_id),
                                  pair_pm.order_sign,
                                  MtfIsValid(pair_pm.gap_signed) ? StringFormat("%+.2fs", pair_pm.gap_signed) : "n/a",
                                  InpChildPeriod, InpParentPeriod,
                                  ZlemaPairStateToString(pair_cp.state_id));
      SetHudLine(1, line1, pair_pm.order_sign > 0 ? clrLimeGreen : (pair_pm.order_sign < 0 ? clrTomato : clrSilver));

      string line2 = "RW_Price_Room: warming...";
      color  clr2  = clrSilver;
      if(has_room)
        {
         string status = (room_pm.rw_parent_room >= 0.0) ? "HELD" : "CROSS_WALL";
         string xtag   = (room_pm.rw_wall_cross_tau >= 1) ? StringFormat("+%db", room_pm.rw_wall_cross_tau) : "NONE";
         line2 = StringFormat("RW_Price_Room(%d/%d, h=%d): %+.2fs [%s] | cross=%s",
                              InpParentPeriod, InpMacroPeriod, room_pm.horizon_used,
                              room_pm.rw_parent_room, status, xtag);
         clr2 = (room_pm.rw_parent_room >= 0.0) ? clrAqua : clrTomato;
        }
      SetHudLine(2, line2, clr2);

      string reg_tag = "WARMING";
      color  clr3    = clrSilver;
      if(MtfIsValid(sq144))
        {
         if(sq144 <= InpV4LowSqThr)
           { reg_tag = StringFormat("LOW: Z_%d Leads", InpSensorPeriod); clr3 = clrGold; }
         else if(sq144 > InpV4HighSqThr)
           { reg_tag = StringFormat("HIGH: Z_%d/%d Leads", InpParentPeriod, InpMacroPeriod); clr3 = clrDeepSkyBlue; }
         else
           { reg_tag = "MID: Balanced"; clr3 = clrSilver; }
        }
      SetHudLine(3, StringFormat("VolRegime sq_pct_%d=%s [%s]",
                                 InpParentPeriod,
                                 MtfIsValid(sq144) ? StringFormat("%.2f", sq144) : "n/a",
                                 reg_tag),
                 clr3);

      bool f6_hit = (f6_l < 1.0 || f6_s < 1.0);
      SetHudLine(4, StringFormat("CS32_F6 Exhaust: L=x%.2f S=x%.2f | zBB=%s dSt=%s",
                                 f6_l, f6_s,
                                 MtfIsValid(z_in_bb) ? StringFormat("%+.2f", z_in_bb) : "n/a",
                                 MtfIsValid(d_stoch) ? StringFormat("%+.3f", d_stoch) : "n/a"),
                 f6_hit ? clrDarkOrange : clrLightGreen);

      color clr5 = (v4_l > 1.0 || v4_s > 1.0) ? clrLimeGreen : clrSilver;
      SetHudLine(5, StringFormat("CS35_V4 RoleMult: L=x%.2f S=x%.2f | v%d=%s os=%+d",
                                 v4_l, v4_s, InpSensorPeriod,
                                 MtfIsValid(v_sens) ? StringFormat("%+.4f", v_sens) : "n/a",
                                 pair_pm.order_sign),
                 clr5);

      string v1_tag = "WARMING";
      color  clr6   = clrSilver;
      if(MtfIsValid(sq144))
        {
         bool v1_armed_at_gate = has_room && ShouldCs35V1LowVolRwLock(sq144, InpV1UnrSigmaGate, room_pm.rw_parent_room,
                                                                      InpV1LowVolSqThr, InpV1UnrSigmaGate);
         if(sq144 > InpV1LowVolSqThr)
           { v1_tag = "HANDS-OFF (HighVol)"; clr6 = clrDeepSkyBlue; }
         else if(v1_armed_at_gate)
           { v1_tag = StringFormat("WALL_NEG (Lock if unr>=%.1fs)", InpV1UnrSigmaGate); clr6 = clrTomato; }
         else
           { v1_tag = "ARMED (Wall Held)"; clr6 = clrGold; }
        }
      SetHudLine(6, StringFormat("CS35_V1 RW-Lock (sq<=%.2f): %s", InpV1LowVolSqThr, v1_tag), clr6);

      string dist_tag = InpConeUseStudentT ? StringFormat("t(df=%.1f)", MTF_STUDT_DF_DEFAULT) : "Gauss";
      double r95 = CalcTailConeRatioVs80(0.95, InpConeUseStudentT);
      double r99 = CalcTailConeRatioVs80(0.99, InpConeUseStudentT);
      string skew_prior = CalcVolRegimeSkewTag(sq144, InpV4LowSqThr, InpV4HighSqThr);
      double live_skew  = CalcRollingLogReturnSkewness(lc, t0_rel, InpParentPeriod);
      color  clr7 = clrAqua;
      if(MtfIsValid(sq144) && sq144 <= InpV4LowSqThr)
         clr7 = clrTomato;
      else if(MtfIsValid(sq144) && sq144 > InpV4HighSqThr)
         clr7 = clrLimeGreen;
      SetHudLine(7, StringFormat("Tail[%s] 95=x%.2f 99=x%.2f | Prior=%s | LiveSk=%s",
                                 dist_tag, r95, r99, skew_prior,
                                 MtfIsValid(live_skew) ? StringFormat("%+.2f", live_skew) : "n/a"),
                 clr7);

      if(ArraySize(g_h4_um_bars) > 0)
        {
         int h4_i = FindLastClosedBarIndex(g_h4_um_rates, PERIOD_H4, time[t0]);
         if(h4_i < 0)
            h4_i = ArraySize(g_h4_um_bars) - 1;
         SH4CascadeHbbBar bu = g_h4_um_bars[h4_i];
         string w_tag = (bu.bear_front_scale >= 377) ? StringFormat("DN->%d", bu.bear_front_scale) :
                        (bu.bull_front_scale >= 377) ? StringFormat("UP->%d", bu.bull_front_scale) :
                        StringFormat("d%d/u%d", bu.bear_front_scale, bu.bull_front_scale);
         string t_lbl = !MtfIsValid(bu.um_tide) ? "N/A" : (bu.um_tide >= 0.25 ? "UP" : (bu.um_tide <= -0.25 ? "DN" : "FLAT"));
         string o_lbl = !MtfIsValid(bu.osc_mean_raw) ? "N/A" : (bu.osc_mean_raw >= 0.25 ? "OB" : (bu.osc_mean_raw <= -0.25 ? "OS" : "MID"));
         string h_tag = (bu.hbb_slam_dir == 1)  ? StringFormat("BULL(%d%s)", bu.hbb_slam_scale, bu.hbb_slam_osc ? "+O" : "") :
                        (bu.hbb_slam_dir == -1) ? StringFormat("BEAR(%d%s)", bu.hbb_slam_scale, bu.hbb_slam_osc ? "+O" : "") :
                        "NONE";
         color clr8 = (bu.hbb_slam_dir != 0) ? clrAqua : ((bu.bear_front_scale >= 377) ? clrTomato : clrLightGray);
         SetHudLine(8, StringFormat("H4(38/39): Wave=%s | Tide=%s(%s) | Osc=%s(%s) | HBB=%s",
                                    w_tag,
                                    MtfIsValid(bu.um_tide) ? StringFormat("%+.2f", bu.um_tide) : "n/a", t_lbl,
                                    MtfIsValid(bu.osc_mean_raw) ? StringFormat("%+.2f", bu.osc_mean_raw) : "n/a", o_lbl,
                                    h_tag),
                    clr8);

         // Nearest H4 ultra-macro SUP/RES line & synthesized live Action summary
         string near_s = "n/a";
         double best_ad = 1e100;
         if(ArraySize(g_h4_um_z_px) >= MTF_H4_ZLEMA_COUNT && close[t0] > 0.0)
           {
            for(int k = 7; k < MTF_H4_ZLEMA_COUNT; k++)
              {
               double px = g_h4_um_z_px[k];
               if(!MtfIsValid(px) || px <= 0.0)
                  continue;
               double dp = (px - close[t0]) / close[t0] * 100.0;
               if(MathAbs(dp) < best_ad)
                 {
                  best_ad = MathAbs(dp);
                  near_s = StringFormat("Z%d %s %+.1f%%", MTF_H4_ZLEMA_SCALES[k], (px <= close[t0]) ? "SUP" : "RES", dp);
                 }
              }
           }
         double net_l = v4_l * f6_l;
         double net_s = v4_s * f6_s;
         string bias_s = (net_l > net_s + 0.05) ? "LONG" : ((net_s > net_l + 0.05) ? "SHORT" : "NEUT");
         string warn_s = (bu.hbb_slam_dir != 0) ? "HBB_SLAM" :
                         (bu.bear_front_scale >= 377) ? "BEAR_WAVE" :
                         (MtfIsValid(bu.osc_mean_raw) && bu.osc_mean_raw >= 0.25) ? "OVERBOUGHT" :
                         (MtfIsValid(bu.osc_mean_raw) && bu.osc_mean_raw <= -0.25) ? "OVERSOLD" : "OK";
         color clr9 = (warn_s == "HBB_SLAM") ? clrAqua : ((warn_s == "BEAR_WAVE" || warn_s == "OVERBOUGHT") ? clrOrangeRed : ((warn_s == "OVERSOLD") ? clrLime : clrWhite));
         SetHudLine(9, StringFormat("Action: %s (L:x%.2f S:x%.2f) | Near:%s | %s",
                                    bias_s, net_l, net_s, near_s, warn_s),
                    clr9);
        }

      // Phase 5.10: 4-Triad (k, k+1, k+2) Scale-Relative Lookahead Strip
      if(InpShowTriadLadderHud)
        {
         SZlemaTriadForecast tr_fast, tr_par, tr_mac;
         ResetZlemaTriadForecast(tr_fast);
         ResetZlemaTriadForecast(tr_par);
         ResetZlemaTriadForecast(tr_mac);
         tr_fast.p0 = InpFastPeriod;   tr_fast.p1 = InpChildPeriod;  tr_fast.p2 = InpParentPeriod;
         tr_par.p0  = InpParentPeriod; tr_par.p1  = InpMacroPeriod;  tr_par.p2  = 377;
         tr_mac.p0  = InpMacroPeriod;  tr_mac.p1  = 377;             tr_mac.p2  = 610;

         double dr0[], dr1[], dr2[];
         CalcZlemaTriadForecast(lc, z_fast, sig_fast, vel_fast, z_ch, sig_ch, vel_ch, z_pa, vel_pa,
                                InpFastPeriod, InpChildPeriod, InpParentPeriod,
                                t0_rel, h_proj, InpRoomHorizonFrac, tr_fast, dr0, dr1, dr2);

         if(n_win >= 580)
           {
            double z377[], atr377[], sig377[], vel377[], acc377[], dist377[];
            CalcZlemaScaleSeries(lc, tr_log, 377, z377, atr377, sig377, vel377, acc377, dist377);
            CalcZlemaTriadForecast(lc, z_pa, sig_pa, vel_pa, z_ma, sig_ma, vel_ma, z377, vel377,
                                   InpParentPeriod, InpMacroPeriod, 377,
                                   t0_rel, h_proj, InpRoomHorizonFrac, tr_par, dr0, dr1, dr2);
            if(n_win >= 940)
              {
               double z610[], atr610[], sig610[], vel610[], acc610[], dist610[];
               CalcZlemaScaleSeries(lc, tr_log, 610, z610, atr610, sig610, vel610, acc610, dist610);
               CalcZlemaTriadForecast(lc, z_ma, sig_ma, vel_ma, z377, sig377, vel377, z610, vel610,
                                      InpMacroPeriod, 377, 610,
                                      t0_rel, h_proj, InpRoomHorizonFrac, tr_mac, dr0, dr1, dr2);
              }
           }

         SetHudLine(10, "Triad(k/k+1/k+2) | P01  x P12  | Outlook    | B/2H | X1->X2     | SymTgt", clrAqua);
         SetHudLine(11, FormatTriadHudRow(tr_fast,     close[t0]), TriadOutlookColor(tr_fast));
         SetHudLine(12, FormatTriadHudRow(triad_focal, close[t0]), TriadOutlookColor(triad_focal));
         SetHudLine(13, FormatTriadHudRow(tr_par,      close[t0]), TriadOutlookColor(tr_par));
         SetHudLine(14, FormatTriadHudRow(tr_mac,      close[t0]), TriadOutlookColor(tr_mac));
        }
      else
        {
         for(int r = 10; r <= 14; r++)
           {
            string nm = MTFSA_ZL_PREFIX + StringFormat("HUD_%02d", r);
            if(ObjectFind(0, nm) >= 0)
               ObjectDelete(0, nm);
           }
        }
     }

   g_last_closed_bar_time = time[t0];
   return(rates_total);
  }
//+------------------------------------------------------------------+
