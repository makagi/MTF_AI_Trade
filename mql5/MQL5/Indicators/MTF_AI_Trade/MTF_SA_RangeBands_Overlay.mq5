//+------------------------------------------------------------------+
//|                                    MTF_SA_RangeBands_Overlay.mq5 |
//|   Phase 5.9: Top-Down Parent -> Child Constrained Cascade Range  |
//|   Bands, Nested Margin Boxes & State Matrix (L0..L4)             |
//+------------------------------------------------------------------+
#property copyright "MTF_AI_Trade"
#property version   "1.10"
#property description "Phase 5.9: Parent->Child constrained time-series range bands (L0 H4 SymAxis -> L1 H4 610 -> L2 H4 144 -> L3 1H 144 -> L4 1m 233m)."
#property description "Draws right-margin nested cascade boxes with binding EFF_CEIL/EFF_FLR owner lines and unified constrained cascade HUD."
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
#include <MTF_AI_Trade/Features/Micro1mTiming.mqh>

input int              InpBrokerUtcOffsetHours   = 0;                 // Broker Server Time - UTC (hours)
input bool             InpShow1HBb144            = true;              // Plot 1H BB(144) Upper/Lower (Aqua=Flat)
input bool             InpShow4HBb144            = true;              // Plot 4H BB(144) Upper/Lower (Gold=Flat)
input bool             InpShow4HBb610            = true;              // Plot 4H BB(610) Upper/Lower (Magenta=Flat)
input bool             InpShowH4SymRange         = true;              // Plot H4 Symmetric Axis Range (Z_a +- |Z_a-Z_p|)
input bool             InpClampBandsToParent     = true;              // Clamp Child Historical Bands Inside Parent Range
input bool             InpShowNestedCascadeBoxes = true;              // Draw Right-Margin Nested Cascade Boxes (L0..L4)
input int              InpCascadeBoxWidthBars    = 4;                 // Width (chart bars) per Cascade Tier Box
input double           InpFlatSlopeThr           = 0.25;              // Horizontal BB Wall |slope_mid| Threshold
input int              InpH4HistoryBars          = 14000;             // H4 History Bars to Load
input int              InpH1HistoryBars          = 3000;              // H1 History Bars to Load
input int              InpM1HistoryBars          = 1500;              // M1 History Bars for L4 (1m 233m) Child Tier
input int              InpMaxBarsToProcess       = 4000;              // Max Chart Bars to Populate
input bool             InpShowMatrixHud          = true;              // Show Unified Cascade Range & State Matrix HUD
input bool             InpShowHudBackdrop        = true;              // Draw Dark Backdrop Behind HUD
input ENUM_BASE_CORNER InpHudCorner              = CORNER_LEFT_LOWER; // HUD Corner (avoids ZlemaField/LiveEntries)

#define MTFSA_RB_PREFIX     "MTFSA_RB_"
#define MTFSA_RB_CAS_PREFIX "MTFSA_RB_CAS_"
#define MTFSA_RB_ROWS       9  // Header + L0..L4 + EffCorr + 1D D55 + 4H 1597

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

MqlRates          g_m1_rates[];
SMicro1mLiveBar   g_m1_bars[];
double            g_m1_mid233[], g_m1_std233[], g_m1_slp233[];
datetime          g_last_m1_closed = 0;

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

string CompactM1RetestTag(const string tag)
  {
   if(tag == "KNIFE_UP")    return "KNIF_U";
   if(tag == "KNIFE_DN")    return "KNIF_D";
   if(tag == "CHOP_WAIT")   return "CHOP_W";
   if(tag == "ABSORB_BUY")  return "ABSORB";
   if(tag == "REJECT_SELL") return "REJECT";
   if(tag == "CLEAN_UP")    return "CLN_UP";
   if(tag == "CLEAN_DN")    return "CLN_DN";
   if(tag == "QUIET")       return "QUIET";
   return "WARM";
  }

color CascadeTierRowColor(const SCascadeTierRange &t)
  {
   if(!t.valid)
      return clrDimGray;
   if(t.relation_tag == "BRK_UP!" || t.relation_tag == "CAPPED_UP")
      return clrGold;
   if(t.relation_tag == "BRK_DN!" || t.relation_tag == "FLOOR_DN")
      return clrAqua;
   if(t.relation_tag == "DRAG_PAR")
      return clrOrange;
   if(t.relation_tag == "COUNTER")
      return clrKhaki;
   if(t.relation_tag == "ALIGN_OPEN")
      return (t.dir_sign >= 0) ? clrLimeGreen : clrLightSalmon;
   return clrSilver;
  }

string BuildCascadeTierRowText(const SCascadeTierRange &t)
  {
   string rng_s = StringFormat("%s..%s", FormatPxCompact(t.eff_lo), FormatPxCompact(t.eff_hi));
   string gauge = FormatRangeGauge(t.pos_in_parent);
   string rm_s  = (MtfIsValid(t.up_room_pct) && MtfIsValid(t.dn_room_pct))
                  ? StringFormat("+%4.1f /-%4.1f%%", t.up_room_pct, t.dn_room_pct)
                  : "  n/a /  n/a ";
   string rel_s = StringFormat("%-10s [C:%s F:%s]", t.relation_tag, t.cap_owner, t.flr_owner);
   return StringFormat("%-8s | %-6s | %s | %-11s | %-14s | %s",
                       t.label, t.state_tag, rng_s, gauge, rm_s, rel_s);
  }

void DrawCasRect(const string name,
                 const datetime t1,
                 const double p1,
                 const datetime t2,
                 const double p2,
                 const color bg_clr,
                 const color border_clr)
  {
   ObjectCreate(0, name, OBJ_RECTANGLE, 0, t1, p1, t2, p2);
   ObjectSetInteger(0, name, OBJPROP_COLOR, border_clr);
   ObjectSetInteger(0, name, OBJPROP_BGCOLOR, bg_clr);
   ObjectSetInteger(0, name, OBJPROP_FILL, true);
   ObjectSetInteger(0, name, OBJPROP_BACK, true);
   ObjectSetInteger(0, name, OBJPROP_WIDTH, 1);
   ObjectSetInteger(0, name, OBJPROP_SELECTABLE, false);
   ObjectSetInteger(0, name, OBJPROP_HIDDEN, true);
  }

void DrawCasSeg(const string name,
                const datetime t1,
                const double p1,
                const datetime t2,
                const double p2,
                const color clr,
                const int width,
                const ENUM_LINE_STYLE style)
  {
   ObjectCreate(0, name, OBJ_TREND, 0, t1, p1, t2, p2);
   ObjectSetInteger(0, name, OBJPROP_COLOR, clr);
   ObjectSetInteger(0, name, OBJPROP_WIDTH, width);
   ObjectSetInteger(0, name, OBJPROP_STYLE, style);
   ObjectSetInteger(0, name, OBJPROP_RAY_RIGHT, false);
   ObjectSetInteger(0, name, OBJPROP_RAY_LEFT, false);
   ObjectSetInteger(0, name, OBJPROP_BACK, false);
   ObjectSetInteger(0, name, OBJPROP_SELECTABLE, false);
   ObjectSetInteger(0, name, OBJPROP_HIDDEN, true);
  }

void DrawCasText(const string name,
                 const datetime t,
                 const double px,
                 const string text,
                 const color clr,
                 const ENUM_ANCHOR_POINT anchor,
                 const int font_size = 7)
  {
   ObjectCreate(0, name, OBJ_TEXT, 0, t, px);
   ObjectSetString(0, name, OBJPROP_FONT, "Consolas");
   ObjectSetInteger(0, name, OBJPROP_FONTSIZE, font_size);
   ObjectSetInteger(0, name, OBJPROP_COLOR, clr);
   ObjectSetInteger(0, name, OBJPROP_ANCHOR, anchor);
   ObjectSetString(0, name, OBJPROP_TEXT, text);
   ObjectSetInteger(0, name, OBJPROP_SELECTABLE, false);
   ObjectSetInteger(0, name, OBJPROP_HIDDEN, true);
  }

void DrawNestedCascadeBoxes(const datetime t0_time,
                            const double cur_px,
                            const SCascadeTierRange &tiers[])
  {
   ObjectsDeleteAll(0, MTFSA_RB_CAS_PREFIX);
   if(!InpShowNestedCascadeBoxes)
      return;
   int n_tiers = ArraySize(tiers);
   if(n_tiers <= 0)
      return;

   long sec     = MathMax((long)60, (long)PeriodSeconds(_Period));
   int w_bars   = MathMax(2, InpCascadeBoxWidthBars);
   datetime t_base = t0_time + (datetime)(3 * sec);
   datetime t_end  = t_base + (datetime)(n_tiers * w_bars * sec);

   color bg_clrs[5] = {C'40,46,56', C'58,34,78', C'78,60,24', C'24,58,84', C'22,72,48'};
   color bd_clrs[5] = {clrSlateGray, clrMediumPurple, clrGoldenrod, clrSteelBlue, clrMediumSeaGreen};

   int best_k = -1;
   int fallback_k = -1;
   for(int k = 0; k < n_tiers && k < 5; k++)
     {
      if(!tiers[k].valid || !MtfIsValid(tiers[k].eff_lo) || !MtfIsValid(tiers[k].eff_hi) ||
         tiers[k].eff_hi <= tiers[k].eff_lo)
         continue;
      fallback_k = k;
      if(tiers[k].relation_tag != "BRK_UP!" && tiers[k].relation_tag != "BRK_DN!")
         best_k = k;

      datetime t1    = t_base + (datetime)(k * w_bars * sec);
      datetime t2    = t1 + (datetime)(w_bars * sec);
      datetime t_mid = t1 + (datetime)((w_bars * sec) / 2);

      string pfx = MTFSA_RB_CAS_PREFIX + StringFormat("T%d_", k);
      DrawCasRect(pfx + "BOX", t1, tiers[k].eff_lo, t2, tiers[k].eff_hi, bg_clrs[k], bd_clrs[k]);

      if(tiers[k].cap_by_parent)
         DrawCasSeg(pfx + "CAP", t1, tiers[k].eff_hi, t2, tiers[k].eff_hi, clrGold, 2, STYLE_SOLID);
      if(tiers[k].flr_by_parent)
         DrawCasSeg(pfx + "FLR", t1, tiers[k].eff_lo, t2, tiers[k].eff_lo, clrAqua, 2, STYLE_SOLID);

      DrawCasText(pfx + "LBL", t_mid, tiers[k].eff_hi, tiers[k].tier_id, clrWhite, ANCHOR_LOWER, 7);
      DrawCasText(pfx + "STT", t_mid, tiers[k].eff_lo, tiers[k].state_tag, clrSilver, ANCHOR_UPPER, 7);
     }

   if(MtfIsValid(cur_px) && cur_px > 0.0)
      DrawCasSeg(MTFSA_RB_CAS_PREFIX + "CUR_PX", t_base, cur_px, t_end, cur_px, clrWhite, 1, STYLE_DOT);

   int ek = (best_k >= 0) ? best_k : fallback_k;
   if(ek >= 0)
     {
      datetime tr_l = t0_time - (datetime)(8 * sec);
      datetime tr_r = t_end + (datetime)(2 * sec);
      color ceil_clr = tiers[ek].cap_by_parent ? clrGold : clrTomato;
      color flr_clr  = tiers[ek].flr_by_parent ? clrAqua : clrLimeGreen;

      DrawCasSeg(MTFSA_RB_CAS_PREFIX + "EFF_CEIL", tr_l, tiers[ek].eff_hi, tr_r, tiers[ek].eff_hi, ceil_clr, 1, STYLE_DASH);
      DrawCasSeg(MTFSA_RB_CAS_PREFIX + "EFF_FLR",  tr_l, tiers[ek].eff_lo, tr_r, tiers[ek].eff_lo, flr_clr,  1, STYLE_DASH);

      string ceil_txt = MtfIsValid(tiers[ek].up_room_pct)
                        ? StringFormat("EFF_CEIL +%.1f%% [%s]", tiers[ek].up_room_pct, tiers[ek].cap_owner)
                        : StringFormat("EFF_CEIL [%s]", tiers[ek].cap_owner);
      string flr_txt  = MtfIsValid(tiers[ek].dn_room_pct)
                        ? StringFormat("EFF_FLR  -%.1f%% [%s]", tiers[ek].dn_room_pct, tiers[ek].flr_owner)
                        : StringFormat("EFF_FLR [%s]", tiers[ek].flr_owner);

      DrawCasText(MTFSA_RB_CAS_PREFIX + "EFF_CEIL_T", tr_r, tiers[ek].eff_hi, ceil_txt, ceil_clr, ANCHOR_LEFT, 8);
      DrawCasText(MTFSA_RB_CAS_PREFIX + "EFF_FLR_T",  tr_r, tiers[ek].eff_lo, flr_txt,  flr_clr,  ANCHOR_LEFT, 8);
     }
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
   IndicatorSetString(INDICATOR_SHORTNAME, "MTF_SA RangeBands v1.10 (Phase 5.9 Cascade)");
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

   // Refresh 1m Microstructure & BB(233) for L4 child tier
   int m1_avail = Bars(_Symbol, PERIOD_M1);
   if(m1_avail >= 250)
     {
      datetime m1_last = iTime(_Symbol, PERIOD_M1, 1);
      if(ArraySize(g_m1_bars) == 0 || m1_last != g_last_m1_closed)
        {
         int req_m1 = MathMax(300, MathMin(InpM1HistoryBars, m1_avail - 1));
         MqlRates tmpm[];
         int cm = CopyRatesChronological(_Symbol, PERIOD_M1, 1, req_m1, tmpm);
         if(cm >= 250)
           {
            ArrayCopy(g_m1_rates, tmpm);
            ArraySetAsSeries(g_m1_rates, false);
            ComputeMicro1mLiveSeries(g_m1_rates, 0.0005, 8.0, g_m1_bars);
            double lcm[], lhm[], llm[], trm[];
            ArrayResize(lcm, cm); ArrayResize(lhm, cm); ArrayResize(llm, cm); ArrayResize(trm, cm);
            for(int i = 0; i < cm; i++)
              {
               lcm[i] = MtfSafeLog(g_m1_rates[i].close);
               lhm[i] = MtfSafeLog(g_m1_rates[i].high);
               llm[i] = MtfSafeLog(g_m1_rates[i].low);
               if(i == 0) trm[0] = MathMax(0.0, lhm[0] - llm[0]);
               else trm[i] = MathMax(lhm[i] - llm[i], MathMax(MathAbs(lhm[i] - lcm[i - 1]), MathAbs(llm[i] - lcm[i - 1])));
              }
            CalcO1LogBbSeries(lcm, trm, 233, g_m1_mid233, g_m1_std233, g_m1_slp233);
            g_last_m1_closed = m1_last;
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
   int nm = ArraySize(g_m1_bars);
   for(int i = start_i; i <= t0; i++)
     {
      double l0_lo = EMPTY_VALUE, l0_hi = EMPTY_VALUE, l0_mid = EMPTY_VALUE;
      double l1_lo = EMPTY_VALUE, l1_hi = EMPTY_VALUE; bool l1_flat = false;
      double l2_lo = EMPTY_VALUE, l2_hi = EMPTY_VALUE; bool l2_flat = false;
      double l3_lo = EMPTY_VALUE, l3_hi = EMPTY_VALUE; bool l3_flat = false;

      // Raw L0..L2 from H4
      int h4i = (n4 > 0) ? FindLastClosedBarIndex(g_h4_rates, PERIOD_H4, time[i]) : -1;
      if(h4i >= 0 && h4i < n4 && g_h4_bands[h4i].valid)
        {
         SH4RangeBandPoint bp = g_h4_bands[h4i];
         if(MtfIsValid(bp.sym_up) && MtfIsValid(bp.sym_lo))
           {
            l0_lo  = bp.sym_lo;
            l0_hi  = bp.sym_up;
            l0_mid = bp.sym_mid;
           }
         if(MtfIsValid(bp.bb610_up) && MtfIsValid(bp.bb610_lo))
           {
            l1_lo   = bp.bb610_lo;
            l1_hi   = bp.bb610_up;
            l1_flat = bp.bb610_flat;
           }
         if(MtfIsValid(bp.bb144_up) && MtfIsValid(bp.bb144_lo))
           {
            l2_lo   = bp.bb144_lo;
            l2_hi   = bp.bb144_up;
            l2_flat = bp.bb144_flat;
           }
        }

      // Raw L3 from 1H BB(144)
      if(n1 > 0)
        {
         int h1i = FindLastClosedBarIndex(g_h1_rates, PERIOD_H1, time[i]);
         if(h1i >= 0 && h1i < n1 && MtfIsValid(g_h1_mid144[h1i]) && MtfIsValid(g_h1_std144[h1i]))
           {
            l3_lo   = MtfSafeExp(g_h1_mid144[h1i] - 2.0 * g_h1_std144[h1i]);
            l3_hi   = MtfSafeExp(g_h1_mid144[h1i] + 2.0 * g_h1_std144[h1i]);
            l3_flat = MtfIsValid(g_h1_slp144[h1i]) && (MathAbs(g_h1_slp144[h1i]) <= InpFlatSlopeThr);
           }
        }

      // Top-down parent clamping (L0 -> L1 -> L2 -> L3)
      double l1e_lo = l1_lo, l1e_hi = l1_hi;
      double l2e_lo = l2_lo, l2e_hi = l2_hi;
      double l3e_lo = l3_lo, l3e_hi = l3_hi;
      if(InpClampBandsToParent)
        {
         if(MtfIsValid(l0_lo) && MtfIsValid(l0_hi))
            ClampChildRangeToParent(l1_lo, l1_hi, l0_lo, l0_hi, l1e_lo, l1e_hi);
         double p2_lo = (MtfIsValid(l1e_lo) && MtfIsValid(l1e_hi)) ? l1e_lo : l0_lo;
         double p2_hi = (MtfIsValid(l1e_lo) && MtfIsValid(l1e_hi)) ? l1e_hi : l0_hi;
         if(MtfIsValid(p2_lo) && MtfIsValid(p2_hi))
            ClampChildRangeToParent(l2_lo, l2_hi, p2_lo, p2_hi, l2e_lo, l2e_hi);
         double p3_lo = (MtfIsValid(l2e_lo) && MtfIsValid(l2e_hi)) ? l2e_lo : p2_lo;
         double p3_hi = (MtfIsValid(l2e_lo) && MtfIsValid(l2e_hi)) ? l2e_hi : p2_hi;
         if(MtfIsValid(p3_lo) && MtfIsValid(p3_hi))
            ClampChildRangeToParent(l3_lo, l3_hi, p3_lo, p3_hi, l3e_lo, l3e_hi);
        }

      if(InpShowH4SymRange && MtfIsValid(l0_hi) && MtfIsValid(l0_lo))
        {
         BufSymUp[i]  = l0_hi;
         BufSymLo[i]  = l0_lo;
         BufSymMid[i] = l0_mid;
        }
      else { BufSymUp[i] = EMPTY_VALUE; BufSymLo[i] = EMPTY_VALUE; BufSymMid[i] = EMPTY_VALUE; }

      if(InpShow4HBb610 && MtfIsValid(l1e_hi) && MtfIsValid(l1e_lo))
        {
         Buf4H6Up[i]  = l1e_hi;  Buf4H6Lo[i]  = l1e_lo;
         Buf4H6UpC[i] = l1_flat ? 1.0 : 0.0;
         Buf4H6LoC[i] = l1_flat ? 1.0 : 0.0;
        }
      else { Buf4H6Up[i] = EMPTY_VALUE; Buf4H6Lo[i] = EMPTY_VALUE; }

      if(InpShow4HBb144 && MtfIsValid(l2e_hi) && MtfIsValid(l2e_lo))
        {
         Buf4H1Up[i]  = l2e_hi;  Buf4H1Lo[i]  = l2e_lo;
         Buf4H1UpC[i] = l2_flat ? 1.0 : 0.0;
         Buf4H1LoC[i] = l2_flat ? 1.0 : 0.0;
        }
      else { Buf4H1Up[i] = EMPTY_VALUE; Buf4H1Lo[i] = EMPTY_VALUE; }

      if(InpShow1HBb144 && MtfIsValid(l3e_hi) && MtfIsValid(l3e_lo))
        {
         Buf1HUp[i]  = l3e_hi;  Buf1HLo[i]  = l3e_lo;
         Buf1HUpC[i] = l3_flat ? 1.0 : 0.0;
         Buf1HLoC[i] = l3_flat ? 1.0 : 0.0;
        }
      else { Buf1HUp[i] = EMPTY_VALUE; Buf1HLo[i] = EMPTY_VALUE; }
     }

   int f_i = rates_total - 1;
   Buf1HUp[f_i]  = EMPTY_VALUE; Buf1HLo[f_i]  = EMPTY_VALUE;
   Buf4H1Up[f_i] = EMPTY_VALUE; Buf4H1Lo[f_i] = EMPTY_VALUE;
   Buf4H6Up[f_i] = EMPTY_VALUE; Buf4H6Lo[f_i] = EMPTY_VALUE;
   BufSymUp[f_i] = EMPTY_VALUE; BufSymLo[f_i] = EMPTY_VALUE; BufSymMid[f_i] = EMPTY_VALUE;

   // Build live 5-tier Parent -> Child constrained cascade (L0 -> L1 -> L2 -> L3 -> L4)
   double cur_px = close[t0];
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
         double lcur = MtfSafeLog(cur_px);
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

   SCascadeTierRange tiers[5];
   for(int k = 0; k < 5; k++)
      ResetCascadeTierRange(tiers[k]);

   // L0: H4 SymAxis (fallback H4 BB610)
   double l0_raw_lo = EMPTY_VALUE, l0_raw_hi = EMPTY_VALUE;
   string l0_state = "WARM";
   int    l0_dir   = 0;
   if(n4 > 0 && ArraySize(g_h4_casc) > 0)
     {
      int h4_now = FindLastClosedBarIndex(g_h4_rates, PERIOD_H4, time[t0]);
      if(h4_now < 0) h4_now = n4 - 1;
      SH4RangeBandPoint bn = g_h4_bands[h4_now];
      SH4CascadeHbbBar  bc = g_h4_casc[h4_now];
      if(MtfIsValid(bn.sym_lo) && MtfIsValid(bn.sym_up) && bn.sym_up > bn.sym_lo)
        {
         l0_raw_lo = bn.sym_lo;
         l0_raw_hi = bn.sym_up;
        }
      else if(MtfIsValid(bn.bb610_lo) && MtfIsValid(bn.bb610_up) && bn.bb610_up > bn.bb610_lo)
        {
         l0_raw_lo = bn.bb610_lo;
         l0_raw_hi = bn.bb610_up;
        }
      if(MtfIsValid(bc.um_tide))
        {
         if(bc.um_tide >= 0.15)       { l0_state = "UM_UP";  l0_dir = 1;  }
         else if(bc.um_tide <= -0.15) { l0_state = "UM_DN";  l0_dir = -1; }
         else                         { l0_state = "UM_FLT"; l0_dir = 0;  }
        }
     }
   BuildRootCascadeTier("L0", "L0 Axis", l0_state, l0_raw_lo, l0_raw_hi, cur_px, l0_dir, false, tiers[0]);

   // L1: H4 610 (g_h4_rows[3])
   if(ArraySize(g_h4_rows) >= 4)
     {
      SMtfPerspStateRow r610 = g_h4_rows[3];
      string st1 = CompactZlemaStateTag(r610.pair_state_id, r610.order_sign);
      int    d1  = (r610.z_dir != 0) ? r610.z_dir : r610.order_sign;
      ApplyParentCascadeConstraint(tiers[0], "L1", "L1 4H610", st1, r610.lo_px, r610.up_px, cur_px, d1, r610.bb_flat, tiers[1]);
     }
   else
      ApplyParentCascadeConstraint(tiers[0], "L1", "L1 4H610", "WARM", EMPTY_VALUE, EMPTY_VALUE, cur_px, 0, false, tiers[1]);

   // L2: H4 144 (g_h4_rows[1])
   if(ArraySize(g_h4_rows) >= 2)
     {
      SMtfPerspStateRow r144 = g_h4_rows[1];
      string st2 = CompactZlemaStateTag(r144.pair_state_id, r144.order_sign);
      int    d2  = (r144.z_dir != 0) ? r144.z_dir : r144.order_sign;
      ApplyParentCascadeConstraint(tiers[1], "L2", "L2 4H144", st2, r144.lo_px, r144.up_px, cur_px, d2, r144.bb_flat, tiers[2]);
     }
   else
      ApplyParentCascadeConstraint(tiers[1], "L2", "L2 4H144", "WARM", EMPTY_VALUE, EMPTY_VALUE, cur_px, 0, false, tiers[2]);

   // L3: 1H 144
   string st3 = CompactZlemaStateTag(r1h.pair_state_id, r1h.order_sign);
   ApplyParentCascadeConstraint(tiers[2], "L3", "L3 1H144", st3, r1h.lo_px, r1h.up_px, cur_px, r1h.order_sign, r1h.bb_flat, tiers[3]);

   // L4: 1m BB(233) + Micro1mTiming state (strictly causal & odd-symmetric)
   double m1_lo = EMPTY_VALUE, m1_hi = EMPTY_VALUE;
   bool   m1_flat = false;
   string m1_state = "WARM";
   int    m1_dir   = 0;
   double m1_eff60 = EMPTY_VALUE, m1_wick3 = EMPTY_VALUE;
   if(nm > 0 && ArraySize(g_m1_mid233) == nm)
     {
      int im = FindLastClosedBarIndex(g_m1_rates, PERIOD_M1, time[t0]);
      if(im < 0) im = nm - 1;
      SMicro1mLiveBar mb = g_m1_bars[im];
      m1_eff60 = mb.eff60;
      m1_wick3 = mb.net_wick3;
      m1_state = CompactM1RetestTag(ClassifyM1RetestTag(mb.eff15_signed, mb.eff60, mb.net_wick3));
      if(mb.micro_bull_front > mb.micro_bear_front)
         m1_dir = 1;
      else if(mb.micro_bear_front > mb.micro_bull_front)
         m1_dir = -1;
      else if(MtfIsValid(mb.eff15_signed))
         m1_dir = (mb.eff15_signed >= 0.08) ? 1 : ((mb.eff15_signed <= -0.08) ? -1 : 0);

      if(MtfIsValid(g_m1_mid233[im]) && MtfIsValid(g_m1_std233[im]) && g_m1_std233[im] > MTF_EPS)
        {
         m1_lo   = MtfSafeExp(g_m1_mid233[im] - 2.0 * g_m1_std233[im]);
         m1_hi   = MtfSafeExp(g_m1_mid233[im] + 2.0 * g_m1_std233[im]);
         m1_flat = MtfIsValid(g_m1_slp233[im]) && (MathAbs(g_m1_slp233[im]) <= InpFlatSlopeThr);
        }
     }
   ApplyParentCascadeConstraint(tiers[3], "L4", "L4 1m233", m1_state, m1_lo, m1_hi, cur_px, m1_dir, m1_flat, tiers[4]);

   // Right-margin nested cascade boxes & effective corridor lines
   DrawNestedCascadeBoxes(time[t0], cur_px, tiers);

   // Unified Constrained Cascade Range & State Matrix HUD
   if(InpShowMatrixHud)
     {
      SetRbBackdrop(780, 140);
      SetRbHudLine(0, "Tier     | State  | Eff Range (Lo..Up) | inParent    | Room (+Up/-Dn) | Rel / Cap-Flr", clrAqua);

      int best_k = -1, fallback_k = -1;
      for(int k = 0; k < 5; k++)
        {
         SetRbHudLine(1 + k, BuildCascadeTierRowText(tiers[k]), CascadeTierRowColor(tiers[k]));
         if(tiers[k].valid && MtfIsValid(tiers[k].eff_lo) && MtfIsValid(tiers[k].eff_hi) && tiers[k].eff_hi > tiers[k].eff_lo)
           {
            fallback_k = k;
            if(tiers[k].relation_tag != "BRK_UP!" && tiers[k].relation_tag != "BRK_DN!")
               best_k = k;
           }
        }

      // Row 6: Effective tightest corridor summary + 1m Eff60/W3
      int ek = (best_k >= 0) ? best_k : fallback_k;
      if(ek >= 0)
        {
         string m1_stat = StringFormat("1m E60:%s W3:%s",
                                       MtfIsValid(m1_eff60) ? StringFormat("%.2f", m1_eff60) : "n/a",
                                       MtfIsValid(m1_wick3) ? StringFormat("%+.2f", m1_wick3) : "n/a");
         string eff_rm  = (MtfIsValid(tiers[ek].up_room_pct) && MtfIsValid(tiers[ek].dn_room_pct))
                          ? StringFormat("C+%.1f%%[%s] F-%.1f%%[%s]",
                                         tiers[ek].up_room_pct, tiers[ek].cap_owner,
                                         tiers[ek].dn_room_pct, tiers[ek].flr_owner)
                          : StringFormat("C[%s] F[%s]", tiers[ek].cap_owner, tiers[ek].flr_owner);
         SetRbHudLine(6, StringFormat("EFF CORR | %-6s | %s..%s | %-28s | %s",
                                      tiers[ek].tier_id, FormatPxCompact(tiers[ek].eff_lo), FormatPxCompact(tiers[ek].eff_hi),
                                      eff_rm, m1_stat),
                      clrWhite);
        }
      else
         SetRbHudLine(6, "EFF CORR | WARM   | warming...", clrDimGray);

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
                        ? (2.0 * (MtfSafeLog(cur_px) - dc.donch_lo55) / (dc.donch_hi55 - dc.donch_lo55) - 1.0)
                        : EMPTY_VALUE;
         string d_st = (dc.pos_a3 > 0) ? "BULL  " : ((dc.pos_a3 < 0) ? "BEAR  " : "FLAT  ");
         string d_w  = (MtfIsValid(d_lo) && MtfIsValid(d_hi) && d_lo > 0.0) ? StringFormat("%5.1f%%", (d_hi - d_lo) / d_lo * 100.0) : "  n/a";
         string d_wt = (dc.sf_macro_chop_z >= 0.5) ? "CHOP_BOX" : "TREND";
         SetRbHudLine(7, StringFormat("1D  D55  | %s | %s..%s | %-11s | W%s CZ%+.2f | %s",
                                      d_st, FormatPxCompact(d_lo), FormatPxCompact(d_hi),
                                      FormatRangeGauge(d_pos), d_w, dc.sf_macro_chop_z, d_wt),
                      (dc.pos_a3 > 0) ? clrLimeGreen : ((dc.pos_a3 < 0) ? clrTomato : clrSilver));
        }
      else
         SetRbHudLine(7, "1D  D55  | WARM   | warming...", clrDimGray);

      // Row 8: 4H 1597 Ultra-Macro BB/ZLEMA reference
      if(ArraySize(g_h4_rows) >= 5)
         SetRbHudLine(8, BuildMatrixRowText(g_h4_rows[4]), StateRowColor(g_h4_rows[4]));
      else
         SetRbHudLine(8, "4H 1597  | WARM   | warming...", clrDimGray);
     }

   g_last_chart_closed = cur_closed;
   return(rates_total);
  }
//+------------------------------------------------------------------+
