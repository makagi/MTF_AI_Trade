//+------------------------------------------------------------------+
//|                                   MTF_SA_VisualValidator_EA.mq5  |
//|  Strategy Tester Visual Validator & 4-Layer Event Logger (DryRun)|
//|  Headless Architecture: directly includes Include/MTF_AI_Trade/  |
//+------------------------------------------------------------------+
#property copyright "MTF_AI_Trade"
#property version   "2.00"
#property description "4H N55 L_swing確認抜け->1M動的トレール(非張り付き)->戻りタッチ・h1_vol_zブレーキ・19f保持確率を検証記録するEA。"
#property description "既定InpDryRunVisualOnly=trueで実発注を完全禁止し、CS6_P3目標エクスポージャー(1D C1/S1 + 4H R3)も併記記録。"
#property description "events_<SYMBOL>.csvに4H FS5/1H Blend/1M 19fスコア・SA整合・HAR-RV安全箱・価格改善ATRを出力。"
#property description "Include/MTF_AI_Trade/直接参照のHeadless構造。#property tester_fileで重みJSONを自動テスター転送。"
#property tester_file "MTF_AI_Trade\\weights_4h_fs5.json"
#property tester_file "MTF_AI_Trade\\weights_1h_volinter.json"
#property tester_file "MTF_AI_Trade\\weights_1m_19f.json"

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>
#include <MTF_AI_Trade/Core/CausalSync.mqh>
#include <MTF_AI_Trade/Features/LogAtrAndHarRv.mqh>
#include <MTF_AI_Trade/Features/MtfBbField.mqh>
#include <MTF_AI_Trade/Features/DropoutAndSwingLevels.mqh>
#include <MTF_AI_Trade/Features/Micro1mTiming.mqh>
#include <MTF_AI_Trade/Execution/TrailRetraceState.mqh>
#include <MTF_AI_Trade/Execution/DailyCoreSignals.mqh>
#include <MTF_AI_Trade/Models/LinearScoreLoader.mqh>
#include <MTF_AI_Trade/Models/FourLayerScorer.mqh>

input bool   InpDryRunVisualOnly         = true;                         // Safety Lock: Visual/Log Only (Zero Orders)
input int    InpBrokerUtcOffsetHours     = 0;                            // Broker Server Time - UTC (hours)
input double InpDeltaConfAtr             = 0.75;                         // Confirmation Distance (4H ATR units)
input double InpDTrailAtr                = 0.50;                         // Dynamic Trail Pullback (4H ATR units)
input int    InpConfirmWindowHours       = 24;                           // Confirm Scan Window (hours)
input int    InpRetraceWindowHours       = 24;                           // Retrace Wait Window (hours)
input double InpKnifeBrakeVolZ           = 0.50;                         // 1H vol_z Knife Brake Threshold
input double InpHarRvQMult               = 3.50;                         // Safe Box Conformal ATR Multiplier
input int    InpDeclusterCooldownMins    = 240;                          // Touch Event Declustering Window (min)
input bool   InpRequire4HSaAlign         = false;                        // Filter 4H Candidates by FS5 SA Alignment
input bool   InpDrawVisuals              = true;                         // Render Chart Lines & HUD
input bool   InpLogEventsCsv             = true;                         // Write Files/MTF_AI_Trade/events_<SYMBOL>.csv
input bool   InpMirrorCsvToCommonInTester= true;                         // Mirror CSV to FILE_COMMON during Tester
input string InpWeights4HFile            = "weights_4h_fs5.json";        // 4H FS5 Weights
input string InpWeights1HFile            = "weights_1h_volinter.json";   // 1H VolInter Weights
input string InpWeights1MFile            = "weights_1m_19f.json";        // 1M 19f HoldProb Weights

#define MTFSA_EA_PREFIX "MTFSA_EA_"

//--- Cached HTF state
MqlRates          g_h4_rates[];
SReversalLevels4H g_h4_levels[];
CMtfBbFieldEngine g_h4_pyr;
double            g_h4_sa_score[];
datetime          g_last_h4_bar_time = 0;

MqlRates          g_h1_rates[];
double            g_h1_vol_z[];
double            g_h1_atr20[];
double            g_h1_atr14[];
double            g_h1_d_drop55[];
CMtfBbFieldEngine g_h1_pyr;
datetime          g_last_h1_bar_time = 0;

MqlRates          g_d1_rates[];
SDailyCoreState   g_d1_core[];
datetime          g_last_d1_bar_time = 0;

//--- Execution & decluster state
CTrailRetraceMachine g_machine;
SDeclusterTracker    g_decluster;
datetime             g_last_m1_bar_open     = 0;
datetime             g_last_started_h4_time = 0;

//--- Models
CLinearScoreModel    g_model_4h;
CLinearScoreModel    g_model_1h;
CLinearScoreModel    g_model_1m;

//--- Event file handles & counters
int    g_csv_handle        = INVALID_HANDLE;
int    g_csv_common_handle = INVALID_HANDLE;
long   g_cnt_m1_bars       = 0;
long   g_cnt_candidates    = 0;
long   g_cnt_confirms      = 0;
long   g_cnt_touches       = 0;
long   g_cnt_unpinned      = 0;
long   g_cnt_knife_brake   = 0;
long   g_cnt_expired       = 0;
long   g_cnt_declustered   = 0;
long   g_cnt_sa_aligned    = 0;
double g_sum_p19f          = 0.0;
long   g_cnt_p19f          = 0;

//+------------------------------------------------------------------+
void WriteEventLine(const string line)
  {
   if(g_csv_handle != INVALID_HANDLE)
      FileWriteString(g_csv_handle, line);
   if(g_csv_common_handle != INVALID_HANDLE)
      FileWriteString(g_csv_common_handle, line);
  }

void OpenEventLogFiles()
  {
   if(!InpLogEventsCsv)
      return;

   string sym_tok = MtfSanitizeFilenameToken(_Symbol);
   string rel     = StringFormat("MTF_AI_Trade\\events_%s.csv", sym_tok);
   string header  =
      "utc_time,symbol,event_type,dir,cand_h4_utc,l_rev_px,confirm_px,l_touch_px,px_imm,px_fill,"
      "atr_4h,h1_vol_z,knife_brake,is_unpinned,declustered_ok,entry_improv_atr,trail_lift_atr,"
      "pre_fill_impulse,pullback_mins,har_rv_up,har_rv_lo,score_1m,"
      "score_4h,sa_4h_aligned,score_1h_blend,d1_w_har,d1_core_exp,cs6_p3_target_exp\n";

   g_csv_handle = FileOpen(rel, FILE_WRITE | FILE_TXT | FILE_ANSI);
   if(g_csv_handle != INVALID_HANDLE)
      FileWriteString(g_csv_handle, header);

   if(MQLInfoInteger(MQL_TESTER) && InpMirrorCsvToCommonInTester)
     {
      g_csv_common_handle = FileOpen(rel, FILE_WRITE | FILE_TXT | FILE_ANSI | FILE_COMMON);
      if(g_csv_common_handle != INVALID_HANDLE)
         FileWriteString(g_csv_common_handle, header);
     }
  }

void CloseEventLogFiles()
  {
   if(g_csv_handle != INVALID_HANDLE)
     {
      FileClose(g_csv_handle);
      g_csv_handle = INVALID_HANDLE;
     }
   if(g_csv_common_handle != INVALID_HANDLE)
     {
      FileClose(g_csv_common_handle);
      g_csv_common_handle = INVALID_HANDLE;
     }
  }

void RefreshHtfData(const datetime cur_time)
  {
   int h4_avail = Bars(_Symbol, PERIOD_H4);
   datetime latest_h4 = (h4_avail > 0) ? iTime(_Symbol, PERIOD_H4, 0) : 0;
   if(ArraySize(g_h4_rates) == 0 || latest_h4 != g_last_h4_bar_time)
     {
      MqlRates tmp4[];
      int c4 = 0;
      if(h4_avail > 0)
         c4 = CopyRatesChronological(_Symbol, PERIOD_H4, 0, MathMin(600, h4_avail), tmp4);
      if(c4 <= 0)
         c4 = CopyRatesChronologicalRange(_Symbol, PERIOD_H4, (datetime)((long)cur_time - 320L * 14400L), cur_time, tmp4);
      if(c4 > 0)
        {
         ArrayCopy(g_h4_rates, tmp4);
         ArraySetAsSeries(g_h4_rates, false);
         Compute4HLevelsSeries(g_h4_rates, g_h4_levels, 55, 13, 21, 20);
         g_h4_pyr.Compute(g_h4_rates, 20, 2.0, false, 144);
         ArrayResize(g_h4_sa_score, c4);
         ArraySetAsSeries(g_h4_sa_score, false);
         for(int i = 0; i < c4; i++)
            g_h4_sa_score[i] = Compute4HSaScore(g_model_4h, g_h4_pyr, g_h4_levels[i], i);
         g_last_h4_bar_time = g_h4_rates[c4 - 1].time;
        }
     }

   int h1_avail = Bars(_Symbol, PERIOD_H1);
   datetime latest_h1 = (h1_avail > 0) ? iTime(_Symbol, PERIOD_H1, 0) : 0;
   if(ArraySize(g_h1_rates) == 0 || latest_h1 != g_last_h1_bar_time)
     {
      MqlRates tmp1[];
      int c1 = 0;
      if(h1_avail > 0)
         c1 = CopyRatesChronological(_Symbol, PERIOD_H1, 0, MathMin(1500, h1_avail), tmp1);
      if(c1 <= 0)
         c1 = CopyRatesChronologicalRange(_Symbol, PERIOD_H1, (datetime)((long)cur_time - 1050L * 3600L), cur_time, tmp1);
      if(c1 > 0)
        {
         ArrayCopy(g_h1_rates, tmp1);
         ArraySetAsSeries(g_h1_rates, false);
         ComputeH1VolZSeries(g_h1_rates, g_h1_vol_z, 20, 720, 48, 3.0);
         CalcLogAtrSeries(g_h1_rates, 20, g_h1_atr20);
         double rv1[], rv5[], rv21[], pk5[];
         CalcHarRvSeries(g_h1_rates, rv1, rv5, rv21, pk5, g_h1_atr14);
         g_h1_pyr.Compute(g_h1_rates, 20, 2.0, false, 144);
         double lc1[], tmp_ld1[];
         ArrayResize(lc1, c1);
         for(int i = 0; i < c1; i++)
            lc1[i] = MtfSafeLog(g_h1_rates[i].close);
         ComputeDropoutLevelSeries(lc1, 55, tmp_ld1, g_h1_d_drop55);
         g_last_h1_bar_time = g_h1_rates[c1 - 1].time;
        }
     }

   int d1_avail = Bars(_Symbol, PERIOD_D1);
   datetime latest_d1 = (d1_avail > 0) ? iTime(_Symbol, PERIOD_D1, 0) : 0;
   if(ArraySize(g_d1_rates) == 0 || latest_d1 != g_last_d1_bar_time)
     {
      MqlRates tmpd[];
      int cd = 0;
      if(d1_avail > 0)
         cd = CopyRatesChronological(_Symbol, PERIOD_D1, 0, MathMin(400, d1_avail), tmpd);
      if(cd <= 0)
         cd = CopyRatesChronologicalRange(_Symbol, PERIOD_D1, (datetime)((long)cur_time - 320L * 86400L), cur_time, tmpd);
      if(cd > 0)
        {
         ArrayCopy(g_d1_rates, tmpd);
         ArraySetAsSeries(g_d1_rates, false);
         ComputeDailyCoreSeries(g_d1_rates, g_d1_core);
         g_last_d1_bar_time = g_d1_rates[cd - 1].time;
        }
     }
  }

void DrawHorizontalLine(const string suffix, const double price, const color clr, const ENUM_LINE_STYLE style, const int width)
  {
   string name = MTFSA_EA_PREFIX + suffix;
   if(!MtfIsValid(price))
     {
      ObjectDelete(0, name);
      return;
     }
   if(ObjectFind(0, name) < 0)
     {
      ObjectCreate(0, name, OBJ_HLINE, 0, 0, price);
      ObjectSetInteger(0, name, OBJPROP_SELECTABLE, false);
      ObjectSetInteger(0, name, OBJPROP_HIDDEN, true);
     }
   ObjectSetDouble(0, name, OBJPROP_PRICE, price);
   ObjectSetInteger(0, name, OBJPROP_COLOR, clr);
   ObjectSetInteger(0, name, OBJPROP_STYLE, style);
   ObjectSetInteger(0, name, OBJPROP_WIDTH, width);
  }

void SetEaHudLine(const int row, const string text, const color clr)
  {
   string name = MTFSA_EA_PREFIX + StringFormat("HUD_%02d", row);
   if(ObjectFind(0, name) < 0)
     {
      ObjectCreate(0, name, OBJ_LABEL, 0, 0, 0);
      ObjectSetInteger(0, name, OBJPROP_CORNER, CORNER_RIGHT_UPPER);
      ObjectSetInteger(0, name, OBJPROP_ANCHOR, ANCHOR_RIGHT_UPPER);
      ObjectSetString(0, name, OBJPROP_FONT, "Consolas");
      ObjectSetInteger(0, name, OBJPROP_FONTSIZE, 9);
      ObjectSetInteger(0, name, OBJPROP_SELECTABLE, false);
      ObjectSetInteger(0, name, OBJPROP_HIDDEN, true);
     }
   ObjectSetInteger(0, name, OBJPROP_XDISTANCE, 14);
   ObjectSetInteger(0, name, OBJPROP_YDISTANCE, 18 + row * 16);
   ObjectSetInteger(0, name, OBJPROP_COLOR, clr);
   ObjectSetString(0, name, OBJPROP_TEXT, text);
  }

void RenderVisuals(const datetime bar_time,
                   const int h4_idx,
                   const int d1_idx,
                   const double h1_vol_z,
                   const double score_4h,
                   const double score_1h_blend,
                   const double p3_target_exp,
                   const SSafeRangeBox &box,
                   const STrailRetraceState &st)
  {
   if(!InpDrawVisuals)
      return;
   if(MQLInfoInteger(MQL_TESTER) && !MQLInfoInteger(MQL_VISUAL_MODE))
      return;

   double swing_px = (h4_idx >= 0 && h4_idx < ArraySize(g_h4_levels) && g_h4_levels[h4_idx].valid)
                     ? MtfSafeExp(g_h4_levels[h4_idx].active_l_swing) : EMPTY_VALUE;
   double sma_px   = (h4_idx >= 0 && h4_idx < ArraySize(g_h4_levels) && g_h4_levels[h4_idx].valid)
                     ? MtfSafeExp(g_h4_levels[h4_idx].sma55) : EMPTY_VALUE;
   double conf_px  = (st.phase == TRAIL_WATCHING_CONFIRM || st.phase == TRAIL_TRAILING)
                     ? MtfSafeExp(st.confirm_level) : EMPTY_VALUE;
   double trail_px = (st.phase == TRAIL_TRAILING) ? MtfSafeExp(st.l_ent) : EMPTY_VALUE;

   DrawHorizontalLine("L_SWING", swing_px, clrGold, STYLE_SOLID, 2);
   DrawHorizontalLine("L_SMA", sma_px, clrSilver, STYLE_DASH, 1);
   DrawHorizontalLine("CONF", conf_px, clrDarkOrange, STYLE_DOT, 1);
   DrawHorizontalLine("TRAIL", trail_px, st.is_unpinned ? clrLimeGreen : clrDimGray, STYLE_SOLID, 2);
   DrawHorizontalLine("HAR_UP", box.valid ? box.upper_price : EMPTY_VALUE, clrSteelBlue, STYLE_DASHDOT, 1);
   DrawHorizontalLine("HAR_LO", box.valid ? box.lower_price : EMPTY_VALUE, clrSteelBlue, STYLE_DASHDOT, 1);

   datetime utc_t = MtfBrokerToUtc(bar_time, InpBrokerUtcOffsetHours);
   SetEaHudLine(0, StringFormat("%s DryRun=%s | UTC %s",
                                MtfFormatSymbolLabel(_Symbol),
                                InpDryRunVisualOnly ? "ON" : "OFF",
                                MtfFormatUtcIso(utc_t)), clrWhite);

   bool brake = IsKnifeBrakeActive(h1_vol_z, InpKnifeBrakeVolZ);
   SetEaHudLine(1, StringFormat("4H FS5=%s | 1H vol_z=%s [%s] | Blend=%s",
                                MtfIsValid(score_4h) ? StringFormat("%+.4f", score_4h) : "n/a",
                                MtfIsValid(h1_vol_z) ? StringFormat("%+.2f", h1_vol_z) : "n/a",
                                brake ? "BRAKE" : "OK",
                                MtfIsValid(score_1h_blend) ? StringFormat("%+.2f", score_1h_blend) : "n/a"),
                brake ? clrTomato : clrLimeGreen);

   double w_har = (d1_idx >= 0 && d1_idx < ArraySize(g_d1_core)) ? g_d1_core[d1_idx].w_har_1d : 1.0;
   SetEaHudLine(2, StringFormat("Phase=%s | 1D w_HAR=%.2f P3_Exp=%+.2f | Touch=%I64d (Unpin=%I64d)",
                                TrailPhaseToString(st.phase), w_har, p3_target_exp,
                                g_cnt_touches, g_cnt_unpinned),
                clrAqua);
  }

void EmitEventRow(const string ev_type,
                  const datetime ev_time,
                  const STrailRetraceState &st,
                  const double h1_vol_z,
                  const bool brake_active,
                  const bool decluster_ok,
                  const SSafeRangeBox &box,
                  const double pre_imp,
                  const int pb_mins,
                  const double score_1m,
                  const double score_4h,
                  const bool sa_aligned,
                  const double score_1h_blend,
                  const double d1_w_har,
                  const double d1_core_exp,
                  const double cs6_p3_exp)
  {
   if(!InpLogEventsCsv)
      return;
   int d = MtfSymbolDigits(_Symbol);
   string row = StringFormat(
      "%s,%s,%s,%d,%s,%s,%s,%s,%s,%s,%s,%s,%d,%d,%d,%s,%s,%s,%d,%s,%s,%s,%s,%d,%s,%s,%s,%s\n",
      MtfFormatUtcIso(MtfBrokerToUtc(ev_time, InpBrokerUtcOffsetHours)),
      _Symbol,
      ev_type,
      st.dir,
      (st.cand_h4_time > 0) ? MtfFormatUtcIso(MtfBrokerToUtc(st.cand_h4_time, InpBrokerUtcOffsetHours)) : "",
      MtfCsvDouble(MtfSafeExp(st.l_rev), d),
      MtfCsvDouble(MtfSafeExp(st.confirm_level), d),
      MtfCsvDouble(MtfSafeExp(st.l_touch), d),
      MtfCsvDouble(MtfSafeExp(st.px_imm), d),
      MtfCsvDouble(MtfSafeExp(st.px_fill), d),
      MtfCsvDouble(st.atr_4h, 8),
      MtfCsvDouble(h1_vol_z, 6),
      brake_active ? 1 : 0,
      st.is_unpinned ? 1 : 0,
      decluster_ok ? 1 : 0,
      MtfCsvDouble(st.entry_improv_atr, 6),
      MtfCsvDouble(st.trail_lift_atr, 6),
      MtfCsvDouble(pre_imp, 6),
      pb_mins,
      box.valid ? MtfCsvDouble(box.upper_price, d) : "",
      box.valid ? MtfCsvDouble(box.lower_price, d) : "",
      MtfCsvDouble(score_1m, 6),
      MtfCsvDouble(score_4h, 8),
      sa_aligned ? 1 : 0,
      MtfCsvDouble(score_1h_blend, 6),
      MtfCsvDouble(d1_w_har, 6),
      MtfCsvDouble(d1_core_exp, 6),
      MtfCsvDouble(cs6_p3_exp, 6));
   WriteEventLine(row);
  }

//+------------------------------------------------------------------+
//| Extensible CS-06+ signal hook (DryRunVisualOnly=true => no order)|
//+------------------------------------------------------------------+
void OnSignalTouch(const STrailRetraceState &st,
                   const SMicro1mFeatures &micro,
                   const double h1_vol_z,
                   const bool knife_brake,
                   const bool decluster_ok,
                   const double score_1m,
                   const double score_4h,
                   const bool sa_aligned,
                   const double cs6_p3_exp)
  {
   if(InpDryRunVisualOnly)
      return;
   // Reserved slot for CS-06+ live order execution
  }

//+------------------------------------------------------------------+
int OnInit()
  {
   if(!InpDryRunVisualOnly)
      Print("MTF_SA_VisualValidator_EA: InpDryRunVisualOnly=false (CS-06 execution hook is dry-stubbed).");

   g_machine.Configure(InpDeltaConfAtr, InpDTrailAtr,
                       InpConfirmWindowHours * 60, InpRetraceWindowHours * 60);
   InitDeclusterTracker(g_decluster, InpDeclusterCooldownMins);
   g_model_4h.LoadFromFile(InpWeights4HFile);
   g_model_1h.LoadFromFile(InpWeights1HFile);
   g_model_1m.LoadFromFile(InpWeights1MFile);

   g_last_m1_bar_open     = 0;
   g_last_started_h4_time = 0;
   g_last_h4_bar_time     = 0;
   g_last_h1_bar_time     = 0;
   g_last_d1_bar_time     = 0;
   g_cnt_m1_bars          = 0;
   g_cnt_candidates       = 0;
   g_cnt_confirms         = 0;
   g_cnt_touches          = 0;
   g_cnt_unpinned         = 0;
   g_cnt_knife_brake      = 0;
   g_cnt_expired          = 0;
   g_cnt_declustered      = 0;
   g_cnt_sa_aligned       = 0;
   g_sum_p19f             = 0.0;
   g_cnt_p19f             = 0;

   OpenEventLogFiles();
   return INIT_SUCCEEDED;
  }

void OnDeinit(const int reason)
  {
   CloseEventLogFiles();
   ObjectsDeleteAll(0, MTFSA_EA_PREFIX);
   string p19f_mean = (g_cnt_p19f > 0) ? StringFormat("%.4f", g_sum_p19f / (double)g_cnt_p19f) : "n/a";
   double last_w_har = (ArraySize(g_d1_core) > 0) ? g_d1_core[ArraySize(g_d1_core) - 1].w_har_1d : 1.0;
   PrintFormat("MTF_SA_VisualValidator_EA Summary [%s]: m1_bars=%I64d cand=%I64d conf=%I64d touch=%I64d unpinned=%I64d declustered=%I64d knife_brake=%I64d sa_aligned=%I64d expired=%I64d p19f_mean=%s d1_w_har=%.4f mode_4h=%s mode_1h=%s mode_1m=%s",
               _Symbol, g_cnt_m1_bars, g_cnt_candidates, g_cnt_confirms,
               g_cnt_touches, g_cnt_unpinned, g_cnt_declustered,
               g_cnt_knife_brake, g_cnt_sa_aligned, g_cnt_expired,
               p19f_mean, last_w_har,
               g_model_4h.ModeLabel(), g_model_1h.ModeLabel(), g_model_1m.ModeLabel());
  }

void OnTick()
  {
   datetime cur_m1_open = iTime(_Symbol, PERIOD_M1, 0);
   if(cur_m1_open <= 0 || cur_m1_open == g_last_m1_bar_open)
      return;
   g_last_m1_bar_open = cur_m1_open;

   int m1_avail = Bars(_Symbol, PERIOD_M1);
   if(m1_avail < 2)
      return;

   MqlRates m1_tail[];
   int n1 = CopyRatesChronological(_Symbol, PERIOD_M1, 1, MathMin(250, m1_avail - 1), m1_tail);
   if(n1 <= 0)
      return;

   MqlRates closed_bar = m1_tail[n1 - 1];
   g_cnt_m1_bars++;

   RefreshHtfData(closed_bar.time);

   int h4_idx = FindLastClosedBarIndex(g_h4_rates, PERIOD_H4, closed_bar.time);
   int h1_idx = FindLastClosedBarIndex(g_h1_rates, PERIOD_H1, closed_bar.time);
   int d1_idx = FindLastClosedBarIndex(g_d1_rates, PERIOD_D1, closed_bar.time);

   double h1_vz    = (h1_idx >= 0 && h1_idx < ArraySize(g_h1_vol_z)) ? g_h1_vol_z[h1_idx] : EMPTY_VALUE;
   bool   brake    = IsKnifeBrakeActive(h1_vz, InpKnifeBrakeVolZ);
   double score_4h = (h4_idx >= 0 && h4_idx < ArraySize(g_h4_sa_score)) ? g_h4_sa_score[h4_idx] : EMPTY_VALUE;
   double score_1h = Compute1HBlendScore(g_model_1h, g_h1_pyr, g_h1_d_drop55, g_h1_atr20, g_h1_vol_z, h1_idx, score_4h);

   SDailyCoreState d1_st;
   ResetDailyCoreState(d1_st);
   if(d1_idx >= 0 && d1_idx < ArraySize(g_d1_core))
      d1_st = g_d1_core[d1_idx];
   double d1_w_har    = d1_st.w_har_1d;
   double d1_core_exp = d1_st.valid ? d1_st.p3_core_exposure : 0.0;

   SSafeRangeBox box;
   ResetSafeRangeBox(box);
   if(h1_idx >= 0 && h1_idx < ArraySize(g_h1_rates))
     {
      double sc = (h1_idx < ArraySize(g_h1_atr14) && MtfIsValid(g_h1_atr14[h1_idx]))
                  ? g_h1_atr14[h1_idx]
                  : ((h1_idx < ArraySize(g_h1_atr20)) ? g_h1_atr20[h1_idx] : EMPTY_VALUE);
      CalcSafeRangeBox(g_h1_rates[h1_idx].close, sc, InpHarRvQMult, EMPTY_VALUE, box);
     }

   if(h4_idx >= 0 && h4_idx < ArraySize(g_h4_levels))
     {
      SReversalLevels4H lv = g_h4_levels[h4_idx];
      bool pass_sa = (!InpRequire4HSaAlign) || (MtfIsValid(score_4h) && ((double)lv.cand_dir * score_4h > 0.0));
      if(lv.valid && lv.cand_dir != 0 && pass_sa && lv.time != g_last_started_h4_time && g_machine.Phase() != TRAIL_TRAILING)
        {
         if(g_machine.StartCandidate(lv.cand_dir, lv.time, closed_bar.time, lv.active_l_swing, lv.atr20))
           {
            g_last_started_h4_time = lv.time;
            g_cnt_candidates++;
           }
        }
     }

   ENUM_TRAIL_PHASE before_ph = g_machine.Phase();
   ENUM_TRAIL_PHASE after_ph  = g_machine.StepClosedM1Bar(closed_bar);
   STrailRetraceState cur_st  = g_machine.GetState();

   bool   sa_aligned = (cur_st.dir != 0 && MtfIsValid(score_4h) && ((double)cur_st.dir * score_4h > 0.0));
   int    r3_eff     = (sa_aligned && !brake && after_ph == TRAIL_TOUCHED) ? cur_st.dir : 0;
   double p3_exp     = CalcCs6P3TargetExposure(d1_st, r3_eff);

   if(before_ph == TRAIL_WATCHING_CONFIRM && after_ph == TRAIL_TRAILING)
     {
      g_cnt_confirms++;
      EmitEventRow("CONFIRM_BREAK", closed_bar.time, cur_st, h1_vz, brake, false,
                   box, EMPTY_VALUE, 0, EMPTY_VALUE,
                   score_4h, sa_aligned, score_1h, d1_w_har, d1_core_exp, p3_exp);
     }
   else if(before_ph == TRAIL_TRAILING && after_ph == TRAIL_TOUCHED)
     {
      g_cnt_touches++;
      if(cur_st.is_unpinned)
         g_cnt_unpinned++;
      if(brake)
         g_cnt_knife_brake++;
      if(sa_aligned)
         g_cnt_sa_aligned++;

      bool decl_ok = CheckAndMarkDeclustered(g_decluster, cur_st.dir, closed_bar.time);
      if(decl_ok)
         g_cnt_declustered++;

      SMicro1mFeatures micro;
      ResetMicro1mFeatures(micro);
      ComputeMicro1mFeatures(m1_tail, n1 - 1, cur_st, micro);

      double score_1m = EMPTY_VALUE;
      if(micro.valid && h4_idx >= 0 && h4_idx < ArraySize(g_h4_levels))
        {
         score_1m = Compute1MHoldProb(g_model_1m, micro, cur_st.dir, score_4h,
                                      g_h4_pyr, g_h4_levels[h4_idx], h4_idx, h1_vz);
        }
      if(MtfIsValid(score_1m))
        {
         g_sum_p19f += score_1m;
         g_cnt_p19f++;
        }

      EmitEventRow("RETRACE_TOUCHED", closed_bar.time, cur_st, h1_vz, brake, decl_ok,
                   box, micro.pre_fill_impulse, cur_st.pullback_mins, score_1m,
                   score_4h, sa_aligned, score_1h, d1_w_har, d1_core_exp, p3_exp);
      OnSignalTouch(cur_st, micro, h1_vz, brake, decl_ok, score_1m, score_4h, sa_aligned, p3_exp);
     }
   else if(before_ph != TRAIL_EXPIRED && after_ph == TRAIL_EXPIRED)
     {
      g_cnt_expired++;
      EmitEventRow("EXPIRED", closed_bar.time, cur_st, h1_vz, brake, false,
                   box, EMPTY_VALUE, 0, EMPTY_VALUE,
                   score_4h, sa_aligned, score_1h, d1_w_har, d1_core_exp, p3_exp);
     }

   RenderVisuals(closed_bar.time, h4_idx, d1_idx, h1_vz, score_4h, score_1h, p3_exp, box, cur_st);
  }
//+------------------------------------------------------------------+
