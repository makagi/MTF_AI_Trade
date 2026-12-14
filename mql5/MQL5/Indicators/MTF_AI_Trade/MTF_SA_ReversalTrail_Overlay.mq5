//+------------------------------------------------------------------+
//|                                 MTF_SA_ReversalTrail_Overlay.mq5 |
//|     Main Chart Overlay: 4H N55 L_swing/L_sma + Dynamic Trail     |
//|     + 1H HAR-RV Safe Box + CS-14 Parent-Tide Stops & HUD (v3.00) |
//+------------------------------------------------------------------+
#property copyright "MTF_AI_Trade"
#property version   "3.00"
#property description "CS-14 Phase 4C統合: 4H N55 L_swing/L_sma・非張り付き動的トレール + CS-14 Active/L_swing構造ストップ線(Magenta/Aqua)。"
#property description "4H FS5 / 1H Blend / 1D Clean MacroBox (ZERO SA_1DShield / ZERO 4h_sa_flip)・ScaleFree Cliff/OppWall・IdealInfo 32f(I3/I4/I5)をHUD統合。"
#property description "1H HAR-RV安全レンジ箱・h1_vol_zナイフ警戒(>0.5赤)・タッチ時1M 19f保持確率と改善幅ATRを要約表示。"
#property description "厳密因果(確定HTF足のみ参照・非リペイント)・対数空間計算・EXT_1H_SCALES(5..1597)対応。"
#property indicator_chart_window
#property indicator_buffers 11
#property indicator_plots   11
#property tester_file "MTF_AI_Trade\\weights_4h_fs5.json"
#property tester_file "MTF_AI_Trade\\weights_1h_volinter.json"
#property tester_file "MTF_AI_Trade\\weights_1m_19f.json"
#property tester_file "MTF_AI_Trade\\weights_i3_hold.json"
#property tester_file "MTF_AI_Trade\\weights_i4_rev.json"
#property tester_file "MTF_AI_Trade\\weights_i4_exhaust.json"
#property tester_file "MTF_AI_Trade\\weights_i5_eff.json"

//--- Plot 1: 4H N55 L_swing (Solid Gold)
#property indicator_label1  "4H N55 L_swing"
#property indicator_type1   DRAW_LINE
#property indicator_color1  clrGold
#property indicator_style1  STYLE_SOLID
#property indicator_width1  2

//--- Plot 2: 4H N55 L_sma (Dashed Silver)
#property indicator_label2  "4H N55 L_sma"
#property indicator_type2   DRAW_LINE
#property indicator_color2  clrSilver
#property indicator_style2  STYLE_DASH
#property indicator_width2  1

//--- Plot 3: Confirm Level (Dotted DarkOrange)
#property indicator_label3  "Confirm Level"
#property indicator_type3   DRAW_LINE
#property indicator_color3  clrDarkOrange
#property indicator_style3  STYLE_DOT
#property indicator_width3  1

//--- Plot 4: Trail L_ent Pinned (Solid DimGray)
#property indicator_label4  "Trail L_ent (Pinned)"
#property indicator_type4   DRAW_LINE
#property indicator_color4  clrDimGray
#property indicator_style4  STYLE_SOLID
#property indicator_width4  2

//--- Plot 5: Trail L_ent Unpinned (Solid LimeGreen)
#property indicator_label5  "Trail L_ent (Unpinned)"
#property indicator_type5   DRAW_LINE
#property indicator_color5  clrLimeGreen
#property indicator_style5  STYLE_SOLID
#property indicator_width5  3

//--- Plot 6: 1H HAR-RV Safe Box Upper
#property indicator_label6  "1H HAR-RV Upper"
#property indicator_type6   DRAW_LINE
#property indicator_color6  clrSteelBlue
#property indicator_style6  STYLE_DASHDOT
#property indicator_width6  1

//--- Plot 7: 1H HAR-RV Safe Box Lower
#property indicator_label7  "1H HAR-RV Lower"
#property indicator_type7   DRAW_LINE
#property indicator_color7  clrSteelBlue
#property indicator_style7  STYLE_DASHDOT
#property indicator_width7  1

//--- Plot 8: Confirm Break Marker
#property indicator_label8  "Confirm Break"
#property indicator_type8   DRAW_ARROW
#property indicator_color8  clrGold
#property indicator_width8  2

//--- Plot 9: Retrace Touch Marker
#property indicator_label9  "Retrace Touch"
#property indicator_type9   DRAW_ARROW
#property indicator_color9  clrLime
#property indicator_width9  2

//--- Plot 10: CS-14 Active Stop (Magenta Solid)
#property indicator_label10 "CS-14 Active Stop"
#property indicator_type10  DRAW_LINE
#property indicator_color10 clrMagenta
#property indicator_style10 STYLE_SOLID
#property indicator_width10 2

//--- Plot 11: CS-14 L_swing Stop (Aqua Dotted)
#property indicator_label11 "CS-14 L_swing Stop"
#property indicator_type11  DRAW_LINE
#property indicator_color11 clrAqua
#property indicator_style11 STYLE_DOT
#property indicator_width11 1

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>
#include <MTF_AI_Trade/Core/CausalSync.mqh>
#include <MTF_AI_Trade/Features/LogAtrAndHarRv.mqh>
#include <MTF_AI_Trade/Features/MtfBbField.mqh>
#include <MTF_AI_Trade/Features/DropoutAndSwingLevels.mqh>
#include <MTF_AI_Trade/Features/Micro1mTiming.mqh>
#include <MTF_AI_Trade/Features/ScaleFreeContext.mqh>
#include <MTF_AI_Trade/Execution/TrailRetraceState.mqh>
#include <MTF_AI_Trade/Execution/DailyCoreSignals.mqh>
#include <MTF_AI_Trade/Execution/ParentTideExitEngine.mqh>
#include <MTF_AI_Trade/Models/LinearScoreLoader.mqh>
#include <MTF_AI_Trade/Models/FourLayerScorer.mqh>
#include <MTF_AI_Trade/Models/IdealInfoScorer.mqh>

input int               InpBrokerUtcOffsetHours = 0;                             // Broker Server Time - UTC (hours)
input ENUM_CS14_PROFILE InpCs14Profile          = CS14_PROFILE_P2_NOLS_CURVWITH; // CS-14 Portfolio Profile (P1 or P2)
input double            InpCs14LSwingBufAtr     = 1.00;                          // P1 L_swing Stop Buffer (4H ATR units)
input double            InpCs14CurvRollK        = 3.50;                          // CS-14 CurvRoll Trail Multiplier (MFE>=2.5)
input double            InpDeltaConfAtr         = 0.75;                          // Confirmation Distance (4H ATR units)
input double            InpDTrailAtr            = 0.50;                          // Dynamic Trail Pullback (4H ATR units)
input int               InpConfirmWindowHours   = 24;                            // Confirm Scan Window (hours)
input int               InpRetraceWindowHours   = 24;                            // Retrace Wait Window (hours)
input double            InpKnifeBrakeVolZ       = 0.50;                          // 1H vol_z Knife Brake Threshold
input bool              InpShowHarRvBox         = true;                          // Show 1H HAR-RV Safe Box
input double            InpHarRvQMult           = 3.50;                          // Safe Box Conformal ATR Multiplier
input bool              InpRequire4HSaAlign     = false;                         // Filter 4H Candidates by FS5 SA Alignment
input bool              InpShowHud              = true;                          // Show Top-Right HUD
input bool              InpShow1DContextHud     = true;                          // Show 1D Clean MacroBox Core Status in HUD
input bool              InpShowCs14Hud          = true;                          // Show CS-14 Parent-Tide & IdealInfo HUD
input int               InpMaxBarsToProcess     = 15000;                         // Max Chart Bars to Process
input string            InpWeights4HFile        = "weights_4h_fs5.json";         // 4H FS5 Weights (Files/MTF_AI_Trade/)
input string            InpWeights1HFile        = "weights_1h_volinter.json";    // 1H VolInter Weights (Files/MTF_AI_Trade/)
input string            InpWeights1MFile        = "weights_1m_19f.json";         // 1M 19f HoldProb Weights (Files/MTF_AI_Trade/)
input string            InpWeightsI3HoldFile    = "weights_i3_hold.json";        // Ideal Info I3 Hold Weights (32f)
input string            InpWeightsI4RevFile     = "weights_i4_rev.json";         // Ideal Info I4 Reversal Weights (32f)
input string            InpWeightsI4ExhFile     = "weights_i4_exhaust.json";     // Ideal Info I4 Exhaustion Weights (32f)
input string            InpWeightsI5EffFile     = "weights_i5_eff.json";         // Ideal Info I5 Efficiency Weights (32f)

#define MTFSA_OVL_PREFIX "MTFSA_OVL_"

//--- Indicator buffers (chronological: 0 = oldest .. rates_total-1 = newest)
double BufSwing[];
double BufSma[];
double BufConfirm[];
double BufTrailPinned[];
double BufTrailUnpinned[];
double BufHarUpper[];
double BufHarLower[];
double BufConfirmMark[];
double BufTouchMark[];
double BufCs14Stop[];
double BufCs14LSwing[];

//--- Cached HTF data
MqlRates             g_h4_rates[];
SReversalLevels4H    g_h4_levels[];
CMtfBbFieldEngine    g_h4_pyr;
double               g_h4_atr20[];
double               g_h4_sa_score[];
SIdealInfo4HCacheRow g_h4_cache[];
datetime             g_last_h4_bar_time = 0;

MqlRates             g_h1_rates[];
double               g_h1_vol_z[];
double               g_h1_atr20[];
double               g_h1_atr14[];
double               g_h1_d_drop55[];
double               g_h1_cliff_den[];
double               g_h1_cliff_max[];
double               g_h1_opp_lg[];
double               g_h1_opp_sh[];
CMtfBbFieldEngine    g_h1_pyr;
CMtfBbFieldEngine    g_h1_pyr_ext;
datetime             g_last_h1_bar_time = 0;

MqlRates             g_d1_rates[];
SDailyCoreState      g_d1_core[];
CMtfBbFieldEngine    g_d1_pyr;
datetime             g_last_d1_bar_time = 0;

//--- Confirmed M1 trail + CS-14 state & snapshots for non-repainting updates
CTrailRetraceMachine g_machine;
STrailRetraceState   g_confirmed_snapshot;
CParentTidePosition  g_cs14_pos;
CParentTidePosition  g_cs14_pos_snapshot;
datetime             g_last_confirmed_m1_time     = 0;
int                  g_snapshot_h4_idx            = -1;
datetime             g_last_cs14_exit_h4_time     = 0;
datetime             g_snapshot_cs14_exit_h4_time = 0;

//--- Latest touch summary for HUD
STrailRetraceState   g_last_touch_state;
SMicro1mFeatures     g_last_touch_micro;
double               g_last_touch_score = EMPTY_VALUE;

//--- Linear / Logistic models
CLinearScoreModel    g_model_4h;
CLinearScoreModel    g_model_1h;
CLinearScoreModel    g_model_1m;
CIdealInfoScorer     g_ideal_scorer;

//+------------------------------------------------------------------+
void ClearHudObjects()
  {
   ObjectsDeleteAll(0, MTFSA_OVL_PREFIX);
  }

void SetHudLine(const int row, const string text, const color clr)
  {
   string name = MTFSA_OVL_PREFIX + StringFormat("HUD_%02d", row);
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

void RefreshHtfCaches(const datetime min_start_time, const datetime max_time)
  {
   datetime h4_start = (datetime)((long)min_start_time - 450L * 14400L);
   int h4_avail = Bars(_Symbol, PERIOD_H4);
   datetime latest_h4 = (h4_avail > 0) ? iTime(_Symbol, PERIOD_H4, 0) : 0;
   if(ArraySize(g_h4_rates) == 0 || latest_h4 != g_last_h4_bar_time)
     {
      MqlRates tmp4[];
      int copied4 = CopyRatesChronologicalRange(_Symbol, PERIOD_H4, h4_start, max_time, tmp4);
      if(copied4 <= 0 && h4_avail > 0)
         copied4 = CopyRatesChronological(_Symbol, PERIOD_H4, 0, MathMin(900, h4_avail), tmp4);
      if(copied4 > 0)
        {
         ArrayCopy(g_h4_rates, tmp4);
         ArraySetAsSeries(g_h4_rates, false);
         Compute4HLevelsSeries(g_h4_rates, g_h4_levels, 55, 13, 21, 20);
         CalcLogAtrSeries(g_h4_rates, 20, g_h4_atr20);
         g_h4_pyr.Compute(g_h4_rates, 20, 2.0, true, 144);
         Compute4HIdealCacheSeries(g_h4_rates, g_h4_pyr, g_h4_atr20, g_h4_cache);
         ArrayResize(g_h4_sa_score, copied4);
         ArraySetAsSeries(g_h4_sa_score, false);
         for(int i = 0; i < copied4; i++)
            g_h4_sa_score[i] = Compute4HSaScore(g_model_4h, g_h4_pyr, g_h4_levels[i], i);
         g_last_h4_bar_time = g_h4_rates[copied4 - 1].time;
        }
     }

   datetime h1_start = (datetime)((long)min_start_time - 2800L * 3600L);
   int h1_avail = Bars(_Symbol, PERIOD_H1);
   datetime latest_h1 = (h1_avail > 0) ? iTime(_Symbol, PERIOD_H1, 0) : 0;
   if(ArraySize(g_h1_rates) == 0 || latest_h1 != g_last_h1_bar_time)
     {
      MqlRates tmp1[];
      int copied1 = CopyRatesChronologicalRange(_Symbol, PERIOD_H1, h1_start, max_time, tmp1);
      if(copied1 <= 0 && h1_avail > 0)
         copied1 = CopyRatesChronological(_Symbol, PERIOD_H1, 0, MathMin(3000, h1_avail), tmp1);
      if(copied1 > 0)
        {
         ArrayCopy(g_h1_rates, tmp1);
         ArraySetAsSeries(g_h1_rates, false);
         ComputeH1VolZSeries(g_h1_rates, g_h1_vol_z, 20, 720, 48, 3.0);
         CalcLogAtrSeries(g_h1_rates, 20, g_h1_atr20);
         double rv1[], rv5[], rv21[], pk5[];
         CalcHarRvSeries(g_h1_rates, rv1, rv5, rv21, pk5, g_h1_atr14);
         g_h1_pyr.Compute(g_h1_rates, 20, 2.0, false, 144);
         g_h1_pyr_ext.ComputeCustomScales(g_h1_rates, MTF_EXT_1H_SCALES, 20, 2.0, true);
         double lc1[], tmp_ld1[];
         ArrayResize(lc1, copied1);
         for(int i = 0; i < copied1; i++)
            lc1[i] = MtfSafeLog(g_h1_rates[i].close);
         ComputeDropoutLevelSeries(lc1, 55, tmp_ld1, g_h1_d_drop55);
         ComputeMultiscaleCliffDensity(lc1, g_h1_atr20, MTF_CLIFF_1H_SCALES, 1.0, g_h1_cliff_den, g_h1_cliff_max);
         ComputeScaleFreeOpposingWall(lc1, g_h1_atr20, g_h1_opp_lg, g_h1_opp_sh);
         g_last_h1_bar_time = g_h1_rates[copied1 - 1].time;
        }
     }

   datetime d1_start = (datetime)((long)min_start_time - 550L * 86400L);
   int d1_avail = Bars(_Symbol, PERIOD_D1);
   datetime latest_d1 = (d1_avail > 0) ? iTime(_Symbol, PERIOD_D1, 0) : 0;
   if(ArraySize(g_d1_rates) == 0 || latest_d1 != g_last_d1_bar_time)
     {
      MqlRates tmpd[];
      int copied_d = CopyRatesChronologicalRange(_Symbol, PERIOD_D1, d1_start, max_time, tmpd);
      if(copied_d <= 0 && d1_avail > 0)
         copied_d = CopyRatesChronological(_Symbol, PERIOD_D1, 0, MathMin(650, d1_avail), tmpd);
      if(copied_d > 0)
        {
         ArrayCopy(g_d1_rates, tmpd);
         ArraySetAsSeries(g_d1_rates, false);
         ComputeDailyCoreSeries(g_d1_rates, g_d1_core);
         g_d1_pyr.Compute(g_d1_rates, 20, 2.0, true, 144);
         g_last_d1_bar_time = g_d1_rates[copied_d - 1].time;
        }
     }
  }

void WriteBarContextBuffers(const int idx,
                            const int h4_idx,
                            const int h1_idx,
                            const STrailRetraceState &st,
                            const double cs14_stop_px = EMPTY_VALUE,
                            const double cs14_lswing_px = EMPTY_VALUE)
  {
   BufSwing[idx]         = EMPTY_VALUE;
   BufSma[idx]           = EMPTY_VALUE;
   BufConfirm[idx]       = EMPTY_VALUE;
   BufTrailPinned[idx]   = EMPTY_VALUE;
   BufTrailUnpinned[idx] = EMPTY_VALUE;
   BufHarUpper[idx]      = EMPTY_VALUE;
   BufHarLower[idx]      = EMPTY_VALUE;
   BufCs14Stop[idx]      = cs14_stop_px;
   BufCs14LSwing[idx]    = cs14_lswing_px;

   if(h4_idx >= 0 && h4_idx < ArraySize(g_h4_levels) && g_h4_levels[h4_idx].valid)
     {
      if(MtfIsValid(g_h4_levels[h4_idx].active_l_swing))
         BufSwing[idx] = MtfSafeExp(g_h4_levels[h4_idx].active_l_swing);
      if(MtfIsValid(g_h4_levels[h4_idx].sma55))
         BufSma[idx] = MtfSafeExp(g_h4_levels[h4_idx].sma55);
     }

   if(InpShowHarRvBox && h1_idx >= 0 && h1_idx < ArraySize(g_h1_rates))
     {
      double scale_atr = (h1_idx < ArraySize(g_h1_atr14) && MtfIsValid(g_h1_atr14[h1_idx]))
                         ? g_h1_atr14[h1_idx]
                         : ((h1_idx < ArraySize(g_h1_atr20)) ? g_h1_atr20[h1_idx] : EMPTY_VALUE);
      SSafeRangeBox box;
      CalcSafeRangeBox(g_h1_rates[h1_idx].close, scale_atr, InpHarRvQMult, EMPTY_VALUE, box);
      if(box.valid)
        {
         BufHarUpper[idx] = box.upper_price;
         BufHarLower[idx] = box.lower_price;
        }
     }

   if(st.phase == TRAIL_WATCHING_CONFIRM || st.phase == TRAIL_TRAILING)
     {
      if(MtfIsValid(st.confirm_level))
         BufConfirm[idx] = MtfSafeExp(st.confirm_level);
     }

   if(st.phase == TRAIL_TRAILING && MtfIsValid(st.l_ent))
     {
      double px_ent = MtfSafeExp(st.l_ent);
      if(st.is_unpinned)
         BufTrailUnpinned[idx] = px_ent;
      else
         BufTrailPinned[idx] = px_ent;
     }
  }

void MaybeStartCandidateFrom4H(CTrailRetraceMachine &machine,
                               const int h4_idx,
                               const datetime watch_start_time)
  {
   if(h4_idx < 0 || h4_idx >= ArraySize(g_h4_levels))
      return;
   SReversalLevels4H lv = g_h4_levels[h4_idx];
   if(!lv.valid || lv.cand_dir == 0 || !MtfIsValid(lv.active_l_swing) || !MtfIsValid(lv.atr20))
      return;

   if(InpRequire4HSaAlign)
     {
      double sa4 = (h4_idx < ArraySize(g_h4_sa_score)) ? g_h4_sa_score[h4_idx] : EMPTY_VALUE;
      if(!MtfIsValid(sa4) || ((double)lv.cand_dir * sa4 <= 0.0))
         return;
     }

   ENUM_TRAIL_PHASE ph = machine.Phase();
   if(ph == TRAIL_TRAILING)
      return;

   machine.StartCandidate(lv.cand_dir, lv.time, watch_start_time, lv.active_l_swing, lv.atr20);
  }

void ScoreLatestTouch(const datetime touch_time, const STrailRetraceState &st)
  {
   g_last_touch_score = EMPTY_VALUE;
   if(!g_last_touch_micro.valid || st.phase != TRAIL_TOUCHED)
      return;
   int h4_idx = FindLastClosedBarIndex(g_h4_rates, PERIOD_H4, touch_time);
   int h1_idx = FindLastClosedBarIndex(g_h1_rates, PERIOD_H1, touch_time);
   if(h4_idx < 0 || h4_idx >= ArraySize(g_h4_levels))
      return;
   double h4_sa = (h4_idx < ArraySize(g_h4_sa_score)) ? g_h4_sa_score[h4_idx] : EMPTY_VALUE;
   double h1_vz = (h1_idx >= 0 && h1_idx < ArraySize(g_h1_vol_z)) ? g_h1_vol_z[h1_idx] : EMPTY_VALUE;
   g_last_touch_score = Compute1MHoldProb(g_model_1m, g_last_touch_micro, st.dir,
                                          h4_sa, g_h4_pyr, g_h4_levels[h4_idx], h4_idx, h1_vz);
  }

void StepCs14PositionOnClosedM1Bar(const MqlRates &closed_bar,
                                      const int h4_idx,
                                      const int h1_idx,
                                      const int d1_idx,
                                      const ENUM_TRAIL_PHASE before_ph,
                                      const ENUM_TRAIL_PHASE after_ph,
                                      const STrailRetraceState &cur_st,
                                      CParentTidePosition &pos,
                                      datetime &last_exit_h4_time)
  {
   if(!pos.IsOpen() && !(before_ph == TRAIL_TRAILING && after_ph == TRAIL_TOUCHED))
      return;

   SDailyCoreState d1_st;
   ResetDailyCoreState(d1_st);
   if(d1_idx >= 0 && d1_idx < ArraySize(g_d1_core))
      d1_st = g_d1_core[d1_idx];

   SIdealInfoScores isc;
   ResetIdealInfoScores(isc);
   double x32[];
   if(BuildIdealInfo32fVector(g_d1_pyr, d1_st, d1_idx, g_h4_pyr, g_h4_atr20, g_h4_cache, h4_idx,
                              g_h1_pyr_ext, g_h1_vol_z, g_h1_cliff_den, g_h1_cliff_max, h1_idx, x32))
     {
      g_ideal_scorer.Score(x32, isc);
     }

   if(pos.IsOpen())
     {
      double curv_4h_prev = (h4_idx >= 0) ? g_h4_pyr.GetContinuum(h4_idx, BB_CH_CURV_MID) : EMPTY_VALUE;
      double k_i4         = CalcCs14TrailK(isc.z_i4_rev, isc.z_i4_exhaust);
      bool   tide_prev    = IsWith1DParentTide(d1_st.slp_cont_1d, pos.Dir());

      double cs14_ex_px = EMPTY_VALUE;
      ENUM_CS14_EXIT_REASON cs14_ex_rsn = CS14_EXIT_NONE;
      bool exited_1m = pos.StepClosedM1Bar(closed_bar, k_i4, curv_4h_prev, tide_prev, cs14_ex_px, cs14_ex_rsn);
      if(!exited_1m && h4_idx >= 0 && h4_idx < ArraySize(g_h4_rates) && g_h4_rates[h4_idx].time != last_exit_h4_time)
        {
         last_exit_h4_time = g_h4_rates[h4_idx].time;
         datetime h4_close_t = (datetime)((long)g_h4_rates[h4_idx].time + PeriodSeconds(PERIOD_H4));
         double   pc4        = g_h4_pyr.GetContinuum(h4_idx, BB_CH_POS);
         double   sc4        = g_h4_pyr.GetContinuum(h4_idx, BB_CH_SLOPE_MID);
         pos.OnClosed4HBar(h4_close_t, closed_bar.close, pc4, sc4, tide_prev, cs14_ex_px, cs14_ex_rsn);
        }
     }

   if(before_ph == TRAIL_TRAILING && after_ph == TRAIL_TOUCHED && !pos.IsOpen())
     {
      double score_4h   = (h4_idx >= 0 && h4_idx < ArraySize(g_h4_sa_score)) ? g_h4_sa_score[h4_idx] : EMPTY_VALUE;
      double h1_vz      = (h1_idx >= 0 && h1_idx < ArraySize(g_h1_vol_z)) ? g_h1_vol_z[h1_idx] : EMPTY_VALUE;
      bool   brake      = IsKnifeBrakeActive(h1_vz, InpKnifeBrakeVolZ);
      bool   sa_aligned = (cur_st.dir != 0 && MtfIsValid(score_4h) && ((double)cur_st.dir * score_4h > 0.0));
      double cliff_den  = (h1_idx >= 0 && h1_idx < ArraySize(g_h1_cliff_den)) ? g_h1_cliff_den[h1_idx] : EMPTY_VALUE;
      double opp_lg     = (h1_idx >= 0 && h1_idx < ArraySize(g_h1_opp_lg))    ? g_h1_opp_lg[h1_idx]    : EMPTY_VALUE;
      double opp_sh     = (h1_idx >= 0 && h1_idx < ArraySize(g_h1_opp_sh))    ? g_h1_opp_sh[h1_idx]    : EMPTY_VALUE;
      double pos_c1h    = (h1_idx >= 0) ? g_h1_pyr_ext.GetContinuum(h1_idx, BB_CH_POS)       : EMPTY_VALUE;
      double slp_c1h    = (h1_idx >= 0) ? g_h1_pyr_ext.GetContinuum(h1_idx, BB_CH_SLOPE_MID) : EMPTY_VALUE;
      bool   cs14_veto  = EvalCs14EntryVeto(pos_c1h, slp_c1h, cliff_den, opp_lg, opp_sh, cur_st.dir);
      double cs14_r3_w  = CalcCs14R3Weight(isc.z_i3_hold, isc.z_i4_rev, isc.z_i5_eff);

      if(sa_aligned && !brake && !cs14_veto)
        {
         if(pos.Open(cur_st.dir, (datetime)((long)closed_bar.time + 60L),
                     cur_st.px_fill, cur_st.l_rev, cur_st.atr_4h, cs14_r3_w))
           {
            if(h4_idx >= 0 && h4_idx < ArraySize(g_h4_rates))
               last_exit_h4_time = g_h4_rates[h4_idx].time;
           }
        }
     }
  }

void RunBackgroundM1TrailSync(const datetime latest_time, STrailRetraceState &out_state)
  {
   ResetTrailRetraceState(out_state);
   g_cs14_pos.Configure(InpCs14Profile, InpCs14LSwingBufAtr, InpCs14CurvRollK);
   g_cs14_pos.ResetOpen();
   g_last_cs14_exit_h4_time = 0;

   int m1_avail = Bars(_Symbol, PERIOD_M1);
   if(m1_avail <= 1)
      return;
   MqlRates m1_rates[];
   int n1 = CopyRatesChronological(_Symbol, PERIOD_M1, 0, MathMin(4320, m1_avail), m1_rates);
   if(n1 <= 1)
      return;

   CTrailRetraceMachine tmp;
   tmp.Configure(InpDeltaConfAtr, InpDTrailAtr,
                 InpConfirmWindowHours * 60, InpRetraceWindowHours * 60);

   int prev_h4 = -1;
   for(int i = 0; i < n1 - 1; i++)
     {
      if(m1_rates[i].time > latest_time)
         break;
      int h4_idx = FindLastClosedBarIndex(g_h4_rates, PERIOD_H4, m1_rates[i].time);
      int h1_idx = FindLastClosedBarIndex(g_h1_rates, PERIOD_H1, m1_rates[i].time);
      int d1_idx = FindLastClosedBarIndex(g_d1_rates, PERIOD_D1, m1_rates[i].time);
      if(h4_idx != prev_h4)
        {
         MaybeStartCandidateFrom4H(tmp, h4_idx, m1_rates[i].time);
         prev_h4 = h4_idx;
        }
      ENUM_TRAIL_PHASE before_ph = tmp.Phase();
      ENUM_TRAIL_PHASE after_ph  = tmp.StepClosedM1Bar(m1_rates[i]);
      STrailRetraceState cur_st  = tmp.GetState();
      if(before_ph == TRAIL_TRAILING && after_ph == TRAIL_TOUCHED)
        {
         g_last_touch_state = cur_st;
         ComputeMicro1mFeatures(m1_rates, i, g_last_touch_state, g_last_touch_micro);
         ScoreLatestTouch(m1_rates[i].time, g_last_touch_state);
        }
      StepCs14PositionOnClosedM1Bar(m1_rates[i], h4_idx, h1_idx, d1_idx, before_ph, after_ph, cur_st,
                                    g_cs14_pos, g_last_cs14_exit_h4_time);
     }
   out_state = tmp.PeekFormingM1Bar(m1_rates[n1 - 1]);
  }

string _DirBadge(const int pos)
  {
   if(pos > 0) return "L";
   if(pos < 0) return "S";
   return "-";
  }

void UpdateHud(const datetime cur_time,
               const double cur_close,
               const int h4_idx,
               const int h1_idx,
               const int d1_idx,
               const STrailRetraceState &st)
  {
   if(!InpShowHud)
      return;

   int n_models = (g_model_4h.IsLoaded() ? 1 : 0) + (g_model_1h.IsLoaded() ? 1 : 0) + (g_model_1m.IsLoaded() ? 1 : 0);
   string mdl_tag = StringFormat("Mdl:%d/3 Ideal:%d/4", n_models, g_ideal_scorer.LoadedCount());

   datetime utc_now = MtfBrokerToUtc(cur_time, InpBrokerUtcOffsetHours);
   string line0 = StringFormat("%s / %s | UTC %s | %s",
                               MtfFormatSymbolLabel(_Symbol),
                               MtfTimeframeToString((ENUM_TIMEFRAMES)_Period),
                               MtfFormatUtcIso(utc_now),
                               mdl_tag);
   SetHudLine(0, line0, clrWhite);

   double h4_sa = (h4_idx >= 0 && h4_idx < ArraySize(g_h4_sa_score)) ? g_h4_sa_score[h4_idx] : EMPTY_VALUE;
   string line1 = "4H SA: syncing...";
   color  clr1  = clrSilver;
   if(h4_idx >= 0 && h4_idx < ArraySize(g_h4_levels) && g_h4_levels[h4_idx].valid)
     {
      SReversalLevels4H lv = g_h4_levels[h4_idx];
      double lc_now = MtfSafeLog(cur_close);
      double dist_atr = (MtfIsValid(lc_now) && MtfIsValid(lv.active_l_swing) && MtfIsValid(lv.atr20))
                        ? (lc_now - lv.active_l_swing) / MathMax(lv.atr20, MTF_EPS)
                        : EMPTY_VALUE;
      string dir_str = (lv.cand_dir > 0) ? "LONG_SW" : (lv.cand_dir < 0 ? "SHORT_SW" : "FLAT");
      string dist_s  = MtfIsValid(dist_atr) ? StringFormat("%+.2f", dist_atr) : "n/a";
      string sa_s    = MtfIsValid(h4_sa) ? StringFormat("%+.4f", h4_sa) : "n/a";
      string sa_tag  = "NEUT";
      if(lv.cand_dir != 0 && MtfIsValid(h4_sa))
         sa_tag = ((double)lv.cand_dir * h4_sa > 0.0) ? "SA_ALIGNED" : "SA_OPPOSED";
      line1 = StringFormat("4H N55 %s | FS5=%s [%s] | dist %s ATR",
                           dir_str, sa_s, sa_tag, dist_s);
      if(sa_tag == "SA_OPPOSED")
         clr1 = clrDarkOrange;
      else
         clr1 = (lv.cand_dir > 0) ? clrLimeGreen : (lv.cand_dir < 0 ? clrTomato : clrSilver);
     }
   SetHudLine(1, line1, clr1);

   double h1_blend = Compute1HBlendScore(g_model_1h, g_h1_pyr, g_h1_d_drop55, g_h1_atr20, g_h1_vol_z, h1_idx, h4_sa);
   string line2 = "1H VolZ: syncing...";
   color  clr2  = clrSilver;
   if(h1_idx >= 0 && h1_idx < ArraySize(g_h1_vol_z) && MtfIsValid(g_h1_vol_z[h1_idx]))
     {
      double vz = g_h1_vol_z[h1_idx];
      bool brake = IsKnifeBrakeActive(vz, InpKnifeBrakeVolZ);
      string badge = brake ? StringFormat("BRAKE >%+.2f", InpKnifeBrakeVolZ) : "OK";
      string bl_s  = MtfIsValid(h1_blend) ? StringFormat("%+.2f", h1_blend) : "n/a";
      line2 = StringFormat("1H vol_z=%+.2f [%s] | Blend=%s | HAR x%.2f", vz, badge, bl_s, InpHarRvQMult);
      clr2  = brake ? clrTomato : clrLimeGreen;
     }
   SetHudLine(2, line2, clr2);

   SDailyCoreState d1s;
   ResetDailyCoreState(d1s);
   if(d1_idx >= 0 && d1_idx < ArraySize(g_d1_core))
      d1s = g_d1_core[d1_idx];

   SIdealInfoScores isc;
   ResetIdealInfoScores(isc);
   double x32[];
   if(BuildIdealInfo32fVector(g_d1_pyr, d1s, d1_idx, g_h4_pyr, g_h4_atr20, g_h4_cache, h4_idx,
                              g_h1_pyr_ext, g_h1_vol_z, g_h1_cliff_den, g_h1_cliff_max, h1_idx, x32))
     {
      g_ideal_scorer.Score(x32, isc);
     }

   int row = 3;
   if(InpShow1DContextHud)
     {
      string line_d1 = "1D Core(CS14): warming...";
      color  clr_d1  = clrSilver;
      if(d1s.valid)
        {
         int    r3_d = g_cs14_pos.IsOpen() ? g_cs14_pos.Dir() : 0;
         double r3_w = g_cs14_pos.IsOpen() ? g_cs14_pos.Weight() : 0.0;
         double cs14_tgt = CalcCs14TargetExposure(d1s, isc.z_i4_haz, isc.z_i5_eff, r3_d, r3_w);
         line_d1 = StringFormat("1D Core(CS14): A3=%s E3=%s | MCZ=%+.2f w_HAR=%.2f | Exp=%+.2f",
                                _DirBadge(d1s.pos_a3),
                                _DirBadge(d1s.pos_e3),
                                d1s.sf_macro_chop_z,
                                d1s.w_har_1d,
                                cs14_tgt);
         clr_d1 = (cs14_tgt > 0.0) ? clrLimeGreen : ((cs14_tgt < 0.0) ? clrTomato : clrSilver);
        }
      SetHudLine(row, line_d1, clr_d1);
      row++;
     }

   if(InpShowCs14Hud)
     {
      int    ref_dir   = g_cs14_pos.IsOpen() ? g_cs14_pos.Dir() : st.dir;
      bool   with_tide = IsWith1DParentTide(d1s.slp_cont_1d, ref_dir);
      double cliff_den = (h1_idx >= 0 && h1_idx < ArraySize(g_h1_cliff_den)) ? g_h1_cliff_den[h1_idx] : EMPTY_VALUE;
      double opp_lg    = (h1_idx >= 0 && h1_idx < ArraySize(g_h1_opp_lg))    ? g_h1_opp_lg[h1_idx]    : EMPTY_VALUE;
      double opp_sh    = (h1_idx >= 0 && h1_idx < ArraySize(g_h1_opp_sh))    ? g_h1_opp_sh[h1_idx]    : EMPTY_VALUE;
      double opp_v     = (ref_dir == 1) ? opp_lg : ((ref_dir == -1) ? opp_sh : EMPTY_VALUE);
      double pos_c1h   = (h1_idx >= 0) ? g_h1_pyr_ext.GetContinuum(h1_idx, BB_CH_POS)       : EMPTY_VALUE;
      double slp_c1h   = (h1_idx >= 0) ? g_h1_pyr_ext.GetContinuum(h1_idx, BB_CH_SLOPE_MID) : EMPTY_VALUE;
      bool   veto_now  = (ref_dir != 0) ? EvalCs14EntryVeto(pos_c1h, slp_c1h, cliff_den, opp_lg, opp_sh, ref_dir) : false;

      string pos_tag   = g_cs14_pos.IsOpen()
                         ? StringFormat("OPEN(%s)", _DirBadge(g_cs14_pos.Dir()))
                         : "FLAT";
      string tide_tag  = (ref_dir == 0 || !MtfIsValid(d1s.slp_cont_1d)) ? "NEUT" : (with_tide ? "WITH" : "CNTR");
      string line_cs14 = StringFormat("CS14[%s] %s | Tide=%s | Cliff=%s OppW=%s [%s]",
                                      Cs14ProfileToString(InpCs14Profile),
                                      pos_tag,
                                      tide_tag,
                                      MtfIsValid(cliff_den) ? StringFormat("%.2f", cliff_den) : "n/a",
                                      MtfIsValid(opp_v)     ? StringFormat("%.2f", opp_v)     : "n/a",
                                      veto_now ? "VETO" : "OK");
      SetHudLine(row, line_cs14, veto_now ? clrDarkOrange : clrMagenta);
      row++;

      double r3_w    = CalcCs14R3Weight(isc.z_i3_hold, isc.z_i4_rev, isc.z_i5_eff);
      double trail_k = CalcCs14TrailK(isc.z_i4_rev, isc.z_i4_exhaust);
      string line_id = StringFormat("Ideal32f: I3=%+.2f I4h=%+.2f I5=%+.2f | R3w=%.2f | TrailK=%.1f",
                                    isc.z_i3_hold, isc.z_i4_haz, isc.z_i5_eff, r3_w, trail_k);
      SetHudLine(row, line_id, isc.valid ? clrPlum : clrSilver);
      row++;
     }

   string line_tr = StringFormat("Trail: %s", TrailPhaseToString(st.phase));
   color  clr_tr  = clrSilver;
   if(st.phase == TRAIL_WATCHING_CONFIRM)
     {
      line_tr = StringFormat("Trail: CONFIRM (%s dc=%.2f) [%dm]",
                             st.dir > 0 ? "L" : "S", st.delta_conf, st.bars_in_confirm);
      clr_tr = clrDarkOrange;
     }
   else if(st.phase == TRAIL_TRAILING)
     {
      double lift = (MtfIsValid(st.l_ent) && MtfIsValid(st.l_rev) && MtfIsValid(st.atr_4h))
                    ? (double)st.dir * (st.l_ent - st.l_rev) / MathMax(st.atr_4h, MTF_EPS)
                    : 0.0;
      line_tr = StringFormat("Trail: TRAILING (%s %+.2f ATR) [%dm]",
                             st.is_unpinned ? "UNPINNED" : "PINNED", lift, st.bars_in_retrace);
      clr_tr = st.is_unpinned ? clrLimeGreen : clrSilver;
     }
   else if(st.phase == TRAIL_TOUCHED)
     {
      line_tr = StringFormat("Trail: TOUCHED (%s Imp %+.2f ATR | Lift %+.2f)",
                             st.is_unpinned ? "UNPIN" : "PIN",
                             MtfIsValid(st.entry_improv_atr) ? st.entry_improv_atr : 0.0,
                             MtfIsValid(st.trail_lift_atr) ? st.trail_lift_atr : 0.0);
      clr_tr = clrLime;
     }
   SetHudLine(row, line_tr, clr_tr);
   row++;

   if(g_last_touch_state.phase == TRAIL_TOUCHED)
     {
      string imp_s = MtfIsValid(g_last_touch_micro.pre_fill_impulse)
                     ? StringFormat("%.2f", g_last_touch_micro.pre_fill_impulse) : "n/a";
      string sc_s  = MtfIsValid(g_last_touch_score)
                     ? StringFormat(" | p19f=%.3f", g_last_touch_score) : "";
      string line_lt = StringFormat("LastTouch: imp=%s ATR | pb=%dm%s",
                                    imp_s, g_last_touch_state.pullback_mins, sc_s);
      SetHudLine(row, line_lt, clrAqua);
      row++;
     }

   for(int extra = row; extra <= 9; extra++)
      ObjectDelete(0, MTFSA_OVL_PREFIX + StringFormat("HUD_%02d", extra));
  }

//+------------------------------------------------------------------+
int OnInit()
  {
   SetIndexBuffer(0, BufSwing, INDICATOR_DATA);
   SetIndexBuffer(1, BufSma, INDICATOR_DATA);
   SetIndexBuffer(2, BufConfirm, INDICATOR_DATA);
   SetIndexBuffer(3, BufTrailPinned, INDICATOR_DATA);
   SetIndexBuffer(4, BufTrailUnpinned, INDICATOR_DATA);
   SetIndexBuffer(5, BufHarUpper, INDICATOR_DATA);
   SetIndexBuffer(6, BufHarLower, INDICATOR_DATA);
   SetIndexBuffer(7, BufConfirmMark, INDICATOR_DATA);
   SetIndexBuffer(8, BufTouchMark, INDICATOR_DATA);
   SetIndexBuffer(9, BufCs14Stop, INDICATOR_DATA);
   SetIndexBuffer(10, BufCs14LSwing, INDICATOR_DATA);

   for(int p = 0; p < 11; p++)
      PlotIndexSetDouble(p, PLOT_EMPTY_VALUE, EMPTY_VALUE);

   PlotIndexSetInteger(7, PLOT_ARROW, 159);
   PlotIndexSetInteger(8, PLOT_ARROW, 233);

   ArraySetAsSeries(BufSwing, false);
   ArraySetAsSeries(BufSma, false);
   ArraySetAsSeries(BufConfirm, false);
   ArraySetAsSeries(BufTrailPinned, false);
   ArraySetAsSeries(BufTrailUnpinned, false);
   ArraySetAsSeries(BufHarUpper, false);
   ArraySetAsSeries(BufHarLower, false);
   ArraySetAsSeries(BufConfirmMark, false);
   ArraySetAsSeries(BufTouchMark, false);
   ArraySetAsSeries(BufCs14Stop, false);
   ArraySetAsSeries(BufCs14LSwing, false);

   g_machine.Configure(InpDeltaConfAtr, InpDTrailAtr,
                       InpConfirmWindowHours * 60, InpRetraceWindowHours * 60);
   g_cs14_pos.Configure(InpCs14Profile, InpCs14LSwingBufAtr, InpCs14CurvRollK);
   g_cs14_pos.ResetOpen();
   g_cs14_pos_snapshot.CopyFrom(g_cs14_pos);
   g_last_cs14_exit_h4_time     = 0;
   g_snapshot_cs14_exit_h4_time = 0;
   ResetTrailRetraceState(g_confirmed_snapshot);
   ResetTrailRetraceState(g_last_touch_state);
   ResetMicro1mFeatures(g_last_touch_micro);

   g_model_4h.LoadFromFile(InpWeights4HFile);
   g_model_1h.LoadFromFile(InpWeights1HFile);
   g_model_1m.LoadFromFile(InpWeights1MFile);
   g_ideal_scorer.LoadAll(InpWeightsI3HoldFile, InpWeightsI4RevFile, InpWeightsI4ExhFile, InpWeightsI5EffFile);

   IndicatorSetString(INDICATOR_SHORTNAME,
                      StringFormat("MTF_SA_Overlay(%s, %s)", _Symbol, Cs14ProfileToString(InpCs14Profile)));
   return INIT_SUCCEEDED;
  }

void OnDeinit(const int reason)
  {
   ClearHudObjects();
  }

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
   if(rates_total < 2)
      return 0;

   ArraySetAsSeries(time, false);
   ArraySetAsSeries(open, false);
   ArraySetAsSeries(high, false);
   ArraySetAsSeries(low, false);
   ArraySetAsSeries(close, false);

   int window_bars = (InpMaxBarsToProcess > 0) ? MathMin(rates_total, InpMaxBarsToProcess) : rates_total;
   int calc_start  = rates_total - window_bars;

   datetime prev_h4_ts = g_last_h4_bar_time;
   datetime prev_h1_ts = g_last_h1_bar_time;
   datetime prev_d1_ts = g_last_d1_bar_time;
   RefreshHtfCaches(time[calc_start], time[rates_total - 1]);

   bool full_rebuild = (prev_calculated == 0 || prev_calculated > rates_total ||
                        g_last_h4_bar_time != prev_h4_ts ||
                        g_last_h1_bar_time != prev_h1_ts ||
                        g_last_d1_bar_time != prev_d1_ts);

   if(_Period == PERIOD_M1)
     {
      if(full_rebuild)
        {
         for(int i = 0; i < rates_total; i++)
           {
            BufSwing[i]         = EMPTY_VALUE;
            BufSma[i]           = EMPTY_VALUE;
            BufConfirm[i]       = EMPTY_VALUE;
            BufTrailPinned[i]   = EMPTY_VALUE;
            BufTrailUnpinned[i] = EMPTY_VALUE;
            BufHarUpper[i]      = EMPTY_VALUE;
            BufHarLower[i]      = EMPTY_VALUE;
            BufConfirmMark[i]   = EMPTY_VALUE;
            BufTouchMark[i]     = EMPTY_VALUE;
            BufCs14Stop[i]      = EMPTY_VALUE;
            BufCs14LSwing[i]    = EMPTY_VALUE;
           }

         g_machine.Reset();
         g_cs14_pos.Configure(InpCs14Profile, InpCs14LSwingBufAtr, InpCs14CurvRollK);
         g_cs14_pos.ResetOpen();
         g_cs14_pos_snapshot.CopyFrom(g_cs14_pos);
         g_snapshot_h4_idx            = -1;
         g_last_confirmed_m1_time     = 0;
         g_last_cs14_exit_h4_time     = 0;
         g_snapshot_cs14_exit_h4_time = 0;
         g_last_touch_score           = EMPTY_VALUE;
         ResetTrailRetraceState(g_last_touch_state);
         ResetMicro1mFeatures(g_last_touch_micro);

         MqlRates m1_buf[];
         ArrayResize(m1_buf, rates_total);
         ArraySetAsSeries(m1_buf, false);
         for(int i = 0; i < rates_total; i++)
           {
            m1_buf[i].time  = time[i];
            m1_buf[i].open  = open[i];
            m1_buf[i].high  = high[i];
            m1_buf[i].low   = low[i];
            m1_buf[i].close = close[i];
           }

         int prev_h4 = -1;
         for(int i = calc_start; i <= rates_total - 2; i++)
           {
            int h4_idx = FindLastClosedBarIndex(g_h4_rates, PERIOD_H4, time[i]);
            int h1_idx = FindLastClosedBarIndex(g_h1_rates, PERIOD_H1, time[i]);
            int d1_idx = FindLastClosedBarIndex(g_d1_rates, PERIOD_D1, time[i]);

            if(h4_idx != prev_h4)
              {
               MaybeStartCandidateFrom4H(g_machine, h4_idx, time[i]);
               prev_h4 = h4_idx;
              }

            ENUM_TRAIL_PHASE before_ph = g_machine.Phase();
            ENUM_TRAIL_PHASE after_ph  = g_machine.StepClosedM1Bar(m1_buf[i]);
            STrailRetraceState cur_st  = g_machine.GetState();

            if(before_ph == TRAIL_WATCHING_CONFIRM && after_ph == TRAIL_TRAILING)
               BufConfirmMark[i] = MtfSafeExp(cur_st.confirm_level);
            if(before_ph == TRAIL_TRAILING && after_ph == TRAIL_TOUCHED)
              {
               BufTouchMark[i]    = MtfSafeExp(cur_st.l_touch);
               g_last_touch_state = cur_st;
               ComputeMicro1mFeatures(m1_buf, i, cur_st, g_last_touch_micro);
               ScoreLatestTouch(time[i], cur_st);
              }
            StepCs14PositionOnClosedM1Bar(m1_buf[i], h4_idx, h1_idx, d1_idx, before_ph, after_ph, cur_st,
                                          g_cs14_pos, g_last_cs14_exit_h4_time);
            WriteBarContextBuffers(i, h4_idx, h1_idx, cur_st,
                                   g_cs14_pos.CurrentStopPrice(), g_cs14_pos.LSwingStopPrice());
           }

         g_confirmed_snapshot         = g_machine.GetState();
         g_cs14_pos_snapshot.CopyFrom(g_cs14_pos);
         g_snapshot_h4_idx            = prev_h4;
         g_snapshot_cs14_exit_h4_time = g_last_cs14_exit_h4_time;
         g_last_confirmed_m1_time     = time[rates_total - 2];
        }
      else
        {
         int start_new = MathMax(calc_start, prev_calculated - 1);
         if(time[rates_total - 2] > g_last_confirmed_m1_time)
           {
            g_machine.SetState(g_confirmed_snapshot);
            g_cs14_pos.CopyFrom(g_cs14_pos_snapshot);
            int prev_h4 = g_snapshot_h4_idx;
            g_last_cs14_exit_h4_time = g_snapshot_cs14_exit_h4_time;
            for(int i = start_new; i <= rates_total - 2; i++)
              {
               if(time[i] <= g_last_confirmed_m1_time)
                  continue;
               int h4_idx = FindLastClosedBarIndex(g_h4_rates, PERIOD_H4, time[i]);
               int h1_idx = FindLastClosedBarIndex(g_h1_rates, PERIOD_H1, time[i]);
               int d1_idx = FindLastClosedBarIndex(g_d1_rates, PERIOD_D1, time[i]);

               if(h4_idx != prev_h4)
                 {
                  MaybeStartCandidateFrom4H(g_machine, h4_idx, time[i]);
                  prev_h4 = h4_idx;
                 }

               MqlRates bar_i;
               bar_i.time  = time[i];
               bar_i.open  = open[i];
               bar_i.high  = high[i];
               bar_i.low   = low[i];
               bar_i.close = close[i];

               ENUM_TRAIL_PHASE before_ph = g_machine.Phase();
               ENUM_TRAIL_PHASE after_ph  = g_machine.StepClosedM1Bar(bar_i);
               STrailRetraceState cur_st  = g_machine.GetState();

               BufConfirmMark[i] = EMPTY_VALUE;
               BufTouchMark[i]   = EMPTY_VALUE;
               if(before_ph == TRAIL_WATCHING_CONFIRM && after_ph == TRAIL_TRAILING)
                  BufConfirmMark[i] = MtfSafeExp(cur_st.confirm_level);
               if(before_ph == TRAIL_TRAILING && after_ph == TRAIL_TOUCHED)
                 {
                  BufTouchMark[i]    = MtfSafeExp(cur_st.l_touch);
                  g_last_touch_state = cur_st;
                  int m1_avail = Bars(_Symbol, PERIOD_M1);
                  MqlRates tail_m1[];
                  int copied_tail = CopyRatesChronological(_Symbol, PERIOD_M1, 1, MathMin(250, MathMax(1, m1_avail - 1)), tail_m1);
                  if(copied_tail >= 100)
                    {
                     ComputeMicro1mFeatures(tail_m1, copied_tail - 1, cur_st, g_last_touch_micro);
                     ScoreLatestTouch(time[i], cur_st);
                    }
                 }
               StepCs14PositionOnClosedM1Bar(bar_i, h4_idx, h1_idx, d1_idx, before_ph, after_ph, cur_st,
                                             g_cs14_pos, g_last_cs14_exit_h4_time);
               WriteBarContextBuffers(i, h4_idx, h1_idx, cur_st,
                                      g_cs14_pos.CurrentStopPrice(), g_cs14_pos.LSwingStopPrice());
              }
            g_confirmed_snapshot         = g_machine.GetState();
            g_cs14_pos_snapshot.CopyFrom(g_cs14_pos);
            g_snapshot_h4_idx            = prev_h4;
            g_snapshot_cs14_exit_h4_time = g_last_cs14_exit_h4_time;
            g_last_confirmed_m1_time     = time[rates_total - 2];
           }
        }

      int last = rates_total - 1;
      int h4_last = FindLastClosedBarIndex(g_h4_rates, PERIOD_H4, time[last]);
      int h1_last = FindLastClosedBarIndex(g_h1_rates, PERIOD_H1, time[last]);
      int d1_last = FindLastClosedBarIndex(g_d1_rates, PERIOD_D1, time[last]);
      MqlRates forming_bar;
      forming_bar.time  = time[last];
      forming_bar.open  = open[last];
      forming_bar.high  = high[last];
      forming_bar.low   = low[last];
      forming_bar.close = close[last];
      STrailRetraceState peek_st = g_machine.PeekFormingM1Bar(forming_bar);

      WriteBarContextBuffers(last, h4_last, h1_last, peek_st,
                             g_cs14_pos.CurrentStopPrice(), g_cs14_pos.LSwingStopPrice());
      BufConfirmMark[last] = EMPTY_VALUE;
      BufTouchMark[last]   = EMPTY_VALUE;
      UpdateHud(time[last], close[last], h4_last, h1_last, d1_last, peek_st);
     }
   else
     {
      int start_idx = full_rebuild ? 0 : MathMax(calc_start, prev_calculated - 1);
      if(full_rebuild)
        {
         for(int i = 0; i < rates_total; i++)
           {
            BufSwing[i]         = EMPTY_VALUE;
            BufSma[i]           = EMPTY_VALUE;
            BufConfirm[i]       = EMPTY_VALUE;
            BufTrailPinned[i]   = EMPTY_VALUE;
            BufTrailUnpinned[i] = EMPTY_VALUE;
            BufHarUpper[i]      = EMPTY_VALUE;
            BufHarLower[i]      = EMPTY_VALUE;
            BufConfirmMark[i]   = EMPTY_VALUE;
            BufTouchMark[i]     = EMPTY_VALUE;
            BufCs14Stop[i]      = EMPTY_VALUE;
            BufCs14LSwing[i]    = EMPTY_VALUE;
           }
         start_idx = calc_start;
        }

      STrailRetraceState empty_st;
      ResetTrailRetraceState(empty_st);
      for(int i = start_idx; i < rates_total; i++)
        {
         int h4_idx = FindLastClosedBarIndex(g_h4_rates, PERIOD_H4, time[i]);
         int h1_idx = FindLastClosedBarIndex(g_h1_rates, PERIOD_H1, time[i]);
         WriteBarContextBuffers(i, h4_idx, h1_idx, empty_st);
        }

      int last    = rates_total - 1;
      int h4_last = FindLastClosedBarIndex(g_h4_rates, PERIOD_H4, time[last]);
      int h1_last = FindLastClosedBarIndex(g_h1_rates, PERIOD_H1, time[last]);
      int d1_last = FindLastClosedBarIndex(g_d1_rates, PERIOD_D1, time[last]);
      STrailRetraceState m1_live_st;
      RunBackgroundM1TrailSync(time[last], m1_live_st);
      WriteBarContextBuffers(last, h4_last, h1_last, m1_live_st,
                             g_cs14_pos.CurrentStopPrice(), g_cs14_pos.LSwingStopPrice());
      UpdateHud(time[last], close[last], h4_last, h1_last, d1_last, m1_live_st);
     }

   return rates_total;
  }
//+------------------------------------------------------------------+
