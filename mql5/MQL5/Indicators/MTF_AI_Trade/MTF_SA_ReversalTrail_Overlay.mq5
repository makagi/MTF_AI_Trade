//+------------------------------------------------------------------+
//|                                 MTF_SA_ReversalTrail_Overlay.mq5 |
//|     Main Chart Overlay: 4H N55 L_swing/L_sma + Dynamic Trail     |
//|     + 1H HAR-RV Safe Box + HUD (BTCUSD / BTCUSDs, M1/H1/H4)      |
//+------------------------------------------------------------------+
#property copyright "MTF_AI_Trade"
#property version   "1.00"
#property description "4H N55 L_swing(実線)/L_sma(破線)と確認抜け(dc ATR)・非張り付き動的トレール線(緑=離陸/灰=張付)を表示。"
#property description "1H HAR-RV安全レンジ箱(上下バンド)と右上HUDで4H傾き・L_swing距離・1H h1_vol_zナイフ警戒(>0.5赤)を監視。"
#property description "タッチ発生時は戻り幅改善(ATR)・離陸幅・pre_fill_impulse・押し戻し時間(分)・任意重みスコアを要約表示。"
#property description "厳密因果(確定HTF足のみ参照・非リペイント)・対数空間計算。BTCUSD/BTCUSDs・M1/H1/H4全対応。"
#property indicator_chart_window
#property indicator_buffers 9
#property indicator_plots   9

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

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>
#include <MTF_AI_Trade/Core/CausalSync.mqh>
#include <MTF_AI_Trade/Features/LogAtrAndHarRv.mqh>
#include <MTF_AI_Trade/Features/DropoutAndSwingLevels.mqh>
#include <MTF_AI_Trade/Features/Micro1mTiming.mqh>
#include <MTF_AI_Trade/Execution/TrailRetraceState.mqh>
#include <MTF_AI_Trade/Models/LinearScoreLoader.mqh>

input int    InpBrokerUtcOffsetHours = 0;      // Broker Server Time - UTC (hours)
input double InpDeltaConfAtr         = 0.75;   // Confirmation Distance (4H ATR units)
input double InpDTrailAtr            = 0.50;   // Dynamic Trail Pullback (4H ATR units)
input int    InpConfirmWindowHours   = 24;     // Confirm Scan Window (hours)
input int    InpRetraceWindowHours   = 24;     // Retrace Wait Window (hours)
input double InpKnifeBrakeVolZ       = 0.50;   // 1H vol_z Knife Brake Threshold
input bool   InpShowHarRvBox         = true;   // Show 1H HAR-RV Safe Box
input double InpHarRvQMult           = 3.50;   // Safe Box Conformal ATR Multiplier
input bool   InpShowHud              = true;   // Show Top-Right HUD
input int    InpMaxBarsToProcess     = 15000;  // Max Chart Bars to Process
input string InpWeights4HFile        = "";     // Optional 4H Model Weights (Files/MTF_AI_Trade/)
input string InpWeights1MFile        = "";     // Optional 1M Model Weights (Files/MTF_AI_Trade/)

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

//--- Cached HTF data
MqlRates          g_h4_rates[];
SReversalLevels4H g_h4_levels[];
datetime          g_last_h4_bar_time = 0;

MqlRates          g_h1_rates[];
double            g_h1_vol_z[];
double            g_h1_atr20[];
double            g_h1_atr14[];
datetime          g_last_h1_bar_time = 0;

//--- Confirmed M1 trail state & snapshot for non-repainting updates
CTrailRetraceMachine g_machine;
STrailRetraceState   g_confirmed_snapshot;
datetime             g_last_confirmed_m1_time = 0;
int                  g_snapshot_h4_idx        = -1;

//--- Latest touch summary for HUD
STrailRetraceState   g_last_touch_state;
SMicro1mFeatures     g_last_touch_micro;
double               g_last_touch_score = EMPTY_VALUE;

//--- Optional linear models
CLinearScoreModel    g_model_4h;
CLinearScoreModel    g_model_1m;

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
   datetime h4_start = (datetime)((long)min_start_time - 90L * 14400L);
   int h4_avail = Bars(_Symbol, PERIOD_H4);
   datetime latest_h4 = (h4_avail > 0) ? iTime(_Symbol, PERIOD_H4, 0) : 0;
   if(ArraySize(g_h4_rates) == 0 || latest_h4 != g_last_h4_bar_time)
     {
      MqlRates tmp4[];
      int copied4 = CopyRatesChronologicalRange(_Symbol, PERIOD_H4, h4_start, max_time, tmp4);
      if(copied4 <= 0)
         copied4 = CopyRatesChronological(_Symbol, PERIOD_H4, 0, 600, tmp4);
      if(copied4 > 0)
        {
         ArrayCopy(g_h4_rates, tmp4);
         ArraySetAsSeries(g_h4_rates, false);
         Compute4HLevelsSeries(g_h4_rates, g_h4_levels, 55, 13, 21, 20);
         g_last_h4_bar_time = g_h4_rates[copied4 - 1].time;
        }
     }

   datetime h1_start = (datetime)((long)min_start_time - 900L * 3600L);
   int h1_avail = Bars(_Symbol, PERIOD_H1);
   datetime latest_h1 = (h1_avail > 0) ? iTime(_Symbol, PERIOD_H1, 0) : 0;
   if(ArraySize(g_h1_rates) == 0 || latest_h1 != g_last_h1_bar_time)
     {
      MqlRates tmp1[];
      int copied1 = CopyRatesChronologicalRange(_Symbol, PERIOD_H1, h1_start, max_time, tmp1);
      if(copied1 <= 0)
         copied1 = CopyRatesChronological(_Symbol, PERIOD_H1, 0, 1500, tmp1);
      if(copied1 > 0)
        {
         ArrayCopy(g_h1_rates, tmp1);
         ArraySetAsSeries(g_h1_rates, false);
         ComputeH1VolZSeries(g_h1_rates, g_h1_vol_z, 20, 720, 48, 3.0);
         CalcLogAtrSeries(g_h1_rates, 20, g_h1_atr20);
         double rv1[], rv5[], rv21[], pk5[];
         CalcHarRvSeries(g_h1_rates, rv1, rv5, rv21, pk5, g_h1_atr14);
         g_last_h1_bar_time = g_h1_rates[copied1 - 1].time;
        }
     }
  }

void WriteBarContextBuffers(const int idx,
                            const int h4_idx,
                            const int h1_idx,
                            const STrailRetraceState &st)
  {
   BufSwing[idx]         = EMPTY_VALUE;
   BufSma[idx]           = EMPTY_VALUE;
   BufConfirm[idx]       = EMPTY_VALUE;
   BufTrailPinned[idx]   = EMPTY_VALUE;
   BufTrailUnpinned[idx] = EMPTY_VALUE;
   BufHarUpper[idx]      = EMPTY_VALUE;
   BufHarLower[idx]      = EMPTY_VALUE;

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

   ENUM_TRAIL_PHASE ph = machine.Phase();
   if(ph == TRAIL_TRAILING)
      return;

   machine.StartCandidate(lv.cand_dir, lv.time, watch_start_time, lv.active_l_swing, lv.atr20);
  }

void RunBackgroundM1TrailSync(const datetime latest_time, STrailRetraceState &out_state)
  {
   ResetTrailRetraceState(out_state);
   MqlRates m1_rates[];
   int n1 = CopyRatesChronological(_Symbol, PERIOD_M1, 0, 4320, m1_rates);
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
      if(h4_idx != prev_h4)
        {
         MaybeStartCandidateFrom4H(tmp, h4_idx, m1_rates[i].time);
         prev_h4 = h4_idx;
        }
      ENUM_TRAIL_PHASE before_ph = tmp.Phase();
      ENUM_TRAIL_PHASE after_ph  = tmp.StepClosedM1Bar(m1_rates[i]);
      if(before_ph == TRAIL_TRAILING && after_ph == TRAIL_TOUCHED)
        {
         g_last_touch_state = tmp.GetState();
         ComputeMicro1mFeatures(m1_rates, i, g_last_touch_state, g_last_touch_micro);
        }
     }
   out_state = tmp.PeekFormingM1Bar(m1_rates[n1 - 1]);
  }

void UpdateHud(const datetime cur_time,
               const double cur_close,
               const int h4_idx,
               const int h1_idx,
               const STrailRetraceState &st)
  {
   if(!InpShowHud)
      return;

   datetime utc_now = MtfBrokerToUtc(cur_time, InpBrokerUtcOffsetHours);
   string line0 = StringFormat("%s / %s | UTC %s",
                               MtfFormatSymbolLabel(_Symbol),
                               MtfTimeframeToString((ENUM_TIMEFRAMES)_Period),
                               MtfFormatUtcIso(utc_now));
   SetHudLine(0, line0, clrWhite);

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
      string dist_s  = MtfIsValid(dist_atr) ? StringFormat("%+.2f ATR", dist_atr) : "n/a";
      line1 = StringFormat("4H N55 %s | slope %+.3f | dist %s | %s",
                           dir_str, lv.pers_sma_chg_norm, dist_s, g_model_4h.ModeLabel());
      clr1 = (lv.cand_dir > 0) ? clrLimeGreen : (lv.cand_dir < 0 ? clrTomato : clrSilver);
     }
   SetHudLine(1, line1, clr1);

   string line2 = "1H VolZ: syncing...";
   color  clr2  = clrSilver;
   if(h1_idx >= 0 && h1_idx < ArraySize(g_h1_vol_z) && MtfIsValid(g_h1_vol_z[h1_idx]))
     {
      double vz = g_h1_vol_z[h1_idx];
      bool brake = IsKnifeBrakeActive(vz, InpKnifeBrakeVolZ);
      string badge = brake ? StringFormat("BRAKE > %+.2f", InpKnifeBrakeVolZ) : "OK";
      line2 = StringFormat("1H h1_vol_z=%+.2f [%s] | HAR-RV x%.2f", vz, badge, InpHarRvQMult);
      clr2  = brake ? clrTomato : clrLimeGreen;
     }
   SetHudLine(2, line2, clr2);

   string line3 = StringFormat("Trail: %s", TrailPhaseToString(st.phase));
   color  clr3  = clrSilver;
   if(st.phase == TRAIL_WATCHING_CONFIRM)
     {
      line3 = StringFormat("Trail: CONFIRM (%s dc=%.2f) [%dm]",
                           st.dir > 0 ? "L" : "S", st.delta_conf, st.bars_in_confirm);
      clr3 = clrDarkOrange;
     }
   else if(st.phase == TRAIL_TRAILING)
     {
      double lift = (MtfIsValid(st.l_ent) && MtfIsValid(st.l_rev) && MtfIsValid(st.atr_4h))
                    ? (double)st.dir * (st.l_ent - st.l_rev) / MathMax(st.atr_4h, MTF_EPS)
                    : 0.0;
      line3 = StringFormat("Trail: TRAILING (%s %+.2f ATR) [%dm]",
                           st.is_unpinned ? "UNPINNED" : "PINNED", lift, st.bars_in_retrace);
      clr3 = st.is_unpinned ? clrLimeGreen : clrSilver;
     }
   else if(st.phase == TRAIL_TOUCHED)
     {
      line3 = StringFormat("Trail: TOUCHED (%s Imp %+.2f ATR | Lift %+.2f)",
                           st.is_unpinned ? "UNPIN" : "PIN",
                           MtfIsValid(st.entry_improv_atr) ? st.entry_improv_atr : 0.0,
                           MtfIsValid(st.trail_lift_atr) ? st.trail_lift_atr : 0.0);
      clr3 = clrLime;
     }
   SetHudLine(3, line3, clr3);

   if(g_last_touch_state.phase == TRAIL_TOUCHED)
     {
      string imp_s = MtfIsValid(g_last_touch_micro.pre_fill_impulse)
                     ? StringFormat("%.2f", g_last_touch_micro.pre_fill_impulse) : "n/a";
      string sc_s  = MtfIsValid(g_last_touch_score)
                     ? StringFormat(" | p=%.3f", g_last_touch_score) : "";
      string line4 = StringFormat("LastTouch: imp=%s ATR | pb=%dm%s",
                                  imp_s, g_last_touch_state.pullback_mins, sc_s);
      SetHudLine(4, line4, clrAqua);
     }
   else
     {
      ObjectDelete(0, MTFSA_OVL_PREFIX + "HUD_04");
     }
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

   for(int p = 0; p < 9; p++)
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

   g_machine.Configure(InpDeltaConfAtr, InpDTrailAtr,
                       InpConfirmWindowHours * 60, InpRetraceWindowHours * 60);
   ResetTrailRetraceState(g_confirmed_snapshot);
   ResetTrailRetraceState(g_last_touch_state);
   ResetMicro1mFeatures(g_last_touch_micro);

   g_model_4h.LoadFromFile(InpWeights4HFile);
   g_model_1m.LoadFromFile(InpWeights1MFile);

   IndicatorSetString(INDICATOR_SHORTNAME,
                      StringFormat("MTF_SA_Overlay(%s)", _Symbol));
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
   RefreshHtfCaches(time[calc_start], time[rates_total - 1]);

   bool full_rebuild = (prev_calculated == 0 || prev_calculated > rates_total ||
                        g_last_h4_bar_time != prev_h4_ts || g_last_h1_bar_time != prev_h1_ts);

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
           }

         g_machine.Reset();
         g_snapshot_h4_idx        = -1;
         g_last_confirmed_m1_time = 0;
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

            if(h4_idx != prev_h4)
              {
               MaybeStartCandidateFrom4H(g_machine, h4_idx, time[i]);
               prev_h4 = h4_idx;
              }

            ENUM_TRAIL_PHASE before_ph = g_machine.Phase();
            ENUM_TRAIL_PHASE after_ph  = g_machine.StepClosedM1Bar(m1_buf[i]);
            STrailRetraceState cur_st  = g_machine.GetState();

            WriteBarContextBuffers(i, h4_idx, h1_idx, cur_st);
            if(before_ph == TRAIL_WATCHING_CONFIRM && after_ph == TRAIL_TRAILING)
               BufConfirmMark[i] = MtfSafeExp(cur_st.confirm_level);
            if(before_ph == TRAIL_TRAILING && after_ph == TRAIL_TOUCHED)
              {
               BufTouchMark[i]    = MtfSafeExp(cur_st.l_touch);
               g_last_touch_state = cur_st;
               ComputeMicro1mFeatures(m1_buf, i, cur_st, g_last_touch_micro);
              }
           }

         g_confirmed_snapshot     = g_machine.GetState();
         g_snapshot_h4_idx        = prev_h4;
         g_last_confirmed_m1_time = time[rates_total - 2];
        }
      else
        {
         // Step any newly closed M1 bars since last snapshot
         int start_new = MathMax(calc_start, prev_calculated - 1);
         if(time[rates_total - 2] > g_last_confirmed_m1_time)
           {
            g_machine.SetState(g_confirmed_snapshot);
            int prev_h4 = g_snapshot_h4_idx;
            for(int i = start_new; i <= rates_total - 2; i++)
              {
               if(time[i] <= g_last_confirmed_m1_time)
                  continue;
               int h4_idx = FindLastClosedBarIndex(g_h4_rates, PERIOD_H4, time[i]);
               int h1_idx = FindLastClosedBarIndex(g_h1_rates, PERIOD_H1, time[i]);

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

               WriteBarContextBuffers(i, h4_idx, h1_idx, cur_st);
               BufConfirmMark[i] = EMPTY_VALUE;
               BufTouchMark[i]   = EMPTY_VALUE;
               if(before_ph == TRAIL_WATCHING_CONFIRM && after_ph == TRAIL_TRAILING)
                  BufConfirmMark[i] = MtfSafeExp(cur_st.confirm_level);
               if(before_ph == TRAIL_TRAILING && after_ph == TRAIL_TOUCHED)
                 {
                  BufTouchMark[i]    = MtfSafeExp(cur_st.l_touch);
                  g_last_touch_state = cur_st;
                  MqlRates tail_m1[];
                  int copied_tail = CopyRatesChronological(_Symbol, PERIOD_M1, 1, 250, tail_m1);
                  if(copied_tail >= 100)
                     ComputeMicro1mFeatures(tail_m1, copied_tail - 1, cur_st, g_last_touch_micro);
                 }
              }
            g_confirmed_snapshot     = g_machine.GetState();
            g_snapshot_h4_idx        = prev_h4;
            g_last_confirmed_m1_time = time[rates_total - 2];
           }
        }

      // Live forming bar (rates_total - 1): non-mutating peek
      int last = rates_total - 1;
      int h4_last = FindLastClosedBarIndex(g_h4_rates, PERIOD_H4, time[last]);
      int h1_last = FindLastClosedBarIndex(g_h1_rates, PERIOD_H1, time[last]);
      MqlRates forming_bar;
      forming_bar.time  = time[last];
      forming_bar.open  = open[last];
      forming_bar.high  = high[last];
      forming_bar.low   = low[last];
      forming_bar.close = close[last];
      STrailRetraceState peek_st = g_machine.PeekFormingM1Bar(forming_bar);

      WriteBarContextBuffers(last, h4_last, h1_last, peek_st);
      BufConfirmMark[last] = EMPTY_VALUE;
      BufTouchMark[last]   = EMPTY_VALUE;
      UpdateHud(time[last], close[last], h4_last, h1_last, peek_st);
     }
   else
     {
      // H1 / H4 / arbitrary higher timeframe chart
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
      STrailRetraceState m1_live_st;
      RunBackgroundM1TrailSync(time[last], m1_live_st);
      WriteBarContextBuffers(last, h4_last, h1_last, m1_live_st);
      UpdateHud(time[last], close[last], h4_last, h1_last, m1_live_st);
     }

   return rates_total;
  }
//+------------------------------------------------------------------+
