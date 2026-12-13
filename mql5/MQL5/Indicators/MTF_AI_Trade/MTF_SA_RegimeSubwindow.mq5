//+------------------------------------------------------------------+
//|                                       MTF_SA_RegimeSubwindow.mq5 |
//|   Subwindow: 1H h1_vol_z (+0.5 Knife Brake) + MTF BB Pyramid     |
//|   Continuum Slope + N55 Dropout + 1H Blend SA (VolInter + 4H)    |
//+------------------------------------------------------------------+
#property copyright "MTF_AI_Trade"
#property version   "3.10"
#property description "Phase 4B: 1H実現ボラZ(h1_vol_z: >+0.5赤警戒) + Fib最大17711ピラミッド連続体傾き + CliffDensity + 1D MacroChop/Tide。"
#property description "N55脱落マージン(ATR正規化)・マルチスケール整合ヒストグラム・1H Blend SA(VolInter+4H)オシレーターを表示。"
#property description "サブ窓タイトルに有効スケール到達範囲(valid<=17711 FULL/LOW_DATA)と1H/4H重みロード状態を表示。"
#property description "厳密因果(確定足同期・非リペイント)・O(N)ローリング計算。BTCUSD/BTCUSDs・M1/H1/H4全対応。"
#property indicator_separate_window
#property indicator_buffers 6
#property indicator_plots   5

#property indicator_level1 -0.50
#property indicator_level2  0.00
#property indicator_level3  0.50
#property indicator_levelcolor clrCrimson
#property indicator_levelstyle STYLE_DOT

//--- Plot 1: 1H h1_vol_z
#property indicator_label1  "1H h1_vol_z"
#property indicator_type1   DRAW_LINE
#property indicator_color1  clrGold
#property indicator_style1  STYLE_SOLID
#property indicator_width1  2

//--- Plot 2: MTF BB Continuum Slope
#property indicator_label2  "BB Continuum Slope"
#property indicator_type2   DRAW_LINE
#property indicator_color2  clrDodgerBlue
#property indicator_style2  STYLE_SOLID
#property indicator_width2  2

//--- Plot 3: N55 Dropout Distance (ATR norm)
#property indicator_label3  "N55 Dropout Dist"
#property indicator_type3   DRAW_LINE
#property indicator_color3  clrMediumOrchid
#property indicator_style3  STYLE_DASH
#property indicator_width3  1

//--- Plot 4: Multi-Scale Alignment Histogram (4 colors: Neutral/Bull/Bear/Brake)
#property indicator_label4  "Multi-Scale Alignment"
#property indicator_type4   DRAW_COLOR_HISTOGRAM
#property indicator_color4  clrDimGray,clrLimeGreen,clrTomato,clrOrangeRed
#property indicator_style4  STYLE_SOLID
#property indicator_width4  2

//--- Plot 5: 1H Blend SA Oscillator (VolInter + 4H, clipped [-3, +3])
#property indicator_label5  "1H Blend SA (VolInter+4H)"
#property indicator_type5   DRAW_LINE
#property indicator_color5  clrAqua
#property indicator_style5  STYLE_SOLID
#property indicator_width5  1

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>
#include <MTF_AI_Trade/Core/CausalSync.mqh>
#include <MTF_AI_Trade/Features/LogAtrAndHarRv.mqh>
#include <MTF_AI_Trade/Features/MtfBbField.mqh>
#include <MTF_AI_Trade/Features/DropoutAndSwingLevels.mqh>
#include <MTF_AI_Trade/Features/ScaleFreeContext.mqh>
#include <MTF_AI_Trade/Execution/DailyCoreSignals.mqh>
#include <MTF_AI_Trade/Models/LinearScoreLoader.mqh>
#include <MTF_AI_Trade/Models/FourLayerScorer.mqh>

input int             InpBrokerUtcOffsetHours = 0;                          // Broker Server Time - UTC (hours)
input int             InpVolZMinSamples        = 720;                        // h1_vol_z Min Expanding Samples
input double          InpKnifeBrakeVolZ        = 0.50;                       // Knife Brake Threshold
input ENUM_TIMEFRAMES InpPyramidTF             = PERIOD_H1;                  // Pyramid Context Timeframe
input int             InpMaxFibScale           = 17711;                      // Max Fibonacci Scale (8..17711)
input int             InpPyramidBars           = 26000;                      // Pyramid History Bars
input int             InpMaxBarsToProcess      = 15000;                      // Max Chart Bars to Process
input string          InpWeights4HFile         = "weights_4h_fs5.json";      // 4H FS5 Weights (Files/MTF_AI_Trade/)
input string          InpWeights1HFile         = "weights_1h_volinter.json"; // 1H VolInter Weights (Files/MTF_AI_Trade/)

double BufVolZ[];
double BufContSlope[];
double BufDropDist[];
double BufAlignHist[];
double BufAlignColor[];
double BufBlendSA[];

MqlRates          g_h1_rates[];
double            g_h1_vol_z[];
double            g_h1_atr20[];
double            g_h1_d_drop55[];
double            g_h1_cliff_den[];
double            g_h1_cliff_max[];
double            g_h1_opp_lg[];
double            g_h1_opp_sh[];
CMtfBbFieldEngine g_h1_pyr_model;
datetime          g_last_h1_time = 0;

MqlRates          g_d1_rates[];
SDailyCoreState   g_d1_core[];
datetime          g_last_d1_time = 0;

MqlRates          g_h4_rates[];
SReversalLevels4H g_h4_levels[];
CMtfBbFieldEngine g_h4_pyr;
double            g_h4_sa_score[];
datetime          g_last_h4_time = 0;

MqlRates          g_pyr_rates[];
CMtfBbFieldEngine g_pyr_engine;
double            g_pyr_atr20[];
double            g_pyr_drop55[];
double            g_pyr_dist55[];
datetime          g_last_pyr_time = 0;

CLinearScoreModel g_model_4h;
CLinearScoreModel g_model_1h;

void RefreshSubwindowCaches(const datetime min_start_time, const datetime max_time)
  {
   int h4_avail = Bars(_Symbol, PERIOD_H4);
   datetime latest_h4 = (h4_avail > 0) ? iTime(_Symbol, PERIOD_H4, 0) : 0;
   if(ArraySize(g_h4_rates) == 0 || latest_h4 != g_last_h4_time)
     {
      datetime h4_start = (datetime)((long)min_start_time - 320L * 14400L);
      MqlRates tmp4[];
      int c4 = CopyRatesChronologicalRange(_Symbol, PERIOD_H4, h4_start, max_time, tmp4);
      if(c4 <= 0 && h4_avail > 0)
         c4 = CopyRatesChronological(_Symbol, PERIOD_H4, 0, MathMin(600, h4_avail), tmp4);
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
         g_last_h4_time = g_h4_rates[c4 - 1].time;
        }
     }

   int h1_avail = Bars(_Symbol, PERIOD_H1);
   datetime latest_h1 = (h1_avail > 0) ? iTime(_Symbol, PERIOD_H1, 0) : 0;
   if(ArraySize(g_h1_rates) == 0 || latest_h1 != g_last_h1_time)
     {
      datetime h1_start = (datetime)((long)min_start_time - 2800L * 3600L);
      MqlRates tmp1[];
      int c1 = CopyRatesChronologicalRange(_Symbol, PERIOD_H1, h1_start, max_time, tmp1);
      if(c1 <= 0 && h1_avail > 0)
         c1 = CopyRatesChronological(_Symbol, PERIOD_H1, 0, MathMin(3000, h1_avail), tmp1);
      if(c1 > 0)
        {
         ArrayCopy(g_h1_rates, tmp1);
         ArraySetAsSeries(g_h1_rates, false);
         ComputeH1VolZSeries(g_h1_rates, g_h1_vol_z, 20, InpVolZMinSamples, 48, 3.0);
         CalcLogAtrSeries(g_h1_rates, 20, g_h1_atr20);
         g_h1_pyr_model.Compute(g_h1_rates, 20, 2.0, false, 144);
         double lc1[], tmp_ld1[];
         ArrayResize(lc1, c1);
         for(int j = 0; j < c1; j++)
            lc1[j] = MtfSafeLog(g_h1_rates[j].close);
         ComputeDropoutLevelSeries(lc1, 55, tmp_ld1, g_h1_d_drop55);
         ComputeMultiscaleCliffDensity(lc1, g_h1_atr20, MTF_CLIFF_1H_SCALES, 1.0, g_h1_cliff_den, g_h1_cliff_max);
         ComputeScaleFreeOpposingWall(lc1, g_h1_atr20, g_h1_opp_lg, g_h1_opp_sh);
         g_last_h1_time = g_h1_rates[c1 - 1].time;
        }
     }

   int d1_avail = Bars(_Symbol, PERIOD_D1);
   datetime latest_d1 = (d1_avail > 0) ? iTime(_Symbol, PERIOD_D1, 0) : 0;
   if(ArraySize(g_d1_rates) == 0 || latest_d1 != g_last_d1_time)
     {
      datetime d1_start = (datetime)((long)min_start_time - 360L * 86400L);
      MqlRates tmpd[];
      int cd = CopyRatesChronologicalRange(_Symbol, PERIOD_D1, d1_start, max_time, tmpd);
      if(cd <= 0 && d1_avail > 0)
         cd = CopyRatesChronological(_Symbol, PERIOD_D1, 0, MathMin(500, d1_avail), tmpd);
      if(cd > 0)
        {
         ArrayCopy(g_d1_rates, tmpd);
         ArraySetAsSeries(g_d1_rates, false);
         ComputeDailyCoreSeries(g_d1_rates, g_d1_core);
         g_last_d1_time = g_d1_rates[cd - 1].time;
        }
     }

   int pyr_avail = Bars(_Symbol, InpPyramidTF);
   datetime latest_pyr = (pyr_avail > 0) ? iTime(_Symbol, InpPyramidTF, 0) : 0;
   if(ArraySize(g_pyr_rates) == 0 || latest_pyr != g_last_pyr_time)
     {
      int p_count = MathMin(MathMax(300, InpPyramidBars), MathMax(1, pyr_avail));
      MqlRates tmpp[];
      int cp = CopyRatesChronological(_Symbol, InpPyramidTF, 0, p_count, tmpp);
      if(cp > 0)
        {
         ArrayCopy(g_pyr_rates, tmpp);
         ArraySetAsSeries(g_pyr_rates, false);
         g_pyr_engine.Compute(g_pyr_rates, 20, 2.0, false, InpMaxFibScale);
         CalcLogAtrSeries(g_pyr_rates, 20, g_pyr_atr20);

         double lc[];
         ArrayResize(lc, cp);
         for(int i = 0; i < cp; i++)
            lc[i] = MtfSafeLog(g_pyr_rates[i].close);
         ComputeDropoutLevelSeries(lc, 55, g_pyr_drop55, g_pyr_dist55);
         g_last_pyr_time = g_pyr_rates[cp - 1].time;

         int latest_idx = cp - 1;
         int v_cnt = g_pyr_engine.GetValidScaleCount(latest_idx);
         int c_cnt = g_pyr_engine.ConfiguredScaleCount();
         int v_max = g_pyr_engine.GetMaxValidScale(latest_idx);
         string cov = g_pyr_engine.IsDataInsufficient(latest_idx)
                      ? StringFormat("valid<=%d %d/%d LOW_DATA", v_max, v_cnt, c_cnt)
                      : StringFormat("valid<=%d %d/%d FULL", v_max, v_cnt, c_cnt);
         string w_tag = (g_model_1h.IsLoaded() && g_model_4h.IsLoaded()) ? "SA:LOADED" : "SA:GEOM";

         double last_cl = (ArraySize(g_h1_cliff_den) >= 2 && MtfIsValid(g_h1_cliff_den[ArraySize(g_h1_cliff_den) - 2]))
                          ? g_h1_cliff_den[ArraySize(g_h1_cliff_den) - 2] : EMPTY_VALUE;
         double last_wl = (ArraySize(g_h1_opp_lg) >= 2 && MtfIsValid(g_h1_opp_lg[ArraySize(g_h1_opp_lg) - 2]))
                          ? g_h1_opp_lg[ArraySize(g_h1_opp_lg) - 2] : EMPTY_VALUE;
         double last_ws = (ArraySize(g_h1_opp_sh) >= 2 && MtfIsValid(g_h1_opp_sh[ArraySize(g_h1_opp_sh) - 2]))
                          ? g_h1_opp_sh[ArraySize(g_h1_opp_sh) - 2] : EMPTY_VALUE;
         int d1_c_sz = ArraySize(g_d1_core);
         double last_mcz = (d1_c_sz >= 2) ? g_d1_core[d1_c_sz - 2].sf_macro_chop_z : 0.0;
         double last_slp1d = (d1_c_sz >= 2 && MtfIsValid(g_d1_core[d1_c_sz - 2].slp_cont_1d))
                             ? g_d1_core[d1_c_sz - 2].slp_cont_1d : EMPTY_VALUE;
         string cs14_tag = StringFormat("Cliff=%s Wall=L%s/S%s MCZ=%+.2f D1Slp=%s",
                                        MtfIsValid(last_cl) ? StringFormat("%.2f", last_cl) : "n/a",
                                        MtfIsValid(last_wl) ? StringFormat("%.2f", last_wl) : "n/a",
                                        MtfIsValid(last_ws) ? StringFormat("%.2f", last_ws) : "n/a",
                                        last_mcz,
                                        MtfIsValid(last_slp1d) ? StringFormat("%+.2f", last_slp1d) : "n/a");
         IndicatorSetString(INDICATOR_SHORTNAME,
                            StringFormat("MTF_SA_Regime(%s, Fib<=%d [%s] | %s | %s)",
                                         _Symbol, g_pyr_engine.MaxConfiguredScale(), cov, w_tag, cs14_tag));
        }
     }
  }

//+------------------------------------------------------------------+
int OnInit()
  {
   SetIndexBuffer(0, BufVolZ, INDICATOR_DATA);
   SetIndexBuffer(1, BufContSlope, INDICATOR_DATA);
   SetIndexBuffer(2, BufDropDist, INDICATOR_DATA);
   SetIndexBuffer(3, BufAlignHist, INDICATOR_DATA);
   SetIndexBuffer(4, BufAlignColor, INDICATOR_COLOR_INDEX);
   SetIndexBuffer(5, BufBlendSA, INDICATOR_DATA);

   for(int p = 0; p < 5; p++)
      PlotIndexSetDouble(p, PLOT_EMPTY_VALUE, EMPTY_VALUE);

   ArraySetAsSeries(BufVolZ, false);
   ArraySetAsSeries(BufContSlope, false);
   ArraySetAsSeries(BufDropDist, false);
   ArraySetAsSeries(BufAlignHist, false);
   ArraySetAsSeries(BufAlignColor, false);
   ArraySetAsSeries(BufBlendSA, false);

   g_model_4h.LoadFromFile(InpWeights4HFile);
   g_model_1h.LoadFromFile(InpWeights1HFile);

   IndicatorSetInteger(INDICATOR_DIGITS, 3);
   IndicatorSetString(INDICATOR_SHORTNAME,
                      StringFormat("MTF_SA_Regime(%s, Brake>%.2f)", _Symbol, InpKnifeBrakeVolZ));
   return INIT_SUCCEEDED;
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

   int window_bars = (InpMaxBarsToProcess > 0) ? MathMin(rates_total, InpMaxBarsToProcess) : rates_total;
   int calc_start  = rates_total - window_bars;

   datetime prev_h1  = g_last_h1_time;
   datetime prev_h4  = g_last_h4_time;
   datetime prev_pyr = g_last_pyr_time;
   RefreshSubwindowCaches(time[calc_start], time[rates_total - 1]);

   bool full_rebuild = (prev_calculated == 0 || prev_calculated > rates_total ||
                        g_last_h1_time != prev_h1 ||
                        g_last_h4_time != prev_h4 ||
                        g_last_pyr_time != prev_pyr);

   int start_idx = full_rebuild ? 0 : MathMax(calc_start, prev_calculated - 1);
   if(full_rebuild)
     {
      for(int i = 0; i < rates_total; i++)
        {
         BufVolZ[i]       = EMPTY_VALUE;
         BufContSlope[i]  = EMPTY_VALUE;
         BufDropDist[i]   = EMPTY_VALUE;
         BufAlignHist[i]  = EMPTY_VALUE;
         BufAlignColor[i] = 0.0;
         BufBlendSA[i]    = EMPTY_VALUE;
        }
      start_idx = calc_start;
     }

   double sqrt55 = MathSqrt(55.0);
   for(int i = start_idx; i < rates_total; i++)
     {
      BufVolZ[i]       = EMPTY_VALUE;
      BufContSlope[i]  = EMPTY_VALUE;
      BufDropDist[i]   = EMPTY_VALUE;
      BufAlignHist[i]  = EMPTY_VALUE;
      BufAlignColor[i] = 0.0;
      BufBlendSA[i]    = EMPTY_VALUE;

      int h1_idx = FindLastClosedBarIndex(g_h1_rates, PERIOD_H1, time[i]);
      double vz = EMPTY_VALUE;
      if(h1_idx >= 0 && h1_idx < ArraySize(g_h1_vol_z))
         vz = g_h1_vol_z[h1_idx];
      BufVolZ[i] = vz;

      int h4_idx = FindLastClosedBarIndex(g_h4_rates, PERIOD_H4, time[i]);
      double h4_sa = (h4_idx >= 0 && h4_idx < ArraySize(g_h4_sa_score)) ? g_h4_sa_score[h4_idx] : EMPTY_VALUE;
      if(h1_idx >= 0)
        {
         double b_sa = Compute1HBlendScore(g_model_1h, g_h1_pyr_model, g_h1_d_drop55, g_h1_atr20, g_h1_vol_z, h1_idx, h4_sa);
         if(MtfIsValid(b_sa))
            BufBlendSA[i] = MtfClip(b_sa, -3.0, 3.0);
        }

      int p_idx = FindLastClosedBarIndex(g_pyr_rates, InpPyramidTF, time[i]);
      if(p_idx >= 0 && p_idx < g_pyr_engine.BarCount())
        {
         double c_slp = g_pyr_engine.GetContinuum(p_idx, BB_CH_SLOPE_MID);
         if(MtfIsValid(c_slp))
            BufContSlope[i] = c_slp;

         if(p_idx < ArraySize(g_pyr_dist55) && p_idx < ArraySize(g_pyr_atr20) &&
            MtfIsValid(g_pyr_dist55[p_idx]) && MtfIsValid(g_pyr_atr20[p_idx]))
           {
            BufDropDist[i] = g_pyr_dist55[p_idx] / (sqrt55 * g_pyr_atr20[p_idx] + MTF_EPS);
           }

         double mode_a = g_pyr_engine.GetModeAlign(p_idx);
         if(MtfIsValid(mode_a))
           {
            BufAlignHist[i] = mode_a * 0.5;
            if(IsKnifeBrakeActive(vz, InpKnifeBrakeVolZ))
               BufAlignColor[i] = 3.0;
            else if(mode_a > 0.25)
               BufAlignColor[i] = 1.0;
            else if(mode_a < -0.25)
               BufAlignColor[i] = 2.0;
            else
               BufAlignColor[i] = 0.0;
           }
        }
     }

   return rates_total;
  }
//+------------------------------------------------------------------+
