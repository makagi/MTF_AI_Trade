//+------------------------------------------------------------------+
//|                                       MTF_SA_RegimeSubwindow.mq5 |
//|   Subwindow: 1H h1_vol_z (+0.5 Knife Brake) + MTF BB Pyramid     |
//|              Continuum Slope + N55 Dropout Distance + Alignment  |
//+------------------------------------------------------------------+
#property copyright "MTF_AI_Trade"
#property version   "1.00"
#property description "1H実現ボラZ(h1_vol_z: >+0.5赤警戒=ナイフ貫通ブレーキ)とFib最大17711ピラミッド連続体傾きを可視化。"
#property description "N55脱落マージン(ATR正規化)とマルチスケール整合ヒストグラム(緑=強気/赤=弱気/橙=高ボラ警戒/灰=中立)を表示。"
#property description "サブ窓タイトルに有効スケール到達範囲(例: valid<=17711 19/19 FULL / LOW_DATA)を表示しデータ不足を明示。"
#property description "厳密因果(確定足同期・非リペイント)・O(N)ローリング計算。BTCUSD/BTCUSDs・M1/H1/H4全対応。"
#property indicator_separate_window
#property indicator_buffers 5
#property indicator_plots   4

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

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>
#include <MTF_AI_Trade/Core/CausalSync.mqh>
#include <MTF_AI_Trade/Features/LogAtrAndHarRv.mqh>
#include <MTF_AI_Trade/Features/MtfBbField.mqh>
#include <MTF_AI_Trade/Features/DropoutAndSwingLevels.mqh>

input int             InpBrokerUtcOffsetHours = 0;          // Broker Server Time - UTC (hours)
input int             InpVolZMinSamples        = 720;        // h1_vol_z Min Expanding Samples
input double          InpKnifeBrakeVolZ        = 0.50;       // Knife Brake Threshold
input ENUM_TIMEFRAMES InpPyramidTF             = PERIOD_H1;  // Pyramid Context Timeframe
input int             InpMaxFibScale           = 17711;      // Max Fibonacci Scale (8..17711)
input int             InpPyramidBars           = 26000;      // Pyramid History Bars
input int             InpMaxBarsToProcess      = 15000;      // Max Chart Bars to Process

double BufVolZ[];
double BufContSlope[];
double BufDropDist[];
double BufAlignHist[];
double BufAlignColor[];

MqlRates          g_h1_rates[];
double            g_h1_vol_z[];
datetime          g_last_h1_time = 0;

MqlRates          g_pyr_rates[];
CMtfBbFieldEngine g_pyr_engine;
double            g_pyr_atr20[];
double            g_pyr_drop55[];
double            g_pyr_dist55[];
datetime          g_last_pyr_time = 0;

void RefreshSubwindowCaches(const datetime min_start_time, const datetime max_time)
  {
   int h1_avail = Bars(_Symbol, PERIOD_H1);
   datetime latest_h1 = (h1_avail > 0) ? iTime(_Symbol, PERIOD_H1, 0) : 0;
   if(ArraySize(g_h1_rates) == 0 || latest_h1 != g_last_h1_time)
     {
      datetime h1_start = (datetime)((long)min_start_time - 900L * 3600L);
      MqlRates tmp1[];
      int c1 = CopyRatesChronologicalRange(_Symbol, PERIOD_H1, h1_start, max_time, tmp1);
      if(c1 <= 0)
         c1 = CopyRatesChronological(_Symbol, PERIOD_H1, 0, 1500, tmp1);
      if(c1 > 0)
        {
         ArrayCopy(g_h1_rates, tmp1);
         ArraySetAsSeries(g_h1_rates, false);
         ComputeH1VolZSeries(g_h1_rates, g_h1_vol_z, 20, InpVolZMinSamples, 48, 3.0);
         g_last_h1_time = g_h1_rates[c1 - 1].time;
        }
     }

   int pyr_avail = Bars(_Symbol, InpPyramidTF);
   datetime latest_pyr = (pyr_avail > 0) ? iTime(_Symbol, InpPyramidTF, 0) : 0;
   if(ArraySize(g_pyr_rates) == 0 || latest_pyr != g_last_pyr_time)
     {
      int p_count = MathMax(300, InpPyramidBars);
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
         IndicatorSetString(INDICATOR_SHORTNAME,
                            StringFormat("MTF_SA_Regime(%s, Fib<=%d [%s])",
                                         _Symbol, g_pyr_engine.MaxConfiguredScale(), cov));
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

   for(int p = 0; p < 4; p++)
      PlotIndexSetDouble(p, PLOT_EMPTY_VALUE, EMPTY_VALUE);

   ArraySetAsSeries(BufVolZ, false);
   ArraySetAsSeries(BufContSlope, false);
   ArraySetAsSeries(BufDropDist, false);
   ArraySetAsSeries(BufAlignHist, false);
   ArraySetAsSeries(BufAlignColor, false);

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
   datetime prev_pyr = g_last_pyr_time;
   RefreshSubwindowCaches(time[calc_start], time[rates_total - 1]);

   bool full_rebuild = (prev_calculated == 0 || prev_calculated > rates_total ||
                        g_last_h1_time != prev_h1 || g_last_pyr_time != prev_pyr);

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

      int h1_idx = FindLastClosedBarIndex(g_h1_rates, PERIOD_H1, time[i]);
      double vz = EMPTY_VALUE;
      if(h1_idx >= 0 && h1_idx < ArraySize(g_h1_vol_z))
         vz = g_h1_vol_z[h1_idx];
      BufVolZ[i] = vz;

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
