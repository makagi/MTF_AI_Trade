//+------------------------------------------------------------------+
//|                                            Export_Parity_CSV.mq5 |
//|   Export M1/H1/H4/D1 Closed-Bar Features & 4-Layer SA Scores     |
//|   Output: Files/MTF_AI_Trade/parity_<SYMBOL>_<TF>.csv            |
//+------------------------------------------------------------------+
#property copyright "MTF_AI_Trade"
#property version   "2.00"
#property description "チャートの確定バー(既定1000本)についてPython参照実装と数値照合するパリティ検証CSVを出力。"
#property description "出力項目: log_atr20, h1_vol_z, HAR-RV5特徴, 4H L_swing/L_sma/N21 dropout。"
#property description "Phase 4追加列: h4_fs5_score, h1_blend_score, d1_w_har, d1_tsmom_score(重みJSON推論一致検証用)。"
#property description "出力先: MQL5/Files/MTF_AI_Trade/parity_<SYMBOL>_<TF>.csv (UTC時刻基準・小数12桁・<1e-8照合用)。"
#property script_show_inputs

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>
#include <MTF_AI_Trade/Core/CausalSync.mqh>
#include <MTF_AI_Trade/Features/LogAtrAndHarRv.mqh>
#include <MTF_AI_Trade/Features/MtfBbField.mqh>
#include <MTF_AI_Trade/Features/DropoutAndSwingLevels.mqh>
#include <MTF_AI_Trade/Features/ScaleFreeContext.mqh>
#include <MTF_AI_Trade/Execution/DailyCoreSignals.mqh>
#include <MTF_AI_Trade/Models/LinearScoreLoader.mqh>
#include <MTF_AI_Trade/Models/FourLayerScorer.mqh>

input int    InpBarsCount            = 1000;                      // Number of Closed Bars to Export
input int    InpBrokerUtcOffsetHours = 0;                         // Broker Server Time - UTC (hours)
input int    InpH1VolZMinSamples     = 720;                       // Minimum Expanding Samples for h1_vol_z
input string InpWeights4HFile        = "weights_4h_fs5.json";     // 4H FS5 Weights JSON
input string InpWeights1HFile        = "weights_1h_volinter.json";// 1H VolInter Weights JSON

//+------------------------------------------------------------------+
void OnStart()
  {
   int avail_chart = Bars(_Symbol, _Period);
   if(avail_chart <= 1)
     {
      PrintFormat("Export_Parity_CSV ERROR: insufficient chart bars for %s %s (%d)",
                  _Symbol, MtfTimeframeToString((ENUM_TIMEFRAMES)_Period), avail_chart);
      return;
     }

   int req_bars = MathMin(MathMax(50, InpBarsCount), avail_chart - 1);
   MqlRates rates_chart[];
   int n_chart = CopyRatesChronological(_Symbol, _Period, 1, req_bars, rates_chart);
   if(n_chart <= 0)
     {
      PrintFormat("Export_Parity_CSV ERROR: CopyRates failed for %s %s (err=%d)",
                  _Symbol, MtfTimeframeToString((ENUM_TIMEFRAMES)_Period), GetLastError());
      return;
     }

   CLinearScoreModel model_4h, model_1h;
   model_4h.LoadFromFile(InpWeights4HFile);
   model_1h.LoadFromFile(InpWeights1HFile);

   double atr20_chart[];
   double rv1[], rv5[], rv21[], pk5[], atr14[];
   CalcLogAtrSeries(rates_chart, 20, atr20_chart);
   CalcHarRvSeries(rates_chart, rv1, rv5, rv21, pk5, atr14);

   // 4H levels & Global_4H_FS5 scores (native on H4 for self-contained parity)
   MqlRates          rates_h4[];
   SReversalLevels4H levels_h4[];
   CMtfBbFieldEngine pyr_h4;
   double            sa_4h[];
   bool              h4_is_chart = (_Period == PERIOD_H4);
   if(h4_is_chart)
     {
      Compute4HLevelsSeries(rates_chart, levels_h4, 55, 13, 21, 20);
      pyr_h4.Compute(rates_chart, 20, 2.0, false, 144);
      ArrayResize(sa_4h, n_chart);
      for(int i = 0; i < n_chart; i++)
         sa_4h[i] = Compute4HSaScore(model_4h, pyr_h4, levels_h4[i], i);
     }
   else
     {
      int h4_avail = Bars(_Symbol, PERIOD_H4);
      datetime h4_start = (datetime)((long)rates_chart[0].time - 320L * 14400L);
      int n_h4 = CopyRatesChronologicalRange(_Symbol, PERIOD_H4, h4_start, rates_chart[n_chart - 1].time, rates_h4);
      if(n_h4 <= 0 && h4_avail > 1)
         n_h4 = CopyRatesChronological(_Symbol, PERIOD_H4, 1, MathMin(600, h4_avail - 1), rates_h4);
      if(n_h4 > 0)
        {
         Compute4HLevelsSeries(rates_h4, levels_h4, 55, 13, 21, 20);
         pyr_h4.Compute(rates_h4, 20, 2.0, false, 144);
         ArrayResize(sa_4h, n_h4);
         for(int i = 0; i < n_h4; i++)
            sa_4h[i] = Compute4HSaScore(model_4h, pyr_h4, levels_h4[i], i);
        }
     }

   // 1H h1_vol_z & 1H VolInter pyramid & CS-14 scale-free wall/cliff gates
   MqlRates          rates_h1[];
   double            vol_z_h1[];
   double            atr20_h1[];
   double            d_drop55_h1[];
   double            cliff_den_h1[];
   double            cliff_max_h1[];
   double            opp_lg_h1[];
   double            opp_sh_h1[];
   CMtfBbFieldEngine pyr_h1;
   bool              h1_is_chart = (_Period == PERIOD_H1);
   if(h1_is_chart)
     {
      ComputeH1VolZSeries(rates_chart, vol_z_h1, 20, InpH1VolZMinSamples, InpH1VolZMinSamples, 3.0);
      ArrayCopy(atr20_h1, atr20_chart);
      pyr_h1.Compute(rates_chart, 20, 2.0, false, 144);
      double lc1[], tmp_ld1[];
      ArrayResize(lc1, n_chart);
      for(int i = 0; i < n_chart; i++)
         lc1[i] = MtfSafeLog(rates_chart[i].close);
      ComputeDropoutLevelSeries(lc1, 55, tmp_ld1, d_drop55_h1);
      ComputeMultiscaleCliffDensity(lc1, atr20_h1, MTF_CLIFF_1H_SCALES, 1.0, cliff_den_h1, cliff_max_h1);
      ComputeScaleFreeOpposingWall(lc1, atr20_h1, opp_lg_h1, opp_sh_h1);
     }
   else
     {
      int h1_avail = Bars(_Symbol, PERIOD_H1);
      datetime h1_start = (datetime)((long)rates_chart[0].time - 2000L * 3600L);
      int n_h1 = CopyRatesChronologicalRange(_Symbol, PERIOD_H1, h1_start, rates_chart[n_chart - 1].time, rates_h1);
      if(n_h1 <= 0 && h1_avail > 1)
         n_h1 = CopyRatesChronological(_Symbol, PERIOD_H1, 1, MathMin(2200, h1_avail - 1), rates_h1);
      if(n_h1 > 0)
        {
         ComputeH1VolZSeries(rates_h1, vol_z_h1, 20, InpH1VolZMinSamples, InpH1VolZMinSamples, 3.0);
         CalcLogAtrSeries(rates_h1, 20, atr20_h1);
         pyr_h1.Compute(rates_h1, 20, 2.0, false, 144);
         double lc1[], tmp_ld1[];
         ArrayResize(lc1, n_h1);
         for(int i = 0; i < n_h1; i++)
            lc1[i] = MtfSafeLog(rates_h1[i].close);
         ComputeDropoutLevelSeries(lc1, 55, tmp_ld1, d_drop55_h1);
         ComputeMultiscaleCliffDensity(lc1, atr20_h1, MTF_CLIFF_1H_SCALES, 1.0, cliff_den_h1, cliff_max_h1);
         ComputeScaleFreeOpposingWall(lc1, atr20_h1, opp_lg_h1, opp_sh_h1);
        }
     }

   // 1D Core state (native on D1 for self-contained parity)
   MqlRates        rates_d1[];
   SDailyCoreState core_d1[];
   bool            d1_is_chart = (_Period == PERIOD_D1);
   if(d1_is_chart)
     {
      ComputeDailyCoreSeries(rates_chart, core_d1);
     }
   else
     {
      int d1_avail = Bars(_Symbol, PERIOD_D1);
      datetime d1_start = (datetime)((long)rates_chart[0].time - 320L * 86400L);
      int n_d1 = CopyRatesChronologicalRange(_Symbol, PERIOD_D1, d1_start, rates_chart[n_chart - 1].time, rates_d1);
      if(n_d1 <= 0 && d1_avail > 1)
         n_d1 = CopyRatesChronological(_Symbol, PERIOD_D1, 1, MathMin(400, d1_avail - 1), rates_d1);
      if(n_d1 > 0)
         ComputeDailyCoreSeries(rates_d1, core_d1);
     }

   string sym_tok = MtfSanitizeFilenameToken(_Symbol);
   string tf_tok  = MtfTimeframeToString((ENUM_TIMEFRAMES)_Period);
   string rel_out = StringFormat("MTF_AI_Trade\\parity_%s_%s.csv", sym_tok, tf_tok);

   ResetLastError();
   int fh = FileOpen(rel_out, FILE_WRITE | FILE_TXT | FILE_ANSI);
   if(fh == INVALID_HANDLE)
     {
      PrintFormat("Export_Parity_CSV ERROR: FileOpen(%s) failed (err=%d)", rel_out, GetLastError());
      return;
     }

   FileWriteString(fh,
      "utc_time,open,high,low,close,log_atr20,h1_vol_z,rv_1,rv_5,rv_21,parkinson_5,atr_log_14,"
      "n55_l_swing_up,n55_l_swing_dn,n55_l_sma,n21_l_dropout,"
      "h4_fs5_score,h1_blend_score,d1_w_har,d1_tsmom_score,"
      "sf_cliff_density,opp_wall_long,opp_wall_short,sf_macro_chop_z,d1_slp_cont\n");

   int px_digits = MtfSymbolDigits(_Symbol);
   for(int i = 0; i < n_chart; i++)
     {
      datetime utc_t = MtfBrokerToUtc(rates_chart[i].time, InpBrokerUtcOffsetHours);

      int h1_idx = h1_is_chart ? i : FindLastClosedBarIndex(rates_h1, PERIOD_H1, rates_chart[i].time);
      double vz       = (h1_idx >= 0 && h1_idx < ArraySize(vol_z_h1)) ? vol_z_h1[h1_idx] : EMPTY_VALUE;
      double cliff_d  = (h1_idx >= 0 && h1_idx < ArraySize(cliff_den_h1)) ? cliff_den_h1[h1_idx] : EMPTY_VALUE;
      double opp_lg_v = (h1_idx >= 0 && h1_idx < ArraySize(opp_lg_h1)) ? opp_lg_h1[h1_idx] : EMPTY_VALUE;
      double opp_sh_v = (h1_idx >= 0 && h1_idx < ArraySize(opp_sh_h1)) ? opp_sh_h1[h1_idx] : EMPTY_VALUE;

      double sw_up = EMPTY_VALUE;
      double sw_dn = EMPTY_VALUE;
      double sma55 = EMPTY_VALUE;
      double drop21 = EMPTY_VALUE;
      double h4_fs5 = EMPTY_VALUE;
      int h4_idx = h4_is_chart ? i : FindLastClosedBarIndex(rates_h4, PERIOD_H4, rates_chart[i].time);
      if(h4_idx >= 0 && h4_idx < ArraySize(levels_h4))
        {
         sw_up  = levels_h4[h4_idx].l_swing_up;
         sw_dn  = levels_h4[h4_idx].l_swing_dn;
         sma55  = levels_h4[h4_idx].sma55;
         drop21 = levels_h4[h4_idx].n21_l_dropout;
        }
      if(h4_idx >= 0 && h4_idx < ArraySize(sa_4h))
         h4_fs5 = sa_4h[h4_idx];

      double h1_blend = (h1_idx >= 0)
                        ? Compute1HBlendScore(model_1h, pyr_h1, d_drop55_h1, atr20_h1, vol_z_h1, h1_idx, h4_fs5)
                        : EMPTY_VALUE;

      double d1_w_har   = EMPTY_VALUE;
      double d1_tsmom   = EMPTY_VALUE;
      double d1_mc_z    = EMPTY_VALUE;
      double d1_slp1d   = EMPTY_VALUE;
      int d1_idx = d1_is_chart ? i : FindLastClosedBarIndex(rates_d1, PERIOD_D1, rates_chart[i].time);
      if(d1_idx >= 0 && d1_idx < ArraySize(core_d1))
        {
         d1_w_har = core_d1[d1_idx].w_har_1d;
         d1_tsmom = core_d1[d1_idx].tsmom_score;
         d1_mc_z  = core_d1[d1_idx].sf_macro_chop_z;
         d1_slp1d = core_d1[d1_idx].slp_cont_1d;
        }

      string row = StringFormat("%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n",
         MtfFormatUtcIso(utc_t),
         DoubleToString(rates_chart[i].open,  px_digits),
         DoubleToString(rates_chart[i].high,  px_digits),
         DoubleToString(rates_chart[i].low,   px_digits),
         DoubleToString(rates_chart[i].close, px_digits),
         MtfCsvDouble(atr20_chart[i], 12),
         MtfCsvDouble(vz,             12),
         MtfCsvDouble(rv1[i],         12),
         MtfCsvDouble(rv5[i],         12),
         MtfCsvDouble(rv21[i],        12),
         MtfCsvDouble(pk5[i],         12),
         MtfCsvDouble(atr14[i],       12),
         MtfCsvDouble(sw_up,          12),
         MtfCsvDouble(sw_dn,          12),
         MtfCsvDouble(sma55,          12),
         MtfCsvDouble(drop21,         12),
         MtfCsvDouble(h4_fs5,         12),
         MtfCsvDouble(h1_blend,       12),
         MtfCsvDouble(d1_w_har,       12),
         MtfCsvDouble(d1_tsmom,       12),
         MtfCsvDouble(cliff_d,        12),
         MtfCsvDouble(opp_lg_v,       12),
         MtfCsvDouble(opp_sh_v,       12),
         MtfCsvDouble(d1_mc_z,        12),
         MtfCsvDouble(d1_slp1d,       12));
      FileWriteString(fh, row);
     }

   FileClose(fh);
   PrintFormat("Export_Parity_CSV OK: %s (%s) rows=%d range=[%s .. %s] mode_4h=%s mode_1h=%s -> MQL5\\Files\\%s",
               _Symbol, tf_tok, n_chart,
               MtfFormatUtcIso(MtfBrokerToUtc(rates_chart[0].time, InpBrokerUtcOffsetHours)),
               MtfFormatUtcIso(MtfBrokerToUtc(rates_chart[n_chart - 1].time, InpBrokerUtcOffsetHours)),
               model_4h.ModeLabel(), model_1h.ModeLabel(), rel_out);
  }
//+------------------------------------------------------------------+
