//+------------------------------------------------------------------+
//|                                            Export_Parity_CSV.mq5 |
//|   Export M1/H1/H4 Closed-Bar Features for Python Parity Check    |
//|   Output: Files/MTF_AI_Trade/parity_<SYMBOL>_<TF>.csv            |
//+------------------------------------------------------------------+
#property copyright "MTF_AI_Trade"
#property version   "1.00"
#property description "チャートの確定バー(既定1000本)についてPython参照実装と数値照合するパリティ検証CSVを出力。"
#property description "出力項目: log_atr20, h1_vol_z, HAR-RV5特徴(rv1/5/21, parkinson5, atr14), 4H L_swing/L_sma/N21 dropout。"
#property description "出力先: MQL5/Files/MTF_AI_Trade/parity_<SYMBOL>_<TF>.csv (UTC時刻基準・小数12桁)。"
#property description "上位足項目は厳密因果インデックスで射影され、Python側との誤差<1e-8検証に利用可能。"
#property script_show_inputs

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>
#include <MTF_AI_Trade/Core/CausalSync.mqh>
#include <MTF_AI_Trade/Features/LogAtrAndHarRv.mqh>
#include <MTF_AI_Trade/Features/DropoutAndSwingLevels.mqh>

input int InpBarsCount            = 1000;  // Number of Closed Bars to Export
input int InpBrokerUtcOffsetHours = 0;     // Broker Server Time - UTC (hours)
input int InpH1VolZMinSamples     = 720;   // Minimum Expanding Samples for h1_vol_z

//+------------------------------------------------------------------+
void OnStart()
  {
   int req_bars = MathMax(50, InpBarsCount);
   MqlRates rates_chart[];
   int n_chart = CopyRatesChronological(_Symbol, _Period, 1, req_bars, rates_chart);
   if(n_chart <= 0)
     {
      PrintFormat("Export_Parity_CSV ERROR: CopyRates failed for %s %s (err=%d)",
                  _Symbol, MtfTimeframeToString((ENUM_TIMEFRAMES)_Period), GetLastError());
      return;
     }

   double atr20_chart[];
   double rv1[], rv5[], rv21[], pk5[], atr14[];
   CalcLogAtrSeries(rates_chart, 20, atr20_chart);
   CalcHarRvSeries(rates_chart, rv1, rv5, rv21, pk5, atr14);

   // 1H h1_vol_z (native on H1 for exact self-contained CSV parity; causal projection otherwise)
   MqlRates rates_h1[];
   double   vol_z_h1[];
   bool     h1_is_chart = (_Period == PERIOD_H1);
   if(h1_is_chart)
     {
      ComputeH1VolZSeries(rates_chart, vol_z_h1, 20, InpH1VolZMinSamples, InpH1VolZMinSamples, 3.0);
     }
   else
     {
      datetime h1_start = (datetime)((long)rates_chart[0].time - 1000L * 3600L);
      int n_h1 = CopyRatesChronologicalRange(_Symbol, PERIOD_H1, h1_start, rates_chart[n_chart - 1].time, rates_h1);
      if(n_h1 <= 0)
         n_h1 = CopyRatesChronological(_Symbol, PERIOD_H1, 1, 2000, rates_h1);
      if(n_h1 > 0)
         ComputeH1VolZSeries(rates_h1, vol_z_h1, 20, InpH1VolZMinSamples, InpH1VolZMinSamples, 3.0);
     }

   // 4H levels (native on H4 for exact self-contained CSV parity; causal projection otherwise)
   MqlRates          rates_h4[];
   SReversalLevels4H levels_h4[];
   bool              h4_is_chart = (_Period == PERIOD_H4);
   if(h4_is_chart)
     {
      Compute4HLevelsSeries(rates_chart, levels_h4, 55, 13, 21, 20);
     }
   else
     {
      datetime h4_start = (datetime)((long)rates_chart[0].time - 120L * 14400L);
      int n_h4 = CopyRatesChronologicalRange(_Symbol, PERIOD_H4, h4_start, rates_chart[n_chart - 1].time, rates_h4);
      if(n_h4 <= 0)
         n_h4 = CopyRatesChronological(_Symbol, PERIOD_H4, 1, 600, rates_h4);
      if(n_h4 > 0)
         Compute4HLevelsSeries(rates_h4, levels_h4, 55, 13, 21, 20);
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
      "utc_time,open,high,low,close,log_atr20,h1_vol_z,rv_1,rv_5,rv_21,parkinson_5,atr_log_14,n55_l_swing_up,n55_l_swing_dn,n55_l_sma,n21_l_dropout\n");

   int px_digits = MtfSymbolDigits(_Symbol);
   for(int i = 0; i < n_chart; i++)
     {
      datetime utc_t = MtfBrokerToUtc(rates_chart[i].time, InpBrokerUtcOffsetHours);

      double vz = EMPTY_VALUE;
      if(h1_is_chart)
        {
         if(i < ArraySize(vol_z_h1))
            vz = vol_z_h1[i];
        }
      else
        {
         int h1_idx = FindLastClosedBarIndex(rates_h1, PERIOD_H1, rates_chart[i].time);
         if(h1_idx >= 0 && h1_idx < ArraySize(vol_z_h1))
            vz = vol_z_h1[h1_idx];
        }

      double sw_up = EMPTY_VALUE;
      double sw_dn = EMPTY_VALUE;
      double sma55 = EMPTY_VALUE;
      double drop21 = EMPTY_VALUE;
      int h4_idx = h4_is_chart ? i : FindLastClosedBarIndex(rates_h4, PERIOD_H4, rates_chart[i].time);
      if(h4_idx >= 0 && h4_idx < ArraySize(levels_h4))
        {
         sw_up  = levels_h4[h4_idx].l_swing_up;
         sw_dn  = levels_h4[h4_idx].l_swing_dn;
         sma55  = levels_h4[h4_idx].sma55;
         drop21 = levels_h4[h4_idx].n21_l_dropout;
        }

      string row = StringFormat("%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n",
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
         MtfCsvDouble(drop21,         12));
      FileWriteString(fh, row);
     }

   FileClose(fh);
   PrintFormat("Export_Parity_CSV OK: %s (%s) rows=%d range=[%s .. %s] -> MQL5\\Files\\%s",
               _Symbol, tf_tok, n_chart,
               MtfFormatUtcIso(MtfBrokerToUtc(rates_chart[0].time, InpBrokerUtcOffsetHours)),
               MtfFormatUtcIso(MtfBrokerToUtc(rates_chart[n_chart - 1].time, InpBrokerUtcOffsetHours)),
               rel_out);
  }
//+------------------------------------------------------------------+
