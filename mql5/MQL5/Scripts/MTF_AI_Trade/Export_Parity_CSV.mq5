//+------------------------------------------------------------------+
//|                                            Export_Parity_CSV.mq5 |
//|   Export M1/H1/H4/D1 Closed-Bar Features & CS-14 Parity Scores   |
//|   Output: Files/MTF_AI_Trade/parity_<SYMBOL>_<TF>.csv            |
//+------------------------------------------------------------------+
#property copyright "MTF_AI_Trade"
#property version   "3.00"
#property description "CS-14 Phase 4C対応(全32列): チャート確定バーのPython参照実装との数値照合CSV出力(既定<2026-04-01 Holdout封印遵守)。"
#property description "出力項目: log_atr20, h1_vol_z, HAR-RV5, 4H L_swing/L_sma/N21 drop, 4H_FS5, 1H_Blend, 1D_MC/wHAR, Cliff/OppWall。"
#property description "Phase 4C追加列: h1_ext_pos_cont, h1_ext_slp_cont (EXT_1H_SCALES 5..1597), z_i3_hold, z_i4_rev, z_i4_exhaust, z_i5_eff, cs14_core_exp。"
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
#include <MTF_AI_Trade/Models/IdealInfoScorer.mqh>

input int      InpBarsCount            = 1000;                        // Number of Closed Bars to Export
input int      InpBrokerUtcOffsetHours = 0;                           // Broker Server Time - UTC (hours)
input int      InpH1VolZMinSamples     = 720;                         // Minimum Expanding Samples for h1_vol_z
input bool     InpRespectHoldoutSeal   = true;                        // Enforce < 2026-04-01 UTC Holdout Seal
input datetime InpHoldoutCutoffUtc     = D'2026.04.01 00:00:00';      // Holdout Cutoff (UTC, Exclusive)
input string   InpWeights4HFile        = "weights_4h_fs5.json";       // 4H FS5 Weights JSON
input string   InpWeights1HFile        = "weights_1h_volinter.json";  // 1H VolInter Weights JSON
input string   InpWeightsI3HoldFile    = "weights_i3_hold.json";      // Ideal Info I3 Hold Weights JSON
input string   InpWeightsI4RevFile     = "weights_i4_rev.json";       // Ideal Info I4 Reversal Weights JSON
input string   InpWeightsI4ExhFile     = "weights_i4_exhaust.json";   // Ideal Info I4 Exhaustion Weights JSON
input string   InpWeightsI5EffFile     = "weights_i5_eff.json";       // Ideal Info I5 Efficiency Weights JSON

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
   int start_pos = 1;
   if(InpRespectHoldoutSeal)
     {
      datetime cutoff_broker = (datetime)((long)InpHoldoutCutoffUtc + (long)InpBrokerUtcOffsetHours * 3600L);
      int shift_cut = iBarShift(_Symbol, _Period, (datetime)((long)cutoff_broker - 1L), false);
      if(shift_cut < 0)
        {
         PrintFormat("Export_Parity_CSV ERROR: no pre-Holdout (< %s UTC) bars available for %s %s (Holdout seal enforced).",
                     MtfFormatUtcIso(InpHoldoutCutoffUtc), _Symbol, MtfTimeframeToString((ENUM_TIMEFRAMES)_Period));
         return;
        }
      while(shift_cut < avail_chart && iTime(_Symbol, _Period, shift_cut) >= cutoff_broker)
         shift_cut++;
      if(shift_cut >= avail_chart)
        {
         PrintFormat("Export_Parity_CSV ERROR: all available bars for %s %s are >= %s UTC (Holdout seal enforced).",
                     _Symbol, MtfTimeframeToString((ENUM_TIMEFRAMES)_Period), MtfFormatUtcIso(InpHoldoutCutoffUtc));
         return;
        }
      start_pos = MathMax(1, shift_cut);
      req_bars  = MathMin(req_bars, avail_chart - start_pos);
      if(req_bars <= 0)
        {
         PrintFormat("Export_Parity_CSV ERROR: empty pre-Holdout export window for %s %s.",
                     _Symbol, MtfTimeframeToString((ENUM_TIMEFRAMES)_Period));
         return;
        }
     }

   MqlRates rates_chart[];
   int n_chart = CopyRatesChronological(_Symbol, _Period, start_pos, req_bars, rates_chart);
   if(n_chart <= 0)
     {
      PrintFormat("Export_Parity_CSV ERROR: CopyRates failed for %s %s (err=%d)",
                  _Symbol, MtfTimeframeToString((ENUM_TIMEFRAMES)_Period), GetLastError());
      return;
     }
   if(InpRespectHoldoutSeal && MtfBrokerToUtc(rates_chart[n_chart - 1].time, InpBrokerUtcOffsetHours) >= InpHoldoutCutoffUtc)
     {
      PrintFormat("Export_Parity_CSV ERROR: exported range crossed Holdout cutoff %s UTC; aborted.",
                  MtfFormatUtcIso(InpHoldoutCutoffUtc));
      return;
     }

   CLinearScoreModel model_4h, model_1h;
   model_4h.LoadFromFile(InpWeights4HFile);
   model_1h.LoadFromFile(InpWeights1HFile);
   CIdealInfoScorer scorer_ideal;
   scorer_ideal.LoadAll(InpWeightsI3HoldFile, InpWeightsI4RevFile, InpWeightsI4ExhFile, InpWeightsI5EffFile);

   double atr20_chart[];
   double rv1[], rv5[], rv21[], pk5[], atr14[];
   CalcLogAtrSeries(rates_chart, 20, atr20_chart);
   CalcHarRvSeries(rates_chart, rv1, rv5, rv21, pk5, atr14);

   // 4H levels & Global_4H_FS5 scores + Ideal Info 4H cache
   MqlRates             rates_h4[];
   SReversalLevels4H    levels_h4[];
   CMtfBbFieldEngine    pyr_h4;
   double               atr20_h4[];
   SIdealInfo4HCacheRow cache_h4[];
   double               sa_4h[];
   bool                 h4_is_chart = (_Period == PERIOD_H4);
   if(h4_is_chart)
     {
      Compute4HLevelsSeries(rates_chart, levels_h4, 55, 13, 21, 20);
      ArrayCopy(atr20_h4, atr20_chart);
      pyr_h4.Compute(rates_chart, 20, 2.0, true, 144);
      Compute4HIdealCacheSeries(rates_chart, pyr_h4, atr20_h4, cache_h4);
      ArrayResize(sa_4h, n_chart);
      for(int i = 0; i < n_chart; i++)
         sa_4h[i] = Compute4HSaScore(model_4h, pyr_h4, levels_h4[i], i);
     }
   else
     {
      int h4_avail = Bars(_Symbol, PERIOD_H4);
      datetime h4_start = (datetime)((long)rates_chart[0].time - 450L * 14400L);
      int n_h4 = CopyRatesChronologicalRange(_Symbol, PERIOD_H4, h4_start, rates_chart[n_chart - 1].time, rates_h4);
      if(n_h4 <= 0 && !InpRespectHoldoutSeal && h4_avail > 1)
         n_h4 = CopyRatesChronological(_Symbol, PERIOD_H4, 1, MathMin(900, h4_avail - 1), rates_h4);
      if(n_h4 > 0)
        {
         Compute4HLevelsSeries(rates_h4, levels_h4, 55, 13, 21, 20);
         CalcLogAtrSeries(rates_h4, 20, atr20_h4);
         pyr_h4.Compute(rates_h4, 20, 2.0, true, 144);
         Compute4HIdealCacheSeries(rates_h4, pyr_h4, atr20_h4, cache_h4);
         ArrayResize(sa_4h, n_h4);
         for(int i = 0; i < n_h4; i++)
            sa_4h[i] = Compute4HSaScore(model_4h, pyr_h4, levels_h4[i], i);
        }
     }

   // 1H h1_vol_z, 1H VolInter pyramid (144), EXT_1H_SCALES pyramid (5..1597), Cliff & OppWall
   MqlRates          rates_h1[];
   double            vol_z_h1[];
   double            atr20_h1[];
   double            d_drop55_h1[];
   double            cliff_den_h1[];
   double            cliff_max_h1[];
   double            opp_lg_h1[];
   double            opp_sh_h1[];
   CMtfBbFieldEngine pyr_h1;
   CMtfBbFieldEngine pyr_h1_ext;
   bool              h1_is_chart = (_Period == PERIOD_H1);
   if(h1_is_chart)
     {
      ComputeH1VolZSeries(rates_chart, vol_z_h1, 20, InpH1VolZMinSamples, InpH1VolZMinSamples, 3.0);
      ArrayCopy(atr20_h1, atr20_chart);
      pyr_h1.Compute(rates_chart, 20, 2.0, false, 144);
      pyr_h1_ext.ComputeCustomScales(rates_chart, MTF_EXT_1H_SCALES, 20, 2.0, true);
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
      datetime h1_start = (datetime)((long)rates_chart[0].time - 2800L * 3600L);
      int n_h1 = CopyRatesChronologicalRange(_Symbol, PERIOD_H1, h1_start, rates_chart[n_chart - 1].time, rates_h1);
      if(n_h1 <= 0 && !InpRespectHoldoutSeal && h1_avail > 1)
         n_h1 = CopyRatesChronological(_Symbol, PERIOD_H1, 1, MathMin(3000, h1_avail - 1), rates_h1);
      if(n_h1 > 0)
        {
         ComputeH1VolZSeries(rates_h1, vol_z_h1, 20, InpH1VolZMinSamples, InpH1VolZMinSamples, 3.0);
         CalcLogAtrSeries(rates_h1, 20, atr20_h1);
         pyr_h1.Compute(rates_h1, 20, 2.0, false, 144);
         pyr_h1_ext.ComputeCustomScales(rates_h1, MTF_EXT_1H_SCALES, 20, 2.0, true);
         double lc1[], tmp_ld1[];
         ArrayResize(lc1, n_h1);
         for(int i = 0; i < n_h1; i++)
            lc1[i] = MtfSafeLog(rates_h1[i].close);
         ComputeDropoutLevelSeries(lc1, 55, tmp_ld1, d_drop55_h1);
         ComputeMultiscaleCliffDensity(lc1, atr20_h1, MTF_CLIFF_1H_SCALES, 1.0, cliff_den_h1, cliff_max_h1);
         ComputeScaleFreeOpposingWall(lc1, atr20_h1, opp_lg_h1, opp_sh_h1);
        }
     }

   // 1D Core state + 1D pyramid (sq_pct enabled)
   MqlRates          rates_d1[];
   SDailyCoreState   core_d1[];
   CMtfBbFieldEngine pyr_d1;
   bool              d1_is_chart = (_Period == PERIOD_D1);
   if(d1_is_chart)
     {
      ComputeDailyCoreSeries(rates_chart, core_d1);
      pyr_d1.Compute(rates_chart, 20, 2.0, true, 144);
     }
   else
     {
      int d1_avail = Bars(_Symbol, PERIOD_D1);
      datetime d1_start = (datetime)((long)rates_chart[0].time - 550L * 86400L);
      int n_d1 = CopyRatesChronologicalRange(_Symbol, PERIOD_D1, d1_start, rates_chart[n_chart - 1].time, rates_d1);
      if(n_d1 <= 0 && !InpRespectHoldoutSeal && d1_avail > 1)
         n_d1 = CopyRatesChronological(_Symbol, PERIOD_D1, 1, MathMin(650, d1_avail - 1), rates_d1);
      if(n_d1 > 0)
        {
         ComputeDailyCoreSeries(rates_d1, core_d1);
         pyr_d1.Compute(rates_d1, 20, 2.0, true, 144);
        }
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
      "sf_cliff_density,opp_wall_long,opp_wall_short,sf_macro_chop_z,d1_slp_cont,"
      "h1_ext_pos_cont,h1_ext_slp_cont,z_i3_hold,z_i4_rev,z_i4_exhaust,z_i5_eff,cs14_core_exp\n");

   int px_digits = MtfSymbolDigits(_Symbol);
   for(int i = 0; i < n_chart; i++)
     {
      datetime utc_t = MtfBrokerToUtc(rates_chart[i].time, InpBrokerUtcOffsetHours);

      int h1_idx = h1_is_chart ? i : FindLastClosedBarIndex(rates_h1, PERIOD_H1, rates_chart[i].time);
      double vz          = (h1_idx >= 0 && h1_idx < ArraySize(vol_z_h1)) ? vol_z_h1[h1_idx] : EMPTY_VALUE;
      double cliff_d     = (h1_idx >= 0 && h1_idx < ArraySize(cliff_den_h1)) ? cliff_den_h1[h1_idx] : EMPTY_VALUE;
      double opp_lg_v    = (h1_idx >= 0 && h1_idx < ArraySize(opp_lg_h1)) ? opp_lg_h1[h1_idx] : EMPTY_VALUE;
      double opp_sh_v    = (h1_idx >= 0 && h1_idx < ArraySize(opp_sh_h1)) ? opp_sh_h1[h1_idx] : EMPTY_VALUE;
      double h1_ext_pos  = (h1_idx >= 0) ? pyr_h1_ext.GetContinuum(h1_idx, BB_CH_POS)       : EMPTY_VALUE;
      double h1_ext_slp  = (h1_idx >= 0) ? pyr_h1_ext.GetContinuum(h1_idx, BB_CH_SLOPE_MID) : EMPTY_VALUE;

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
      SDailyCoreState d1_st;
      ResetDailyCoreState(d1_st);
      if(d1_idx >= 0 && d1_idx < ArraySize(core_d1))
        {
         d1_st    = core_d1[d1_idx];
         d1_w_har = d1_st.w_har_1d;
         d1_tsmom = d1_st.tsmom_score;
         d1_mc_z  = d1_st.sf_macro_chop_z;
         d1_slp1d = d1_st.slp_cont_1d;
        }

      SIdealInfoScores isc;
      ResetIdealInfoScores(isc);
      double x32[];
      if(BuildIdealInfo32fVector(pyr_d1, d1_st, d1_idx, pyr_h4, atr20_h4, cache_h4, h4_idx,
                                 pyr_h1_ext, vol_z_h1, cliff_den_h1, cliff_max_h1, h1_idx, x32))
        {
         scorer_ideal.Score(x32, isc);
        }

      double z_i3_v  = isc.valid ? isc.z_i3_hold    : EMPTY_VALUE;
      double z_i4r_v = isc.valid ? isc.z_i4_rev     : EMPTY_VALUE;
      double z_i4e_v = isc.valid ? isc.z_i4_exhaust : EMPTY_VALUE;
      double z_i5_v  = isc.valid ? isc.z_i5_eff     : EMPTY_VALUE;
      double cs14_ce = d1_st.valid ? CalcCs14TargetExposure(d1_st, isc.z_i4_haz, isc.z_i5_eff, 0, 0.0) : EMPTY_VALUE;

      string row = StringFormat("%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n",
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
         MtfCsvDouble(d1_slp1d,       12),
         MtfCsvDouble(h1_ext_pos,     12),
         MtfCsvDouble(h1_ext_slp,     12),
         MtfCsvDouble(z_i3_v,         12),
         MtfCsvDouble(z_i4r_v,        12),
         MtfCsvDouble(z_i4e_v,        12),
         MtfCsvDouble(z_i5_v,         12),
         MtfCsvDouble(cs14_ce,        12));
      FileWriteString(fh, row);
     }

   FileClose(fh);
   PrintFormat("Export_Parity_CSV OK v3.00: %s (%s) rows=%d range=[%s .. %s] seal=%s mode_4h=%s mode_1h=%s ideal=%s -> MQL5\\Files\\%s",
               _Symbol, tf_tok, n_chart,
               MtfFormatUtcIso(MtfBrokerToUtc(rates_chart[0].time, InpBrokerUtcOffsetHours)),
               MtfFormatUtcIso(MtfBrokerToUtc(rates_chart[n_chart - 1].time, InpBrokerUtcOffsetHours)),
               InpRespectHoldoutSeal ? "PRE_HOLDOUT" : "UNSEALED",
               model_4h.ModeLabel(), model_1h.ModeLabel(), scorer_ideal.ModeLabel(), rel_out);
  }
//+------------------------------------------------------------------+
