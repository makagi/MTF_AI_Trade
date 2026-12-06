//+------------------------------------------------------------------+
//|                                              FourLayerScorer.mqh |
//|   Headless 4H FS5, 1H VolInter+4H Blend & 1M 19f Feature Builders |
//+------------------------------------------------------------------+
#ifndef __MTF_AI_TRADE_FOUR_LAYER_SCORER_MQH__
#define __MTF_AI_TRADE_FOUR_LAYER_SCORER_MQH__

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>
#include <MTF_AI_Trade/Features/MtfBbField.mqh>
#include <MTF_AI_Trade/Features/DropoutAndSwingLevels.mqh>
#include <MTF_AI_Trade/Features/Micro1mTiming.mqh>
#include <MTF_AI_Trade/Models/LinearScoreLoader.mqh>

//+------------------------------------------------------------------+
//| Build 5-element odd feature vector for Global_4H_FS5             |
//| [pos_cont, slope_cont, slope_root, curv_cont, n55_drop_norm]     |
//+------------------------------------------------------------------+
bool Build4HOddFs5Vector(const CMtfBbFieldEngine &pyr_4h,
                         const SReversalLevels4H &lv4,
                         const int h4_idx,
                         double &out_x5[])
  {
   ArrayResize(out_x5, 5);
   ArraySetAsSeries(out_x5, false);
   if(h4_idx < 0 || h4_idx >= pyr_4h.BarCount())
      return false;

   double pos_c  = pyr_4h.GetContinuum(h4_idx, BB_CH_POS);
   double slp_c  = pyr_4h.GetContinuum(h4_idx, BB_CH_SLOPE_MID);
   double slp_r  = pyr_4h.GetRoot(h4_idx, BB_CH_SLOPE_MID);
   double crv_c  = pyr_4h.GetContinuum(h4_idx, BB_CH_CURV_MID);
   double d_drop = lv4.n55_d_dropout;
   double atr20  = lv4.atr20;
   if(!MtfIsValid(pos_c) || !MtfIsValid(slp_c) || !MtfIsValid(slp_r) ||
      !MtfIsValid(crv_c) || !MtfIsValid(d_drop) || !MtfIsValid(atr20) || atr20 <= 0.0)
      return false;

   out_x5[0] = pos_c;
   out_x5[1] = slp_c;
   out_x5[2] = slp_r;
   out_x5[3] = crv_c;
   out_x5[4] = d_drop / (MathSqrt(55.0) * atr20 + MTF_EPS);
   return true;
  }

//+------------------------------------------------------------------+
//| Compute 4H SA score (Global_4H_FS5 if loaded, else continuum slp)|
//+------------------------------------------------------------------+
double Compute4HSaScore(const CLinearScoreModel &model_4h,
                        const CMtfBbFieldEngine &pyr_4h,
                        const SReversalLevels4H &lv4,
                        const int h4_idx)
  {
   double x5[];
   if(model_4h.IsLoaded() && model_4h.FeatureCount() == 5 &&
      Build4HOddFs5Vector(pyr_4h, lv4, h4_idx, x5))
     {
      double pred = model_4h.Predict(x5);
      if(MtfIsValid(pred))
         return pred;
     }
   if(h4_idx >= 0 && h4_idx < pyr_4h.BarCount())
      return pyr_4h.GetContinuum(h4_idx, BB_CH_SLOPE_MID);
   return EMPTY_VALUE;
  }

//+------------------------------------------------------------------+
//| Build 10-element odd vector for 1H VolInter [X_odd5, X_odd5*vz]  |
//+------------------------------------------------------------------+
bool Build1HVolInterVector(const CMtfBbFieldEngine &pyr_1h,
                           const double &d_drop55_1h[],
                           const double &atr20_1h[],
                           const double &h1_vol_z[],
                           const int h1_idx,
                           double &out_x10[])
  {
   ArrayResize(out_x10, 10);
   ArraySetAsSeries(out_x10, false);
   if(h1_idx < 0 || h1_idx >= pyr_1h.BarCount() ||
      h1_idx >= ArraySize(d_drop55_1h) || h1_idx >= ArraySize(atr20_1h) ||
      h1_idx >= ArraySize(h1_vol_z))
      return false;

   double pos_c  = pyr_1h.GetContinuum(h1_idx, BB_CH_POS);
   double slp_c  = pyr_1h.GetContinuum(h1_idx, BB_CH_SLOPE_MID);
   double slp_r  = pyr_1h.GetRoot(h1_idx, BB_CH_SLOPE_MID);
   double crv_c  = pyr_1h.GetContinuum(h1_idx, BB_CH_CURV_MID);
   double d_drop = d_drop55_1h[h1_idx];
   double atr20  = atr20_1h[h1_idx];
   double vz     = h1_vol_z[h1_idx];

   if(!MtfIsValid(pos_c) || !MtfIsValid(slp_c) || !MtfIsValid(slp_r) ||
      !MtfIsValid(crv_c) || !MtfIsValid(d_drop) || !MtfIsValid(atr20) ||
      !MtfIsValid(vz) || atr20 <= 0.0)
      return false;

   double drop_norm = d_drop / (MathSqrt(55.0) * atr20 + MTF_EPS);
   out_x10[0] = pos_c;
   out_x10[1] = slp_c;
   out_x10[2] = slp_r;
   out_x10[3] = crv_c;
   out_x10[4] = drop_norm;
   for(int j = 0; j < 5; j++)
      out_x10[5 + j] = out_x10[j] * vz;
   return true;
  }

//+------------------------------------------------------------------+
//| Compute CS-06 1H Blend score: 0.5*(1H_VI/0.03) + 0.5*(4H/0.03)   |
//+------------------------------------------------------------------+
double Compute1HBlendScore(const CLinearScoreModel &model_1h,
                           const CMtfBbFieldEngine &pyr_1h,
                           const double &d_drop55_1h[],
                           const double &atr20_1h[],
                           const double &h1_vol_z[],
                           const int h1_idx,
                           const double h4_sa_score)
  {
   double h1_vi = EMPTY_VALUE;
   double x10[];
   if(model_1h.IsLoaded() && model_1h.FeatureCount() == 10 &&
      Build1HVolInterVector(pyr_1h, d_drop55_1h, atr20_1h, h1_vol_z, h1_idx, x10))
     {
      h1_vi = model_1h.Predict(x10);
     }
   if(!MtfIsValid(h1_vi) && h1_idx >= 0 && h1_idx < pyr_1h.BarCount())
      h1_vi = pyr_1h.GetContinuum(h1_idx, BB_CH_SLOPE_MID);

   if(MtfIsValid(h1_vi) && MtfIsValid(h4_sa_score))
      return 0.5 * (h1_vi / 0.03) + 0.5 * (h4_sa_score / 0.03);
   return h1_vi;
  }

//+------------------------------------------------------------------+
//| Build 19-element CS-05D/CS-06 vector at 1M touch                 |
//| [14 M1 micro + 4 4H even context + h1_vol_z]                     |
//+------------------------------------------------------------------+
bool Build1M19fVector(const SMicro1mFeatures &micro,
                      const int dir,
                      const double h4_sa_score,
                      const CMtfBbFieldEngine &pyr_4h,
                      const SReversalLevels4H &lv4,
                      const int h4_idx,
                      const double h1_vol_z,
                      double &out_x19[])
  {
   ArrayResize(out_x19, 19);
   ArraySetAsSeries(out_x19, false);
   if(!micro.valid || (dir != 1 && dir != -1) || !MtfIsValid(h4_sa_score) ||
      h4_idx < 0 || h4_idx >= pyr_4h.BarCount() || !lv4.valid)
      return false;

   double x14[];
   MicroFeaturesToArray(micro, x14);
   for(int i = 0; i < 14; i++)
     {
      if(!MtfIsValid(x14[i]))
         return false;
      out_x19[i] = x14[i];
     }

   double d         = (double)dir;
   double h4_pos    = pyr_4h.GetContinuum(h4_idx, BB_CH_POS);
   double h4_w_root = pyr_4h.GetRoot(h4_idx, BB_CH_WIDTH_NORM);
   double h4_drop   = lv4.n55_d_dropout;
   double atr4      = MathMax(lv4.atr20, MTF_EPS);
   if(!MtfIsValid(h4_pos) || !MtfIsValid(h4_w_root) || !MtfIsValid(h4_drop) || !MtfIsValid(lv4.atr20))
      return false;

   out_x19[14] = d * h4_sa_score;
   out_x19[15] = d * h4_pos;
   out_x19[16] = h4_w_root;
   out_x19[17] = d * h4_drop / (MathSqrt(55.0) * atr4 + MTF_EPS);
   out_x19[18] = MtfIsValid(h1_vol_z) ? h1_vol_z : 0.0;
   return true;
  }

//+------------------------------------------------------------------+
//| Predict 1M hold probability (19f LogReg, or 14f fallback)        |
//+------------------------------------------------------------------+
double Compute1MHoldProb(const CLinearScoreModel &model_1m,
                         const SMicro1mFeatures &micro,
                         const int dir,
                         const double h4_sa_score,
                         const CMtfBbFieldEngine &pyr_4h,
                         const SReversalLevels4H &lv4,
                         const int h4_idx,
                         const double h1_vol_z)
  {
   if(!model_1m.IsLoaded() || !micro.valid)
      return EMPTY_VALUE;

   if(model_1m.FeatureCount() >= 19)
     {
      double x19[];
      if(Build1M19fVector(micro, dir, h4_sa_score, pyr_4h, lv4, h4_idx, h1_vol_z, x19))
         return model_1m.Predict(x19);
      return EMPTY_VALUE;
     }

   if(model_1m.FeatureCount() == 14)
     {
      double x14[];
      MicroFeaturesToArray(micro, x14);
      return model_1m.Predict(x14);
     }
   return EMPTY_VALUE;
  }

#endif // __MTF_AI_TRADE_FOUR_LAYER_SCORER_MQH__
//+------------------------------------------------------------------+
