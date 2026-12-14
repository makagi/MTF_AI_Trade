//+------------------------------------------------------------------+
//|                                              IdealInfoScorer.mqh |
//|   CONC-INF-001 / CS-10..CS-14 Causal 32f Scale-Free Ideal Info   |
//|   Scorer + Clean Entry Veto, Sizing & Tight-Trail Policy         |
//|   Reference Truth: 190/192/194/200/run.py                        |
//+------------------------------------------------------------------+
#ifndef __MTF_AI_TRADE_IDEAL_INFO_SCORER_MQH__
#define __MTF_AI_TRADE_IDEAL_INFO_SCORER_MQH__

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>
#include <MTF_AI_Trade/Features/LogAtrAndHarRv.mqh>
#include <MTF_AI_Trade/Features/MtfBbField.mqh>
#include <MTF_AI_Trade/Features/ScaleFreeContext.mqh>
#include <MTF_AI_Trade/Execution/DailyCoreSignals.mqh>
#include <MTF_AI_Trade/Models/LinearScoreLoader.mqh>

#define MTF_IDEAL_32F_COUNT 32

struct SIdealInfo4HCacheRow
  {
   double atr5;
   double vol_z;
   double w_cont_chg3;
   double cliff_den;
   double cliff_max;
   double ribbon_spread;
   double ix_urgency;
   double abs_stoch_cont;
   double mean_abs_stoch;
   double abs_stoch_vel3;
   double abs_stoch_shear;
   double leg_log_age;
   double abs_leg_excursion;
   bool   valid;
  };

void ResetIdealInfo4HCacheRow(SIdealInfo4HCacheRow &r)
  {
   r.atr5              = EMPTY_VALUE;
   r.vol_z             = 0.0;
   r.w_cont_chg3       = EMPTY_VALUE;
   r.cliff_den         = EMPTY_VALUE;
   r.cliff_max         = EMPTY_VALUE;
   r.ribbon_spread     = EMPTY_VALUE;
   r.ix_urgency        = EMPTY_VALUE;
   r.abs_stoch_cont    = EMPTY_VALUE;
   r.mean_abs_stoch    = EMPTY_VALUE;
   r.abs_stoch_vel3    = EMPTY_VALUE;
   r.abs_stoch_shear   = EMPTY_VALUE;
   r.leg_log_age       = EMPTY_VALUE;
   r.abs_leg_excursion = EMPTY_VALUE;
   r.valid             = false;
  }

struct SIdealInfoScores
  {
   double raw_i3;
   double raw_i4_rev;
   double raw_i4_exh;
   double raw_i5_eff;
   double z_i3_hold;
   double z_i4_rev;
   double z_i4_exhaust;
   double z_i4_haz;
   double z_i5_eff;
   bool   valid;
  };

void ResetIdealInfoScores(SIdealInfoScores &s)
  {
   s.raw_i3       = EMPTY_VALUE;
   s.raw_i4_rev   = EMPTY_VALUE;
   s.raw_i4_exh   = EMPTY_VALUE;
   s.raw_i5_eff   = EMPTY_VALUE;
   s.z_i3_hold    = 0.0;
   s.z_i4_rev     = 0.0;
   s.z_i4_exhaust = 0.0;
   s.z_i4_haz     = 0.0;
   s.z_i5_eff     = 0.0;
   s.valid        = false;
  }

//+------------------------------------------------------------------+
//| Precompute causal 4H Tier-2 sub-features (F2..F5 on H4 timeline) |
//+------------------------------------------------------------------+
void Compute4HIdealCacheSeries(const MqlRates &rates_4h[],
                               const CMtfBbFieldEngine &pyr_4h,
                               const double &atr20_4h[],
                               SIdealInfo4HCacheRow &out[])
  {
   int n = ArraySize(rates_4h);
   ArrayResize(out, n);
   ArraySetAsSeries(out, false);
   for(int i = 0; i < n; i++)
      ResetIdealInfo4HCacheRow(out[i]);
   if(n <= 10 || ArraySize(atr20_4h) < n || pyr_4h.BarCount() < n)
      return;

   double lc[], lh[], ll[];
   ArrayResize(lc, n);
   ArrayResize(lh, n);
   ArrayResize(ll, n);
   for(int i = 0; i < n; i++)
     {
      lc[i] = MtfSafeLog(rates_4h[i].close);
      lh[i] = MtfSafeLog(rates_4h[i].high);
      ll[i] = MtfSafeLog(rates_4h[i].low);
     }

   double atr5[];
   CalcLogAtrSeries(rates_4h, 5, atr5);

   double vol_z4[];
   ComputeExpandingCausalZ(atr20_4h, 180, 3.0, vol_z4);

   double cliff_den[], cliff_max[];
   ComputeMultiscaleCliffDensity(lc, atr20_4h, MTF_CLIFF_4H_SCALES, 1.0, cliff_den, cliff_max);

   // F3: Ribbon SMAs {21,34,55,89,144} + Intersection pairs {(8,13)..(89,144)}
   const int rib_scales[5] = {21, 34, 55, 89, 144};
   double rib_sma[];
   ArrayResize(rib_sma, 5 * n);
   for(int rs = 0; rs < 5; rs++)
     {
      double tmp_m[];
      CalcScaleFreeSmaSeries(lc, rib_scales[rs], tmp_m);
      for(int t = 0; t < n; t++)
         rib_sma[rs * n + t] = tmp_m[t];
     }

   const int ix_ks[6] = {8, 13, 21, 34, 55, 89};
   const int ix_kl[6] = {13, 21, 34, 55, 89, 144};
   const int all_ix_sc[7] = {8, 13, 21, 34, 55, 89, 144};
   double ix_mid[], ix_vel[];
   ArrayResize(ix_mid, 7 * n);
   ArrayResize(ix_vel, 7 * n);
   for(int si = 0; si < 7; si++)
     {
      int k_sc = all_ix_sc[si];
      int d_k  = MathMax(1, (int)MathRound((double)k_sc / 5.0));
      double tmp_s[];
      CalcScaleFreeSmaSeries(lc, k_sc, tmp_s);
      for(int t = 0; t < n; t++)
        {
         ix_mid[si * n + t] = tmp_s[t];
         if(t >= d_k && MtfIsValid(tmp_s[t]) && MtfIsValid(tmp_s[t - d_k]))
            ix_vel[si * n + t] = (tmp_s[t] - tmp_s[t - d_k]) / (double)d_k;
         else
            ix_vel[si * n + t] = EMPTY_VALUE;
        }
     }

   // F4: Multi-scale Stoch_d {8,13,21,34,55,89} smoothed(3)
   const int ph_sc[6] = {8, 13, 21, 34, 55, 89};
   double st_sm[];
   ArrayResize(st_sm, 6 * n);
   for(int pi = 0; pi < 6; pi++)
     {
      int k_ph = ph_sc[pi];
      double raw_k[];
      ArrayResize(raw_k, n);
      for(int t = 0; t < n; t++)
        {
         raw_k[t] = EMPTY_VALUE;
         if(t >= k_ph - 1 && MtfIsValid(lc[t]))
           {
            double hh = -1e100, llv = 1e100;
            bool ok_w = true;
            for(int j = t - k_ph + 1; j <= t; j++)
              {
               if(!MtfIsValid(lh[j]) || !MtfIsValid(ll[j])) { ok_w = false; break; }
               if(lh[j] > hh) hh = lh[j];
               if(ll[j] < llv) llv = ll[j];
              }
            if(ok_w)
              {
               double sp = hh - llv;
               double r0 = (sp > 1e-12) ? MtfClip((lc[t] - llv) / sp, 0.0, 1.0) : 0.5;
               raw_k[t] = r0 - 0.5;
              }
           }
        }
      for(int t = 0; t < n; t++)
        {
         if(t >= 2 && MtfIsValid(raw_k[t]) && MtfIsValid(raw_k[t - 1]) && MtfIsValid(raw_k[t - 2]))
            st_sm[pi * n + t] = (raw_k[t] + raw_k[t - 1] + raw_k[t - 2]) / 3.0;
         else
            st_sm[pi * n + t] = EMPTY_VALUE;
        }
     }

   double st_cont_arr[];
   ArrayResize(st_cont_arr, n);
   for(int i = 0; i < n; i++)
      st_cont_arr[i] = EMPTY_VALUE;

   int last_flip = -1;
   int prev_sgn  = 0;

   for(int t = 0; t < n; t++)
     {
      double a4 = atr20_4h[t];
      out[t].atr5      = atr5[t];
      out[t].vol_z     = vol_z4[t];
      out[t].cliff_den = cliff_den[t];
      out[t].cliff_max = cliff_max[t];

      double wc_now  = pyr_4h.GetContinuum(t, BB_CH_WIDTH_NORM);
      double wc_prev = (t >= 3) ? pyr_4h.GetContinuum(t - 3, BB_CH_WIDTH_NORM) : EMPTY_VALUE;
      if(MtfIsValid(wc_now) && MtfIsValid(wc_prev))
         out[t].w_cont_chg3 = wc_now - wc_prev;

      // Ribbon spread
      if(MtfIsValid(a4) && a4 > 0.0)
        {
         double r_vals[5];
         int r_cnt = 0;
         double r_sum = 0.0;
         for(int rs = 0; rs < 5; rs++)
           {
            double mv = rib_sma[rs * n + t];
            if(MtfIsValid(mv))
              {
               r_vals[r_cnt] = mv;
               r_sum += mv;
               r_cnt++;
              }
           }
         if(r_cnt >= 3)
           {
            double r_mu = r_sum / (double)r_cnt;
            double var = 0.0;
            for(int q = 0; q < r_cnt; q++)
               var += (r_vals[q] - r_mu) * (r_vals[q] - r_mu);
            out[t].ribbon_spread = MathSqrt(var / (double)r_cnt) / MathMax(a4, MTF_EPS);
           }
        }

      // Intersection urgency (pairs stored by indices p, p+1 in all_ix_sc)
      if(MtfIsValid(a4))
        {
         double u_sum = 0.0;
         int    u_cnt = 0;
         for(int p = 0; p < 6; p++)
           {
            double ms = ix_mid[p * n + t];
            double ml = ix_mid[(p + 1) * n + t];
            double vs = ix_vel[p * n + t];
            double vl = ix_vel[(p + 1) * n + t];
            if(MtfIsValid(ms) && MtfIsValid(ml) && MtfIsValid(vs) && MtfIsValid(vl))
              {
               double dv = vs - vl;
               double uk = 0.0;
               if(vs * vl < 0.0 && MathAbs(dv) > 1e-10)
                 {
                  double tau = -(ms - ml) / dv;
                  double kl  = (double)ix_kl[p];
                  if(tau > 0.0 && tau <= 4.0 * kl)
                     uk = 1.0 / (1.0 + tau / kl);
                 }
               u_sum += uk;
               u_cnt++;
              }
           }
         if(u_cnt > 0)
            out[t].ix_urgency = u_sum / (double)u_cnt;
        }

      // Stoch metrics
      double s_sum = 0.0, abs_sum = 0.0;
      int    s_cnt = 0;
      double fast_s = 0.0, macro_s = 0.0;
      int    fast_c = 0, macro_c = 0;
      for(int pi = 0; pi < 6; pi++)
        {
         double sv = st_sm[pi * n + t];
         if(MtfIsValid(sv))
           {
            s_sum   += sv;
            abs_sum += MathAbs(sv);
            s_cnt++;
            if(pi < 2)  { fast_s += sv; fast_c++; }
            if(pi >= 4) { macro_s += sv; macro_c++; }
           }
        }
      if(s_cnt > 0)
        {
         double sc_v = s_sum / (double)s_cnt;
         st_cont_arr[t]        = sc_v;
         out[t].abs_stoch_cont = MathAbs(sc_v);
         out[t].mean_abs_stoch = abs_sum / (double)s_cnt;
         if(t >= 3 && MtfIsValid(st_cont_arr[t - 3]))
            out[t].abs_stoch_vel3 = MathAbs(sc_v - st_cont_arr[t - 3]);
         if(fast_c > 0 && macro_c > 0)
            out[t].abs_stoch_shear = MathAbs((fast_s / (double)fast_c) - (macro_s / (double)macro_c));
        }

      // F5 leg age & excursion
      double p_c4 = pyr_4h.GetContinuum(t, BB_CH_POS);
      if(MtfIsValid(p_c4) && MtfIsValid(a4) && MtfIsValid(lc[t]))
        {
         int sgn = (p_c4 >= 0.0) ? 1 : -1;
         if(prev_sgn == 0 || sgn != prev_sgn)
           {
            last_flip = t;
            prev_sgn  = sgn;
           }
         if(last_flip >= 0 && MtfIsValid(lc[last_flip]))
           {
            out[t].leg_log_age       = MathLog(1.0 + (double)(t - last_flip));
            out[t].abs_leg_excursion = MathAbs(lc[t] - lc[last_flip]) / MathMax(a4, MTF_EPS);
           }
        }
      out[t].valid = MtfIsValid(a4);
     }
  }

//+------------------------------------------------------------------+
//| Build exact 32-element CS-14 F_All_ScaleFree["even"] vector      |
//+------------------------------------------------------------------+
bool BuildIdealInfo32fVector(const CMtfBbFieldEngine &pyr_1d,
                             const SDailyCoreState &d1_st,
                             const int d1_idx,
                             const CMtfBbFieldEngine &pyr_4h,
                             const double &atr20_4h[],
                             const SIdealInfo4HCacheRow &cache_4h[],
                             const int h4_idx,
                             const CMtfBbFieldEngine &pyr_1h,
                             const double &h1_vol_z[],
                             const double &h1_cliff_den[],
                             const double &h1_cliff_max[],
                             const int h1_idx,
                             double &out_x32[])
  {
   ArrayResize(out_x32, MTF_IDEAL_32F_COUNT);
   ArraySetAsSeries(out_x32, false);
   if(d1_idx < 0 || d1_idx >= pyr_1d.BarCount() || !d1_st.valid ||
      h4_idx < 0 || h4_idx >= pyr_4h.BarCount() || h4_idx >= ArraySize(cache_4h) ||
      h1_idx < 0 || h1_idx >= pyr_1h.BarCount() || h1_idx >= ArraySize(h1_vol_z) ||
      h1_idx >= ArraySize(h1_cliff_den) || h1_idx >= ArraySize(h1_cliff_max))
      return false;

   SBbPyramidSummary s1d, s4, s1h;
   if(!pyr_1d.GetSummary(d1_idx, s1d) || !pyr_4h.GetSummary(h4_idx, s4) || !pyr_1h.GetSummary(h1_idx, s1h))
      return false;

   SIdealInfo4HCacheRow c4 = cache_4h[h4_idx];
   if(!c4.valid || !MtfIsValid(atr20_4h[h4_idx]) || atr20_4h[h4_idx] <= 0.0 ||
      !MtfIsValid(d1_st.har_vol_1d) || !MtfIsValid(h1_vol_z[h1_idx]))
      return false;

   // Exact order matching export_cs14_weights.py:EXPECTED_32F_NAMES
   // F1_Pyramid_Geom (0..11)
   out_x32[0]  = s1d.continuum[BB_CH_SQ_PCT];
   out_x32[1]  = s1d.continuum[BB_CH_WIDTH_NORM];
   out_x32[2]  = s4.fast[BB_CH_SQ_PCT];
   out_x32[3]  = s4.continuum[BB_CH_SQ_PCT];
   out_x32[4]  = s4.continuum[BB_CH_WIDTH_NORM];
   out_x32[5]  = s4.fast[BB_CH_EXP_RATE];
   out_x32[6]  = MathAbs(s4.continuum[BB_CH_POS]);
   out_x32[7]  = MathAbs(s4.continuum[BB_CH_SLOPE_MID]);
   out_x32[8]  = MathAbs(s4.shear[BB_CH_POS]);
   out_x32[9]  = s1h.continuum[BB_CH_SQ_PCT];
   out_x32[10] = MathAbs(s1h.continuum[BB_CH_POS]);
   out_x32[11] = MathAbs(s1h.continuum[BB_CH_SLOPE_MID]);

   // F2_Vol_Energy (12..17)
   out_x32[12] = MathLog(MathMax(d1_st.har_vol_1d, 1e-6));
   out_x32[13] = h1_vol_z[h1_idx];
   out_x32[14] = c4.vol_z;
   out_x32[15] = MathLog(MathMax(atr20_4h[h4_idx], 1e-6));
   out_x32[16] = MathLog(MathMax(c4.atr5, 1e-6) / MathMax(atr20_4h[h4_idx], 1e-6));
   out_x32[17] = c4.w_cont_chg3;

   // F3_Boundary_Memory (18..23)
   out_x32[18] = h1_cliff_den[h1_idx];
   out_x32[19] = h1_cliff_max[h1_idx];
   out_x32[20] = c4.cliff_den;
   out_x32[21] = c4.cliff_max;
   out_x32[22] = c4.ribbon_spread;
   out_x32[23] = c4.ix_urgency;

   // F4_Phase_Osc (24..27)
   out_x32[24] = c4.abs_stoch_cont;
   out_x32[25] = c4.mean_abs_stoch;
   out_x32[26] = c4.abs_stoch_vel3;
   out_x32[27] = c4.abs_stoch_shear;

   // F5_Age_Hazard (28..31)
   out_x32[28] = c4.leg_log_age;
   out_x32[29] = c4.abs_leg_excursion;
   double h1_pos_mac = MtfIsValid(s1h.macro[BB_CH_POS]) ? s1h.macro[BB_CH_POS] : s1h.effective_macro[BB_CH_POS];
   out_x32[30] = MtfIsValid(h1_pos_mac) ? (MathAbs(s1d.continuum[BB_CH_POS]) * MathAbs(h1_pos_mac)) : EMPTY_VALUE;
   out_x32[31] = (MtfIsValid(s4.fast[BB_CH_WIDTH_NORM]) && MtfIsValid(s4.continuum[BB_CH_WIDTH_NORM]))
                 ? (s4.fast[BB_CH_WIDTH_NORM] / MathMax(s4.continuum[BB_CH_WIDTH_NORM], 1e-6))
                 : EMPTY_VALUE;

   for(int i = 0; i < MTF_IDEAL_32F_COUNT; i++)
     {
      if(!MtfIsValid(out_x32[i]))
         return false;
     }
   return true;
  }

//+------------------------------------------------------------------+
//| Container holding all 4 Ideal Info weights (graceful neutral=0.0)|
//+------------------------------------------------------------------+
class CIdealInfoScorer
  {
public:
   CLinearScoreModel m_i3_hold;
   CLinearScoreModel m_i4_rev;
   CLinearScoreModel m_i4_exh;
   CLinearScoreModel m_i5_eff;

   int LoadAll(const string f_i3 = "weights_i3_hold.json",
               const string f_i4r = "weights_i4_rev.json",
               const string f_i4e = "weights_i4_exhaust.json",
               const string f_i5 = "weights_i5_eff.json")
     {
      int cnt = 0;
      if(m_i3_hold.LoadFromFile(f_i3)) cnt++;
      if(m_i4_rev.LoadFromFile(f_i4r)) cnt++;
      if(m_i4_exh.LoadFromFile(f_i4e)) cnt++;
      if(m_i5_eff.LoadFromFile(f_i5))  cnt++;
      return cnt;
     }

   int LoadedCount() const
     {
      int c = 0;
      if(m_i3_hold.IsLoaded()) c++;
      if(m_i4_rev.IsLoaded())  c++;
      if(m_i4_exh.IsLoaded())  c++;
      if(m_i5_eff.IsLoaded())  c++;
      return c;
     }

   string ModeLabel() const
     {
      return StringFormat("IDEAL:%d/4", LoadedCount());
     }

   bool Score(const double &x32[], SIdealInfoScores &out) const
     {
      ResetIdealInfoScores(out);
      if(ArraySize(x32) < MTF_IDEAL_32F_COUNT)
         return false;
      for(int i = 0; i < MTF_IDEAL_32F_COUNT; i++)
        {
         if(!MtfIsValid(x32[i]))
            return false;
        }
      out.raw_i3       = m_i3_hold.Predict(x32);
      out.raw_i4_rev   = m_i4_rev.Predict(x32);
      out.raw_i4_exh   = m_i4_exh.Predict(x32);
      out.raw_i5_eff   = m_i5_eff.Predict(x32);
      out.z_i3_hold    = m_i3_hold.PredictZ(x32, 3.0);
      out.z_i4_rev     = m_i4_rev.PredictZ(x32, 3.0);
      out.z_i4_exhaust = m_i4_exh.PredictZ(x32, 3.0);
      out.z_i4_haz     = 0.5 * out.z_i4_rev + 0.5 * out.z_i4_exhaust;
      out.z_i5_eff     = m_i5_eff.PredictZ(x32, 3.0);
      out.valid        = true;
      return true;
     }
  };

//+------------------------------------------------------------------+
//| CS-14 Clean Policy Functions matching 200/run.py 1:1             |
//+------------------------------------------------------------------+
bool EvalCs14EntryVeto(const double pos_c1h,
                       const double slp_c1h,
                       const double cliff_den_1h,
                       const double opp_wall_lg,
                       const double opp_wall_sh,
                       const int d_val)
  {
   if(d_val != 1 && d_val != -1)
      return true;
   double d = (double)d_val;
   if(MtfIsValid(pos_c1h) && MtfIsValid(slp_c1h) && (d * pos_c1h < -0.25) && (d * slp_c1h < 0.0))
      return true;
   if(MtfIsValid(cliff_den_1h) && cliff_den_1h > 0.50)
      return true;
   double ow = (d_val == 1) ? opp_wall_lg : opp_wall_sh;
   if(MtfIsValid(ow) && ow >= 0.375)
      return true;
   return false;
  }

double CalcCs14R3Weight(const double z_i3_hold, const double z_i4_rev, const double z_i5_eff)
  {
   double z3 = MtfIsValid(z_i3_hold) ? z_i3_hold : 0.0;
   double z4 = MtfIsValid(z_i4_rev)  ? z_i4_rev  : 0.0;
   double z5 = MtfIsValid(z_i5_eff)  ? z_i5_eff  : 0.0;
   double w0 = MtfClip(1.0 + 0.25 * z3 - 0.30 * z4, 0.40, 1.40);
   double mc = MtfClip(1.0 + 0.30 * MathMin(0.0, z5), 0.40, 1.00);
   return MtfClip(w0 * mc, 0.30, 1.40);
  }

double CalcCs14TrailK(const double z_i4_rev, const double z_i4_exhaust)
  {
   double zr = MtfIsValid(z_i4_rev)     ? z_i4_rev     : 0.0;
   double ze = MtfIsValid(z_i4_exhaust) ? z_i4_exhaust : 0.0;
   if(zr > 0.75 || ze > 1.0)
      return 3.5;
   return 6.0;
  }

#endif // __MTF_AI_TRADE_IDEAL_INFO_SCORER_MQH__
//+------------------------------------------------------------------+
