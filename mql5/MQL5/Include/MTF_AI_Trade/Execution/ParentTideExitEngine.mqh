//+------------------------------------------------------------------+
//|                                        ParentTideExitEngine.mqh  |
//|   CS-14 (K-144..K-145) Dynamic 1D Parent-Tide Structural Exit    |
//|   Lifecycle: ZERO 4h_sa_flip, ZERO SA_1DShield, 100% Causal      |
//+------------------------------------------------------------------+
#ifndef __MTF_AI_TRADE_PARENT_TIDE_EXIT_ENGINE_MQH__
#define __MTF_AI_TRADE_PARENT_TIDE_EXIT_ENGINE_MQH__

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>

enum ENUM_CS14_PROFILE
  {
   CS14_PROFILE_P1_LS10_CURV     = 0,  // Full Calmar 5.09: LSwing +/-1.0 ATR + CurvRoll(k=3.5, all) + DynTide PyrFlip
   CS14_PROFILE_P2_NOLS_CURVWITH = 1   // B26Cal 3.65, B26 +100.59%, L/S Both > 0: NoLS + CurvRoll(k=3.5, with_tide) + DynTide PyrFlip
  };

enum ENUM_CS14_EXIT_REASON
  {
   CS14_EXIT_NONE        = 0,
   CS14_EXIT_1M_CHAND    = 1,
   CS14_EXIT_1M_LSWING   = 2,
   CS14_EXIT_4H_PYR_FLIP = 3
  };

string Cs14ExitReasonToString(const ENUM_CS14_EXIT_REASON reason)
  {
   switch(reason)
     {
      case CS14_EXIT_1M_CHAND:    return "1m_chand";
      case CS14_EXIT_1M_LSWING:   return "1m_lswing_inv";
      case CS14_EXIT_4H_PYR_FLIP: return "4h_pyr_flip";
      default:                    return "none";
     }
  }

string Cs14ProfileToString(const ENUM_CS14_PROFILE prof)
  {
   return (prof == CS14_PROFILE_P1_LS10_CURV) ? "P1_LS10_Curv" : "P2_NoLS_CurvWith";
  }

//+------------------------------------------------------------------+
//| Causal 4H position manager matching sim_4h_sleeve_cs14 1:1       |
//+------------------------------------------------------------------+
class CParentTidePosition
  {
private:
   ENUM_CS14_PROFILE     m_profile;
   double                m_l_swing_buf_atr;
   double                m_curv_roll_k;
   bool                  m_open;
   int                   m_dir;
   datetime              m_entry_time;
   double                m_entry_log;
   double                m_ext_log;
   double                m_l_rev_log;
   bool                  m_has_l_stop;
   double                m_l_stop_log;
   double                m_entry_atr_4h;
   double                m_weight;
   double                m_last_eff_stop_log;
   double                m_last_k_cur;
   datetime              m_last_exit_time;
   double                m_last_exit_px;
   ENUM_CS14_EXIT_REASON m_last_exit_reason;

public:
   CParentTidePosition()
     {
      m_profile          = CS14_PROFILE_P2_NOLS_CURVWITH;
      m_l_swing_buf_atr  = 1.0;
      m_curv_roll_k      = 3.5;
      m_last_exit_time   = 0;
      m_last_exit_px     = EMPTY_VALUE;
      m_last_exit_reason = CS14_EXIT_NONE;
      ResetOpen();
     }

   void ResetOpen()
     {
      m_open              = false;
      m_dir               = 0;
      m_entry_time        = 0;
      m_entry_log         = EMPTY_VALUE;
      m_ext_log           = EMPTY_VALUE;
      m_l_rev_log         = EMPTY_VALUE;
      m_has_l_stop        = false;
      m_l_stop_log        = EMPTY_VALUE;
      m_entry_atr_4h      = EMPTY_VALUE;
      m_weight            = 1.0;
      m_last_eff_stop_log = EMPTY_VALUE;
      m_last_k_cur        = 6.0;
     }

   void Configure(const ENUM_CS14_PROFILE prof = CS14_PROFILE_P2_NOLS_CURVWITH,
                  const double l_swing_buf_atr = 1.0,
                  const double curv_roll_k = 3.5)
     {
      m_profile         = prof;
      m_l_swing_buf_atr = l_swing_buf_atr;
      m_curv_roll_k     = curv_roll_k;
     }

   void CopyFrom(const CParentTidePosition &src)
     {
      m_profile           = src.m_profile;
      m_l_swing_buf_atr   = src.m_l_swing_buf_atr;
      m_curv_roll_k       = src.m_curv_roll_k;
      m_open              = src.m_open;
      m_dir               = src.m_dir;
      m_entry_time        = src.m_entry_time;
      m_entry_log         = src.m_entry_log;
      m_ext_log           = src.m_ext_log;
      m_l_rev_log         = src.m_l_rev_log;
      m_has_l_stop        = src.m_has_l_stop;
      m_l_stop_log        = src.m_l_stop_log;
      m_entry_atr_4h      = src.m_entry_atr_4h;
      m_weight            = src.m_weight;
      m_last_eff_stop_log = src.m_last_eff_stop_log;
      m_last_k_cur        = src.m_last_k_cur;
      m_last_exit_time    = src.m_last_exit_time;
      m_last_exit_px      = src.m_last_exit_px;
      m_last_exit_reason  = src.m_last_exit_reason;
     }

   bool                  IsOpen()          const { return m_open; }
   int                   Dir()             const { return m_dir; }
   double                Weight()          const { return m_weight; }
   double                LastKCur()        const { return m_last_k_cur; }
   datetime              LastExitTime()    const { return m_last_exit_time; }
   double                LastExitPrice()   const { return m_last_exit_px; }
   ENUM_CS14_EXIT_REASON LastExitReason()  const { return m_last_exit_reason; }

   double RunningMfeAtr() const
     {
      if(!m_open || !MtfIsValid(m_ext_log) || !MtfIsValid(m_entry_log) || !MtfIsValid(m_entry_atr_4h))
         return 0.0;
      return (double)m_dir * (m_ext_log - m_entry_log) / MathMax(m_entry_atr_4h, MTF_EPS);
     }

   double CurrentStopPrice() const
     {
      return (m_open && MtfIsValid(m_last_eff_stop_log)) ? MtfSafeExp(m_last_eff_stop_log) : EMPTY_VALUE;
     }

   double LSwingStopPrice() const
     {
      return (m_open && m_has_l_stop && MtfIsValid(m_l_stop_log)) ? MtfSafeExp(m_l_stop_log) : EMPTY_VALUE;
     }

   bool Open(const int dir,
             const datetime entry_time,
             const double entry_px_log,
             const double l_rev_log,
             const double entry_atr_4h,
             const double weight)
     {
      if((dir != 1 && dir != -1) || !MtfIsValid(entry_px_log) || !MtfIsValid(l_rev_log) ||
         !MtfIsValid(entry_atr_4h) || entry_atr_4h <= 0.0)
         return false;

      m_open         = true;
      m_dir          = dir;
      m_entry_time   = entry_time;
      m_entry_log    = entry_px_log;
      m_ext_log      = entry_px_log;
      m_l_rev_log    = l_rev_log;
      m_entry_atr_4h = entry_atr_4h;
      m_weight       = weight;
      m_has_l_stop   = (m_profile == CS14_PROFILE_P1_LS10_CURV);
      m_l_stop_log   = m_has_l_stop ? (l_rev_log - (double)dir * m_l_swing_buf_atr * entry_atr_4h) : EMPTY_VALUE;
      m_last_k_cur   = 6.0;
      double c_init  = (dir == 1) ? (entry_px_log - m_last_k_cur * entry_atr_4h) : (entry_px_log + m_last_k_cur * entry_atr_4h);
      if(m_has_l_stop)
         m_last_eff_stop_log = (dir == 1) ? MathMax(c_init, m_l_stop_log) : MathMin(c_init, m_l_stop_log);
      else
         m_last_eff_stop_log = c_init;
      return true;
     }

   //--- Closed 1M bar scan: dynamic Chandelier (+CurvRoll) + optional L_swing stop
   bool StepClosedM1Bar(const MqlRates &closed_bar,
                        const double k_chand_i4,
                        const double curv_cont_4h_prev,
                        const bool with_1d_tide_prev,
                        double &out_exit_px,
                        ENUM_CS14_EXIT_REASON &out_reason)
     {
      out_exit_px = EMPTY_VALUE;
      out_reason  = CS14_EXIT_NONE;
      if(!m_open)
         return false;

      double op_m = MtfSafeLog(closed_bar.open);
      double hi_m = MtfSafeLog(closed_bar.high);
      double lo_m = MtfSafeLog(closed_bar.low);
      if(!MtfIsValid(op_m) || !MtfIsValid(hi_m) || !MtfIsValid(lo_m))
         return false;

      double run_mfe = RunningMfeAtr();
      double k_cur   = MtfIsValid(k_chand_i4) ? k_chand_i4 : 6.0;
      if(run_mfe >= 2.5 && MtfIsValid(curv_cont_4h_prev) && ((double)m_dir * curv_cont_4h_prev < 0.0))
        {
         bool apply_curv = (m_profile == CS14_PROFILE_P1_LS10_CURV) ? true : with_1d_tide_prev;
         if(apply_curv)
            k_cur = MathMin(k_cur, m_curv_roll_k);
        }
      m_last_k_cur = k_cur;

      double k_atr = k_cur * m_entry_atr_4h;
      if(m_dir == 1)
        {
         if(hi_m > m_ext_log)
            m_ext_log = hi_m;
         double chand_stop = m_ext_log - k_atr;
         double eff_stop   = m_has_l_stop ? MathMax(chand_stop, m_l_stop_log) : chand_stop;
         m_last_eff_stop_log = eff_stop;
         if(lo_m <= eff_stop)
           {
            double fill_log   = MathMin(op_m, eff_stop);
            out_exit_px        = MtfSafeExp(fill_log);
            out_reason         = (m_has_l_stop && m_l_stop_log >= chand_stop) ? CS14_EXIT_1M_LSWING : CS14_EXIT_1M_CHAND;
            m_last_exit_time   = (datetime)((long)closed_bar.time + 60L);
            m_last_exit_px     = out_exit_px;
            m_last_exit_reason = out_reason;
            ResetOpen();
            return true;
           }
        }
      else
        {
         if(lo_m < m_ext_log)
            m_ext_log = lo_m;
         double chand_stop = m_ext_log + k_atr;
         double eff_stop   = m_has_l_stop ? MathMin(chand_stop, m_l_stop_log) : chand_stop;
         m_last_eff_stop_log = eff_stop;
         if(hi_m >= eff_stop)
           {
            double fill_log   = MathMax(op_m, eff_stop);
            out_exit_px        = MtfSafeExp(fill_log);
            out_reason         = (m_has_l_stop && m_l_stop_log <= chand_stop) ? CS14_EXIT_1M_LSWING : CS14_EXIT_1M_CHAND;
            m_last_exit_time   = (datetime)((long)closed_bar.time + 60L);
            m_last_exit_px     = out_exit_px;
            m_last_exit_reason = out_reason;
            ResetOpen();
            return true;
           }
        }
      return false;
     }

   //--- Closed 4H bar check: DynTide counter-tide 4h_pyr_flip
   bool OnClosed4HBar(const datetime h4_close_time,
                      const double exit_ref_px,
                      const double pos_cont_4h,
                      const double slp_cont_4h,
                      const bool with_1d_tide_now,
                      double &out_exit_px,
                      ENUM_CS14_EXIT_REASON &out_reason)
     {
      out_exit_px = EMPTY_VALUE;
      out_reason  = CS14_EXIT_NONE;
      if(!m_open || h4_close_time < m_entry_time)
         return false;

      if(!with_1d_tide_now && MtfIsValid(pos_cont_4h) && MtfIsValid(slp_cont_4h) &&
         ((double)m_dir * pos_cont_4h < 0.0) && ((double)m_dir * slp_cont_4h < 0.0))
        {
         out_exit_px        = MtfIsValid(exit_ref_px) ? exit_ref_px : EMPTY_VALUE;
         out_reason         = CS14_EXIT_4H_PYR_FLIP;
         m_last_exit_time   = h4_close_time;
         m_last_exit_px     = out_exit_px;
         m_last_exit_reason = out_reason;
         ResetOpen();
         return true;
        }
      return false;
     }
  };

#endif // __MTF_AI_TRADE_PARENT_TIDE_EXIT_ENGINE_MQH__
//+------------------------------------------------------------------+
