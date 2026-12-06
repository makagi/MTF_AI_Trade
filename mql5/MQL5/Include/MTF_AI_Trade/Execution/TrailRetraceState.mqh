//+------------------------------------------------------------------+
//|                                            TrailRetraceState.mqh |
//|   K-125 Dynamic Trail-Retrace State Machine (CS-05D Parity)      |
//|   Reference Truth: 177-cs05d/.../run.py:simulate_trail_retrace_1m|
//+------------------------------------------------------------------+
#ifndef __MTF_AI_TRADE_TRAIL_RETRACE_STATE_MQH__
#define __MTF_AI_TRADE_TRAIL_RETRACE_STATE_MQH__

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>

enum ENUM_TRAIL_PHASE
  {
   TRAIL_IDLE             = 0,
   TRAIL_WATCHING_CONFIRM = 1,
   TRAIL_TRAILING         = 2,
   TRAIL_TOUCHED          = 3,
   TRAIL_EXPIRED          = 4
  };

struct STrailRetraceState
  {
   ENUM_TRAIL_PHASE phase;
   int              dir;                  // +1 Long, -1 Short, 0 None
   datetime         cand_h4_time;
   datetime         watch_start_time;
   double           l_rev;                // Log-price reversal level
   double           atr_4h;               // Log ATR(20) on completed 4H bar
   double           delta_conf;
   double           d_trail;
   double           confirm_level;        // l_rev + dir * delta_conf * atr_4h (log)
   int              bars_in_confirm;
   datetime         confirm_time;
   double           px_imm;               // Log-price immediate confirm fill
   double           extreme_ext;          // Log-price running extreme from j_brk .. u-1
   double           l_ent;                // Log-price dynamic trail level
   bool             is_unpinned;
   int              bars_in_retrace;
   datetime         touch_time;
   double           l_touch;
   double           px_fill;
   double           entry_improv_atr;
   double           trail_lift_atr;
   double           pre_fill_impulse_atr;
   int              pullback_mins;
  };

void ResetTrailRetraceState(STrailRetraceState &s)
  {
   s.phase                = TRAIL_IDLE;
   s.dir                  = 0;
   s.cand_h4_time         = 0;
   s.watch_start_time     = 0;
   s.l_rev                = EMPTY_VALUE;
   s.atr_4h               = EMPTY_VALUE;
   s.delta_conf           = 0.75;
   s.d_trail              = 0.50;
   s.confirm_level        = EMPTY_VALUE;
   s.bars_in_confirm      = 0;
   s.confirm_time         = 0;
   s.px_imm               = EMPTY_VALUE;
   s.extreme_ext          = EMPTY_VALUE;
   s.l_ent                = EMPTY_VALUE;
   s.is_unpinned          = false;
   s.bars_in_retrace      = 0;
   s.touch_time           = 0;
   s.l_touch              = EMPTY_VALUE;
   s.px_fill              = EMPTY_VALUE;
   s.entry_improv_atr     = EMPTY_VALUE;
   s.trail_lift_atr       = EMPTY_VALUE;
   s.pre_fill_impulse_atr = EMPTY_VALUE;
   s.pullback_mins        = 0;
  }

string TrailPhaseToString(const ENUM_TRAIL_PHASE ph)
  {
   switch(ph)
     {
      case TRAIL_IDLE:             return "IDLE";
      case TRAIL_WATCHING_CONFIRM: return "CONFIRM";
      case TRAIL_TRAILING:         return "TRAILING";
      case TRAIL_TOUCHED:          return "TOUCHED";
      case TRAIL_EXPIRED:          return "EXPIRED";
      default:                     return "UNKNOWN";
     }
  }

//+------------------------------------------------------------------+
//| Deterministic state machine for causal 1M trail-retrace          |
//+------------------------------------------------------------------+
class CTrailRetraceMachine
  {
private:
   STrailRetraceState m_state;
   double             m_delta_conf;
   double             m_d_trail;
   int                m_max_confirm_bars;
   int                m_max_retrace_bars;

   void RecomputeTrailLevel()
     {
      if(m_state.dir == 1)
         m_state.l_ent = MathMax(m_state.l_rev, m_state.extreme_ext - m_d_trail * m_state.atr_4h);
      else if(m_state.dir == -1)
         m_state.l_ent = MathMin(m_state.l_rev, m_state.extreme_ext + m_d_trail * m_state.atr_4h);
      else
         m_state.l_ent = EMPTY_VALUE;

      if(MtfIsValid(m_state.l_ent) && MtfIsValid(m_state.l_rev) && MtfIsValid(m_state.atr_4h))
         m_state.is_unpinned = ((double)m_state.dir * (m_state.l_ent - m_state.l_rev) > 1e-6 * m_state.atr_4h);
      else
         m_state.is_unpinned = false;
     }

public:
   CTrailRetraceMachine()
     {
      m_delta_conf       = 0.75;
      m_d_trail          = 0.50;
      m_max_confirm_bars = 1440;
      m_max_retrace_bars = 1440;
      ResetTrailRetraceState(m_state);
     }

   void Configure(const double delta_conf = 0.75,
                  const double d_trail = 0.50,
                  const int max_confirm_bars = 1440,
                  const int max_retrace_bars = 1440)
     {
      m_delta_conf       = delta_conf;
      m_d_trail          = d_trail;
      m_max_confirm_bars = MathMax(1, max_confirm_bars);
      m_max_retrace_bars = MathMax(1, max_retrace_bars);
      m_state.delta_conf = m_delta_conf;
      m_state.d_trail    = m_d_trail;
     }

   void Reset()
     {
      ResetTrailRetraceState(m_state);
      m_state.delta_conf = m_delta_conf;
      m_state.d_trail    = m_d_trail;
     }

   STrailRetraceState GetState() const { return m_state; }
   void SetState(const STrailRetraceState &s) { m_state = s; }
   ENUM_TRAIL_PHASE Phase() const { return m_state.phase; }

   bool StartCandidate(const int dir,
                       const datetime cand_h4_time,
                       const datetime watch_start_time,
                       const double l_rev,
                       const double atr_4h)
     {
      if((dir != 1 && dir != -1) || !MtfIsValid(l_rev) || !MtfIsValid(atr_4h) || atr_4h <= 0.0)
         return false;

      ResetTrailRetraceState(m_state);
      m_state.phase            = TRAIL_WATCHING_CONFIRM;
      m_state.dir              = dir;
      m_state.cand_h4_time     = cand_h4_time;
      m_state.watch_start_time = watch_start_time;
      m_state.l_rev            = l_rev;
      m_state.atr_4h           = atr_4h;
      m_state.delta_conf       = m_delta_conf;
      m_state.d_trail          = m_d_trail;
      m_state.confirm_level    = l_rev + (double)dir * m_delta_conf * atr_4h;
      return true;
     }

   //+------------------------------------------------------------------+
   //| Step strictly on a completed M1 bar                              |
   //+------------------------------------------------------------------+
   ENUM_TRAIL_PHASE StepClosedM1Bar(const MqlRates &bar)
     {
      if(m_state.phase == TRAIL_IDLE || m_state.phase == TRAIL_TOUCHED || m_state.phase == TRAIL_EXPIRED)
         return m_state.phase;

      double lo = MtfSafeLog(bar.open);
      double lh = MtfSafeLog(bar.high);
      double ll = MtfSafeLog(bar.low);
      if(!MtfIsValid(lo) || !MtfIsValid(lh) || !MtfIsValid(ll))
         return m_state.phase;

      if(m_state.phase == TRAIL_WATCHING_CONFIRM)
        {
         m_state.bars_in_confirm++;
         bool hit = (m_state.dir == 1)
                    ? (lh >= m_state.confirm_level - MTF_TOUCH_TOL)
                    : (ll <= m_state.confirm_level + MTF_TOUCH_TOL);
         if(hit)
           {
            m_state.phase        = TRAIL_TRAILING;
            m_state.confirm_time = bar.time;
            m_state.px_imm       = (m_state.dir == 1)
                                   ? MathMax(lo, m_state.confirm_level)
                                   : MathMin(lo, m_state.confirm_level);
            m_state.extreme_ext  = (m_state.dir == 1) ? lh : ll;
            m_state.bars_in_retrace = 0;
            RecomputeTrailLevel();
            return m_state.phase;
           }

         if(m_state.bars_in_confirm >= m_max_confirm_bars)
            m_state.phase = TRAIL_EXPIRED;
         return m_state.phase;
        }

      if(m_state.phase == TRAIL_TRAILING)
        {
         m_state.bars_in_retrace++;

         // 1. Causal touch check using extreme up to bar u - 1 (current m_state.l_ent)
         bool touched = (m_state.dir == 1)
                        ? (ll <= m_state.l_ent + MTF_TOUCH_TOL)
                        : (lh >= m_state.l_ent - MTF_TOUCH_TOL);
         if(touched)
           {
            double l_touch = m_state.l_ent;
            double px_fill = (m_state.dir == 1)
                             ? MathMin(lo, l_touch)
                             : MathMax(lo, l_touch);
            double atr_safe = MathMax(m_state.atr_4h, MTF_EPS);

            m_state.phase                = TRAIL_TOUCHED;
            m_state.touch_time           = bar.time;
            m_state.l_touch              = l_touch;
            m_state.px_fill              = px_fill;
            m_state.is_unpinned          = ((double)m_state.dir * (l_touch - m_state.l_rev) > 1e-6 * m_state.atr_4h);
            m_state.entry_improv_atr     = (m_state.px_imm - px_fill) * (double)m_state.dir / atr_safe;
            m_state.trail_lift_atr       = (double)m_state.dir * (l_touch - m_state.l_rev) / atr_safe;
            m_state.pre_fill_impulse_atr = (double)m_state.dir * (m_state.extreme_ext - m_state.l_rev) / atr_safe;
            m_state.pullback_mins        = m_state.bars_in_retrace;
            return m_state.phase;
           }

         // 2. Not touched: update running extreme & trail level for bar u + 1
         if(m_state.dir == 1)
           {
            if(lh > m_state.extreme_ext)
               m_state.extreme_ext = lh;
           }
         else
           {
            if(ll < m_state.extreme_ext)
               m_state.extreme_ext = ll;
           }
         RecomputeTrailLevel();

         if(m_state.bars_in_retrace >= m_max_retrace_bars)
            m_state.phase = TRAIL_EXPIRED;
         return m_state.phase;
        }

      return m_state.phase;
     }

   //+------------------------------------------------------------------+
   //| Non-mutating peek on forming bar 0 for live HUD preview only     |
   //+------------------------------------------------------------------+
   STrailRetraceState PeekFormingM1Bar(const MqlRates &forming_bar) const
     {
      CTrailRetraceMachine copy_machine;
      copy_machine.Configure(m_delta_conf, m_d_trail, m_max_confirm_bars, m_max_retrace_bars);
      copy_machine.SetState(m_state);
      copy_machine.StepClosedM1Bar(forming_bar);
      return copy_machine.GetState();
     }
  };

//+------------------------------------------------------------------+
//| Batch simulator matching 177-cs05d/run.py:simulate_trail_retrace |
//+------------------------------------------------------------------+
STrailRetraceState SimulateTrailRetrace1M(const MqlRates &rates_1m[],
                                          const double l_rev,
                                          const double atr_4h,
                                          const int d_val,
                                          const double delta_conf,
                                          const double d_trail,
                                          const int i0,
                                          const int i_brk_lim,
                                          const int max_ret_bars)
  {
   CTrailRetraceMachine m;
   m.Configure(delta_conf, d_trail, MathMax(1, i_brk_lim - i0), max_ret_bars);
   STrailRetraceState out;
   ResetTrailRetraceState(out);

   int n1 = ArraySize(rates_1m);
   if(i0 < 0 || i_brk_lim <= i0 || i0 >= n1)
      return out;

   if(!m.StartCandidate(d_val, 0, rates_1m[i0].time, l_rev, atr_4h))
      return out;

   int i_end = MathMin(i_brk_lim, n1);
   int idx = i0;
   while(idx < i_end && m.Phase() == TRAIL_WATCHING_CONFIRM)
     {
      m.StepClosedM1Bar(rates_1m[idx]);
      idx++;
     }

   if(m.Phase() != TRAIL_TRAILING)
      return m.GetState();

   int u_lim = MathMin(idx + max_ret_bars, n1);
   while(idx < u_lim && m.Phase() == TRAIL_TRAILING)
     {
      m.StepClosedM1Bar(rates_1m[idx]);
      idx++;
     }
   return m.GetState();
  }

#endif // __MTF_AI_TRADE_TRAIL_RETRACE_STATE_MQH__
//+------------------------------------------------------------------+
