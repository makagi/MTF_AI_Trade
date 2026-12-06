//+------------------------------------------------------------------+
//|                                                   CausalSync.mqh |
//|           Strict Causal HTF Bar Synchronization (Non-Repainting) |
//+------------------------------------------------------------------+
#ifndef __MTF_AI_TRADE_CAUSAL_SYNC_MQH__
#define __MTF_AI_TRADE_CAUSAL_SYNC_MQH__

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>

//+------------------------------------------------------------------+
//| Return largest chronological index idx in rates_htf[] such that  |
//| rates_htf[idx].time + PeriodSeconds(tf_htf) <= cur_bar_open_time |
//| Returns -1 if no completed HTF bar exists before cur_bar_open_time|
//+------------------------------------------------------------------+
int FindLastClosedBarIndex(const MqlRates &rates_htf[],
                           const ENUM_TIMEFRAMES tf_htf,
                           const datetime cur_bar_open_time)
  {
   int n = ArraySize(rates_htf);
   if(n <= 0)
      return -1;

   long period_sec = (long)PeriodSeconds(tf_htf);
   if(period_sec <= 0)
      return -1;

   long cutoff = (long)cur_bar_open_time - period_sec;
   if((long)rates_htf[0].time > cutoff)
      return -1;

   int lo = 0;
   int hi = n - 1;
   int ans = -1;
   while(lo <= hi)
     {
      int mid = lo + (hi - lo) / 2;
      if((long)rates_htf[mid].time <= cutoff)
        {
         ans = mid;
         lo = mid + 1;
        }
      else
        {
         hi = mid - 1;
        }
     }
   return ans;
  }

//+------------------------------------------------------------------+
//| Copy bars chronologically (index 0 = oldest, n-1 = newest)       |
//+------------------------------------------------------------------+
int CopyRatesChronological(const string sym,
                           const ENUM_TIMEFRAMES tf,
                           const int start_pos,
                           const int count,
                           MqlRates &out_rates[])
  {
   ArrayResize(out_rates, 0);
   ArraySetAsSeries(out_rates, false);
   if(count <= 0)
      return 0;

   ResetLastError();
   int copied = CopyRates(sym, tf, start_pos, count, out_rates);
   if(copied <= 0)
     {
      ArrayResize(out_rates, 0);
      return 0;
     }
   ArraySetAsSeries(out_rates, false);
   return copied;
  }

//+------------------------------------------------------------------+
//| Copy bars in [start_time, stop_time] chronologically               |
//+------------------------------------------------------------------+
int CopyRatesChronologicalRange(const string sym,
                                const ENUM_TIMEFRAMES tf,
                                const datetime start_time,
                                const datetime stop_time,
                                MqlRates &out_rates[])
  {
   ArrayResize(out_rates, 0);
   ArraySetAsSeries(out_rates, false);
   if(stop_time < start_time)
      return 0;

   ResetLastError();
   int copied = CopyRates(sym, tf, start_time, stop_time, out_rates);
   if(copied <= 0)
     {
      ArrayResize(out_rates, 0);
      return 0;
     }
   ArraySetAsSeries(out_rates, false);
   return copied;
  }

//+------------------------------------------------------------------+
//| Find first chronological bar with time >= target_time            |
//+------------------------------------------------------------------+
int FindFirstBarAtOrAfter(const MqlRates &rates[], const datetime target_time)
  {
   int n = ArraySize(rates);
   if(n <= 0)
      return -1;

   int lo = 0;
   int hi = n - 1;
   int ans = -1;
   while(lo <= hi)
     {
      int mid = lo + (hi - lo) / 2;
      if(rates[mid].time >= target_time)
        {
         ans = mid;
         hi = mid - 1;
        }
      else
        {
         lo = mid + 1;
        }
     }
   return ans;
  }

#endif // __MTF_AI_TRADE_CAUSAL_SYNC_MQH__
//+------------------------------------------------------------------+
