//+------------------------------------------------------------------+
//|                                                  SymbolUtils.mqh |
//|                     MTF_AI_Trade Core Symbol/Precision/Time Util |
//+------------------------------------------------------------------+
#ifndef __MTF_AI_TRADE_SYMBOL_UTILS_MQH__
#define __MTF_AI_TRADE_SYMBOL_UTILS_MQH__

#define MTF_EPS       1e-8
#define MTF_RANK_TOL  1e-12
#define MTF_TOUCH_TOL 1e-12

#define MTF_FIB_ALL_COUNT         21
#define MTF_FIB_PYRAMID_MAX_SCALES 19
#define MTF_FIB_MAX_SCALE         17711
#define MTF_EXT_1H_SCALE_COUNT    13

const int MTF_FIB_SERIES_ALL[MTF_FIB_ALL_COUNT] =
  {
   1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233,
   377, 610, 987, 1597, 2584, 4181, 6765, 10946, 17711
  };

const int MTF_PYRAMID_SCALES_19[MTF_FIB_PYRAMID_MAX_SCALES] =
  {
   3, 5, 8, 13, 21, 34, 55, 89, 144, 233,
   377, 610, 987, 1597, 2584, 4181, 6765, 10946, 17711
  };

const int MTF_EXT_1H_SCALES[MTF_EXT_1H_SCALE_COUNT] =
  {
   5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597
  };

//+------------------------------------------------------------------+
//| Build odd-length Fibonacci pyramid scale array up to max_scale   |
//| Guarantees odd length >= 3 so triad layers converge to 1 Root    |
//+------------------------------------------------------------------+
int MtfBuildOddFibPyramidScales(const int max_fib_scale, int &out_scales[])
  {
   int capped = MathMax(8, MathMin(max_fib_scale, MTF_FIB_MAX_SCALE));
   int cnt = 0;
   for(int i = 0; i < MTF_FIB_PYRAMID_MAX_SCALES; i++)
     {
      if(MTF_PYRAMID_SCALES_19[i] <= capped)
         cnt++;
     }
   if(cnt < 3)
      cnt = 3;
   if((cnt % 2) == 0)
      cnt--;

   ArrayResize(out_scales, cnt);
   ArraySetAsSeries(out_scales, false);
   for(int i = 0; i < cnt; i++)
      out_scales[i] = MTF_PYRAMID_SCALES_19[i];
   return cnt;
  }

//+------------------------------------------------------------------+
//| Numeric validity & safe math helpers                             |
//+------------------------------------------------------------------+
bool MtfIsValid(const double v)
  {
   return (MathIsValidNumber(v) && v != EMPTY_VALUE && MathAbs(v) < 1e100);
  }

double MtfSafeLog(const double px)
  {
   if(px <= 0.0 || !MathIsValidNumber(px) || px == EMPTY_VALUE)
      return EMPTY_VALUE;
   return MathLog(px);
  }

double MtfSafeExp(const double lpx)
  {
   if(!MtfIsValid(lpx) || lpx < -50.0 || lpx > 50.0)
      return EMPTY_VALUE;
   return MathExp(lpx);
  }

double MtfClip(const double x, const double lo, const double hi)
  {
   if(!MtfIsValid(x))
      return EMPTY_VALUE;
   if(x < lo)
      return lo;
   if(x > hi)
      return hi;
   return x;
  }

//+------------------------------------------------------------------+
//| Symbol normalization & broker metadata helpers                   |
//+------------------------------------------------------------------+
string MtfNormalizeLogicalSymbol(const string sym)
  {
   string s = sym;
   StringTrimLeft(s);
   StringTrimRight(s);
   int len = StringLen(s);
   if(len <= 0)
      return "";

   // Strip common broker delimiter suffixes (e.g. BTCUSD.m, BTCUSD_i, BTCUSD-c)
   for(int i = 0; i < len; i++)
     {
      ushort ch = StringGetCharacter(s, i);
      if(ch == '.' || ch == '_' || ch == '-' || ch == '#' || ch == '+')
        {
         s = StringSubstr(s, 0, i);
         len = StringLen(s);
         break;
        }
     }

   // Strip trailing lowercase broker suffix chars (e.g. BTCUSDs -> BTCUSD)
   while(len > 3)
     {
      ushort last_ch = StringGetCharacter(s, len - 1);
      if(last_ch >= 'a' && last_ch <= 'z')
        {
         s = StringSubstr(s, 0, len - 1);
         len--;
        }
      else
        {
         break;
        }
     }

   StringToUpper(s);
   return s;
  }

bool MtfIsDemoSuffixSymbol(const string sym)
  {
   string norm = MtfNormalizeLogicalSymbol(sym);
   return (norm != sym && StringLen(norm) > 0);
  }

string MtfFormatSymbolLabel(const string sym)
  {
   long trade_mode = AccountInfoInteger(ACCOUNT_TRADE_MODE);
   if(MtfIsDemoSuffixSymbol(sym) || trade_mode == ACCOUNT_TRADE_MODE_DEMO)
      return sym + " (Demo)";
   return sym;
  }

string MtfTimeframeToString(const ENUM_TIMEFRAMES tf)
  {
   switch(tf)
     {
      case PERIOD_M1:  return "M1";
      case PERIOD_M2:  return "M2";
      case PERIOD_M3:  return "M3";
      case PERIOD_M4:  return "M4";
      case PERIOD_M5:  return "M5";
      case PERIOD_M6:  return "M6";
      case PERIOD_M10: return "M10";
      case PERIOD_M12: return "M12";
      case PERIOD_M15: return "M15";
      case PERIOD_M20: return "M20";
      case PERIOD_M30: return "M30";
      case PERIOD_H1:  return "H1";
      case PERIOD_H2:  return "H2";
      case PERIOD_H3:  return "H3";
      case PERIOD_H4:  return "H4";
      case PERIOD_H6:  return "H6";
      case PERIOD_H8:  return "H8";
      case PERIOD_H12: return "H12";
      case PERIOD_D1:  return "D1";
      case PERIOD_W1:  return "W1";
      case PERIOD_MN1: return "MN1";
      default:         return StringFormat("TF%d", (int)tf);
     }
  }

string MtfSanitizeFilenameToken(const string s)
  {
   string out = s;
   StringReplace(out, "\\", "_");
   StringReplace(out, "/", "_");
   StringReplace(out, ":", "_");
   StringReplace(out, "*", "_");
   StringReplace(out, "?", "_");
   StringReplace(out, "\"", "_");
   StringReplace(out, "<", "_");
   StringReplace(out, ">", "_");
   StringReplace(out, "|", "_");
   StringReplace(out, " ", "_");
   return out;
  }

int MtfSymbolDigits(const string sym)
  {
   int d = (int)SymbolInfoInteger(sym, SYMBOL_DIGITS);
   return (d >= 0 ? d : _Digits);
  }

double MtfSymbolPoint(const string sym)
  {
   double pt = SymbolInfoDouble(sym, SYMBOL_POINT);
   return (pt > 0.0 ? pt : _Point);
  }

double MtfSymbolTickSize(const string sym)
  {
   double ts = SymbolInfoDouble(sym, SYMBOL_TRADE_TICK_SIZE);
   if(ts > 0.0)
      return ts;
   return MtfSymbolPoint(sym);
  }

double MtfNormalizePrice(const string sym, const double price)
  {
   if(!MtfIsValid(price))
      return EMPTY_VALUE;
   double ts = MtfSymbolTickSize(sym);
   int digits = MtfSymbolDigits(sym);
   if(ts > 0.0)
     {
      double snapped = MathRound(price / ts) * ts;
      return NormalizeDouble(snapped, digits);
     }
   return NormalizeDouble(price, digits);
  }

//+------------------------------------------------------------------+
//| UTC time & CSV formatting helpers                                |
//+------------------------------------------------------------------+
datetime MtfBrokerToUtc(const datetime broker_time, const int broker_utc_offset_hours)
  {
   return (datetime)((long)broker_time - (long)broker_utc_offset_hours * 3600);
  }

string MtfFormatUtcIso(const datetime utc_time)
  {
   MqlDateTime dt;
   TimeToStruct(utc_time, dt);
   return StringFormat("%04d-%02d-%02d %02d:%02d:%02d",
                       dt.year, dt.mon, dt.day, dt.hour, dt.min, dt.sec);
  }

string MtfCsvDouble(const double v, const int digits = 12)
  {
   if(!MtfIsValid(v))
      return "";
   return DoubleToString(v, digits);
  }

#endif // __MTF_AI_TRADE_SYMBOL_UTILS_MQH__
//+------------------------------------------------------------------+
