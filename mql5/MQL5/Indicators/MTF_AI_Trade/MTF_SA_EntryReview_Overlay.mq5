//+------------------------------------------------------------------+
//|                                   MTF_SA_EntryReview_Overlay.mq5 |
//|   Phase 5.3 (方式A): CS-35 Trade Replay & Missed-Ideal Overlay   |
//|   Strictly Pre-Holdout (< 2026-04-01) Visual Review Tool         |
//+------------------------------------------------------------------+
#property copyright "MTF_AI_Trade"
#property version   "1.30"
#property description "Phase 5.5 (方式A v1.30): Reads pre-Holdout (<2026-04-01) cs35_entry_review.csv (26 cols; 18/21-col backward compatible) with CS-37 scale-covariant E5a early-stop lines (1D S21 & 4H S5) and optional legacy CS-36 D5 48h stop."
#property description "Hard Holdout seal enabled by default (InpRespectHoldoutSeal=true). HUD: CORNER_RIGHT_LOWER."
#property indicator_chart_window
#property indicator_buffers 0
#property indicator_plots   0
#property tester_file "MTF_AI_Trade\\cs35_entry_review.csv"

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>

input string           InpCsvFile              = "cs35_entry_review.csv"; // CSV in MQL5/Files/MTF_AI_Trade/
input int              InpBrokerUtcOffsetHours = 0;                       // Broker Server Time - UTC (hours)
input bool             InpRespectHoldoutSeal   = true;                    // Hard-skip rows >= 2026-04-01 00:00Z
input bool             InpShowWins             = true;                    // Show WIN Trades (Lime)
input bool             InpShowLosses           = true;                    // Show LOSS Trades (Tomato)
input bool             InpShowGivebacks        = true;                    // Show GIVEBACK Trades (DarkOrange)
input bool             InpShowMissedIdeal      = true;                    // Show MISSED_IDEAL Origins (Gold Diamond)
input bool             InpShowExitLinks        = true;                    // Draw Entry -> Exit Connector Lines
input bool             InpShowLabels           = true;                    // Draw PnL / Miss Labels
input int              InpMaxDisplayedRows     = 400;                     // Max Recent Rows to Draw
input bool             InpShowHud              = true;                    // Show Review Summary HUD
input ENUM_BASE_CORNER InpHudCorner            = CORNER_RIGHT_LOWER;      // HUD Corner (avoids other overlays)
input bool             InpShowScaleCovStop     = true;                    // Show CS-37 Scale-Covariant Stop (1D+4H)
input double           InpScaleCovWinMult      = 1.00;                    // Scale-Covariant Window Mult (x S0: 21h/5h)
input bool             InpShowLegacyD5Stop     = false;                   // Show Legacy CS-36 D5 48h Stop (Optional)
input int              InpD5StopWindowHours    = 48;                      // Legacy D5 Stop Window (hours)

#define MTFSA_ER_PREFIX "MTFSA_ER_"

struct SEntryReviewRow
  {
   string   kind;
   datetime entry_utc;
   datetime exit_utc;
   int      side;
   string   sleeve;
   double   entry_px;
   double   exit_px;
   double   net40_pct;
   double   mfe_pct;
   double   weight;
   double   v4_mult;
   double   f6_mult;
   string   exit_tag;
   string   outcome;
   double   h1_pos144;
   double   h1_pre24_atr;
   double   h1_sq144;
   string   reason_detail;
   double   d5_stop_px;
   int      d5_hit;
   double   d5_delta_pct;
   int      sc_chased;
   int      sc_scale_h;
   double   sc_stop_px;
   int      sc_hit;
   double   sc_delta_pct;
   bool     has_sc_cols;
  };

SEntryReviewRow g_rows[];
int             g_row_cnt     = 0;
bool            g_csv_loaded  = false;
bool            g_drawn       = false;
int             g_skipped_ho  = 0;

//+------------------------------------------------------------------+
void ClearEntryReviewObjects()
  {
   ObjectsDeleteAll(0, MTFSA_ER_PREFIX);
  }

void SetHudLine(const int row, const string text, const color clr)
  {
   string name = MTFSA_ER_PREFIX + StringFormat("HUD_%02d", row);
   bool is_lower = (InpHudCorner == CORNER_LEFT_LOWER || InpHudCorner == CORNER_RIGHT_LOWER);
   bool is_right = (InpHudCorner == CORNER_RIGHT_LOWER || InpHudCorner == CORNER_RIGHT_UPPER);

   ENUM_ANCHOR_POINT anchor = ANCHOR_LEFT_UPPER;
   if(is_lower && !is_right)      anchor = ANCHOR_LEFT_LOWER;
   else if(is_lower && is_right)  anchor = ANCHOR_RIGHT_LOWER;
   else if(!is_lower && is_right) anchor = ANCHOR_RIGHT_UPPER;

   if(ObjectFind(0, name) < 0)
     {
      ObjectCreate(0, name, OBJ_LABEL, 0, 0, 0);
      ObjectSetString(0, name, OBJPROP_FONT, "Consolas");
      ObjectSetInteger(0, name, OBJPROP_FONTSIZE, 8);
      ObjectSetInteger(0, name, OBJPROP_SELECTABLE, false);
      ObjectSetInteger(0, name, OBJPROP_HIDDEN, true);
     }
   ObjectSetInteger(0, name, OBJPROP_CORNER, InpHudCorner);
   ObjectSetInteger(0, name, OBJPROP_ANCHOR, anchor);
   ObjectSetInteger(0, name, OBJPROP_XDISTANCE, 12);
   int y_dist = is_lower ? (14 + (4 - row) * 14) : (16 + row * 14);
   ObjectSetInteger(0, name, OBJPROP_YDISTANCE, y_dist);
   ObjectSetInteger(0, name, OBJPROP_COLOR, clr);
   ObjectSetString(0, name, OBJPROP_TEXT, text);
  }

bool LoadReviewCsv()
  {
   ArrayResize(g_rows, 0);
   g_row_cnt    = 0;
   g_skipped_ho = 0;
   g_csv_loaded = false;

   string rel_path = "MTF_AI_Trade\\" + InpCsvFile;
   int handle = FileOpen(rel_path, FILE_READ | FILE_TXT | FILE_ANSI);
   if(handle == INVALID_HANDLE)
      return false;

   datetime holdout_cut = D'2026.04.01 00:00:00';
   bool first_line = true;
   while(!FileIsEnding(handle))
     {
      string line = FileReadString(handle);
      StringTrimLeft(line);
      StringTrimRight(line);
      if(StringLen(line) == 0)
         continue;
      if(first_line)
        {
         first_line = false;
         if(StringFind(line, "kind,") == 0)
            continue;
        }

      string cols[];
      int nc = StringSplit(line, ',', cols);
      if(nc < 14)
         continue;

      datetime ent_t = StringToTime(cols[1]);
      datetime ex_t  = StringToTime(cols[2]);
      if(InpRespectHoldoutSeal && (ent_t >= holdout_cut || ex_t >= holdout_cut))
        {
         g_skipped_ho++;
         continue;
        }

      SEntryReviewRow r;
      r.kind      = cols[0];
      r.entry_utc = ent_t;
      r.exit_utc  = ex_t;
      r.side      = (int)StringToInteger(cols[3]);
      r.sleeve    = cols[4];
      r.entry_px  = StringToDouble(cols[5]);
      r.exit_px   = StringToDouble(cols[6]);
      r.net40_pct = StringToDouble(cols[7]);
      r.mfe_pct   = StringToDouble(cols[8]);
      r.weight    = StringToDouble(cols[9]);
      r.v4_mult   = StringToDouble(cols[10]);
      r.f6_mult   = StringToDouble(cols[11]);
      r.exit_tag      = cols[12];
      r.outcome       = cols[13];
      if(nc >= 18)
        {
         r.h1_pos144    = StringToDouble(cols[14]);
         r.h1_pre24_atr = StringToDouble(cols[15]);
         r.h1_sq144     = StringToDouble(cols[16]);
         r.reason_detail = cols[17];
        }
      else
        {
         r.h1_pos144     = 0.0;
         r.h1_pre24_atr  = 0.0;
         r.h1_sq144      = 0.0;
         r.reason_detail = "";
        }
      if(nc >= 21)
        {
         r.d5_stop_px   = StringToDouble(cols[18]);
         r.d5_hit       = (int)StringToInteger(cols[19]);
         r.d5_delta_pct = StringToDouble(cols[20]);
        }
      else
        {
         r.d5_stop_px   = 0.0;
         r.d5_hit       = 0;
         r.d5_delta_pct = 0.0;
        }
      if(nc >= 26)
        {
         r.sc_chased    = (int)StringToInteger(cols[21]);
         r.sc_scale_h   = (int)StringToInteger(cols[22]);
         r.sc_stop_px   = StringToDouble(cols[23]);
         r.sc_hit       = (int)StringToInteger(cols[24]);
         r.sc_delta_pct = StringToDouble(cols[25]);
         r.has_sc_cols  = true;
        }
      else
        {
         r.sc_chased    = 0;
         r.sc_scale_h   = 0;
         r.sc_stop_px   = 0.0;
         r.sc_hit       = 0;
         r.sc_delta_pct = 0.0;
         r.has_sc_cols  = false;
        }

      ArrayResize(g_rows, g_row_cnt + 1);
      g_rows[g_row_cnt] = r;
      g_row_cnt++;
     }

   FileClose(handle);
   g_csv_loaded = true;
   return true;
  }

void DrawReviewObjects()
  {
   ClearEntryReviewObjects();

   int n_win = 0, n_loss = 0, n_gb = 0, n_miss = 0, n_sc1d = 0, n_sc1d_hit = 0, n_sc4h = 0, n_sc4h_hit = 0, n_drawn = 0;
   if(g_csv_loaded && g_row_cnt > 0)
     {
      int start_idx = MathMax(0, g_row_cnt - MathMax(1, InpMaxDisplayedRows));
      long off_sec  = (long)InpBrokerUtcOffsetHours * 3600L;

      for(int i = start_idx; i < g_row_cnt; i++)
        {
         SEntryReviewRow r = g_rows[i];
         bool is_miss = (r.kind == "MISSED_IDEAL" || r.outcome == "MISSED");
         bool is_win  = (!is_miss && r.outcome == "WIN");
         bool is_gb   = (!is_miss && r.outcome == "GIVEBACK");
         bool is_loss = (!is_miss && !is_win && !is_gb);

         if(is_win)  n_win++;
         if(is_gb)   n_gb++;
         if(is_loss) n_loss++;
         if(is_miss) n_miss++;

         if((is_win && !InpShowWins) || (is_loss && !InpShowLosses) ||
            (is_gb && !InpShowGivebacks) || (is_miss && !InpShowMissedIdeal))
            continue;

         color clr = clrLime;
         int   arr_code = (r.side >= 0) ? 233 : 234;
         int   arr_w    = 2;
         string lbl_txt = "";

         bool is_1d_chase = (!is_miss && StringFind(r.sleeve, "1D_") == 0 &&
                            r.h1_pos144 >= 1.0 && r.h1_pre24_atr >= 3.0);
         bool is_sc_chase = (!is_miss && r.has_sc_cols && r.sc_chased == 1);
         if(is_sc_chase)
           {
            if(r.sc_scale_h == 21)
              {
               n_sc1d++;
               if(r.sc_hit == 1)
                  n_sc1d_hit++;
              }
            else if(r.sc_scale_h == 5)
              {
               n_sc4h++;
               if(r.sc_hit == 1)
                  n_sc4h_hit++;
              }
           }
         string sl_short = r.sleeve;
         if(r.sleeve == "1D_C1") sl_short = "C1";
         else if(r.sleeve == "1D_S1") sl_short = "S1";
         else if(r.sleeve == "4H_R3") sl_short = "R3";
         string ch_mark = (is_sc_chase || (!r.has_sc_cols && is_1d_chase)) ? " [CH]" : "";

         if(is_miss)
           {
            clr      = clrGold;
            arr_code = 117; // Wingdings diamond
            arr_w    = 2;
            lbl_txt  = StringFormat("MISS%s +%.1f%%", r.side >= 0 ? "L" : "S", r.mfe_pct);
           }
         else if(is_win)
           {
            clr     = clrLimeGreen;
            lbl_txt = StringFormat("%s %+.1f%%%s", sl_short, r.net40_pct, ch_mark);
           }
         else if(is_gb)
           {
            clr     = clrDarkOrange;
            lbl_txt = StringFormat("%s GB %+.1f%%%s", sl_short, r.net40_pct, ch_mark);
           }
         else
           {
            clr     = clrTomato;
            lbl_txt = StringFormat("%s %+.1f%%%s", sl_short, r.net40_pct, ch_mark);
           }

         datetime t_ent = (datetime)((long)r.entry_utc + off_sec);
         datetime t_ex  = (datetime)((long)r.exit_utc  + off_sec);
         string tip = StringFormat("%s [%s] %s | %s -> %s | net40=%+.2f%% mfe=+%.2f%% w=%.2f V4=%.2f F6=%.2f tag=%s | 1H pos144=%+.2f pre24=%+.1fATR sq144=%.2f | reason=%s",
                                   r.outcome, r.sleeve, (r.side >= 0 ? "LONG" : "SHORT"),
                                   TimeToString(r.entry_utc, TIME_DATE | TIME_MINUTES),
                                   TimeToString(r.exit_utc,  TIME_DATE | TIME_MINUTES),
                                   r.net40_pct, r.mfe_pct, r.weight, r.v4_mult, r.f6_mult, r.exit_tag,
                                   r.h1_pos144, r.h1_pre24_atr, r.h1_sq144, r.reason_detail);

         string aname = MTFSA_ER_PREFIX + StringFormat("A_%04d", i);
         if(ObjectCreate(0, aname, OBJ_ARROW, 0, t_ent, r.entry_px))
           {
            ObjectSetInteger(0, aname, OBJPROP_ARROWCODE, arr_code);
            ObjectSetInteger(0, aname, OBJPROP_COLOR, clr);
            ObjectSetInteger(0, aname, OBJPROP_WIDTH, arr_w);
            ObjectSetInteger(0, aname, OBJPROP_ANCHOR, (r.side >= 0) ? ANCHOR_TOP : ANCHOR_BOTTOM);
            ObjectSetInteger(0, aname, OBJPROP_SELECTABLE, false);
            ObjectSetInteger(0, aname, OBJPROP_HIDDEN, true);
            ObjectSetString(0, aname, OBJPROP_TOOLTIP, tip);
           }

         if(InpShowExitLinks && t_ex > t_ent && MtfIsValid(r.exit_px))
           {
            string lname = MTFSA_ER_PREFIX + StringFormat("L_%04d", i);
            if(ObjectCreate(0, lname, OBJ_TREND, 0, t_ent, r.entry_px, t_ex, r.exit_px))
              {
               ObjectSetInteger(0, lname, OBJPROP_RAY_RIGHT, false);
               ObjectSetInteger(0, lname, OBJPROP_RAY_LEFT, false);
               ObjectSetInteger(0, lname, OBJPROP_COLOR, clr);
               ObjectSetInteger(0, lname, OBJPROP_STYLE, is_miss ? STYLE_DOT : STYLE_DASH);
               ObjectSetInteger(0, lname, OBJPROP_WIDTH, 1);
               ObjectSetInteger(0, lname, OBJPROP_SELECTABLE, false);
               ObjectSetInteger(0, lname, OBJPROP_HIDDEN, true);
               ObjectSetString(0, lname, OBJPROP_TOOLTIP, tip);
              }
           }

         if(InpShowLabels)
           {
            string tname = MTFSA_ER_PREFIX + StringFormat("T_%04d", i);
            double lpx = r.entry_px * ((r.side >= 0) ? 0.992 : 1.008);
            if(ObjectCreate(0, tname, OBJ_TEXT, 0, t_ent, lpx))
              {
               ObjectSetString(0, tname, OBJPROP_TEXT, lbl_txt);
               ObjectSetString(0, tname, OBJPROP_FONT, "Consolas");
               ObjectSetInteger(0, tname, OBJPROP_FONTSIZE, 7);
               ObjectSetInteger(0, tname, OBJPROP_COLOR, clr);
               ObjectSetInteger(0, tname, OBJPROP_ANCHOR, (r.side >= 0) ? ANCHOR_UPPER : ANCHOR_LOWER);
               ObjectSetInteger(0, tname, OBJPROP_SELECTABLE, false);
               ObjectSetInteger(0, tname, OBJPROP_HIDDEN, true);
               ObjectSetString(0, tname, OBJPROP_TOOLTIP, tip);
              }
           }

         if(InpShowScaleCovStop && is_sc_chase && MtfIsValid(r.sc_stop_px) && r.sc_stop_px > 0.0 && r.sc_scale_h > 0)
           {
            bool is_1d_sc = (r.sc_scale_h == 21);
            long sc_win_sec = (long)MathMax(60.0, MathRound((double)r.sc_scale_h * InpScaleCovWinMult * 3600.0));
            datetime t_sc_end = (datetime)((long)t_ent + sc_win_sec);
            if(t_ex > t_ent && t_ex < t_sc_end)
               t_sc_end = t_ex;
            color sc_clr = is_1d_sc ? ((r.sc_hit == 1) ? clrMagenta : clrOrchid) : ((r.sc_hit == 1) ? clrDeepPink : clrViolet);
            string tag_k = is_1d_sc ? "E1" : "E5-4H";
            string sc_tip = StringFormat("CS-37 %s (S0=%dh, %.2fS0) [%s] | stop=%.2f | hit=%s | dNet40=%+.2f%%",
                                         tag_k, r.sc_scale_h, InpScaleCovWinMult, r.sleeve, r.sc_stop_px,
                                         (r.sc_hit == 1 ? "YES" : "NO"), r.sc_delta_pct);
            string scln = MTFSA_ER_PREFIX + StringFormat("SCL_%04d", i);
            if(ObjectCreate(0, scln, OBJ_TREND, 0, t_ent, r.sc_stop_px, t_sc_end, r.sc_stop_px))
              {
               ObjectSetInteger(0, scln, OBJPROP_RAY_RIGHT, false);
               ObjectSetInteger(0, scln, OBJPROP_RAY_LEFT, false);
               ObjectSetInteger(0, scln, OBJPROP_COLOR, sc_clr);
               ObjectSetInteger(0, scln, OBJPROP_STYLE, (r.sc_hit == 1) ? STYLE_SOLID : STYLE_DOT);
               ObjectSetInteger(0, scln, OBJPROP_WIDTH, (r.sc_hit == 1) ? 2 : 1);
               ObjectSetInteger(0, scln, OBJPROP_SELECTABLE, false);
               ObjectSetInteger(0, scln, OBJPROP_HIDDEN, true);
               ObjectSetString(0, scln, OBJPROP_TOOLTIP, sc_tip);
              }
            if(r.sc_hit == 1 && InpShowLabels)
              {
               string sctx = MTFSA_ER_PREFIX + StringFormat("SCT_%04d", i);
               if(ObjectCreate(0, sctx, OBJ_TEXT, 0, t_sc_end, r.sc_stop_px))
                 {
                  ObjectSetString(0, sctx, OBJPROP_TEXT, StringFormat("%s HIT %+.1f%%", tag_k, r.sc_delta_pct));
                  ObjectSetString(0, sctx, OBJPROP_FONT, "Consolas");
                  ObjectSetInteger(0, sctx, OBJPROP_FONTSIZE, 7);
                  ObjectSetInteger(0, sctx, OBJPROP_COLOR, sc_clr);
                  ObjectSetInteger(0, sctx, OBJPROP_ANCHOR, (r.side >= 0) ? ANCHOR_UPPER : ANCHOR_LOWER);
                  ObjectSetInteger(0, sctx, OBJPROP_SELECTABLE, false);
                  ObjectSetInteger(0, sctx, OBJPROP_HIDDEN, true);
                  ObjectSetString(0, sctx, OBJPROP_TOOLTIP, sc_tip);
                 }
              }
           }

         if(InpShowLegacyD5Stop && is_1d_chase && MtfIsValid(r.d5_stop_px) && r.d5_stop_px > 0.0)
           {
            datetime t_d5_end = (datetime)((long)t_ent + (long)MathMax(1, InpD5StopWindowHours) * 3600L);
            if(t_ex > t_ent && t_ex < t_d5_end)
               t_d5_end = t_ex;
            color d5_clr = (r.d5_hit == 1) ? clrMagenta : clrOrchid;
            string d5_tip = StringFormat("Legacy D5 %dh [%s] | stop=%.2f | hit=%s | dNet40=%+.2f%%",
                                         InpD5StopWindowHours, r.sleeve, r.d5_stop_px,
                                         (r.d5_hit == 1 ? "YES" : "NO"), r.d5_delta_pct);
            string d5ln = MTFSA_ER_PREFIX + StringFormat("D5L_%04d", i);
            if(ObjectCreate(0, d5ln, OBJ_TREND, 0, t_ent, r.d5_stop_px, t_d5_end, r.d5_stop_px))
              {
               ObjectSetInteger(0, d5ln, OBJPROP_RAY_RIGHT, false);
               ObjectSetInteger(0, d5ln, OBJPROP_RAY_LEFT, false);
               ObjectSetInteger(0, d5ln, OBJPROP_COLOR, d5_clr);
               ObjectSetInteger(0, d5ln, OBJPROP_STYLE, (r.d5_hit == 1) ? STYLE_SOLID : STYLE_DOT);
               ObjectSetInteger(0, d5ln, OBJPROP_WIDTH, (r.d5_hit == 1) ? 2 : 1);
               ObjectSetInteger(0, d5ln, OBJPROP_SELECTABLE, false);
               ObjectSetInteger(0, d5ln, OBJPROP_HIDDEN, true);
               ObjectSetString(0, d5ln, OBJPROP_TOOLTIP, d5_tip);
              }
            if(r.d5_hit == 1 && InpShowLabels)
              {
               string d5tx = MTFSA_ER_PREFIX + StringFormat("D5T_%04d", i);
               if(ObjectCreate(0, d5tx, OBJ_TEXT, 0, t_d5_end, r.d5_stop_px))
                 {
                  ObjectSetString(0, d5tx, OBJPROP_TEXT, StringFormat("D5 HIT %+.1f%%", r.d5_delta_pct));
                  ObjectSetString(0, d5tx, OBJPROP_FONT, "Consolas");
                  ObjectSetInteger(0, d5tx, OBJPROP_FONTSIZE, 7);
                  ObjectSetInteger(0, d5tx, OBJPROP_COLOR, clrMagenta);
                  ObjectSetInteger(0, d5tx, OBJPROP_ANCHOR, (r.side >= 0) ? ANCHOR_UPPER : ANCHOR_LOWER);
                  ObjectSetInteger(0, d5tx, OBJPROP_SELECTABLE, false);
                  ObjectSetInteger(0, d5tx, OBJPROP_HIDDEN, true);
                  ObjectSetString(0, d5tx, OBJPROP_TOOLTIP, d5_tip);
                 }
              }
           }
         n_drawn++;
        }
     }

   if(InpShowHud)
     {
      if(!g_csv_loaded)
        {
         SetHudLine(0, "EntryReview v1.30 | CSV NOT FOUND", clrTomato);
         SetHudLine(1, "File: Files/MTF_AI_Trade/" + InpCsvFile, clrSilver);
         SetHudLine(2, "Run: mql5/scripts/export_cs35_entry_review_csv.py", clrGold);
         SetHudLine(3, "CS37 E5a: waiting CSV (26 cols)", clrOrchid);
         SetHudLine(4, "Holdout Seal: < 2026-04-01", clrLightGreen);
        }
      else
        {
         SetHudLine(0, StringFormat("EntryReview v1.30 | %s (%d drawn)", InpCsvFile, n_drawn), clrWhite);
         SetHudLine(1, StringFormat("Trades: WIN=%d | LOSS=%d | GB=%d", n_win, n_loss, n_gb), clrLimeGreen);
         SetHudLine(2, StringFormat("Missed Ideal (Gold diamond): %d", n_miss), clrGold);
         SetHudLine(3, StringFormat("CS37 E5a: 1D=%d(HIT=%d) | 4H=%d(HIT=%d)", n_sc1d, n_sc1d_hit, n_sc4h, n_sc4h_hit), clrMagenta);
         SetHudLine(4, StringFormat("Holdout Seal <2026-04-01: %s (skip=%d)",
                                    InpRespectHoldoutSeal ? "ON" : "OFF", g_skipped_ho),
                    InpRespectHoldoutSeal ? clrLightGreen : clrTomato);
        }
     }
  }

//+------------------------------------------------------------------+
int OnInit()
  {
   g_drawn = false;
   LoadReviewCsv();
   IndicatorSetString(INDICATOR_SHORTNAME, "MTF_SA_EntryReview_Overlay(v1.30)");
   return(INIT_SUCCEEDED);
  }

//+------------------------------------------------------------------+
void OnDeinit(const int reason)
  {
   ClearEntryReviewObjects();
  }

//+------------------------------------------------------------------+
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
      return(0);
   if(!g_drawn || prev_calculated == 0)
     {
      DrawReviewObjects();
      g_drawn = true;
     }
   return(rates_total);
  }
//+------------------------------------------------------------------+
