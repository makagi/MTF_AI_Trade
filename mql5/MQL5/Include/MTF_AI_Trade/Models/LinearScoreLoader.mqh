//+------------------------------------------------------------------+
//|                                            LinearScoreLoader.mqh |
//|     Optional Python Weight CSV/JSON Loader & Ridge/LogReg Scorer |
//+------------------------------------------------------------------+
#ifndef __MTF_AI_TRADE_LINEAR_SCORE_LOADER_MQH__
#define __MTF_AI_TRADE_LINEAR_SCORE_LOADER_MQH__

#include <MTF_AI_Trade/Core/SymbolUtils.mqh>

enum ENUM_LINEAR_MODEL_TYPE
  {
   MODEL_LINEAR_EVEN = 0,
   MODEL_LINEAR_ODD  = 1,
   MODEL_LOGREG      = 2
  };

//+------------------------------------------------------------------+
//| Linear / Logistic Regression inference with graceful fallback    |
//| Missing files never raise runtime errors; ModeLabel reports      |
//| "NO_WEIGHTS_GEOMETRIC_ONLY".                                     |
//+------------------------------------------------------------------+
class CLinearScoreModel
  {
private:
   bool                   m_loaded;
   ENUM_LINEAR_MODEL_TYPE m_type;
   double                 m_intercept;
   bool                   m_has_z_stats;
   double                 m_z_mu;
   double                 m_z_sd;
   int                    m_n_features;
   string                 m_names[];
   double                 m_mu[];
   double                 m_scale[];
   double                 m_weights[];

   void Clear()
     {
      m_loaded      = false;
      m_type        = MODEL_LINEAR_EVEN;
      m_intercept   = 0.0;
      m_has_z_stats = false;
      m_z_mu        = 0.0;
      m_z_sd        = 1.0;
      m_n_features  = 0;
      ArrayResize(m_names, 0);
      ArrayResize(m_mu, 0);
      ArrayResize(m_scale, 0);
      ArrayResize(m_weights, 0);
     }

   ENUM_LINEAR_MODEL_TYPE ParseModelType(const string raw) const
     {
      string s = raw;
      StringTrimLeft(s);
      StringTrimRight(s);
      StringToUpper(s);
      if(StringFind(s, "ODD") >= 0)
         return MODEL_LINEAR_ODD;
      if(StringFind(s, "LOGREG") >= 0 || StringFind(s, "LOGISTIC") >= 0)
         return MODEL_LOGREG;
      return MODEL_LINEAR_EVEN;
     }

   bool ParseCsvModel(const int fh)
     {
      Clear();
      while(!FileIsEnding(fh))
        {
         string line = FileReadString(fh);
         StringTrimLeft(line);
         StringTrimRight(line);
         if(StringLen(line) == 0)
            continue;

         if(StringGetCharacter(line, 0) == '#')
           {
            int pos_type = StringFind(line, "model_type=");
            if(pos_type >= 0)
               m_type = ParseModelType(StringSubstr(line, pos_type + 11));
            int pos_int = StringFind(line, "intercept=");
            if(pos_int >= 0)
               m_intercept = StringToDouble(StringSubstr(line, pos_int + 10));
            continue;
           }

         string parts[];
         int k = StringSplit(line, ',', parts);
         if(k < 4)
            continue;

         string name = parts[0];
         StringTrimLeft(name);
         StringTrimRight(name);
         string name_lo = name;
         StringToLower(name_lo);
         if(name_lo == "feature" || name_lo == "name")
            continue;
         if(name_lo == "intercept" || name_lo == "__intercept__")
           {
            m_intercept = StringToDouble(parts[3]);
            continue;
           }

         int idx = m_n_features;
         m_n_features++;
         ArrayResize(m_names, m_n_features);
         ArrayResize(m_mu, m_n_features);
         ArrayResize(m_scale, m_n_features);
         ArrayResize(m_weights, m_n_features);

         double sc = StringToDouble(parts[2]);
         if(!MtfIsValid(sc) || MathAbs(sc) <= 1e-12)
            sc = 1.0;
         m_names[idx]   = name;
         m_mu[idx]      = StringToDouble(parts[1]);
         m_scale[idx]   = sc;
         m_weights[idx] = StringToDouble(parts[3]);
        }

      m_loaded = (m_n_features > 0);
      return m_loaded;
     }

   bool ExtractJsonNumberArray(const string json_text, const string key, double &out[]) const
     {
      ArrayResize(out, 0);
      int pos = StringFind(json_text, "\"" + key + "\"");
      if(pos < 0)
         return false;
      int lb = StringFind(json_text, "[", pos);
      int rb = StringFind(json_text, "]", lb);
      if(lb < 0 || rb <= lb)
         return false;
      string body = StringSubstr(json_text, lb + 1, rb - lb - 1);
      string tokens[];
      int cnt = StringSplit(body, ',', tokens);
      if(cnt <= 0)
         return false;
      ArrayResize(out, cnt);
      for(int i = 0; i < cnt; i++)
        {
         StringTrimLeft(tokens[i]);
         StringTrimRight(tokens[i]);
         out[i] = StringToDouble(tokens[i]);
        }
      return true;
     }

   bool ExtractJsonStringValue(const string json_text, const string key, string &out_val) const
     {
      out_val = "";
      int pos = StringFind(json_text, "\"" + key + "\"");
      if(pos < 0)
         return false;
      int colon = StringFind(json_text, ":", pos);
      if(colon < 0)
         return false;
      int q1 = StringFind(json_text, "\"", colon + 1);
      if(q1 < 0)
         return false;
      int q2 = StringFind(json_text, "\"", q1 + 1);
      if(q2 <= q1)
         return false;
      out_val = StringSubstr(json_text, q1 + 1, q2 - q1 - 1);
      return true;
     }

   bool ExtractJsonNumberValue(const string json_text, const string key, double &out_val) const
     {
      out_val = EMPTY_VALUE;
      int pos_key = StringFind(json_text, "\"" + key + "\"");
      if(pos_key < 0)
         return false;
      int colon = StringFind(json_text, ":", pos_key);
      if(colon <= pos_key)
         return false;
      int comma   = StringFind(json_text, ",", colon);
      int brace   = StringFind(json_text, "}", colon);
      int end_pos = (comma >= 0 && (brace < 0 || comma < brace)) ? comma : brace;
      if(end_pos <= colon)
         return false;
      string raw = StringSubstr(json_text, colon + 1, end_pos - colon - 1);
      StringTrimLeft(raw);
      StringTrimRight(raw);
      if(StringLen(raw) == 0)
         return false;
      out_val = StringToDouble(raw);
      return MtfIsValid(out_val);
     }

   bool ParseJsonModel(const int fh)
     {
      Clear();
      string content = "";
      while(!FileIsEnding(fh))
         content += FileReadString(fh) + "\n";

      string explicit_type = "";
      if(ExtractJsonStringValue(content, "model_type", explicit_type))
         m_type = ParseModelType(explicit_type);
      else if(StringFind(content, "LOGREG") >= 0 || StringFind(content, "logreg") >= 0)
         m_type = MODEL_LOGREG;
      else if(StringFind(content, "ODD") >= 0 || StringFind(content, "odd") >= 0)
         m_type = MODEL_LINEAR_ODD;

      double tmp_int = 0.0;
      if(ExtractJsonNumberValue(content, "intercept", tmp_int))
         m_intercept = tmp_int;

      double tmp_zmu = 0.0, tmp_zsd = 1.0;
      bool has_zmu = ExtractJsonNumberValue(content, "z_mu", tmp_zmu);
      bool has_zsd = ExtractJsonNumberValue(content, "z_sd", tmp_zsd);
      if(has_zmu && has_zsd && tmp_zsd > 1e-12)
        {
         m_has_z_stats = true;
         m_z_mu        = tmp_zmu;
         m_z_sd        = tmp_zsd;
        }

      double w_arr[], mu_arr[], sc_arr[];
      if(!ExtractJsonNumberArray(content, "w", w_arr))
         return false;

      int p = ArraySize(w_arr);
      if(p <= 0)
         return false;

      bool has_mu = ExtractJsonNumberArray(content, "mu", mu_arr);
      bool has_sc = ExtractJsonNumberArray(content, "scale", sc_arr);

      m_n_features = p;
      ArrayResize(m_names, p);
      ArrayResize(m_mu, p);
      ArrayResize(m_scale, p);
      ArrayResize(m_weights, p);
      for(int i = 0; i < p; i++)
        {
         m_names[i]   = StringFormat("f%d", i);
         m_mu[i]      = (has_mu && ArraySize(mu_arr) == p) ? mu_arr[i] : 0.0;
         double sc    = (has_sc && ArraySize(sc_arr) == p) ? sc_arr[i] : 1.0;
         m_scale[i]   = (MathAbs(sc) > 1e-12) ? sc : 1.0;
         m_weights[i] = w_arr[i];
        }

      m_loaded = true;
      return true;
     }

public:
   CLinearScoreModel()
     {
      Clear();
     }

   bool                   IsLoaded()     const { return m_loaded; }
   int                    FeatureCount() const { return m_n_features; }
   ENUM_LINEAR_MODEL_TYPE ModelType()    const { return m_type; }
   bool                   HasZStats()    const { return m_has_z_stats; }
   double                 ZMu()          const { return m_z_mu; }
   double                 ZSd()          const { return m_z_sd; }
   string                 ModeLabel()    const { return (m_loaded ? "WEIGHTS_LOADED" : "NO_WEIGHTS_GEOMETRIC_ONLY"); }

   bool LoadFromFile(const string rel_path, const bool use_common = false)
     {
      Clear();
      string trimmed = rel_path;
      StringTrimLeft(trimmed);
      StringTrimRight(trimmed);
      if(StringLen(trimmed) == 0)
         return false;

      string full_rel = trimmed;
      if(StringFind(full_rel, "MTF_AI_Trade") != 0)
         full_rel = "MTF_AI_Trade\\" + trimmed;

      bool eff_common = use_common;
      if(!eff_common && !FileIsExist(full_rel, 0) && FileIsExist(full_rel, FILE_COMMON))
         eff_common = true;

      int flags = FILE_READ | FILE_TXT | FILE_ANSI;
      if(eff_common)
         flags |= FILE_COMMON;

      if(!FileIsExist(full_rel, eff_common ? FILE_COMMON : 0))
         return false;

      ResetLastError();
      int fh = FileOpen(full_rel, flags);
      if(fh == INVALID_HANDLE)
         return false;

      string lo = full_rel;
      StringToLower(lo);
      bool ok = (StringFind(lo, ".json") >= 0) ? ParseJsonModel(fh) : ParseCsvModel(fh);
      FileClose(fh);
      return ok;
     }

   double Predict(const double &x[]) const
     {
      if(!m_loaded || m_n_features <= 0 || ArraySize(x) < m_n_features)
         return EMPTY_VALUE;

      double acc = (m_type == MODEL_LINEAR_ODD) ? 0.0 : m_intercept;
      for(int i = 0; i < m_n_features; i++)
        {
         if(!MtfIsValid(x[i]))
            return EMPTY_VALUE;
         double xs = (m_type == MODEL_LINEAR_ODD)
                     ? (x[i] / m_scale[i])
                     : ((x[i] - m_mu[i]) / m_scale[i]);
         acc += xs * m_weights[i];
        }

      if(m_type == MODEL_LOGREG)
        {
         double logits = MtfClip(acc, -30.0, 30.0);
         return 1.0 / (1.0 + MathExp(-logits));
        }
      return acc;
     }

   double PredictZ(const double &x[], const double clip_abs = 3.0) const
     {
      if(!m_loaded || !m_has_z_stats || m_z_sd <= 1e-12)
         return 0.0;
      double pred = Predict(x);
      if(!MtfIsValid(pred))
         return 0.0;
      return MtfClip((pred - m_z_mu) / m_z_sd, -clip_abs, clip_abs);
     }
  };

#endif // __MTF_AI_TRADE_LINEAR_SCORE_LOADER_MQH__
//+------------------------------------------------------------------+
