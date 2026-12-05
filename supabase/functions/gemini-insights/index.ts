// Supabase Edge Function: gemini-insights
// Secure server-side proxy to Google AI Studio (Gemini) for Personal Expenses Tracker.
// Requires Supabase Secret: GEMINI_API_KEY (configured in Supabase Dashboard -> Edge Functions -> Secrets).

import { createClient } from "https://esm.sh/@supabase/supabase-js@2.49.4";

const ALLOWED_ORIGINS = new Set([
  "https://ozylberg-netizen.github.io",
  "http://127.0.0.1:8000",
  "http://localhost:8000",
]);

const PREFERRED_MODELS = [
  "gemini-3.5-flash-lite",
  "gemini-3.1-flash-lite",
  "gemini-2.5-flash",
  "gemini-2.0-flash",
  "gemini-3.6-flash",
  "gemini-3.8-flash",
  "gemini-4-hydrogen",
];

let cachedModels: string[] | null = null;
const rateBuckets = new Map<string, number[]>();

function corsHeadersFor(origin: string | null): Record<string, string> {
  const headers: Record<string, string> = {
    "Access-Control-Allow-Headers": "authorization, x-client-info, apikey, content-type",
    "Access-Control-Allow-Methods": "POST, OPTIONS",
    "Vary": "Origin",
  };
  if (origin && ALLOWED_ORIGINS.has(origin)) {
    headers["Access-Control-Allow-Origin"] = origin;
  }
  return headers;
}

function jsonResponse(body: unknown, status: number, origin: string | null): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      ...corsHeadersFor(origin),
      "Content-Type": "application/json; charset=utf-8",
    },
  });
}

function checkRateLimit(userId: string): boolean {
  const now = Date.now();
  const windowMs = 60_000;
  const maxPerMinute = 15;
  const recent = (rateBuckets.get(userId) || []).filter((ts) => now - ts < windowMs);
  if (recent.length >= maxPerMinute) {
    rateBuckets.set(userId, recent);
    return false;
  }
  recent.push(now);
  rateBuckets.set(userId, recent);
  return true;
}

async function resolveFreeFlashModels(apiKey: string, forceRefresh = false): Promise<string[]> {
  if (cachedModels && cachedModels.length && !forceRefresh) return cachedModels;
  try {
    const resp = await fetch("https://generativelanguage.googleapis.com/v1beta/models", {
      headers: { "x-goog-api-key": apiKey },
      signal: AbortSignal.timeout(10_000),
    });
    if (resp.ok) {
      const json = await resp.json();
      const available: string[] = (json.models || [])
        .filter((m: { supportedGenerationMethods?: string[] }) =>
          Array.isArray(m.supportedGenerationMethods) &&
          m.supportedGenerationMethods.includes("generateContent")
        )
        .map((m: { name?: string }) => String(m.name || "").replace(/^models\//, ""));

      const ordered: string[] = [];
      for (const pref of PREFERRED_MODELS) {
        if (available.includes(pref) && !ordered.includes(pref)) ordered.push(pref);
      }
      for (const name of available) {
        if (
          !ordered.includes(name) &&
          (name.includes("flash") || name.includes("hydrogen")) &&
          !name.includes("thinking") &&
          !name.includes("image") &&
          !name.includes("audio") &&
          !name.includes("tts")
        ) {
          ordered.push(name);
        }
      }
      if (ordered.length) {
        cachedModels = ordered.slice(0, 3);
        return cachedModels;
      }
    }
  } catch {
    // Fall back to default model list below
  }
  cachedModels = PREFERRED_MODELS.slice(0, 3);
  return cachedModels;
}

function sanitizeSnapshot(raw: unknown): Record<string, unknown> {
  if (!raw || typeof raw !== "object") return {};
  const obj = raw as Record<string, unknown>;
  const allowedKeys = [
    "period",
    "currency",
    "totalExpensesILS",
    "transactionCount",
    "overallMonthlyBudgetILS",
    "monthlyIncomeILS",
    "recurringMonthlyTotalILS",
    "coupleBreakdownILS",
    "categories",
    "topVendors",
    "spendingByWeekdayILS",
    "recent4MonthsTrend",
    "savingsGoalsCount",
  ];
  const clean: Record<string, unknown> = {};
  for (const k of allowedKeys) {
    if (k in obj) clean[k] = obj[k];
  }
  return clean;
}

async function callGemini(
  apiKey: string,
  promptText: string,
  expectJson: boolean,
): Promise<{ ok: boolean; status: number; text?: string; model?: string; errorMessage?: string }> {
  const models = await resolveFreeFlashModels(apiKey);
  const body: Record<string, unknown> = {
    contents: [{ role: "user", parts: [{ text: promptText }] }],
    generationConfig: {
      temperature: 0.35,
      maxOutputTokens: 4096,
      ...(expectJson ? { responseMimeType: "application/json" } : {}),
    },
  };

  let lastStatus = 503;
  let lastError = "Gemini request failed";

  for (const model of models) {
    const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent`;
    try {
      const resp = await fetch(url, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "x-goog-api-key": apiKey,
        },
        body: JSON.stringify(body),
        signal: AbortSignal.timeout(10_000),
      });

      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        lastStatus = resp.status;
        lastError = String(data?.error?.message || "Gemini request failed");
        // Retry next free model on transient overload, rate-limit, or missing model
        if (resp.status === 404 || resp.status === 429 || resp.status >= 500) {
          continue;
        }
        return { ok: false, status: resp.status, errorMessage: lastError };
      }

      const text = (data?.candidates?.[0]?.content?.parts || [])
        .filter((p: { thought?: boolean; text?: string }) => !p.thought && typeof p.text === "string")
        .map((p: { text?: string }) => p.text || "")
        .join("")
        .trim();

      if (text) {
        return { ok: true, status: 200, text, model };
      }
      lastStatus = 502;
      lastError = "Empty response from model";
    } catch {
      lastStatus = 503;
      lastError = "Model request timed out";
    }
  }

  // Clear cache so next call refreshes model list
  cachedModels = null;
  return { ok: false, status: lastStatus, errorMessage: lastError };
}

Deno.serve(async (req: Request) => {
  const origin = req.headers.get("Origin");

  if (req.method === "OPTIONS") {
    if (origin && !ALLOWED_ORIGINS.has(origin)) {
      return new Response("Forbidden", { status: 403 });
    }
    return new Response("ok", { headers: corsHeadersFor(origin) });
  }

  if (req.method !== "POST") {
    return jsonResponse({ error: "Method not allowed" }, 405, origin);
  }

  if (origin && !ALLOWED_ORIGINS.has(origin)) {
    return jsonResponse({ error: "Origin not allowed" }, 403, origin);
  }

  const authHeader = req.headers.get("Authorization");
  if (!authHeader || !authHeader.startsWith("Bearer ")) {
    return jsonResponse({ error: "נדרשת התחברות כדי להשתמש בניתוח AI." }, 401, origin);
  }

  const supabaseUrl = Deno.env.get("SUPABASE_URL");
  const supabaseAnonKey = Deno.env.get("SUPABASE_ANON_KEY");
  const geminiApiKey = Deno.env.get("GEMINI_API_KEY");

  if (!supabaseUrl || !supabaseAnonKey) {
    return jsonResponse({ error: "שגיאת הגדרת שרת Supabase." }, 500, origin);
  }
  if (!geminiApiKey) {
    return jsonResponse(
      { error: "הסוד GEMINI_API_KEY טרם הוגדר ב-Supabase Edge Functions Secrets." },
      503,
      origin,
    );
  }

  // Verify user JWT via Supabase Auth
  const supabase = createClient(supabaseUrl, supabaseAnonKey, {
    global: { headers: { Authorization: authHeader } },
  });
  const { data: { user }, error: authError } = await supabase.auth.getUser();
  if (authError || !user) {
    return jsonResponse({ error: "פג תוקף ההתחברות. יש להתחבר מחדש." }, 401, origin);
  }

  if (!checkRateLimit(user.id)) {
    return jsonResponse({ error: "בוצעו יותר מדי בקשות בדקה האחרונה. המתן רגע ונסה שוב." }, 429, origin);
  }

  // Parse & validate payload size
  const rawBody = await req.text();
  if (rawBody.length > 24_000) {
    return jsonResponse({ error: "הנתונים שנשלחו גדולים מדי." }, 413, origin);
  }

  let payload: { mode?: string; question?: string; snapshot?: unknown };
  try {
    payload = JSON.parse(rawBody);
  } catch {
    return jsonResponse({ error: "בקשה לא תקינה." }, 400, origin);
  }

  const mode = payload.mode === "question" ? "question" : "analysis";
  const snapshot = sanitizeSnapshot(payload.snapshot);
  const snapshotJson = JSON.stringify(snapshot);

  let prompt = "";
  let expectJson = false;

  if (mode === "question") {
    const question = String(payload.question || "").trim().slice(0, 240);
    if (!question) {
      return jsonResponse({ error: "נא להזין שאלה." }, 400, origin);
    }
    prompt = `אתה יועץ כלכלת משפחה ישראלי. ענה בעברית ברורה, תמציתית ומעשית (עד 5 שורות או 4 נקודות קצרות) עם מספרים ב-₪ המבוססים אך ורק על הנתונים.
שאלת המשתמש: "${question}"
נתוני ההוצאות האנונימיים:
${snapshotJson}`;
  } else {
    expectJson = true;
    prompt = `אתה יועץ כלכלת משפחה ישראלי חד, מעשי ותמציתי. כל הסכומים בשקלים (₪).
נתח את סיכום ההוצאות האנונימי הבא והחזר JSON תקין בלבד (ללא טקסט מסביב) במבנה:
{
  "summary": "משפט סיכום אחד חד וברור על המצב החודשי",
  "savingOpportunityMonthly": 500,
  "insights": [
    { "type": "danger|warn|good|tip", "title": "כותרת קצרה", "detail": "תובנה חדה ומעשית עם מספרים ב-₪" }
  ],
  "nextMonthPlan": "המלצת פעולה ממוקדת אחת קונקרטית לחודש הבא"
}
תן 4 תובנות מגוונות וקונקרטיות (אל תחזור על נתונים טריוויאליים בלי תובנה). התייחס לנתונים בלבד:
${snapshotJson}`;
  }

  const result = await callGemini(geminiApiKey, prompt, expectJson);
  if (!result.ok) {
    const status = result.status;
    let userMsg = "לא ניתן לקבל תשובה מ-Gemini כרגע. נסה שוב בעוד רגע.";
    if (status === 400 || status === 401 || status === 403) {
      userMsg = "מפתח GEMINI_API_KEY בשרת אינו תקין או חסר הרשאה. בדוק אותו ב-Supabase Secrets.";
    } else if (status === 429) {
      userMsg = "הגעת למכסת הבקשות החינמית לדקה ב-Google AI Studio. המתן כדקה ונסה שוב.";
    } else if (status >= 500) {
      userMsg = "שרתי Google AI Studio עמוסים כרגע. נסה שוב בעוד כמה שניות.";
    }
    return jsonResponse({ error: userMsg }, status >= 400 && status < 600 ? status : 502, origin);
  }

  if (mode === "analysis") {
    const cleaned = (result.text || "")
      .replace(/^```(?:json)?\s*/i, "")
      .replace(/\s*```$/, "")
      .trim();
    try {
      const parsed = JSON.parse(cleaned);
      return jsonResponse({ mode, model: result.model, data: parsed }, 200, origin);
    } catch {
      return jsonResponse({ mode, model: result.model, text: result.text }, 200, origin);
    }
  }

  return jsonResponse({ mode, model: result.model, text: result.text }, 200, origin);
});
