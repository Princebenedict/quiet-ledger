import { serve } from "@hono/node-server";
import { serveStatic } from "@hono/node-server/serve-static";
import { Hono } from "hono";
import { basicAuth } from "hono/basic-auth";
import { DatabaseSync } from "node:sqlite";
import { createHash, randomUUID } from "node:crypto";
import { mkdirSync } from "node:fs";

// ---------- config ----------
const PASSWORD = process.env.APP_PASSWORD;
if (!PASSWORD) {
  console.error("Set APP_PASSWORD before starting. The dashboard holds financial data.");
  process.exit(1);
}
// Each value is the gateway base URL shown on the connector's detail page in the Fly dashboard.
const GW = {
  llm: process.env.GW_LLM, // OpenAI-compatible connector (OpenRouter)
  box: process.env.GW_BOX,
  pinecone: process.env.GW_PINECONE, // Pinecone connector gateway URL (no index name)
};
const MODEL = process.env.LLM_MODEL ?? "anthropic/claude-sonnet-4.5";
const PC_INDEX = process.env.PC_INDEX ?? "quiet-ledger-mem";
const PC_JSON = { "content-type": "application/json", "X-Pinecone-API-Version": "2025-04" };

// ---------- storage ----------
mkdirSync("data", { recursive: true });
const db = new DatabaseSync("data/ledger.db");
db.exec(`
create table if not exists receipts(id text primary key, merchant text, date text, amount real, currency text, category text, items text, box_file_id text, source text, created_at text);
create table if not exists proposals(id text primary key, kind text, title text, reason text, payload text, status text, outcome text, created_at text, decided_at text, receipt_id text);
create table if not exists audit(seq integer primary key autoincrement, ts text, event text, ref text, detail text, prev text, hash text);
`);

const rows = (sql: string, ...a: any[]) => db.prepare(sql).all(...a) as any[];
const one = (sql: string, ...a: any[]) => db.prepare(sql).get(...a) as any;

// Append-only audit log. Each row hashes the previous row, so edits are detectable.
function audit(event: string, ref: string, detail: unknown) {
  const prev = one("select hash from audit order by seq desc limit 1")?.hash ?? "genesis";
  const ts = new Date().toISOString();
  const d = JSON.stringify(detail);
  const hash = createHash("sha256").update(prev + ts + event + ref + d).digest("hex");
  db.prepare("insert into audit(ts,event,ref,detail,prev,hash) values(?,?,?,?,?,?)").run(ts, event, ref, d, prev, hash);
}

// ---------- connector gateway ----------
async function gw(base: string | undefined, path: string, init: RequestInit = {}) {
  if (!base) throw new Error("Connector not configured");
  const r = await fetch(base.replace(/\/$/, "") + path, { ...init, signal: AbortSignal.timeout(60_000) });
  const text = await r.text();
  if (!r.ok) throw new Error(`Gateway ${r.status}: ${text.slice(0, 300)}`);
  return text ? JSON.parse(text) : {};
}

async function boxUpload(name: string, data: Buffer, type: string): Promise<string> {
  const fd = new FormData();
  fd.append("attributes", JSON.stringify({ name, parent: { id: process.env.BOX_FOLDER_ID ?? "0" } }));
  fd.append("file", new Blob([data as unknown as BlobPart], { type }), name);
  const r = await gw(GW.box, process.env.BOX_UPLOAD_PATH ?? "/2.0/files/content", { method: "POST", body: fd });
  return r.entries?.[0]?.id;
}

const slug = (m: string) => "m:" + m.toLowerCase().replace(/[^a-z0-9]+/g, "-");

// The connector allows embed, upsert and fetch, so memory is an exact lookup by merchant id.
async function recallCategory(merchant: string): Promise<string | null> {
  if (!GW.pinecone) return null;
  try {
    const id = slug(merchant);
    const res = await gw(GW.pinecone, `/indexes/${PC_INDEX}/vectors/fetch?ids=${encodeURIComponent(id)}&namespace=ledger`, { headers: PC_JSON });
    const m = res.vectors?.[id]?.metadata;
    return m?.merchant?.toLowerCase() === merchant.toLowerCase() ? m.category : null;
  } catch {
    return null;
  }
}

async function remember(r: { merchant: string; category: string; amount: number; date: string }) {
  if (!GW.pinecone) return;
  const e = await gw(GW.pinecone, "/embed", {
    method: "POST",
    headers: PC_JSON,
    body: JSON.stringify({ model: "llama-text-embed-v2", parameters: { input_type: "passage", truncate: "END" }, inputs: [{ text: `${r.merchant} ${r.category}` }] }),
  });
  const values = e.data?.[0]?.values;
  if (!values) throw new Error("No embedding returned");
  await gw(GW.pinecone, `/indexes/${PC_INDEX}/vectors/upsert`, {
    method: "POST",
    headers: PC_JSON,
    body: JSON.stringify({ namespace: "ledger", vectors: [{ id: slug(r.merchant), values, metadata: { merchant: r.merchant, category: r.category, last_amount: r.amount, last_date: r.date } }] }),
  });
}

// ---------- extraction ----------
const CATS = ["groceries", "dining", "transport", "software", "utilities", "health", "shopping", "travel", "subscriptions", "other"];

async function extract(input: { text?: string; image?: { mime: string; b64: string } }) {
  const prompt =
    "Extract this receipt. Reply with JSON only: {merchant, date (YYYY-MM-DD), amount (number, the total paid), currency (ISO code), category (one of " +
    CATS.join(", ") +
    "), items: [{name, price}]}. Use null for anything you cannot read. Never guess.\n" +
    (input.text ?? "");
  const content: any[] = [{ type: "text", text: prompt }];
  if (input.image) content.push({ type: "image_url", image_url: { url: `data:${input.image.mime};base64,${input.image.b64}` } });
  const out = await gw(GW.llm, "/chat/completions", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ model: MODEL, messages: [{ role: "user", content }], response_format: { type: "json_object" } }),
  });
  const raw: string = out.choices?.[0]?.message?.content ?? "";
  let j: any;
  try {
    j = JSON.parse(raw.replace(/```json|```/g, "").trim());
  } catch {
    console.error("extract: model reply was not JSON:", raw.slice(0, 500));
    throw new Error("The model did not return readable data for this receipt. Nothing was saved. Try a sharper, closer photo or paste the text.");
  }
  const missing: string[] = [];
  if (typeof j.merchant !== "string" || !j.merchant.trim()) missing.push("merchant");
  if (!/^\d{4}-\d{2}-\d{2}$/.test(j.date ?? "")) missing.push("date (with year)");
  if (typeof j.amount !== "number") missing.push("total");
  if (missing.length) {
    console.error("extract: missing", missing.join(", "), "raw:", raw.slice(0, 500));
    throw new Error(`Could not read the ${missing.join(", ")} on this receipt. Nothing was saved. Try a sharper photo or paste the text.`);
  }
  return {
    merchant: j.merchant.trim(),
    date: j.date as string,
    amount: j.amount as number,
    currency: (j.currency ?? "USD") as string,
    category: CATS.includes(j.category) ? (j.category as string) : "other",
    items: Array.isArray(j.items) ? j.items : [],
  };
}

// ---------- analysis ----------
function subscriptions() {
  const by = new Map<string, any[]>();
  for (const r of rows("select * from receipts order by date")) {
    const k = r.merchant.toLowerCase();
    by.set(k, [...(by.get(k) ?? []), r]);
  }
  const out: any[] = [];
  for (const list of by.values()) {
    if (list.length < 2) continue;
    const gaps = list.slice(1).map((r, i) => (Date.parse(r.date) - Date.parse(list[i].date)) / 864e5);
    if (!gaps.every((g) => g >= 26 && g <= 35)) continue;
    const last = list[list.length - 1];
    out.push({ merchant: last.merchant, currency: last.currency, amount: last.amount, prev: list[list.length - 2].amount, annual: last.amount * 12, last: last.date, count: list.length });
  }
  return out;
}

function propose(kind: string, title: string, reason: string, payload: any, receiptId: string) {
  const dupe = one("select 1 as x from proposals where kind=? and status='pending' and json_extract(payload,'$.merchant')=?", kind, payload.merchant);
  if (dupe) return;
  const id = randomUUID();
  db.prepare("insert into proposals(id,kind,title,reason,payload,status,created_at,receipt_id) values(?,?,?,?,?, 'pending', ?, ?)").run(
    id, kind, title, reason, JSON.stringify(payload), new Date().toISOString(), receiptId,
  );
  audit("proposal.created", id, { kind, title, reason, payload, receipt: receiptId });
}

function analyze(receiptId: string) {
  const r = one("select * from receipts where id=?", receiptId);
  const twin = rows("select * from receipts where lower(merchant)=lower(?) and id<>? and amount=? and abs(julianday(date)-julianday(?))<=3", r.merchant, r.id, r.amount, r.date)[0];
  if (twin) {
    const evidence = `Two charges of ${r.amount} ${r.currency} from ${r.merchant}, on ${twin.date} and ${r.date}.`;
    propose("dispute_charge", `Possible duplicate charge at ${r.merchant}`, evidence, {
      merchant: r.merchant, evidence,
      draft: `Hello, I was charged ${r.amount} ${r.currency} by ${r.merchant} twice, on ${twin.date} and ${r.date}. Please review the second charge and refund it if it was made in error.`,
    }, r.id);
  }
  const s = subscriptions().find((x) => x.merchant.toLowerCase() === r.merchant.toLowerCase());
  if (s && s.amount > s.prev * 1.05) {
    const pct = Math.round((s.amount / s.prev - 1) * 100);
    const evidence = `${s.merchant} went from ${s.prev} to ${s.amount} ${s.currency} (+${pct}%). Annual cost is now ${s.annual.toFixed(2)} ${s.currency}.`;
    propose("cancel_subscription", `Review ${s.merchant}: price rose ${pct}%`, evidence, { merchant: s.merchant, evidence, annual: s.annual, currency: s.currency }, r.id);
  }
}

// ---------- execution (only reachable from an approval) ----------
async function execute(p: any): Promise<string> {
  const pl = JSON.parse(p.payload);
  if (p.kind === "tax_report") {
    const list = rows("select * from receipts where substr(date,1,4)=? order by date", String(pl.year));
    const q = (v: any) => `"${String(v ?? "").replace(/"/g, '""')}"`;
    const csv = ["merchant,date,amount,currency,category", ...list.map((r) => [r.merchant, r.date, r.amount, r.currency, r.category].map(q).join(","))].join("\n");
    if (!GW.box) throw new Error("Box connector is not configured, so the report could not be stored.");
    const id = await boxUpload(`quiet-ledger-${pl.year}-${p.id.slice(0, 6)}.csv`, Buffer.from(csv), "text/csv");
    return `Report with ${list.length} receipts stored in Box (file ${id}).`;
  }
  if (p.kind === "cancel_subscription")
    return "Approved. No cancellation runner is connected in this build, so nothing was cancelled. Cancel it with the merchant directly.";
  if (p.kind === "dispute_charge")
    return "Approved. The dispute draft is saved with this record. Nothing was sent automatically; send it to your card issuer.";
  throw new Error("Unknown proposal kind");
}

// ---------- http ----------
const app = new Hono();
app.use("*", basicAuth({ username: "ledger", password: PASSWORD }));

app.get("/api/state", (c) =>
  c.json({
    receipts: rows("select id,merchant,date,amount,currency,category,box_file_id,source from receipts order by date desc limit 500"),
    proposals: rows("select * from proposals order by created_at desc limit 100").map((p) => ({ ...p, payload: JSON.parse(p.payload) })),
    subscriptions: subscriptions(),
    audit: rows("select seq,ts,event,ref,detail from audit order by seq desc limit 40").map((a) => ({ ...a, detail: JSON.parse(a.detail) })),
    connectors: { llm: !!GW.llm, box: !!GW.box, pinecone: !!GW.pinecone },
  }),
);

app.post("/api/ingest", async (c) => {
  const b = await c.req.parseBody();
  const file = b.file instanceof File ? b.file : null;
  const text = typeof b.text === "string" ? b.text.trim() : "";
  if (!file && !text) return c.json({ error: "Add a photo or paste the receipt text." }, 400);
  const id = randomUUID();
  audit("ingest.received", id, { source: file ? "photo" : "text", name: file?.name ?? null });
  try {
    const buf = file ? Buffer.from(await file.arrayBuffer()) : Buffer.from(text);
    const x = await extract({ text, image: file ? { mime: file.type || "image/jpeg", b64: buf.toString("base64") } : undefined });
    const remembered = await recallCategory(x.merchant);
    if (remembered) x.category = remembered;
    let boxId: string | null = null;
    let boxError: string | null = null;
    if (GW.box) {
      try { boxId = await boxUpload(`${id.slice(0, 8)}-${file?.name ?? "receipt.txt"}`, buf, file?.type || "text/plain"); }
      catch (e: any) { boxError = e.message; }
    }
    db.prepare("insert into receipts values(?,?,?,?,?,?,?,?,?,?)").run(id, x.merchant, x.date, x.amount, x.currency, x.category, JSON.stringify(x.items), boxId, file ? "photo" : "text", new Date().toISOString());
    audit("ingest.extracted", id, { ...x, box: boxId, boxError, categoryFromMemory: !!remembered });
    try { await remember(x); } catch (e: any) { audit("memory.failed", id, { error: e.message }); }
    analyze(id);
    return c.json({ ok: true, id, boxError });
  } catch (e: any) {
    audit("ingest.failed", id, { error: e.message });
    return c.json({ error: e.message }, 422);
  }
});

app.post("/api/report", async (c) => {
  const { year } = await c.req.json();
  const n = one("select count(*) as n from receipts where substr(date,1,4)=?", String(year)).n;
  if (!n) return c.json({ error: `No receipts for ${year} yet.` }, 400);
  propose("tax_report", `Generate ${year} expense report`, `${n} receipts from ${year} will be exported as CSV and stored in Box.`, { merchant: `report-${year}`, year, evidence: `${n} receipts` }, "");
  return c.json({ ok: true });
});

// The only path to execute(): a pending proposal must be explicitly approved.
app.post("/api/proposals/:id/:act", async (c) => {
  const { id, act } = c.req.param();
  if (act !== "approve" && act !== "reject") return c.json({ error: "Unknown action" }, 400);
  const status = act === "approve" ? "approved" : "rejected";
  const res = db.prepare("update proposals set status=?, decided_at=? where id=? and status='pending'").run(status, new Date().toISOString(), id);
  if (!res.changes) return c.json({ error: "Already decided, or not found." }, 409);
  const p = one("select * from proposals where id=?", id);
  audit(`proposal.${status}`, id, { kind: p.kind, title: p.title });
  if (act === "reject") return c.json({ ok: true });
  try {
    const outcome = await execute(p);
    db.prepare("update proposals set status='done', outcome=? where id=?").run(outcome, id);
    audit("proposal.outcome", id, { outcome });
    return c.json({ ok: true, outcome });
  } catch (e: any) {
    db.prepare("update proposals set status='failed', outcome=? where id=?").run(e.message, id);
    audit("proposal.failed", id, { error: e.message });
    return c.json({ error: e.message }, 422);
  }
});

app.get("/api/audit/verify", (c) => {
  let prev = "genesis";
  for (const a of rows("select * from audit order by seq")) {
    const h = createHash("sha256").update(prev + a.ts + a.event + a.ref + a.detail).digest("hex");
    if (a.prev !== prev || a.hash !== h) return c.json({ ok: false, brokenAt: a.seq });
    prev = a.hash;
  }
  return c.json({ ok: true });
});

app.use("/*", serveStatic({ root: "./public" }));

serve({ fetch: app.fetch, port: Number(process.env.PORT ?? 8080) }, (i) => console.log(`Quiet Ledger on :${i.port}`));