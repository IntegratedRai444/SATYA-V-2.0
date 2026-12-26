/**
 * Supabase connectivity & schema validation script.
 * Tests URL + anon/service keys against every table in database/schema.sql.
 *
 * Usage: node scripts/check-supabase.js
 * Reads credentials from server/.env (or environment).
 */
const fs = require('fs');
const path = require('path');

// --- Load .env (arg: path to env file, default server/.env) ---
const envPath = process.argv[2]
  ? path.resolve(process.argv[2])
  : path.join(__dirname, '..', '.env');
const env = {};
if (fs.existsSync(envPath)) {
  for (const line of fs.readFileSync(envPath, 'utf8').split('\n')) {
    const m = line.match(/^\s*([A-Z0-9_]+)\s*=\s*(.*)\s*$/);
    if (m) env[m[1]] = m[2].replace(/^["']|["']$/g, '');
  }
}
const URL_ = process.env.SUPABASE_URL || env.SUPABASE_URL;
const ANON = process.env.SUPABASE_ANON_KEY || env.SUPABASE_ANON_KEY;
const SERVICE = process.env.SUPABASE_SERVICE_ROLE_KEY || env.SUPABASE_SERVICE_ROLE_KEY;

const TABLES = [
  'users', 'tasks', 'chat_conversations', 'chat_messages',
  'notifications', 'user_preferences', 'api_keys', 'login_attempts',
  'auth_sessions', 'password_reset_tokens', 'audit_logs', 'settings',
];

async function probe(base, key, label) {
  console.log(`\n=== ${label} ===`);
  if (!URL_ || !key) { console.log('  MISSING URL or KEY'); return; }
  const headers = { apikey: key, Authorization: `Bearer ${key}` };

  // 1. Root connectivity
  try {
    const r = await fetch(`${URL_}/rest/v1/`, { headers });
    console.log(`  REST root: HTTP ${r.status} ${r.ok ? 'OK' : 'FAIL'}`);
  } catch (e) {
    console.log(`  REST root: CONNECTION FAILED - ${e.message}`);
    return;
  }

  // 2. Per-table SELECT (RLS test: anon should get 200 + filtered rows, or 401/403 if locked)
  for (const t of TABLES) {
    try {
      const r = await fetch(`${URL_}/rest/v1/${t}?select=*&limit=1`, { headers });
      const body = await r.text();
      if (r.ok) {
        const rows = JSON.parse(body);
        console.log(`  ${t.padEnd(24)} HTTP ${r.status}  OK (${rows.length} row visible)`);
      } else {
        let msg = body.slice(0, 120);
        try { msg = JSON.parse(body).message || msg; } catch {}
        console.log(`  ${t.padEnd(24)} HTTP ${r.status}  ${msg}`);
      }
    } catch (e) {
      console.log(`  ${t.padEnd(24)} FETCH ERROR - ${e.message}`);
    }
  }
}

(async () => {
  console.log(`Supabase URL: ${URL_ || 'NOT SET'}`);
  console.log(`Anon key:     ${ANON ? ANON.slice(0, 20) + '...' : 'NOT SET'}`);
  console.log(`Service key:  ${SERVICE ? SERVICE.slice(0, 20) + '...' : 'NOT SET'}`);
  await probe(URL_, ANON, 'ANON KEY (client-side, RLS applies)');
  if (SERVICE) await probe(URL_, SERVICE, 'SERVICE ROLE (server-side, bypasses RLS)');
})();
