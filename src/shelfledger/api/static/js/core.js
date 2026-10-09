// Shared helpers for every screen: building elements safely, talking to the API, words, dialogs.
// Nothing in this app writes HTML from data: text always goes in as text.

import { DICT } from './i18n.js';

/* ------------------------------------------------------------------ elements */

export function h(tag, props, ...kids) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key === 'class') el.className = value;
    else if (key === 'text') el.textContent = value;
    else if (key.startsWith('on') && typeof value === 'function') el.addEventListener(key.slice(2), value);
    else if (key === 'value') el.value = value;
    else if (key === 'checked' || key === 'disabled' || key === 'selected' || key === 'required') el[key] = !!value;
    else el.setAttribute(key, value === true ? '' : String(value));
  }
  append(el, kids);
  return el;
}

function append(el, kids) {
  for (const kid of kids) {
    if (kid === undefined || kid === null || kid === false) continue;
    if (Array.isArray(kid)) append(el, kid);
    else if (kid instanceof Node) el.appendChild(kid);
    else el.appendChild(document.createTextNode(String(kid)));
  }
}

export function clear(el) {
  while (el.firstChild) el.removeChild(el.firstChild);
  return el;
}

export function fill(el, ...kids) {
  clear(el);
  append(el, kids);
  return el;
}

/* ------------------------------------------------------------------ words */

let lang = 'en';
try {
  const saved = localStorage.getItem('sl-lang');
  if (saved === 'en' || saved === 'ur') lang = saved;
} catch (e) { /* storage may be blocked: English it is */ }

export function getLang() { return lang; }

export function setLang(next) {
  lang = next === 'ur' ? 'ur' : 'en';
  try { localStorage.setItem('sl-lang', lang); } catch (e) { /* ignore */ }
  document.documentElement.lang = lang === 'ur' ? 'ur-Latn' : 'en';
}

// t('key', {n: 3}) -> the sentence in the chosen language, with {n} filled in
export function t(key, vars) {
  const table = DICT[lang] || DICT.en;
  let text = table[key] ?? DICT.en[key] ?? key;
  if (vars) for (const [k, v] of Object.entries(vars)) text = text.split('{' + k + '}').join(String(v));
  return text;
}

/* ------------------------------------------------------------------ formatting */

export function money(value) {
  if (value === null || value === undefined) return '—';
  const n = Number(value);
  return 'Rs ' + (Number.isFinite(n) ? n.toLocaleString('en-PK', { minimumFractionDigits: 2, maximumFractionDigits: 2 }) : String(value));
}

export function when(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '—';
  return d.toLocaleString(lang === 'ur' ? 'en-GB' : undefined, { dateStyle: 'medium', timeStyle: 'short' });
}

export function clock(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? '—' : d.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' });
}

export function pill(text, tone) {
  return h('span', { class: 'pill' + (tone ? ' ' + tone : ''), text });
}

/* ------------------------------------------------------------------ the session */

let token = null;
let me = null;
try { token = sessionStorage.getItem('sl-token'); } catch (e) { /* ignore */ }

export function getToken() { return token; }
export function getMe() { return me; }
export function setMe(value) { me = value; }

export function setSession(newToken) {
  token = newToken;
  try {
    if (newToken) sessionStorage.setItem('sl-token', newToken);
    else sessionStorage.removeItem('sl-token');
  } catch (e) { /* the token then lives only in memory */ }
  if (!newToken) me = null;
}

let onExpired = () => {};
export function whenExpired(fn) { onExpired = fn; }

// Called when the server says the person must first finish account setup (a new password or
// two-step sign-in), for example because an admin reset their password while they were signed in.
let onSetup = () => {};
export function whenSetupNeeded(fn) { onSetup = fn; }

/* ------------------------------------------------------------------ the API */

export class ApiError extends Error {
  constructor(status, body) {
    super(describe(status, body));
    this.status = status;
    this.code = (body && body.error) || 'unknown';
    this.requestId = (body && body.request_id) || null;
  }
}

function describe(status, body) {
  const code = body && body.error;
  if (code === 'forbidden') return t('err.forbidden');
  if (code === 'session_invalid') return t('err.expired');
  if (code === 'setup_required') return t('err.setup');
  if (code === 'rate_limited') return t('err.slow');
  if (code === 'internal' || status >= 500) return t('err.internal');
  if (code === 'invalid_request' && Array.isArray(body.fields) && body.fields.length) {
    return body.fields.map((f) => (f.field || '?') + ': ' + (f.problem || f.message || t('err.invalid'))).join('; ');
  }
  if (body && typeof body.message === 'string' && body.message) return body.message;
  return t('err.generic');
}

export async function api(method, path, body) {
  const headers = {};
  if (token) headers.Authorization = 'Bearer ' + token;
  const init = { method, headers, cache: 'no-store' };
  if (body !== undefined) {
    headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(body);
  }
  let res;
  try {
    res = await fetch('/v1' + path, init);
  } catch (e) {
    throw new ApiError(0, { error: 'offline', message: t('err.offline') });
  }
  if (res.status === 204) return null;
  let data = null;
  try { data = await res.json(); } catch (e) { /* not JSON */ }
  if (!res.ok) {
    if (res.status === 401 && data && data.error === 'session_invalid' && token) onExpired();
    if (res.status === 403 && data && data.error === 'setup_required' && token) onSetup();
    throw new ApiError(res.status, data);
  }
  return data;
}

/* ------------------------------------------------------------------ messages */

export function toast(text, tone) {
  const box = document.getElementById('toasts');
  const el = h('div', { class: 'toast' + (tone ? ' ' + tone : ''), text });
  box.appendChild(el);
  setTimeout(() => el.remove(), tone === 'bad' ? 7000 : 3500);
}

// Run an action: show a toast with the result or the error; never leave a button stuck.
export async function act(button, fn, okText) {
  if (button) button.disabled = true;
  try {
    const result = await fn();
    if (okText) toast(okText, 'ok');
    return { ok: true, result };
  } catch (e) {
    toast(e instanceof ApiError ? e.message : t('err.generic'), 'bad');
    return { ok: false, error: e };
  } finally {
    if (button) button.disabled = false;
  }
}

/* ------------------------------------------------------------------ dialogs (no window.prompt) */

// fields: [{name, label, type, required, maxlength, min, max, value, options, hint}]
export function askForm({ title, intro, fields, confirm, danger, validate }) {
  const dlg = document.getElementById('dlg');
  return new Promise((resolve) => {
    const inputs = {};
    const rows = fields.map((f) => {
      let input;
      if (f.type === 'textarea') {
        input = h('textarea', { id: 'f-' + f.name, rows: 3, maxlength: f.maxlength || 500, required: f.required !== false, value: f.value || '' });
      } else if (f.type === 'select') {
        input = h('select', { id: 'f-' + f.name }, f.options.map((o) => h('option', { value: o.value, selected: o.value === f.value }, o.label)));
      } else {
        input = h('input', {
          id: 'f-' + f.name, type: f.type || 'text', required: f.required !== false, maxlength: f.maxlength,
          min: f.min, max: f.max, value: f.value ?? '', autocomplete: f.type === 'password' ? 'new-password' : 'off',
          inputmode: f.inputmode,
        });
      }
      inputs[f.name] = input;
      return h('label', { class: 'field', for: 'f-' + f.name }, h('span', { text: f.label }), input, f.hint ? h('small', { text: f.hint }) : null);
    });
    const submit = h('button', { type: 'submit', class: 'btn ' + (danger ? 'danger' : 'primary'), text: confirm || t('ok') });
    const cancel = h('button', { type: 'button', class: 'btn', text: t('cancel'), onclick: () => dlg.close('cancel') });
    const problem = h('p', { class: 'form-msg', role: 'alert' });
    const form = h('form', { method: 'dialog', class: 'dialog-form' },
      h('h2', { text: title }), intro ? h('p', { class: 'muted', text: intro }) : null, rows, problem,
      h('div', { class: 'row end' }, cancel, submit));
    form.addEventListener('submit', (ev) => {
      ev.preventDefault();
      if (!form.reportValidity()) return;
      const out = {};
      for (const f of fields) {
        const raw = inputs[f.name].value;
        out[f.name] = f.type === 'number' ? Number(raw) : (f.trim === false ? raw : raw.trim());
      }
      const bad = validate ? validate(out) : null;
      if (bad) { problem.textContent = bad; return; } // the box stays open so nothing typed is lost
      dlg.close('ok');
      resolve(out);
    });
    dlg.addEventListener('close', () => resolve(null), { once: true });
    fill(dlg, form);
    dlg.showModal();
    const first = form.querySelector('input,textarea,select');
    if (first) first.focus();
  });
}

export function askReason({ title, intro, label, confirm, danger }) {
  return askForm({
    title, intro, confirm, danger,
    fields: [{ name: 'reason', label: label || t('reason'), type: 'textarea', maxlength: 500 }],
  }).then((v) => (v ? v.reason : null));
}

// Show a value that is displayed only once (a temporary password, a setup key, recovery codes)
// in a dialog, with a Copy button. Resolves when the dialog is closed. Nothing is stored.
export function showSecret({ title, intro, text, multiline }) {
  const dlg = document.getElementById('dlg');
  return new Promise((resolve) => {
    const copy = h('button', { type: 'button', class: 'btn', text: t('copy'), onclick: async () => {
      try { await navigator.clipboard.writeText(text); toast(t('copied'), 'ok'); } catch (e) { toast(t('copy.fail'), 'bad'); }
    } });
    const close = h('button', { type: 'button', class: 'btn primary', text: t('close'), onclick: () => dlg.close('ok') });
    dlg.addEventListener('close', () => resolve(), { once: true });
    fill(dlg, h('div', { class: 'dialog-form' },
      h('h2', { text: title }), intro ? h('p', { class: 'muted', text: intro }) : null,
      h('pre', { class: 'secret' + (multiline ? ' multi' : ''), text, tabindex: '0' }),
      h('div', { class: 'row end' }, copy, close)));
    dlg.showModal();
    close.focus();
  });
}

export function dialogOpen() {
  const dlg = document.getElementById('dlg');
  return !!dlg && dlg.open;
}

/* ------------------------------------------------------------------ small widgets */

export function empty(text) { return h('p', { class: 'empty', text }); }

export function table(headers, rows) {
  return h('div', { class: 'scroll' }, h('table', { class: 'tbl' },
    h('thead', null, h('tr', null, headers.map((x) => h('th', { scope: 'col', text: x })))),
    h('tbody', null, rows)));
}

// Re-run `load` on a timer while the screen is showing and the page is visible.
export function poll(load, every) {
  let stopped = false;
  let busy = false;
  async function tick() {
    if (stopped || busy || document.hidden || dialogOpen()) return;
    busy = true;
    try { await load(); } catch (e) { /* a later tick will try again */ } finally { busy = false; }
  }
  const id = setInterval(tick, every || 5000);
  return () => { stopped = true; clearInterval(id); };
}
