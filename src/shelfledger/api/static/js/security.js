// Two-step sign-in for your own account: set it up, see its state, get new recovery codes, turn
// it off. Also used as the forced screen for a role that must have it before anything else.
// The setup key and the recovery codes live only in variables on this page, never in storage.

import { act, api, askForm, fill, h, t, toast } from './core.js';

export function mount(root, { me }) {
  return run(root, me, null);
}

// `done` runs when a forced setup finishes, so the shell can look at the account again.
export function mountForced(root, me, done) {
  return run(root, me, done);
}

function run(root, _me, done) {
  const box = h('div', { class: 'steps' });
  let alive = true;

  fill(root, h('section', { class: 'panel' },
    h('h1', { text: t('sec.title') }),
    h('p', { class: 'muted', text: t(done ? 'gate.mfa.intro' : 'sec.intro') }),
    box));
  load().catch((e) => toast(e.message, 'bad'));

  async function load() {
    const status = await api('GET', '/me/mfa');
    if (!alive) return;
    if (status.enabled) manage(status); else begin(status);
  }

  // ------------------------------------------------------------------ not on yet
  function begin(status) {
    const pw = h('input', { id: 'sec-pw', type: 'password', required: true, maxlength: 256, autocomplete: 'current-password' });
    const go = h('button', { type: 'submit', class: 'btn primary', text: t('sec.start') });
    const msg = h('p', { class: 'form-msg', role: 'alert' });
    const form = h('form', { class: 'step', onsubmit: async (ev) => {
      ev.preventDefault();
      msg.textContent = '';
      go.disabled = true;
      try {
        const out = await api('POST', '/me/mfa/setup', { password: pw.value });
        pw.value = '';
        showKey(out);
      } catch (e) {
        pw.value = '';
        msg.textContent = e.status === 401 ? t('sec.pw.bad') : e.message;
        pw.focus();
      } finally {
        go.disabled = false;
      }
    } },
    h('h2', { text: t('sec.step1') }),
    status.required ? h('p', { class: 'callout', text: t('sec.required') }) : null,
    h('label', { class: 'field', for: 'sec-pw' }, h('span', { text: t('sec.pw') }), pw),
    msg, h('div', { class: 'row' }, go));
    fill(box, form);
    pw.focus();
  }

  function showKey(out) {
    const code = h('input', { id: 'sec-code', type: 'text', required: true, maxlength: 12, inputmode: 'numeric', autocomplete: 'one-time-code', pattern: '[0-9 ]{6,7}' });
    const go = h('button', { type: 'submit', class: 'btn primary', text: t('sec.confirm') });
    const msg = h('p', { class: 'form-msg', role: 'alert' });
    // only ever link to an authenticator entry
    const safe = typeof out.uri === 'string' && out.uri.startsWith('otpauth://totp/');
    const form = h('form', { class: 'step', onsubmit: async (ev) => {
      ev.preventDefault();
      msg.textContent = '';
      go.disabled = true;
      try {
        const res = await api('POST', '/me/mfa/confirm', { code: code.value });
        showCodes(res.recovery_codes);
      } catch (e) {
        code.value = '';
        msg.textContent = e.status === 401 ? t('sec.code.bad') : e.message;
        code.focus();
      } finally {
        go.disabled = false;
      }
    } },
    h('h2', { text: t('sec.step2') }), h('p', { class: 'muted', text: t('sec.step2.intro') }),
    h('p', { class: 'muted', text: t('sec.key') }),
    h('pre', { class: 'secret', text: out.secret, tabindex: '0' }),
    safe ? h('p', null, h('a', { href: out.uri, text: t('sec.link') })) : null,
    h('h2', { text: t('sec.step3') }),
    h('label', { class: 'field', for: 'sec-code' }, h('span', { text: t('sec.code') }), code),
    msg, h('div', { class: 'row' }, go));
    fill(box, form);
    code.focus();
  }

  function showCodes(codes) {
    const saved = h('input', { id: 'sec-saved', type: 'checkbox' });
    const next = h('button', { type: 'button', class: 'btn primary', text: t('sec.codes.done'), disabled: true, onclick: () => finish() });
    saved.addEventListener('change', () => { next.disabled = !saved.checked; });
    const copy = h('button', { type: 'button', class: 'btn', text: t('sec.codes.copy'), onclick: async () => {
      try { await navigator.clipboard.writeText(codes.join('\n')); toast(t('copied'), 'ok'); } catch (e) { toast(t('copy.fail'), 'bad'); }
    } });
    fill(box, h('div', { class: 'step' },
      h('h2', { text: t('sec.codes.title') }), h('p', { class: 'muted', text: t('sec.codes.intro') }),
      h('ul', { class: 'codes' }, codes.map((c) => h('li', { text: c }))),
      h('div', { class: 'row' }, copy),
      h('label', { class: 'check', for: 'sec-saved' }, saved, h('span', { text: t('sec.codes.saved') })),
      h('div', { class: 'row' }, next)));
    next.scrollIntoView({ block: 'nearest' });
  }

  function finish() {
    if (done) { alive = false; done(); return; }
    load().catch((e) => toast(e.message, 'bad'));
  }

  // --------------------------------------------------------------------- already on
  function manage(status) {
    fill(box, h('div', { class: 'step' },
      h('h2', { text: t('sec.on.title') }),
      h('p', null, h('strong', { text: t('sec.on') }), ' · ', t('sec.recovery.left', { n: status.recovery_codes_left })),
      status.recovery_codes_left <= 2 ? h('p', { class: 'callout warn', text: t('sec.recovery.low') }) : null,
      status.required ? h('p', { class: 'muted', text: t('sec.required') }) : null,
      h('div', { class: 'row wrap' },
        h('button', { type: 'button', class: 'btn', text: t('sec.newcodes'), onclick: async (ev) => {
          const f = await askForm({ title: t('sec.newcodes'), intro: t('sec.newcodes.intro'), confirm: t('sec.newcodes'), fields: passwordAndCode() });
          if (!f) return;
          const r = await act(ev.currentTarget, () => api('POST', '/me/mfa/recovery-codes', { password: f.password, code: f.code }));
          if (r.ok) { showCodes(r.result.recovery_codes); }
        } }),
        status.required ? null : h('button', { type: 'button', class: 'btn danger', text: t('sec.disable'), onclick: async (ev) => {
          const f = await askForm({ title: t('sec.disable.title'), intro: t('sec.disable.intro'), confirm: t('sec.disable'), danger: true, fields: passwordAndCode() });
          if (!f) return;
          const r = await act(ev.currentTarget, () => api('POST', '/me/mfa/disable', { password: f.password, code: f.code }), t('sec.disabled'));
          if (r.ok) load().catch((e) => toast(e.message, 'bad'));
        } }))));
  }

  function passwordAndCode() {
    return [
      { name: 'password', label: t('sec.pw'), type: 'password', maxlength: 256, trim: false },
      { name: 'code', label: t('sec.code.any'), maxlength: 32, inputmode: 'text' },
    ];
  }

  return () => { alive = false; };
}


