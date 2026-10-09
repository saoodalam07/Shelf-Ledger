// The shell: sign-in, the menu for each role, and switching between screens.

import { act, api, askForm, fill, getMe, getToken, h, setLang, getLang, setMe, setSession, t, toast, whenExpired, whenSetupNeeded, ApiError } from './core.js';
import * as carts from './carts.js';
import * as cases from './cases.js';
import * as alerts from './alerts.js';
import * as racks from './racks.js';
import * as stock from './stock.js';
import * as users from './users.js';
import * as devices from './devices.js';
import * as security from './security.js';

const SCREENS = { carts, cases, alerts, racks, stock, users, devices, security };

// Which screens each role gets. The server still checks every call; this only hides what a
// person cannot use anyway.
const MENU = {
  cashier: ['carts'],
  floor_staff: ['alerts', 'racks'],
  manager: ['cases', 'alerts', 'stock', 'racks', 'carts'],
  reviewer: ['cases', 'stock', 'racks'],
  admin: ['users', 'devices'],
  ml_engineer: [],
};

const app = document.getElementById('app');
let cleanup = null;
let notice = null;

function stopScreen() {
  if (cleanup) { cleanup(); cleanup = null; }
}

/* ------------------------------------------------------------------ sign in */

function showLogin() {
  stopScreen();
  document.title = 'ShelfLedger';
  const user = h('input', { id: 'username', name: 'username', type: 'text', required: true, maxlength: 64, autocomplete: 'username', autocapitalize: 'none', spellcheck: 'false' });
  const pass = h('input', { id: 'password', name: 'password', type: 'password', required: true, maxlength: 256, autocomplete: 'current-password' });
  const code = h('input', { id: 'code', name: 'code', type: 'text', maxlength: 32, autocomplete: 'one-time-code', autocapitalize: 'none', spellcheck: 'false' });
  const codeRow = h('label', { class: 'field', for: 'code', hidden: true }, h('span', { text: t('login.code') }), code, h('small', { text: t('login.code.hint') }));
  const message = h('p', { class: 'form-msg', role: 'alert', text: notice || '' });
  notice = null;
  const button = h('button', { type: 'submit', class: 'btn primary wide', text: t('login.submit') });
  const form = h('form', { class: 'login-card' },
    h('div', { class: 'brand big' }, h('span', { class: 'mark', 'aria-hidden': 'true' }), h('span', { text: 'ShelfLedger' })),
    h('p', { class: 'muted', text: t('login.intro') }),
    h('label', { class: 'field', for: 'username' }, h('span', { text: t('login.user') }), user),
    h('label', { class: 'field', for: 'password' }, h('span', { text: t('login.pass') }), pass),
    codeRow,
    message, button,
    h('p', { class: 'fine', text: t('login.fine') }));
  form.addEventListener('submit', async (ev) => {
    ev.preventDefault();
    message.textContent = '';
    button.disabled = true;
    const sentCode = !codeRow.hidden && code.value.trim() !== '';
    try {
      const body = { username: user.value.trim(), password: pass.value };
      if (sentCode) body.code = code.value.trim();
      const res = await api('POST', '/auth/login', body);
      pass.value = '';
      code.value = '';
      setSession(res.token);
      setMe(res.user);
      route();
    } catch (e) {
      if (e instanceof ApiError && e.code === 'mfa_required') {
        // the password was right: ask for the code, and keep the password for the next try
        codeRow.hidden = false;
        message.textContent = t('login.code.intro');
        message.className = 'form-msg info';
        code.focus();
      } else {
        message.className = 'form-msg';
        const bad = e instanceof ApiError && e.status === 401 && e.code === 'invalid_credentials';
        message.textContent = bad ? t(sentCode ? 'login.code.bad' : 'login.bad') : (e.message || t('err.generic'));
        if (sentCode && bad) { code.value = ''; code.focus(); } else { pass.value = ''; code.value = ''; codeRow.hidden = true; pass.focus(); }
      }
    } finally {
      button.disabled = false;
    }
  });
  fill(app, h('div', { class: 'login-wrap' }, langButton(showLogin), form));
  user.focus();
}

function langButton(rerender) {
  return h('button', {
    type: 'button', class: 'btn small lang', text: getLang() === 'en' ? 'Roman Urdu' : 'English',
    onclick: () => { setLang(getLang() === 'en' ? 'ur' : 'en'); rerender(); },
  });
}

/* ------------------------------------------------------------------ the shell */

function changePassword() {
  askForm({
    title: t('pw.title'), confirm: t('pw.submit'),
    validate: (v) => (v.next !== v.again ? t('pw.mismatch') : null),
    fields: [
      { name: 'old', label: t('pw.old'), type: 'password', maxlength: 256, trim: false },
      { name: 'next', label: t('pw.new'), type: 'password', maxlength: 256, trim: false, hint: t('pw.hint') },
      { name: 'again', label: t('pw.again'), type: 'password', maxlength: 256, trim: false },
    ],
  }).then(async (v) => {
    if (!v) return;
    const done = await act(null, () => api('POST', '/me/password', { old_password: v.old, new_password: v.next }));
    if (done.ok) {
      setSession(null);
      notice = t('pw.done');
      showLogin();
    }
  });
}

async function signOut() {
  try { await api('POST', '/auth/logout'); } catch (e) { /* the session ends either way */ }
  setSession(null);
  showLogin();
}

function shell(screens, current) {
  const me = getMe();
  const nav = h('nav', { class: 'nav', 'aria-label': t('nav.label') },
    screens.map((name) => h('a', { href: '#/' + name, class: 'tab', 'aria-current': name === current ? 'page' : null, text: t('nav.' + name) })));
  const header = h('header', { class: 'top' },
    h('div', { class: 'brand' }, h('span', { class: 'mark', 'aria-hidden': 'true' }), h('span', { text: 'ShelfLedger' })),
    h('div', { class: 'who' },
      h('span', { class: 'chip', text: me.store_id }),
      h('span', { class: 'chip strong', text: me.username + ' · ' + t('role.' + me.role) }),
      langButton(route),
      h('button', { type: 'button', class: 'btn small', text: t('account'), onclick: changePassword }),
      h('a', { class: 'btn small', href: '#/security', text: t('security') }),
      h('button', { type: 'button', class: 'btn small', text: t('signout'), onclick: signOut })));
  const main = h('main', { id: 'main', tabindex: '-1' });
  fill(app, header, nav, main);
  return main;
}

// What a person must finish before anything else: a new password (an admin issued a temporary
// one) and/or two-step sign-in (their role needs it). The menu is not shown until then.
function showGate(me) {
  stopScreen();
  document.title = t('gate.title') + ' · ShelfLedger';
  const main = h('main', { id: 'main', tabindex: '-1' });
  const header = h('header', { class: 'top' },
    h('div', { class: 'brand' }, h('span', { class: 'mark', 'aria-hidden': 'true' }), h('span', { text: 'ShelfLedger' })),
    h('div', { class: 'who' },
      h('span', { class: 'chip strong', text: me.username + ' · ' + t('role.' + me.role) }),
      langButton(route),
      h('button', { type: 'button', class: 'btn small', text: t('signout'), onclick: signOut })));
  fill(app, header, main);
  if (me.pending.includes('password_change')) {
    forcedPassword(main);
  } else {
    cleanup = security.mountForced(main, me, async () => {
      try { setMe(await api('GET', '/me')); } catch (e) { /* the sign-in page shows if the session ended */ }
      route();
    });
  }
}

function forcedPassword(main) {
  const old = h('input', { id: 'gate-old', type: 'password', required: true, maxlength: 256, autocomplete: 'current-password' });
  const next = h('input', { id: 'gate-new', type: 'password', required: true, maxlength: 256, autocomplete: 'new-password' });
  const again = h('input', { id: 'gate-again', type: 'password', required: true, maxlength: 256, autocomplete: 'new-password' });
  const message = h('p', { class: 'form-msg', role: 'alert' });
  const go = h('button', { type: 'submit', class: 'btn primary', text: t('pw.submit') });
  const form = h('form', { class: 'step', onsubmit: async (ev) => {
    ev.preventDefault();
    message.textContent = '';
    if (next.value !== again.value) { message.textContent = t('pw.mismatch'); return; }
    go.disabled = true;
    try {
      await api('POST', '/me/password', { old_password: old.value, new_password: next.value });
      setSession(null);
      notice = t('pw.done');
      showLogin();
    } catch (e) {
      message.textContent = e.status === 401 ? t('gate.password.bad') : e.message;
      old.value = '';
      old.focus();
    } finally {
      go.disabled = false;
    }
  } },
  h('h2', { text: t('gate.password.title') }), h('p', { class: 'muted', text: t('gate.password.intro') }),
  h('label', { class: 'field', for: 'gate-old' }, h('span', { text: t('gate.password.old') }), old),
  h('label', { class: 'field', for: 'gate-new' }, h('span', { text: t('pw.new') }), next, h('small', { text: t('pw.hint') })),
  h('label', { class: 'field', for: 'gate-again' }, h('span', { text: t('pw.again') }), again),
  message, h('div', { class: 'row' }, go));
  fill(main, h('section', { class: 'panel gate' }, h('h1', { text: t('gate.title') }), form));
  old.focus();
}

function route() {
  stopScreen();
  if (!getToken() || !getMe()) { showLogin(); return; }
  const me = getMe();
  if (Array.isArray(me.pending) && me.pending.length > 0) { showGate(me); return; }
  const screens = MENU[me.role] || [];
  let name = location.hash.replace(/^#\//, '').split('?')[0];
  if (name !== 'security') {
    if (screens.length === 0) {
      const main = shell([], '');
      fill(main, h('section', { class: 'panel' }, h('h1', { text: t('none.title') }), h('p', { class: 'muted', text: t('none.body') })));
      return;
    }
    if (!screens.includes(name)) {
      name = screens[0];
      if (location.hash !== '#/' + name) history.replaceState(null, '', '#/' + name);
    }
  }
  const main = shell(screens, name);
  document.title = t('nav.' + name) + ' · ShelfLedger';
  cleanup = SCREENS[name].mount(main, { me });
  main.focus({ preventScroll: true });
}

whenExpired(() => {
  setSession(null);
  notice = t('err.expired');
  showLogin();
});
// An admin may reset this person's password or two-step sign-in while they are signed in: the
// server then asks for setup first, and the screen follows.
whenSetupNeeded(async () => {
  try { setMe(await api('GET', '/me')); } catch (e) { return; }
  route();
});
window.addEventListener('hashchange', route);

async function start() {
  setLang(getLang());
  if (getToken()) {
    try {
      setMe(await api('GET', '/me'));
    } catch (e) {
      setSession(null);
      if (e instanceof ApiError && e.code === 'session_invalid') return; // the sign-in page is already showing, with its message
    }
  }
  route();
}
start();
