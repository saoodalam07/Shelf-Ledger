// Wrong-rack alerts: a product found on a rack it does not belong on. Floor staff move it back;
// a manager can close an alert with a written reason. An alert is a task, never an accusation.

import { act, api, askForm, askReason, empty, fill, h, pill, poll, t, toast, when } from './core.js';

const TONE = { Open: 'warn', Escalated: 'bad', Fixed: 'ok', Closed: '' };

export function mount(root, { me }) {
  const isStaff = me.role === 'floor_staff';
  const isManager = me.role === 'manager';
  let showDone = false;

  const list = h('div', { class: 'alert-list' });
  const toggle = h('button', { type: 'button', class: 'btn small', 'aria-pressed': 'false', onclick: () => {
    showDone = !showDone;
    toggle.setAttribute('aria-pressed', String(showDone));
    toggle.textContent = t(showDone ? 'alerts.hidedone' : 'alerts.showdone');
    refresh().catch((e) => toast(e.message, 'bad'));
  } });
  toggle.textContent = t('alerts.showdone');

  async function refresh() {
    const query = showDone ? '?state=Open&state=Escalated&state=Fixed&state=Closed' : '';
    const alerts = await api('GET', '/alerts' + query);
    fill(list, alerts.length === 0 ? empty(t('alerts.none')) : alerts.map(card));
  }

  function card(a) {
    const live = a.state === 'Open' || a.state === 'Escalated';
    const home = a.home_racks.length ? a.home_racks.join(' / ') : t('alerts.ownrack');
    const run = (btn, fn, ok) => act(btn, fn, ok).then((r) => { if (r.ok) refresh(); return r; });
    const buttons = [];
    if (live && isStaff) {
      buttons.push(h('button', { type: 'button', class: 'btn primary', text: t('alerts.back'), onclick: async (ev) => {
        const btn = ev.currentTarget;
        const f = await askForm({ title: t('alerts.back.title'), intro: t('alerts.back.intro', { q: a.quantity, product: a.product, home }), confirm: t('alerts.back'),
          fields: [{ name: 'quantity', label: t('alerts.back.qty'), type: 'number', min: 1, max: a.quantity, value: a.quantity, hint: t('alerts.back.hint') }] });
        if (!f) return;
        const body = f.quantity >= 1 && f.quantity < a.quantity ? { quantity: f.quantity } : {};
        const r = await run(btn, () => api('POST', '/alerts/' + a.alert_id + '/moved-back', body), t('alerts.backdone'));
        if (r.ok && r.result && r.result.quantity_left > 0) toast(t('alerts.left', { n: r.result.quantity_left }));
      } }));
      buttons.push(h('button', { type: 'button', class: 'btn', text: t('alerts.cannot'), onclick: async (ev) => {
        const btn = ev.currentTarget;
        const f = await askForm({ title: t('alerts.cannot.title'), intro: t('alerts.cannot.intro'), confirm: t('alerts.cannot'),
          fields: [{ name: 'note', label: t('alerts.cannot.note'), type: 'textarea', maxlength: 500 }] });
        if (f) run(btn, () => api('POST', '/alerts/' + a.alert_id + '/cannot-find', { note: f.note }), t('alerts.cannotdone'));
      } }));
    }
    if (live && isManager) {
      buttons.push(h('button', { type: 'button', class: 'btn', text: t('alerts.close'), onclick: async (ev) => {
        const btn = ev.currentTarget;
        const reason = await askReason({ title: t('alerts.close.title'), intro: t('alerts.close.intro'), confirm: t('alerts.close') });
        if (reason) run(btn, () => api('POST', '/alerts/' + a.alert_id + '/close', { reason }), t('alerts.closed'));
      } }));
    }
    return h('article', { class: 'alert-card ' + (a.state === 'Escalated' ? 'esc' : '') },
      h('div', { class: 'row between wrap' },
        h('strong', { text: t('alerts.msg', { q: a.quantity, product: a.product, rack: a.found_rack, home }) }),
        pill(t('astate.' + a.state), TONE[a.state])),
      h('small', { class: 'muted', text: t('alerts.seen', { first: when(a.first_seen), last: when(a.last_seen) }) }),
      a.escalated_why ? h('p', { class: 'callout warn', text: a.escalated_why }) : null,
      !live && a.resolution ? h('p', { class: 'muted', text: t('res.' + a.resolution) + (a.note ? ' — ' + a.note : '') }) : null,
      buttons.length ? h('div', { class: 'row' }, buttons) : null);
  }

  fill(root, h('section', { class: 'panel' },
    h('div', { class: 'row between wrap' }, h('h1', { text: t('alerts.title') }), toggle),
    h('p', { class: 'muted', text: t(isStaff ? 'alerts.intro.staff' : 'alerts.intro.manager') }),
    list));
  refresh().catch((e) => toast(e.message, 'bad'));
  return poll(refresh, 5000);
}
