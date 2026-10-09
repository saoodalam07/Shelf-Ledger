// Review cases: units that left a rack and were not billed at the exit. The words are always
// "review needed": a case is a question to check, never a finding about a person.

import { act, api, askForm, empty, fill, h, pill, poll, t, table, toast, when } from './core.js';

const STATE_TONE = { Open: 'warn', InReview: 'accent', Closed: 'ok', Dismissed: 'ok', Confirmed: 'bad' };
const FILTERS = [
  ['todo', ['Open', 'InReview']],
  ['confirmed', ['Confirmed']],
  ['done', ['Closed', 'Dismissed']],
  ['all', null],
];
const OUTCOMES = ['false_alarm', 'paid_after_check', 'loss_confirmed'];

export function mount(root, { me }) {
  const isManager = me.role === 'manager';
  let filter = 'todo';
  let selected = null;
  let shownKey = null;

  const chips = h('div', { class: 'chips', role: 'group', 'aria-label': t('cases.filter') });
  const listBox = h('div', { class: 'case-list' });
  const detail = h('div', { class: 'case-detail' });

  function drawChips() {
    fill(chips, FILTERS.map(([key]) => h('button', {
      type: 'button', class: 'chip-btn' + (key === filter ? ' on' : ''), 'aria-pressed': key === filter ? 'true' : 'false',
      text: t('cases.f.' + key), onclick: () => { filter = key; drawChips(); refreshList().catch((e) => toast(e.message, 'bad')); },
    })));
  }

  async function refreshList() {
    const states = FILTERS.find(([key]) => key === filter)[1];
    const query = states ? '?' + states.map((s) => 'state=' + encodeURIComponent(s)).join('&') : '';
    const list = await api('GET', '/cases' + query);
    fill(listBox, list.length === 0 ? empty(t('cases.none')) : list.map((c) => {
      const items = c.items.map(([name, units]) => units + ' × ' + name).join(', ') || t('cases.noitems');
      return h('button', { type: 'button', class: 'case-item' + (c.case_id === selected ? ' on' : ''), 'aria-pressed': c.case_id === selected ? 'true' : 'false',
        onclick: () => { selected = c.case_id; shownKey = null; refreshList(); refreshDetail(); } },
        h('div', { class: 'row between' }, h('strong', { text: items }), pill(t('cstate.' + c.state), STATE_TONE[c.state])),
        h('small', { class: 'muted', text: t(c.source === 'exit' ? 'cases.src.exit' : 'cases.src.sweep') + ' · ' + when(c.exit_at || c.opened_at) }));
    }));
  }

  async function refreshDetail(force) {
    if (!selected) {
      fill(detail, h('p', { class: 'empty', text: t('cases.pick') }));
      return;
    }
    const id = selected;
    let d;
    try { d = await api('GET', '/cases/' + id); } catch (e) {
      if (e.status === 404) { selected = null; shownKey = null; fill(detail, h('p', { class: 'empty', text: t('cases.pick') })); return; }
      throw e;
    }
    if (selected !== id) return;
    const key = id + ':' + d.summary.state + ':' + d.summary.units_open + ':' + (d.outcome || '');
    if (!force && key === shownKey) return; // keep what the reviewer is typing
    shownKey = key;
    renderDetail(d);
  }

  function renderDetail(d) {
    const s = d.summary;
    const items = s.items.map(([name, units]) => units + ' × ' + name).join(', ') || t('cases.noitems');
    fill(detail,
      h('div', { class: 'row between wrap' }, h('h2', { text: items }), pill(t('cstate.' + s.state), STATE_TONE[s.state])),
      h('p', { class: 'callout', text: d.reason }),
      h('dl', { class: 'facts' },
        h('div', null, h('dt', { text: t('cases.opened') }), h('dd', { text: when(s.opened_at) })),
        h('div', null, h('dt', { text: t('cases.exit') }), h('dd', { text: when(s.exit_at) })),
        h('div', null, h('dt', { text: t('cases.source') }), h('dd', { text: t(s.source === 'exit' ? 'cases.src.exit' : 'cases.src.sweep') })),
        h('div', null, h('dt', { text: t('cases.units') }), h('dd', { text: String(s.units_open) })),
        d.reviewer ? h('div', null, h('dt', { text: t('cases.reviewer') }), h('dd', { text: d.reviewer })) : null),
      d.tied_candidates > 1 ? h('p', { class: 'callout warn', text: t('cases.tied', { n: d.tied_candidates }) }) : null,
      d.notes.length ? h('ul', { class: 'hints' }, d.notes.map((n) => h('li', { text: n }))) : null,
      h('h3', { text: t('cases.pickups') }),
      d.pickups.length === 0 ? empty(t('cases.nopickups')) : table(
        [t('cases.p.product'), t('cases.p.rack'), t('cases.p.when'), t('cases.p.units'), t('cases.p.since')],
        d.pickups.map((p) => h('tr', null, h('td', { text: p.product }), h('td', { text: p.rack_id }), h('td', { text: when(p.at) }), h('td', { class: 'num', text: String(p.units) }), h('td', { text: p.state })))),
      h('h3', { text: t('cases.clips') }),
      d.clips.length === 0 ? empty(t('cases.noclips')) : table(
        [t('cases.c.camera'), t('cases.c.window'), t('cases.c.ref'), t('cases.c.keep')],
        d.clips.map((c) => h('tr', null,
          h('td', { text: c.kind === 'exit' ? t('cases.c.exit') : t('cases.c.rack', { rack: c.rack_id || c.source }) }),
          h('td', { text: when(c.start) + ' → ' + when(c.end) }),
          h('td', { class: 'mono', text: c.clip_ref }),
          h('td', { text: when(c.retain_until) })))),
      closing(d));
  }

  function closing(d) {
    const s = d.summary;
    if (s.state === 'Open') {
      return h('div', { class: 'decision' },
        h('p', { class: 'muted', text: t('cases.start.intro') }),
        h('button', { type: 'button', class: 'btn primary', text: t('cases.start'), onclick: async (ev) => {
          const r = await act(ev.currentTarget, () => api('POST', '/cases/' + s.case_id + '/review'), t('cases.started'));
          if (r.ok) { await refreshList(); await refreshDetail(true); }
        } }));
    }
    if (s.state === 'InReview') return decisionForm(d);
    // finished
    return h('div', { class: 'decision' },
      h('h3', { text: t('cases.decided') }),
      h('p', null, d.outcome ? h('strong', { text: t('outcome.' + d.outcome) }) : null, d.decision ? ' — ' + d.decision : null),
      d.closed_at ? h('p', { class: 'muted', text: t('cases.closedat', { when: when(d.closed_at) }) }) : null,
      s.state === 'Confirmed' && isManager ? writeOffBox(d) : null);
  }

  function decisionForm(d) {
    const s = d.summary;
    const reason = h('textarea', { id: 'decision-reason', rows: 3, maxlength: 500, required: true });
    const bill = h('input', { id: 'decision-bill', type: 'text', maxlength: 64, autocomplete: 'off' });
    const billRow = h('label', { class: 'field', for: 'decision-bill', hidden: true }, h('span', { text: t('cases.bill') }), bill, h('small', { text: t('cases.bill.hint') }));
    let outcome = null;
    const radios = OUTCOMES.map((o) => h('label', { class: 'choice', for: 'out-' + o },
      h('input', { type: 'radio', name: 'outcome', id: 'out-' + o, value: o, required: true, onchange: () => { outcome = o; billRow.hidden = o !== 'paid_after_check'; } }),
      h('span', null, h('strong', { text: t('outcome.' + o) }), h('small', { class: 'block muted', text: t('outcome.' + o + '.help') }))));
    const submit = h('button', { type: 'submit', class: 'btn primary', text: t('cases.decide') });
    const form = h('form', { class: 'decision', onsubmit: async (ev) => {
      ev.preventDefault();
      if (!outcome) return;
      const body = { outcome, reason: reason.value.trim() };
      if (outcome === 'paid_after_check' && bill.value.trim()) body.bill_id = bill.value.trim();
      const r = await act(submit, () => api('POST', '/cases/' + s.case_id + '/resolve', body), t('cases.done'));
      if (r.ok) {
        await refreshList();
        await refreshDetail(true);
        const x = r.result;
        toast(t('cases.result', { paid: x.units_paid, back: x.units_returned, open: x.units_left_open }), 'ok');
      }
    } },
    h('h3', { text: t('cases.decide.title') }),
    h('p', { class: 'muted', text: t('cases.decide.intro') }),
    h('div', { class: 'choices' }, radios), billRow,
    h('label', { class: 'field', for: 'decision-reason' }, h('span', { text: t('cases.reason') }), reason),
    h('div', { class: 'row' }, submit));
    return form;
  }

  // After "loss confirmed" a manager takes the missing units off the books, with the same reason.
  function writeOffBox(d) {
    const s = d.summary;
    const button = h('button', { type: 'button', class: 'btn danger', text: t('cases.writeoff'), onclick: async () => {
      let stock;
      try { stock = await api('GET', '/stock'); } catch (e) { toast(e.message, 'bad'); return; }
      const options = s.items.map(([name, units]) => {
        const row = stock.find((x) => x.product === name);
        return row ? { value: row.levels.sku_id, label: name + ' (' + units + ')', units } : null;
      }).filter(Boolean);
      if (options.length === 0) { toast(t('cases.writeoff.none'), 'bad'); return; }
      const f = await askForm({ title: t('cases.writeoff.title'), intro: t('cases.writeoff.intro'), confirm: t('cases.writeoff.confirm'), danger: true,
        fields: [
          { name: 'sku', label: t('stock.product'), type: 'select', options },
          { name: 'quantity', label: t('stock.qty'), type: 'number', min: 1, max: 100000, value: Math.max(1, options[0].units) },
          { name: 'note', label: t('cases.reason'), type: 'textarea', maxlength: 500, value: d.decision || '' },
        ] });
      if (!f) return;
      await act(button, () => api('POST', '/stock/write-off', { sku_id: f.sku, quantity: f.quantity, note: f.note }), t('cases.writeoff.done'));
    } });
    return h('div', { class: 'decision' }, h('p', { class: 'muted', text: t('cases.writeoff.help') }), button);
  }

  fill(root, h('section', { class: 'panel' },
    h('h1', { text: t('cases.title') }),
    h('p', { class: 'muted', text: t('cases.intro') }),
    h('div', { class: 'split' }, h('aside', { class: 'side' }, chips, listBox), detail)));
  drawChips();
  refreshList().then(() => refreshDetail()).catch((e) => toast(e.message, 'bad'));
  return poll(async () => { await refreshList(); await refreshDetail(); }, 6000);
}
