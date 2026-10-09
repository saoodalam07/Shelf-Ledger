// Stock of every product: in the godown, expected on the racks, and what the rack cameras count.
// A gap is shown as "check the shelf", a question to look at, not a finding about anyone.
// Managers also receive stock and write units off the books, always with a reason.

import { act, api, askForm, empty, fill, h, pill, poll, t, table, toast } from './core.js';

export function mount(root, { me }) {
  const isManager = me.role === 'manager';
  const box = h('div');
  let rows = [];

  async function refresh() {
    rows = await api('GET', '/stock');
    if (rows.length === 0) { fill(box, empty(t('stock.none'))); return; }
    fill(box, table(
      [t('stock.product'), t('stock.godown'), t('stock.expected'), t('stock.seen'), t('stock.gap')],
      rows.map((r) => {
        const l = r.levels;
        let gap;
        if (l.gap === null || l.gap === undefined) gap = pill(t('stock.notcounted', { a: l.lanes_observed, b: l.lanes_total }));
        else if (l.gap === 0) gap = pill(t('stock.match'), 'ok');
        else gap = pill(t('stock.check', { n: Math.abs(l.gap) }), 'warn');
        return h('tr', null,
          h('td', null, h('strong', { text: r.product })),
          h('td', { class: 'num', text: String(l.godown) }),
          h('td', { class: 'num', text: String(l.shelf_expected) }),
          h('td', { class: 'num', text: l.shelf_observed === null || l.shelf_observed === undefined ? '—' : String(l.shelf_observed) }),
          h('td', null, gap));
      })));
  }

  function options() { return rows.map((r) => ({ value: r.levels.sku_id, label: r.product })); }

  const receive = h('button', { type: 'button', class: 'btn primary', text: t('stock.receive'), onclick: async (ev) => {
    if (rows.length === 0) { toast(t('stock.none'), 'bad'); return; }
    const f = await askForm({ title: t('stock.receive.title'), intro: t('stock.receive.intro'), confirm: t('stock.receive'),
      fields: [
        { name: 'sku', label: t('stock.product'), type: 'select', options: options() },
        { name: 'quantity', label: t('stock.qty'), type: 'number', min: 1, max: 100000, value: 1 },
        { name: 'note', label: t('note.opt'), type: 'textarea', required: false, maxlength: 500 },
      ] });
    if (!f) return;
    const body = { sku_id: f.sku, quantity: f.quantity };
    if (f.note) body.note = f.note;
    const r = await act(ev.currentTarget, () => api('POST', '/stock/receive', body), t('stock.received'));
    if (r.ok) refresh();
  } });

  const writeOff = h('button', { type: 'button', class: 'btn danger', text: t('stock.writeoff'), onclick: async (ev) => {
    if (rows.length === 0) { toast(t('stock.none'), 'bad'); return; }
    const f = await askForm({ title: t('stock.writeoff.title'), intro: t('stock.writeoff.intro'), confirm: t('stock.writeoff'), danger: true,
      fields: [
        { name: 'sku', label: t('stock.product'), type: 'select', options: options() },
        { name: 'quantity', label: t('stock.qty'), type: 'number', min: 1, max: 100000, value: 1 },
        { name: 'note', label: t('stock.writeoff.reason'), type: 'textarea', maxlength: 500 },
      ] });
    if (!f) return;
    const r = await act(ev.currentTarget, () => api('POST', '/stock/write-off', { sku_id: f.sku, quantity: f.quantity, note: f.note }), t('stock.writtenoff'));
    if (r.ok) refresh();
  } });

  fill(root, h('section', { class: 'panel' },
    h('div', { class: 'row between wrap' }, h('h1', { text: t('stock.title') }), isManager ? h('div', { class: 'row' }, receive, writeOff) : null),
    h('p', { class: 'muted', text: t('stock.intro') }),
    box));
  refresh().catch((e) => toast(e.message, 'bad'));
  return poll(refresh, 10000);
}
