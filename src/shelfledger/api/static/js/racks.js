// Rack lanes: which product belongs on which rack. Staff move units between the godown and a
// rack; managers can too. Reviewers can look.

import { act, api, askForm, empty, fill, h, poll, t, table, toast } from './core.js';

export function mount(root, { me }) {
  const canMove = me.role === 'floor_staff' || me.role === 'manager';
  const box = h('div');

  async function refresh() {
    const lanes = await api('GET', '/lanes');
    if (lanes.length === 0) { fill(box, empty(t('racks.none'))); return; }
    const byRack = new Map();
    for (const lane of lanes) {
      if (!byRack.has(lane.rack_id)) byRack.set(lane.rack_id, []);
      byRack.get(lane.rack_id).push(lane);
    }
    fill(box, [...byRack.entries()].map(([rack, items]) => h('section', { class: 'rack' },
      h('h2', { text: t('racks.rack', { rack }) }),
      table([t('racks.product'), t('racks.barcode'), canMove ? '' : null].filter((x) => x !== null),
        items.map((l) => h('tr', null,
          h('td', null, h('strong', { text: l.product })),
          h('td', { class: 'mono', text: l.barcode }),
          canMove ? h('td', { class: 'actions' }, moveButton(l, 'restock'), moveButton(l, 'pull-back')) : null))))));
  }

  function moveButton(lane, kind) {
    const restock = kind === 'restock';
    return h('button', { type: 'button', class: 'btn small' + (restock ? ' primary' : ''), text: t(restock ? 'racks.restock' : 'racks.pull'), onclick: async (ev) => {
      const btn = ev.currentTarget;
      const f = await askForm({ title: t(restock ? 'racks.restock.title' : 'racks.pull.title', { product: lane.product, rack: lane.rack_id }),
        intro: t(restock ? 'racks.restock.intro' : 'racks.pull.intro'), confirm: t(restock ? 'racks.restock' : 'racks.pull'),
        fields: [
          { name: 'quantity', label: t('stock.qty'), type: 'number', min: 1, max: 100000, value: 1 },
          { name: 'note', label: t('note.opt'), type: 'textarea', required: false, maxlength: 500 },
        ] });
      if (!f) return;
      const body = { quantity: f.quantity };
      if (f.note) body.note = f.note;
      await act(btn, () => api('POST', '/lanes/' + lane.lane_id + '/' + kind, body), t(restock ? 'racks.restocked' : 'racks.pulled'));
    } });
  }

  fill(root, h('section', { class: 'panel' }, h('h1', { text: t('racks.title') }), h('p', { class: 'muted', text: t(canMove ? 'racks.intro.move' : 'racks.intro.view') }), box));
  refresh().catch((e) => toast(e.message, 'bad'));
  return poll(refresh, 10000);
}
