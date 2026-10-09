// Admin: the cameras and sensors of this store. A device signs every event with its own key;
// only the public half is registered here. Revoking a device stops its events at once.

import { act, api, askForm, empty, fill, h, pill, poll, t, table, toast, when } from './core.js';

const TYPES = ['camera', 'edge_server', 'weight_sensor', 'distance_sensor'];
const TONE = { active: 'ok', degraded: 'warn', revoked: '' };

export function mount(root, { me }) {
  const box = h('div');

  async function refresh() {
    const devices = await api('GET', '/admin/devices');
    fill(box, devices.length === 0 ? empty(t('devices.none')) : table(
      [t('devices.name'), t('devices.type'), t('devices.status'), t('devices.expiry'), t('devices.since'), ''],
      devices.map((d) => h('tr', { class: d.status === 'revoked' ? 'off' : null },
        h('td', null, h('strong', { text: d.name })),
        h('td', { text: t('dtype.' + d.device_type) }),
        h('td', null, pill(t('dstate.' + d.status), TONE[d.status])),
        h('td', { text: d.certificate_expiry ? when(d.certificate_expiry) : '—' }),
        h('td', { text: when(d.created_at) }),
        h('td', { class: 'actions' }, d.status !== 'revoked' ? revokeButton(d) : null)))));
  }

  function revokeButton(d) {
    return h('button', { type: 'button', class: 'btn small danger', text: t('devices.revoke'), onclick: async (ev) => {
      const f = await askForm({ title: t('devices.revoke.title', { name: d.name }), intro: t('devices.revoke.intro'), confirm: t('devices.revoke'), danger: true, fields: [] });
      if (!f) return;
      const r = await act(ev.currentTarget, () => api('POST', '/admin/devices/' + d.device_id + '/revoke'), t('devices.revoked'));
      if (r.ok) refresh();
    } });
  }

  const add = h('button', { type: 'button', class: 'btn primary', text: t('devices.add'), onclick: async (ev) => {
    const f = await askForm({ title: t('devices.add.title'), intro: t('devices.add.intro', { store: me.store_id }), confirm: t('devices.add'),
      fields: [
        { name: 'name', label: t('devices.name'), maxlength: 64 },
        { name: 'device_type', label: t('devices.type'), type: 'select', value: 'camera', options: TYPES.map((x) => ({ value: x, label: t('dtype.' + x) })) },
        { name: 'public_key', label: t('devices.key'), maxlength: 43, hint: t('devices.key.hint') },
      ] });
    if (!f) return;
    if (!/^[A-Za-z0-9_-]{43}$/.test(f.public_key)) { toast(t('devices.key.bad'), 'bad'); return; }
    const r = await act(ev.currentTarget, () => api('POST', '/admin/devices', { name: f.name, device_type: f.device_type, public_key: f.public_key }), t('devices.added'));
    if (r.ok) refresh();
  } });

  fill(root, h('section', { class: 'panel' },
    h('div', { class: 'row between wrap' }, h('h1', { text: t('devices.title') }), add),
    h('p', { class: 'muted', text: t('devices.intro', { store: me.store_id }) }),
    box));
  refresh().catch((e) => toast(e.message, 'bad'));
  return poll(refresh, 15000);
}
