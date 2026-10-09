// Admin: the people of this store. Roles decide what each person's screens show.

import { act, api, askForm, empty, fill, h, pill, poll, t, table, toast, when } from './core.js';

const ROLES = ['cashier', 'floor_staff', 'manager', 'reviewer', 'admin', 'ml_engineer'];

export function mount(root, { me }) {
  const box = h('div');

  async function refresh() {
    const users = await api('GET', '/admin/users');
    fill(box, users.length === 0 ? empty(t('users.none')) : table(
      [t('users.name'), t('users.role'), t('users.status'), t('users.since'), ''],
      users.map((u) => {
        const self = u.username === me.username;
        return h('tr', { class: u.active ? null : 'off' },
          h('td', null, h('strong', { text: u.username }), self ? h('small', { class: 'muted block', text: t('users.you') }) : null),
          h('td', { text: t('role.' + u.role) }),
          h('td', null, pill(t(u.active ? 'users.active' : 'users.inactive'), u.active ? 'ok' : '')),
          h('td', { text: when(u.created_at) }),
          h('td', { class: 'actions' }, u.active && !self ? [roleButton(u), stopButton(u)] : null));
      })));
  }

  function roleButton(u) {
    return h('button', { type: 'button', class: 'btn small', text: t('users.changerole'), onclick: async (ev) => {
      const f = await askForm({ title: t('users.changerole.title', { name: u.username }), intro: t('users.changerole.intro'), confirm: t('users.changerole'),
        fields: [{ name: 'role', label: t('users.role'), type: 'select', value: u.role, options: ROLES.map((r) => ({ value: r, label: t('role.' + r) })) }] });
      if (!f || f.role === u.role) return;
      const r = await act(ev.currentTarget, () => api('POST', '/admin/users/' + u.user_id + '/role', { role: f.role }), t('users.rolechanged'));
      if (r.ok) refresh();
    } });
  }

  function stopButton(u) {
    return h('button', { type: 'button', class: 'btn small danger', text: t('users.deactivate'), onclick: async (ev) => {
      const f = await askForm({ title: t('users.deactivate.title', { name: u.username }), intro: t('users.deactivate.intro'), confirm: t('users.deactivate'), danger: true, fields: [] });
      if (!f) return;
      const r = await act(ev.currentTarget, () => api('POST', '/admin/users/' + u.user_id + '/deactivate'), t('users.deactivated'));
      if (r.ok) refresh();
    } });
  }

  const add = h('button', { type: 'button', class: 'btn primary', text: t('users.add'), onclick: async (ev) => {
    const f = await askForm({ title: t('users.add.title'), intro: t('users.add.intro'), confirm: t('users.add'),
      fields: [
        { name: 'username', label: t('users.name'), maxlength: 32, hint: t('users.name.hint') },
        { name: 'password', label: t('users.password'), type: 'password', maxlength: 256, trim: false, hint: t('pw.hint') },
        { name: 'role', label: t('users.role'), type: 'select', value: 'cashier', options: ROLES.map((r) => ({ value: r, label: t('role.' + r) })) },
      ] });
    if (!f) return;
    const r = await act(ev.currentTarget, () => api('POST', '/admin/users', { username: f.username, password: f.password, role: f.role }), t('users.added'));
    if (r.ok) refresh();
  } });

  fill(root, h('section', { class: 'panel' },
    h('div', { class: 'row between wrap' }, h('h1', { text: t('users.title') }), add),
    h('p', { class: 'muted', text: t('users.intro', { store: me.store_id }) }),
    box));
  refresh().catch((e) => toast(e.message, 'bad'));
  return poll(refresh, 15000);
}
