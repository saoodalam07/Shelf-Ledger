// The cashier's screen: live trolleys, the bill of one trolley, and the steps to payment.
// Managers see the same list read-only. A line the camera was unsure about is shown as
// "check", never as a charge: nothing is billed until the cashier looks at it.

import { act, api, askForm, askReason, empty, fill, h, money, pill, poll, t, table, toast, when } from './core.js';

const STATE_TONE = { Open: 'warn', Manual: 'warn', Finalised: 'accent', Paid: 'ok', Closed: '' };
const SOURCE = { camera: 'src.camera', cashier_scan: 'src.scan', cashier_fix: 'src.fix' };

export function mount(root, { me }) {
  const isCashier = me.role === 'cashier';
  let selected = null;
  let lastList = [];

  const listBox = h('div', { class: 'cart-list' });
  const detail = h('div', { class: 'cart-detail' });
  const head = h('div', { class: 'cart-head' });
  const notes = h('div');
  const linesBox = h('div');
  const scanBox = h('div');
  const foot = h('div', { class: 'cart-foot' });
  fill(detail, head, notes, scanBox, linesBox, foot);

  /* ------------------------------------------------------------ left: trolleys */

  const numberInput = h('input', { id: 'trolley-no', type: 'number', min: 1, max: 9999, step: 1, inputmode: 'numeric', required: true });
  const openForm = isCashier
    ? h('form', { class: 'inline-form', onsubmit: async (ev) => {
        ev.preventDefault();
        const n = Number(numberInput.value);
        if (!Number.isInteger(n) || n < 1 || n > 9999) { toast(t('carts.badnumber'), 'bad'); return; }
        const done = await act(ev.submitter, () => api('POST', '/carts', { trolley_no: n }), t('carts.opened', { n }));
        if (done.ok) { numberInput.value = ''; selected = done.result.cart_id; await refreshAll(); }
      } },
      h('label', { class: 'field', for: 'trolley-no' }, h('span', { text: t('carts.number') }), numberInput),
      h('button', { type: 'submit', class: 'btn primary', text: t('carts.open') }))
    : null;

  function renderList(list) {
    lastList = list;
    if (selected && !list.some((c) => c.cart_id === selected)) { selected = null; showNone(); }
    fill(listBox, list.length === 0 ? empty(t('carts.none')) : list.map((c) => {
      const btn = h('button', { type: 'button', class: 'cart-item' + (c.cart_id === selected ? ' on' : ''), 'aria-pressed': c.cart_id === selected ? 'true' : 'false',
        onclick: () => { selected = c.cart_id; renderList(lastList); refreshCart(); } },
        h('span', { class: 'cart-no', text: t('cart.trolley', { n: c.trolley_no }) }),
        pill(t('state.' + c.state), STATE_TONE[c.state]),
        h('span', { class: 'muted', text: t('cart.summary', { u: c.units, total: money(c.total) }) }),
        c.needs_check > 0 ? pill(t('cart.tocheck', { n: c.needs_check }), 'warn') : null,
        c.late_events > 0 ? pill(t('cart.late'), 'warn') : null);
      return btn;
    }));
  }

  async function refreshList() { renderList(await api('GET', '/carts')); }

  /* ------------------------------------------------------------ right: one trolley */

  function showNone() {
    fill(head, h('p', { class: 'empty', text: t('cart.pick') }));
    fill(notes); fill(scanBox); fill(linesBox); fill(foot);
    scanBox.dataset.mode = '';
  }

  async function refreshCart() {
    if (!selected) { showNone(); return; }
    const id = selected;
    let view;
    try {
      view = await api('GET', '/carts/' + id);
    } catch (e) {
      if (e.status === 404 && selected === id) { selected = null; showNone(); await refreshList(); return; }
      throw e;
    }
    if (selected !== id) return;
    renderCart(view);
  }

  function renderCart(v) {
    const editable = isCashier && (v.state === 'Open' || v.state === 'Manual');
    fill(head,
      h('h2', { text: t('cart.trolley', { n: v.trolley_no }) }),
      pill(t('state.' + v.state), STATE_TONE[v.state]),
      v.manual ? pill(t('cart.manual'), 'warn') : null,
      h('span', { class: 'muted', text: t('cart.opened', { when: when(v.opened_at) }) }));

    fill(notes,
      v.notes.length ? h('ul', { class: 'hints' }, v.notes.map((n) => h('li', { text: n }))) : null,
      v.late_events > 0 ? h('p', { class: 'callout warn', text: t('cart.latetext', { n: v.late_events }) }) : null);

    renderScan(v, editable);

    const showPrice = v.state === 'Finalised' || v.state === 'Paid';
    const heads = [t('line.product'), t('line.qty'), t('line.status')];
    if (showPrice) heads.splice(2, 0, t('line.price'));
    if (editable) heads.push('');
    fill(linesBox,
      v.lines.length === 0 ? empty(t('cart.nolines')) : table(heads, v.lines.map((l) => lineRow(l, v, showPrice, editable))),
      h('div', { class: 'totals' },
        h('span', { text: t('cart.units', { n: v.units }) }),
        h('strong', { text: t('cart.total', { total: money(v.total) }) })));

    renderFoot(v, editable);
  }

  function lineRow(l, v, showPrice, editable) {
    const name = l.product
      ? h('div', null, h('strong', { text: l.product }))
      : h('div', null, h('strong', { class: 'unknown', text: t('line.unknown') }),
        l.guess ? h('small', { class: 'muted', text: t('line.guess', { name: l.guess }) }) : null);
    let status;
    if (l.check) status = h('div', null, pill(t('line.check'), 'warn'), h('small', { class: 'muted block', text: l.check }));
    else if (l.confirmed) status = pill(t('line.confirmed'), 'ok');
    else status = pill(t(SOURCE[l.source] || 'src.camera'));
    const cells = [
      h('td', null, name),
      h('td', { class: 'num', text: String(l.quantity) }),
      showPrice ? h('td', { class: 'num', text: l.counted ? money(l.unit_price) : '—' }) : null,
      h('td', null, status, l.source === 'camera' && !l.confirmed ? h('small', { class: 'muted block', text: t('line.sure', { p: Math.round(l.confidence * 100) }) }) : null,
        !l.counted && !showPrice ? h('small', { class: 'muted block', text: t('line.notcounted') }) : null),
    ].filter(Boolean);
    if (editable) cells.push(h('td', { class: 'actions' }, lineActions(l)));
    return h('tr', { class: l.check ? 'needs' : null }, cells);
  }

  function lineActions(l) {
    const run = (btn, fn, ok) => act(btn, fn, ok).then((r) => { if (r.ok) refreshAll(); });
    return [
      l.confirmed ? null : h('button', { type: 'button', class: 'btn small primary', text: t('line.confirm'),
        onclick: (ev) => run(ev.currentTarget, () => api('POST', '/carts/lines/' + l.line_id + '/confirm'), t('line.confirmed')) }),
      h('button', { type: 'button', class: 'btn small', text: t('line.fix'), onclick: async (ev) => {
        const btn = ev.currentTarget;
        const v = await askForm({ title: t('line.fix.title'), intro: t('line.fix.intro'), confirm: t('line.fix'),
          fields: [
            { name: 'barcode', label: t('cart.barcode'), maxlength: 64, inputmode: 'numeric' },
            { name: 'quantity', label: t('line.qty.opt'), type: 'number', min: 1, max: 1000, required: false },
          ] });
        if (!v) return;
        const body = { barcode: v.barcode };
        if (Number.isInteger(v.quantity) && v.quantity >= 1) body.quantity = v.quantity;
        run(btn, () => api('POST', '/carts/lines/' + l.line_id + '/fix', body), t('line.fixed'));
      } }),
      h('button', { type: 'button', class: 'btn small', text: t('line.qty.change'), onclick: async (ev) => {
        const btn = ev.currentTarget;
        const v = await askForm({ title: t('line.qty.title'), confirm: t('line.qty.change'),
          fields: [
            { name: 'quantity', label: t('line.qty'), type: 'number', min: 1, max: 1000, value: l.quantity },
            { name: 'reason', label: t('reason.opt'), type: 'textarea', required: false, maxlength: 500 },
          ] });
        if (!v) return;
        const body = { quantity: v.quantity };
        if (v.reason) body.reason = v.reason;
        run(btn, () => api('POST', '/carts/lines/' + l.line_id + '/quantity', body), t('line.qty.done'));
      } }),
      h('button', { type: 'button', class: 'btn small danger', text: t('line.remove'), onclick: async (ev) => {
        const btn = ev.currentTarget;
        const reason = await askReason({ title: t('line.remove.title'), intro: t('line.remove.intro'), confirm: t('line.remove'), danger: true });
        if (reason) run(btn, () => api('POST', '/carts/lines/' + l.line_id + '/remove', { reason }), t('line.removed'));
      } }),
    ];
  }

  function renderScan(v, editable) {
    const mode = editable ? v.cart_id : 'none';
    if (scanBox.dataset.mode === mode) return; // keep what the cashier is typing
    scanBox.dataset.mode = mode;
    if (!editable) { fill(scanBox); return; }
    const code = h('input', { id: 'scan-code', type: 'text', inputmode: 'numeric', maxlength: 64, required: true, autocomplete: 'off', 'aria-label': t('cart.barcode'), placeholder: t('cart.scan.hint') });
    const qty = h('input', { id: 'scan-qty', type: 'number', min: 1, max: 1000, value: 1, required: true, 'aria-label': t('line.qty') });
    fill(scanBox, h('form', { class: 'scan', onsubmit: async (ev) => {
      ev.preventDefault();
      const barcode = code.value.trim();
      if (!barcode) return;
      const done = await act(ev.submitter, () => api('POST', '/carts/' + v.cart_id + '/scan', { barcode, quantity: Number(qty.value) || 1 }), t('cart.added'));
      if (done.ok) { code.value = ''; qty.value = 1; await refreshAll(); }
      code.focus();
    } },
    h('label', { class: 'field grow', for: 'scan-code' }, h('span', { text: t('cart.scan') }), code),
    h('label', { class: 'field narrow', for: 'scan-qty' }, h('span', { text: t('line.qty') }), qty),
    h('button', { type: 'submit', class: 'btn primary', text: t('cart.add') })));
  }

  function renderFoot(v, editable) {
    const buttons = [];
    const run = (btn, fn, ok) => act(btn, fn, ok).then((r) => { if (r.ok) refreshAll(); return r; });
    if (isCashier && (v.state === 'Open' || v.state === 'Manual')) {
      if (v.state === 'Open') {
        buttons.push(h('button', { type: 'button', class: 'btn', text: t('cart.manualbtn'), onclick: async (ev) => {
          const btn = ev.currentTarget;
          const reason = await askReason({ title: t('cart.manual.title'), intro: t('cart.manual.intro'), confirm: t('cart.manualbtn') });
          if (reason) run(btn, () => api('POST', '/carts/' + v.cart_id + '/manual', { reason }), t('cart.manual.done'));
        } }));
      }
      buttons.push(h('button', { type: 'button', class: 'btn primary', text: t('cart.bill'), disabled: v.needs_check > 0 || v.lines.length === 0,
        onclick: (ev) => run(ev.currentTarget, () => api('POST', '/carts/' + v.cart_id + '/bill'), t('cart.billed')) }));
      buttons.push(h('button', { type: 'button', class: 'btn danger', text: t('cart.cancel'), onclick: async (ev) => {
        const btn = ev.currentTarget;
        const f = await askForm({ title: t('cart.cancel.title'), intro: t('cart.cancel.intro'), confirm: t('cart.cancel'), danger: true,
          fields: [{ name: 'reason', label: t('reason.opt'), type: 'textarea', required: false, maxlength: 500 }] });
        if (!f) return;
        const r = await run(btn, () => api('POST', '/carts/' + v.cart_id + '/close', f.reason ? { reason: f.reason } : {}), t('cart.closed'));
        if (r.ok) selected = null;
      } }));
    }
    if (isCashier && v.state === 'Finalised') {
      buttons.push(h('button', { type: 'button', class: 'btn primary', text: t('cart.pay'), onclick: async (ev) => {
        const btn = ev.currentTarget;
        let saved = 'C1';
        try { saved = localStorage.getItem('sl-counter') || 'C1'; } catch (e) { /* ignore */ }
        const f = await askForm({ title: t('cart.pay.title'), intro: t('cart.pay.intro', { total: money(v.total) }), confirm: t('cart.pay.confirm'),
          fields: [
            { name: 'counter', label: t('cart.pay.counter'), maxlength: 32, value: saved },
            { name: 'ref', label: t('cart.pay.ref'), maxlength: 64, required: false },
          ] });
        if (!f) return;
        if (!/^[A-Za-z0-9._-]+$/.test(f.counter)) { toast(t('cart.pay.badcounter'), 'bad'); return; }
        try { localStorage.setItem('sl-counter', f.counter); } catch (e) { /* ignore */ }
        const body = { counter_id: f.counter };
        if (f.ref) body.external_ref = f.ref;
        const r = await run(btn, () => api('POST', '/carts/' + v.cart_id + '/pay', body), t('cart.paid'));
        if (r.ok && r.result && r.result.attributed === false) toast(t('cart.pay.unattributed'), 'bad');
      } }));
      buttons.push(h('button', { type: 'button', class: 'btn', text: t('cart.reopen'), onclick: async (ev) => {
        const btn = ev.currentTarget;
        const reason = await askReason({ title: t('cart.reopen.title'), intro: t('cart.reopen.intro'), confirm: t('cart.reopen') });
        if (reason) run(btn, () => api('POST', '/carts/' + v.cart_id + '/reopen', { reason }), t('cart.reopened'));
      } }));
    }
    if (isCashier && v.state === 'Paid') {
      buttons.push(h('button', { type: 'button', class: 'btn primary', text: t('cart.close'), onclick: async (ev) => {
        const r = await run(ev.currentTarget, () => api('POST', '/carts/' + v.cart_id + '/close', {}), t('cart.closed'));
        if (r.ok) selected = null;
      } }));
    }
    const hint = v.needs_check > 0 && editable ? h('p', { class: 'callout warn', text: t('cart.needscheck', { n: v.needs_check }) }) : null;
    fill(foot, hint, buttons.length ? h('div', { class: 'row' }, buttons) : null);
  }

  /* ------------------------------------------------------------ go */

  async function refreshAll() {
    await refreshList();
    await refreshCart();
  }

  fill(root, h('section', { class: 'panel' },
    h('h1', { text: t('carts.title') }),
    isCashier ? null : h('p', { class: 'muted', text: t('carts.readonly') }),
    h('div', { class: 'split' },
      h('aside', { class: 'side' }, h('h2', { text: t('carts.list') }), openForm, listBox),
      detail)));
  showNone();
  refreshAll().catch((e) => toast(e.message, 'bad'));
  return poll(refreshAll, 4000);
}
