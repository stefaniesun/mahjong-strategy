"use strict";
// 复用 play 牌桌的绘制、浮窗、动画和操作布局。牌局与建议由 table.js 适配。
const SUIT_IMG = { W: 'Man', T: 'Sou', B: 'Pin' };
const SUIT_CN = { W: '万', T: '条', B: '筒' };
const CN_SUIT = { '万': 'W', '条': 'T', '筒': 'B' };
const SUIT_ORDER = { W: 0, T: 1, B: 2 };
const fromLabel = l => { const s = String(l); return s.slice(0, -1) + CN_SUIT[s.slice(-1)]; };
const img = code => `<img draggable="false" src="/tiles/${SUIT_IMG[code.slice(-1)]}${code.slice(0, -1)}.png" alt="${tileName(code)}">`;
function tileHtml(code, cls = '', attrs = '') {
  if (!code) return `<span class="tile back ${cls}" ${attrs}></span>`;
  return `<span class="tile ${cls}" ${attrs} title="${esc(code.slice(0, -1) + SUIT_CN[code.slice(-1)])}">${img(code)}</span>`;
}
const miniL = label => tileHtml(fromLabel(label), 'mini');

const cls = n => (n > 0 ? 'pos' : n < 0 ? 'neg' : '');
// 一手牌打完之前不公布分数: 分数的高低和正负, 都能反推出胡牌那家是几番(牌的大小),
// 这是真人坐桌上拿不到的信息, 所以整手牌期间一律遮住, 结算后才亮出来。
const scoreHidden = () => !(view && view.finished);
const scoreCell = (total, tip) => scoreHidden()
  ? `<div class="score masked" title="${esc(tip || '本局结束后公布')}">—</div>`
  : `<div class="score ${cls(total)}">${signed(total)}</div>`;

// ---------- 牌桌 ----------
function plate(seat, posCls) {
  const v = view;
  const suit = seat.void;
  const dealer = v.dealer === seat.seat ? '<span class="badge-dealer">庄</span>' : '';
  const active = v.current === seat.seat && !v.finished ? 'active' : '';
  const avatar = seat.is_ai ? 'AI' : '我';
  const voidChip = suit ? `<span class="void-chip ${suit}">缺${SUIT_CN[suit]}</span>` : '<span class="void-chip none">未定缺</span>';
  const won = seat.won && seat.win;
  const wonTag = won ? `<div class="won-tag">${esc(seat.win.how)} · 第${seat.win.order}家</div>` : '';
  const flush = seat.is_ai && v.phase === 'play' && typeof pureSuitStatus === 'function' ? pureSuitStatus(seat.seat) : null;
  const flushChip = flush && (flush.level === 'danger' || flush.level === 'watch')
    ? `<span class="flush-chip ${flush.level}" title="${esc(`${flush.name}${flush.label}概率 ${(flush.prob*100).toFixed(0)}%（警戒≥45% · 高危≥65%${flush.won ? ' · 已胡锁牌扣余张' : ''}）`)}">${flush.level === 'danger' ? '⚠ ' : ''}${flush.suitName}清 ${Math.round(flush.prob*100)}%</span>`
    : '';
  const qidu = seat.is_ai && v.phase === 'play' && typeof sevenPairsStatus === 'function' ? sevenPairsStatus(seat.seat) : null;
  const qiduChip = qidu && (qidu.level === 'danger' || qidu.level === 'watch')
    ? `<span class="qidu-chip ${qidu.level}" title="${esc(`${qidu.name}${qidu.label}概率 ${(qidu.prob*100).toFixed(0)}%${qidu.pairSlots != null ? `（非缺门余牌可凑 ${qidu.pairSlots} 对槽）` : ''} · 警戒≥35% · 高危≥55% · 谨防生单张单钓`)}">${qidu.level === 'danger' ? '⚠ ' : ''}七对 ${Math.round(qidu.prob*100)}%</span>`
    : '';
  const tp = seat.is_ai && v.phase === 'play' && !won && typeof tenpaiStatus === 'function' ? tenpaiStatus(seat.seat) : null;
  let tpChip = '';
  if (tp) {
    const pPct = Math.round(tp.prob * 100);
    const sub = typeof tp.nnProb === 'number' && typeof tp.ruleProb === 'number'
      ? `（NN ${Math.round(tp.nnProb*100)}% / 规则 ${Math.round(tp.ruleProb*100)}%）` : '';
    if (tp.level === 'unready_exact') {
      tpChip = `<span class="tp-chip unready" title="${esc(`${tp.name}${tp.label}${sub} · 0%点炮，尾局谨防喂碰进听，我方听牌可查大叫`)}">未听 0%</span>`;
    } else if (tp.level === 'unready') {
      tpChip = `<span class="tp-chip unready" title="${esc(`${tp.name}听牌率仅 ${pPct}%${sub} · 疑似未听牌，尾张谨防喂碰进听，可查大叫`)}">疑未听 ${pPct}%</span>`;
    } else if (tp.level === 'danger') {
      tpChip = `<span class="tp-chip danger" title="${esc(`${tp.name}高危已听 ${pPct}%${sub}`)}">听 ${pPct}%</span>`;
    } else if (tp.level === 'watch' && Number(v.wall) <= 18) {
      tpChip = `<span class="tp-chip watch" title="${esc(`${tp.name}听牌概率 ${pPct}%${sub}`)}">听 ${pPct}%</span>`;
    }
  }
  const flushCls = flush && flush.level === 'danger' ? 'flush-danger'
    : (qidu && qidu.level === 'danger' ? 'qidu-danger'
    : (flush && flush.level === 'watch' ? 'flush-watch'
    : (qidu && qidu.level === 'watch' ? 'qidu-watch' : '')));
  const thisHand = (!scoreHidden() && seat.score !== 0 && seat.score !== seat.total) ? `<small>本局 ${signed(seat.score)}</small>` : '';
  return `<div class="plate ${posCls} ${active} ${won ? 'won' : ''} ${suit ? 'void-' + suit : ''} ${flushCls}">${wonTag}<div class="avatar">${avatar}</div>
<div class="info"><div class="who">${esc(seat.name)} ${dealer}</div><div class="plate-chips">${voidChip}${tpChip}${flushChip}${qiduChip}</div></div>
<div class="score-box" title="${scoreHidden() ? '打牌期间不公布分数 · 结算后公布' : '累计得分'}">${scoreCell(seat.total, '打牌期间不公布分数 · 结算后公布')}${thisHand}</div></div>`;
}
function meldsHtml(seat, dir) {
  const side = dir === 'left' || dir === 'right';
  const rot = dir === 'left' ? '90deg' : '-90deg';
  return seat.melds.map(m => {
    const n = m.kind === 'kong' ? 4 : 3;
    const tiles = [];
    for (let i = 0; i < n; i++) {
      const hide = m.concealed && (i === 0 || i === 3);
      const c = side ? `side meld` : 'meld';
      tiles.push(hide ? `<span class="tile back ${c}"></span>` : tileHtml(m.tile, c + (m.concealed ? ' dim' : ''), side ? `style="--rot:${rot}"` : ''));
    }
    return `<div title="${m.concealed ? '暗杠' : m.kind==='pong' ? '碰' : '杠'} ${tileName(m.tile)}" class="meld ${side ? 'col' : ''}">${tiles.join('')}</div>`;
  }).join('');
}
function winTileHtml(seat, dir) {
  if (!seat.won || !seat.win || !seat.win.tile) return '';
  const side = dir === 'left' || dir === 'right';
  const rot = dir === 'left' ? '90deg' : '-90deg';
  return tileHtml(seat.win.tile, `${side ? 'side ' : ''}win-tile won-tile`, side ? `style="--rot:${rot}"` : '');
}
function backsHtml(seat, dir) {
  const known = seat.known_tiles || [];
  const inferred = seat.inferred_tiles || [];

  const n = seat.hidden;
  const win = winTileHtml(seat, dir);
  const knownHtml = known.map(code => tileHtml(code, 'known-tile', `title="${esc(`换牌已知：${seat.name}手中仍持 ${tileName(code)}`)}"`)).join('');
  const infHtml = inferred.map(code => tileHtml(code, 'inferred-tile', `title="${esc(`公开牌池反推：已胡${seat.name}暗手必持 ${tileName(code)}`)}"`)).join('');
  if (dir === 'top') return `<div class="backs-row">${'<span class="tile back"></span>'.repeat(n)}${knownHtml}${infHtml}${win}</div>`;
  const rot = dir === 'left' ? '90deg' : '-90deg';
  const sideKnown = known.map(code => tileHtml(code, 'side known-tile', `style="--rot:${rot}" title="${esc(`换牌已知：${seat.name}手中仍持 ${tileName(code)}`)}"`)).join('');
  const sideInf = inferred.map(code => tileHtml(code, 'side inferred-tile', `style="--rot:${rot}" title="${esc(`公开牌池反推：已胡${seat.name}暗手必持 ${tileName(code)}`)}"`)).join('');
  return `<div class="backs-col">${'<span class="tile back side"></span>'.repeat(n)}${sideKnown}${sideInf}${win}</div>`;
}
function riverHtml(seat, dir) {
  const pend = view.pending && view.pending.seat === seat.seat;
  const isLastDis = lastDiscardSeat === seat.seat;
  const side = dir === 'left' || dir === 'right';
  const rot = dir === 'left' ? '90deg' : '-90deg';
  return seat.river.map((code, i) => {
    let c = side ? 'side' : '';
    const last = i === seat.river.length - 1;
    if (last && (pend || isLastDis)) c += ' latest';
    if (last && freshSeats.has(seat.seat)) c += ' fresh';
    return tileHtml(code, c, side ? `style="--rot:${rot}"` : '');
  }).join('');
}
let freshSeats = new Set();

// ---------- 各家"在等什么牌"· 浮动可拖动面板 ----------
// 概率口径 = P(该家已听) × P(听这张 | 已听); 已听概率低时(且牌墙还厚)不打扰
// 面板常驻在 felt 之外(只换内容), 所以拖到什么位置都不会被重绘打回原点
const OW_KEY = 'mj.owdock.v2';
const OW_SEAT_CN = ['自己', '下家', '对家', '上家'];
let owState = (() => {
  try { return JSON.parse(localStorage.getItem(OW_KEY) || 'null') || {}; } catch (e) { return {}; }
})();
let owDrag = null;

function owDockEl() { return document.getElementById('owDock'); }

function owDefaultPos(w) {
  const stage = document.querySelector('.stage');
  const r = stage ? stage.getBoundingClientRect() : { right: innerWidth, top: 58, height: innerHeight - 120 };
  return { x: Math.round(r.right - w - 14), y: Math.round(r.top + 8) };
}

function placeOwDock() {
  const el = owDockEl();
  if (!el || el.hidden) return;
  const w = el.offsetWidth || 240, h = el.offsetHeight || 96;
  const def = owDefaultPos(w);
  const x = Number.isFinite(owState.x) ? owState.x : def.x;
  const y = Number.isFinite(owState.y) ? owState.y : def.y;
  el.style.left = Math.min(Math.max(4, x), Math.max(4, innerWidth - w - 4)) + 'px';
  el.style.top = Math.min(Math.max(4, y), Math.max(4, innerHeight - h - 4)) + 'px';
}

function renderOwDock() {
  const el = owDockEl();
  if (!el) return;
  const rep = view && view.hints;
  if (!view || view.finished || !rep) { el.hidden = true; return; }
  if (owState.min == null) owState.min = document.getElementById("felt").clientWidth < 1190;
  const wall = Number(view.wall) || 0;
  const bySeat = new Map((rep.opp_waits || []).map(e => [e.seat, e]));
  const rows = [];
  for (const i of [1, 2, 3]) {
    const seat = view.seats[i];
    if (!seat) continue;
    if (seat.won) { rows.push({ i, won: true }); continue; }
    const e = bySeat.get(i);
    if (!e) continue;
    const tp = Number(e.tenpai_prob) || 0;
    const showUnready = (e.unready_exact || e.unready_likely) && wall <= 18;
    if (!showUnready && (!e.waits || !e.waits.length)) continue;
    if (!showUnready && tp < 0.3 && wall > 20) continue;   // 牌墙还厚又没听牌迹象: 不打扰
    rows.push({ i, e, tp, showUnready });
  }
  if (!rows.length) { el.hidden = true; return; }
  const level = p => (p >= 0.18 ? 'hot' : (p >= 0.10 ? 'warm' : 'cool'));
  const body = rows.map(r => {
    if (r.won) {
      return `<div class="owd-row"><span class="owd-seat s${r.i}">${OW_SEAT_CN[r.i]}</span><span class="owd-won">已胡 · 不用管</span></div>`;
    }
    const e = r.e;
    if (r.showUnready && (!e.waits || !e.waits.length || e.unready_exact)) {
      const tip = `${e.name} ${e.unready_exact ? '明确未听牌 (0%)' : `听牌率约 ${Math.round(r.tp * 100)}%`} · 尾局谨防喂碰进听，我方听牌可查大叫`;
      return `<div class="owd-row" title="${esc(tip)}"><span class="owd-seat s${r.i}">${OW_SEAT_CN[r.i]}</span><span class="owd-tp unready">${Math.round(r.tp * 100)}%</span><span class="owd-won" style="color:#6ee7b7">${e.unready_exact ? '明确未听 · 防喂碰/查叫' : '疑未听 · 防喂碰/查叫'}</span></div>`;
    }
    const items = e.waits.slice(0, 4).map(w => {
      const tag = (w.tags || []).join(' · ') || '按牌河与余张估计';
      return `<span class="owd-t ${level(w.prob)}" title="${esc(w.tile + ' 约 ' + Math.round(w.prob * 100) + '% · ' + tag)}">${miniL(w.tile)}<b>${Math.round(w.prob * 100)}%</b></span>`;
    }).join('');
    const more = e.waits.length > 4 ? `<span class="owd-more">+${e.waits.length - 4}</span>` : '';
    const all = e.waits.map(w => `${w.tile} ${Math.round(w.prob * 100)}%`).join('、');
    const negLine = (e.cannot_win && e.cannot_win.length) ? `\n同手未变不能胡: ${e.cannot_win.join('、')}` : '';
    const tip = `${e.name}  听牌概率约 ${Math.round(r.tp * 100)}%(暗牌 ${e.hidden} 张 · 副露 ${e.n_melds} 组)
在等: ${all}${negLine}
${e.source === 'enum' ? '精算: 已枚举他所有可能的听牌手牌' : '粗估: 暗牌太多无法精确枚举, 根据副露、牌河与余张估计'}`;
    return `<div class="owd-row" title="${esc(tip)}"><span class="owd-seat s${r.i}">${OW_SEAT_CN[r.i]}</span><span class="owd-tp ${r.tp >= 0.8 ? 'hot' : ''}">${Math.round(r.tp * 100)}%</span><span class="owd-src ${e.source === 'enum' ? 'enum' : ''}">${e.source === 'enum' ? '精算' : '粗估'}</span><span class="owd-tiles">${items}${more}</span></div>`;
  }).join('');
  const sum = rows.filter(r => r.e).map(r => `${OW_SEAT_CN[r.i]}${Math.round(r.tp * 100)}%`).join(' ');
  const alert = rows.some(r => r.e && r.tp >= 0.8 && r.e.waits.some(w => w.prob >= 0.18));
  el.className = 'owdock' + (owState.min ? ' min' : '') + (alert ? ' alert' : '') + (owDrag ? ' dragging' : '');
  el.innerHTML = `<div class="owd-head" title="按住可拖到任意位置 · 双击回到默认位置 · 位置会自动记住">`
    + `<span class="owd-grip">⋮⋮</span><span class="owd-title">各家在等</span>`
    + `<span class="owd-sum">${esc(sum)}</span>`
    + `<button class="owd-min" title="${owState.min ? '展开' : '折叠'}">${owState.min ? '+' : '—'}</button></div>`
    + `<div class="owd-body">${body}</div>`;
  el.hidden = false;
  placeOwDock();
}

// 拖动 / 折叠 / 复位: 元素常驻, 事件只绑一次
(function bindOwDock() {
  const el = owDockEl();
  if (!el) return;
  el.addEventListener('pointerdown', ev => {
    if (ev.target.closest('.owd-min')) return;
    if (ev.pointerType === 'mouse' && ev.button !== 0) return;
    const r = el.getBoundingClientRect();
    owDrag = { dx: ev.clientX - r.left, dy: ev.clientY - r.top };
    el.classList.add('dragging');
    try { el.setPointerCapture(ev.pointerId); } catch (e) { }
    ev.preventDefault();
  });
  window.addEventListener('pointermove', ev => {
    if (!owDrag) return;
    const w = el.offsetWidth, h = el.offsetHeight;
    const x = Math.min(Math.max(4, ev.clientX - owDrag.dx), innerWidth - w - 4);
    const y = Math.min(Math.max(4, ev.clientY - owDrag.dy), innerHeight - h - 4);
    el.style.left = x + 'px';
    el.style.top = y + 'px';
    owState.x = x;
    owState.y = y;
  });
  window.addEventListener('pointerup', () => {
    if (!owDrag) return;
    owDrag = null;
    el.classList.remove('dragging');
    try { localStorage.setItem(OW_KEY, JSON.stringify(owState)); } catch (e) { }
  });
  el.addEventListener('click', ev => {
    if (!ev.target.closest('.owd-min')) return;
    owState.min = !owState.min;
    try { localStorage.setItem(OW_KEY, JSON.stringify(owState)); } catch (e) { }
    renderOwDock();
  });
  el.addEventListener('dblclick', ev => {
    if (ev.target.closest('.owd-min')) return;
    owState.x = null;   // null 不是有限数 → 下次回落默认位置
    owState.y = null;
    try { localStorage.setItem(OW_KEY, JSON.stringify(owState)); } catch (e) { }
    placeOwDock();
  });
  window.addEventListener('resize', placeOwDock);
})();

// ---------- 主桌浮层: 墙内必在 / 花色推理 —— 可拖动, 位置自动记住 ----------
// 两者原本画在 #felt 里, 每次重绘都会被重建、位置被打回原位。
// 改成常驻 body 的容器(只换内容), 拖动坐标存 localStorage, 重绘不再复位。
const DOCK_KEY = 'mj.floatdock.v1';
let dockPos = (() => {
  try { return JSON.parse(localStorage.getItem(DOCK_KEY) || 'null') || {}; } catch (e) { return {}; }
})();

function dockSave() {
  try { localStorage.setItem(DOCK_KEY, JSON.stringify(dockPos)); } catch (e) { }
}

function dockClamp(el, x, y) {
  const w = el.offsetWidth || 160, h = el.offsetHeight || 40;
  return {
    x: Math.min(Math.max(4, x), Math.max(4, innerWidth - w - 4)),
    y: Math.min(Math.max(4, y), Math.max(4, innerHeight - h - 4)),
  };
}

function placeDock(el, key, def) {
  if (!el || el.hidden) return;
  const p = dockPos[key] || {};
  const base = (Number.isFinite(p.x) && Number.isFinite(p.y)) ? p : def();
  const c = dockClamp(el, base.x, base.y);
  el.style.left = c.x + 'px';
  el.style.top = c.y + 'px';
}

function bindDockDrag(el, key, def, handleSel) {
  if (!el || el.dataset.dragBound) return;
  el.dataset.dragBound = '1';
  let drag = null;
  el.addEventListener('pointerdown', ev => {
    if (ev.target.closest('button, .sh-tab, .sh-pill')) return;
    if (handleSel && !ev.target.closest(handleSel)) return;
    if (ev.pointerType === 'mouse' && ev.button !== 0) return;
    const r = el.getBoundingClientRect();
    drag = { dx: ev.clientX - r.left, dy: ev.clientY - r.top, sx: ev.clientX, sy: ev.clientY, active: false };
    try { el.setPointerCapture(ev.pointerId); } catch (e) { }
  });
  window.addEventListener('pointermove', ev => {
    if (!drag) return;
    if (!drag.active) {
      if (Math.abs(ev.clientX - drag.sx) + Math.abs(ev.clientY - drag.sy) < 4) return;
      drag.active = true;               // 超过 4px 才算拖动, 免得误伤点击
      el.classList.add('dragging');
    }
    const c = dockClamp(el, ev.clientX - drag.dx, ev.clientY - drag.dy);
    el.style.left = c.x + 'px';
    el.style.top = c.y + 'px';
    dockPos[key] = c;
  });
  window.addEventListener('pointerup', () => {
    if (!drag) return;
    if (drag.active) dockSave();
    drag = null;
    el.classList.remove('dragging');
  });
  el.addEventListener('dblclick', ev => {
    if (ev.target.closest('button, .sh-tab, .sh-pill')) return;
    if (handleSel && !ev.target.closest(handleSel)) return;
    delete dockPos[key];
    dockSave();
    placeDock(el, key, def);
  });
}

function suitHudDefaultPos() {
  const el = document.getElementById('suitHudDock');
  const w = el?.offsetWidth || 266;
  const f = document.getElementById('felt');
  const r = f ? f.getBoundingClientRect() : { right: innerWidth, top: 60 };
  const collapsed = el.querySelector(".collapsed");
  const y = document.querySelector(".p-right").getBoundingClientRect().bottom + 9;
  return { x: r.right - (collapsed ? 104 : 118) - w, y };
}

function renderSuitHudDock() {
  const el = document.getElementById('suitHudDock');
  if (!el) return;
  const html = suitHudHtml();
  if (!html) { el.hidden = true; el.innerHTML = ''; return; }
  el.hidden = false;
  el.innerHTML = html;
  placeDock(el, 'suit', suitHudDefaultPos);
}

(function bindFloatDocks() {
  bindDockDrag(document.getElementById('suitHudDock'), 'suit', suitHudDefaultPos, '.sh-top');
  window.addEventListener('resize', () => {
    if (view) { renderSuitHudDock(); fitTenpaiDock(); }
  });
})();

function renderTable() {
  const v = view;
  const s = v.seats;
  const top = s[2], left = s[3], right = s[1], me = s[0];
  const curPos = v.finished || v.current === null ? -1 : v.current;
  const dirs = [0, 1, 2, 3].map(i => {
    const vs = s[i].void;
    const vpill = vs
      ? `<span class="vpill ${vs}">缺${SUIT_CN[vs]}</span>`
      : (v.phase === 'play' || v.phase === 'finished' ? '' : '<span class="vpill none">未缺</span>');
    return `<div class="dir d${i} ${curPos === i ? 'on' : ''}"><span>${['自己', '下家', '对家', '上家'][i]}</span>${vpill}</div><div class="bar b${i} ${curPos === i ? 'on' : ''}"></div>`;
  }).join('');
  const phaseText = { swap_three: '换三张', declare_void: '定缺', play: '行牌', finished: '本局结束' }[v.phase] || v.phase;

  let html = `
  <div class="zone z-top">${plate(top, 'p-top')}
<div style="display:flex;gap:14px;align-items:flex-end">${backsHtml(top, 'top')}<div class="melds">${meldsHtml(top, 'top')}</div></div></div>
  <div class="zone z-left">${plate(left, 'p-left')}
<div class="melds col">${meldsHtml(left, 'left')}</div>${backsHtml(left, 'left')}</div>
  <div class="zone z-right">${plate(right, 'p-right')}
<div class="melds col">${meldsHtml(right, 'right')}</div>${backsHtml(right, 'right')}</div>
  <div class="center">
<div class="river r-top">${riverHtml(top, 'top')}</div>
<div class="river r-left">${riverHtml(left, 'left')}</div>
<div class="compass">${dirs}<div class="mid"><div class="wall">${v.wall}</div><div class="lbl">余牌 · ${phaseText}</div></div></div>
<div class="river r-right">${riverHtml(right, 'right')}</div>
<div class="river r-bot">${riverHtml(me, 'bottom')}</div>
  </div>
  <div class="zone z-bottom">${plate(me, 'p-bottom')}
<div class="myrow"><div class="hand" id="hand">${myHandHtml()}</div>${me.won && me.win && me.win.tile ? `<div class="win-mine">${tileHtml(me.win.tile, 'hand won-tile')}</div>` : ''}<div class="melds">${meldsHtml(me, 'bottom')}</div></div>
  </div>
  <div class="ticker" id="ticker">${v.events.slice(-6).map(e => `<div>${esc(e.text)}</div>`).join('')}</div>
  <div id="tenpaiDockWrap">${tenpaiDockHtml()}</div>
  ${actionsHtml()}`;
  document.getElementById('felt').innerHTML = html;

  renderSuitHudDock();
  bindHand();
  renderOwDock();
}

let suitHudCollapsed = null;
let suitHudSelected = null;
function setSuitHudTab(s) {
  suitHudSelected = s;
  renderSuitHudDock();
}
function toggleSuitHud() {
  suitHudCollapsed = !document.querySelector("#suitHudDock .collapsed");
  renderSuitHudDock();
}

function activeWaitCodes() {
  const set = new Set();
  const info = view?.hints?.own_info;
  if (!info) return set;
  let waits = null;
  if (info.mode === 'wait' && info.shanten === 0 && info.waits?.length) waits = info.waits;
  else if (info.mode === 'discard') {
    const tp = tenpaiDiscardMap();
    const chosen = selected.length ? tp.map[codeAt(selected[0])] : tp.best;
    if (chosen && chosen.waits?.length) waits = chosen.waits;
  }
  if (waits) waits.forEach(w => set.add(fromLabel(w.tile)));
  return set;
}

function suitHudHtml() {
  const v = view;
  if (!v || v.finished || v.phase !== 'play' || v.seats?.[0]?.won) return '';
  const list = v.hints?.suit_inference;
  if (!list || !list.length) return '';
  const nonVoid = list.filter(s => !s.is_my_void);
  if (!nonVoid.length) return '';
  const hasWinner = v.seats.some(s => s.won);
  const hasVoid2 = nonVoid.some(s => s.opp_void_count >= 2);
  if (!hasWinner && !hasVoid2 && v.wall > 24) return '';

  const waits = activeWaitCodes();
  // 默认优先展示: 用户手动选的花色 -> 当前听口最集中的花色 -> 对手缺门最多/已胡线索最多的花色
  let cur = nonVoid.find(s => s.suit === suitHudSelected);
  if (!cur) {
    const waitCounts = {};
    waits.forEach(c => { const su = c.slice(-1); waitCounts[su] = (waitCounts[su] || 0) + 1; });
    cur = nonVoid.slice().sort((a, b) =>
      (waitCounts[b.suit] || 0) - (waitCounts[a.suit] || 0)
      || b.opp_void_count - a.opp_void_count
      || b.winner_expected - a.winner_expected
      || b.wall_share - a.wall_share
    )[0];
  }
  if (!cur) return '';

  const compact = document.getElementById("felt").clientWidth < 970 || v.seats[1].river.length > 0;
  if (suitHudCollapsed ?? compact) {
    return `<div class="suit-hud collapsed"><div class="sh-top"><span class="sh-title">🔍 ${esc(cur.label)}子推理</span><button class="sh-toggle" onclick="toggleSuitHud()">展开</button></div></div>`;
  }

  const tabs = nonVoid.map(s => `<button class="sh-tab ${s.suit === cur.suit ? 'on' : ''}" onclick="setSuitHudTab('${s.suit}')">${esc(s.label)}</button>`).join('');
  const voidPill = cur.opp_void_count > 0
    ? `<span class="sh-pill ${cur.opp_void_count >= 2 ? 'void2' : ''}">${cur.opp_void_count}家缺${esc(cur.label)}(${cur.void_seats.map(esc).join('、')})</span>`
    : '';
  const wallPct = Math.round((cur.wall_share || 0) * 100);
  const pills = `${voidPill}<span class="sh-pill wall">墙内 ≈${cur.wall_expected.toFixed(1)}/${v.wall} (${wallPct}%)</span>`
    + (cur.winner_expected >= 0.2 ? `<span class="sh-pill win">已胡估扣 ≈${cur.winner_expected.toFixed(1)}</span>` : '')
    + `<span class="sh-pill">在场对手 ≈${cur.active_opp_expected.toFixed(1)}</span>`;

  const grid = cur.tiles.map(t => {
    const zero = t.unseen === 0;
    const status = zero ? '绝' : '余' + t.unseen;
    const held = t.winner_expected >= 0.25 ? `<span class="ck">扣${t.winner_expected.toFixed(1)}</span>` : '';
    const tip = `${t.tile} · 未见 ${t.unseen} 张，墙内估 ${t.wall_expected.toFixed(2)}，已胡估扣 ${t.winner_expected.toFixed(2)}，在场对手估计 ${t.active_opp_expected.toFixed(2)}`;
    return `<div class="sh-cell ${zero ? 'zero' : ''} ${waits.has(t.code) ? 'is-wait' : ''}" title="${esc(tip)}">${tileHtml(t.code, 'mini')}<div class="sh-cmeta"><b>${status}</b><span class="cw">${zero ? '' : '墙' + t.wall_expected.toFixed(1)}</span>${held}</div></div>`;
  }).join('');

  return `<div class="suit-hud"><div class="sh-top"><span class="sh-title">🔍 ${esc(cur.label)}子推理</span><div style="display:flex;align-items:center;gap:4px"><div class="sh-tabs">${tabs}</div><button class="sh-toggle" onclick="toggleSuitHud()">收起</button></div></div><div class="sh-pills">${pills}</div><div class="sh-grid">${grid}</div></div>`;
}

function tenpaiDiscardMap() {
  const out = { map: {}, best: null };
  const v = view;
  if (!v || v.finished || v.phase !== 'play' || v.seats?.[0]?.won) return out;
  const info = v.hints?.own_info;
  const legalDisc = v.decision?.discard || [];
  if (!info || info.mode !== 'discard' || !legalDisc.length) return out;
  const list = info.candidates;
  for (const c of list) {
    if (c.shanten_after !== 0 || !c.waits || !c.waits.length) continue;
    const code = fromLabel(c.tile);
    if (!legalDisc.includes(code)) continue;
    if (!out.map[code]) out.map[code] = c;
    if (!out.best) out.best = c;
  }
  return out;
}

function tenpaiDockHtml(previewCode = null) {
  const v = view;
  if (!v || v.finished || v.phase !== 'play' || v.seats?.[0]?.won) return '';
  const info = v.hints?.own_info;
  if (!info) return '';

  let waits = null;
  let headHtml = '';
  let discardCode = null;
  if (info.mode === 'wait' && info.shanten === 0 && info.waits && info.waits.length) {
    waits = info.waits;
    const total = waits.reduce((s, w) => s + (Number(w.remaining) || 0), 0);
    headHtml = total > 0 ? '听牌' : '死听';
  } else if (info.mode === 'wait') {
    // 若正在响应碰牌且碰后直接听牌，主桌浮条直接预览碰后听口与墙内实余！
    const pAlert = v.hints?.pong;
    if (pAlert) {
      waits = pAlert.waits_after;
      headHtml = `碰${miniL(pAlert.tile)}打${miniL(pAlert.best_discard)}听`;
    }
  } else if (info.mode === 'discard') {
    const tp = tenpaiDiscardMap();
    let chosen = null;
    if (previewCode) {
      chosen = tp.map[previewCode];
    } else if (selected.length === 1) {
      const selCode = selected[0] === 'drawn' ? v.drawn : v.hand[selected[0]];
      if (selCode && tp.map[selCode]) chosen = tp.map[selCode];
    }
    if (!chosen && !previewCode && !selected.length && topPick()?.kind !== 'self_win') chosen = tp.best;
    if (chosen && chosen.waits && chosen.waits.length) {
      waits = chosen.waits;
      discardCode = fromLabel(chosen.tile);
      headHtml = `打 ${miniL(chosen.tile)} 听`;
    }
  }
  if (!waits || !waits.length) return '';

  const totalLive = waits.reduce((s, w) => s + (Number(w.remaining) || 0), 0);
  const deadAll = totalLive === 0;
  const itemsHtml = waits.map(w => {
    const code = fromLabel(w.tile);
    const rem = Number(w.remaining) || 0;
    const remCls = rem >= 2 ? 'ok' : (rem === 1 ? 'low' : 'zero');
    const remTxt = rem > 0 ? `剩 ${rem} 张` : '已绝';
    const fan = w.fan;
    const fanCls = fan >= 2 ? 'hi' : (fan === 1 ? 'mid' : '');
    const fanTxt = fan == null ? '' : fan > 0 ? `${fan}番` : '平胡';
    const hasInf = rem > 0 && w.wall_expected !== undefined;
    const wExp = Number(w.wall_expected) || 0;
    const winExp = Number(w.winner_expected) || 0;
    const actExp = Number(w.active_opp_expected) || 0;

    // 来源拆解: 墙上几张 / 在场对手手里几张 / 已胡者扣掉几张 —— 只显示有意义的项
    const chips = [];
    if (hasInf) {
      const wk = wExp < 0.05 ? 0 : wExp;
      const wTxt = wk === 0 ? '墙 0' : `墙 ${Math.abs(wk - Math.round(wk)) < 0.05 ? Math.round(wk) : wk.toFixed(1)}`;
      chips.push(`<span class="td-chip ${wk === 0 ? 'zero' : 'good'}" title="预期还在牌墙里的张数">${wTxt}</span>`);
    }
    if (actExp >= 0.5) chips.push(`<span class="td-chip" title="预期在未胡对手手里的张数">他家 ${Math.round(actExp)}</span>`);
    if (winExp >= 0.25) chips.push(`<span class="td-chip cut" title="预期被已胡者扣住的张数">已胡扣 ${winExp >= 1 ? Math.round(winExp) : winExp.toFixed(1)}</span>`);

    const verdict = waitVerdict(w, rem, wExp, hasInf);
    return `<div class="td-item ${rem === 0 ? 'dead' : ''}">${tileHtml(code, 'mini')}<div class="td-meta">`
      + `<div class="td-row"><span class="td-rem ${remCls}">${remTxt}</span><span class="td-fan ${fanCls}">${fanTxt}</span>${chips.length ? '<span class="td-split">/</span>' + chips.join('') : ''}</div>`
      + `<div class="td-row"><span class="td-verdict ${verdict.cls}">${verdict.txt}</span></div>`
      + `</div></div>`;
  }).join('');
  const nWait = waits.filter(w => (Number(w.remaining) || 0) > 0).length;
  // 全部听口都摸不到(墙内 0 张)但还没荒庄: 听牌身份本身值钱(查叫不赔), 要说清楚
  const allOutOfWall = !deadAll && waits.every(w => (w.wall_expected === undefined ? 1 : Number(w.wall_expected)) < 0.05);
  const guardNote = allOutOfWall && Number(view.wall) <= 18 ? ' · 守叫免赔' : '';
  const headSub = (deadAll ? '全部已绝' : (nWait > 1 ? `活口 ${totalLive} 张` : `独听 ${totalLive} 张`)) + guardNote;
  const sInfo = discardCode && typeof safetyByTileMap === 'function' ? safetyByTileMap()[discardCode] : null;
  const safeTag = sInfo ? `<div class="td-safe" style="--safe-bg:${sInfo.colors.solid}">风险 ${sInfo.score}</div>` : '';
  return `<div class="tenpai-dock ${deadAll ? 'dead' : ''}"><div class="td-head"><div class="td-title">${headHtml}</div><div class="td-sum">${headSub}</div>${safeTag}</div><div class="td-list">${itemsHtml}</div></div>`;
}

// 这张听口到底有没有戏: 明确给结论, 而不是丢一堆数字让人自己算
function waitVerdict(w, rem, wExp, hasInf) {
  if (rem === 0) return { cls: 'bad', txt: '牌已绝·无解' };
  if (!hasInf) return { cls: 'mid', txt: '可等' };
  if (wExp >= 0.95) return { cls: 'good', txt: '预计墙内有牌' };
  if (wExp >= 0.4) return { cls: 'mid', txt: '墙上剩<1张·靠摸靠送' };
  // 墙上基本没有 -> 只能靠对手打出来
  if (Number(w.active_opp_expected) >= 0.9) return { cls: 'bad', txt: '预计多在对手手中' };
  return { cls: 'bad', txt: '预计墙内较少' };
}

function updateTenpaiPreview(code) {
  const wrap = document.getElementById('tenpaiDockWrap');
  if (wrap) {
    wrap.innerHTML = tenpaiDockHtml(code);
    fitTenpaiDock();
  }
}

function fitTenpaiDock() {
  const dock = document.querySelector('.tenpai-dock');
  const controls = document.querySelector('#felt .actions');
  if (!dock || !controls?.childElementCount) return;
  const felt = document.getElementById('felt').getBoundingClientRect();
  const plate = document.querySelector('.p-bottom').getBoundingClientRect();
  const buttons = controls.getBoundingClientRect();
  const start = (plate.bottom > buttons.top ? plate.right - felt.left : 0) + 12;
  const end = buttons.left - felt.left - 12;
  dock.style.cssText = '';
  if (end - start < 290) {
    dock.style.bottom = (felt.bottom - buttons.top + 10) + 'px';
    dock.style.maxWidth = '92%';
  } else {
    dock.style.maxWidth = (end - start) + 'px';
    dock.style.left = ((end + start) / 2) + 'px';
  }
}

function sortedHand() {
  const v = view;
  const vs = v.seats[0].void;
  const key = c => (c.slice(-1) === vs ? 10 : SUIT_ORDER[c.slice(-1)]) * 10 + Number(c.slice(0, -1));
  return v.hand.map((c, i) => ({ c, i })).sort((a, b) => key(a.c) - key(b.c));
}
function myHandHtml() {
  const v = view;
  const d = v.decision;
  const vs = v.seats[0].void;
  const canDiscard = d && d.discard.length > 0;
  const canSwap = d && d.swap;
  const tpMap = canDiscard ? tenpaiDiscardMap().map : {};
  const safeMap = canDiscard && typeof safetyByTileMap === 'function' ? safetyByTileMap() : {};
  const me = v.seats[0];
  let shownApart = me.won && me.win && me.win.how === '自摸' ? me.win.tile : null;
  const inHand = sortedHand().filter(({ c }) => {
    if (c !== shownApart) return true;
    shownApart = null;
    return false;
  });
  const tileWithSafety = (code, k, attrs) => {
    const s = canDiscard ? safeMap[code] : null;
    const tip = s ? ` title="${esc(`${tileName(code)} · 风险度 ${s.score}/100（${s.label} · ${s.source}点炮约 ${(s.prob*100).toFixed(1)}%）`)}"` : '';
    const raw = tileHtml(code, k, attrs + tip);
    if (!s) return raw;
    const badge = `<span class="hand-safe" style="--safe-bg:${s.colors.solid}">${s.score}</span>`;
    return raw.replace(/<\/span>$/, badge + '</span>');
  };
  const items = inHand.map(({ c, i }) => {
    let k = 'hand';
    if (canDiscard && d.discard.includes(c)) k += ' can';
    if (canSwap) k += ' can';
    if (selected.includes(i)) k += ' sel';
    if (vs && c.slice(-1) === vs && v.phase !== 'swap_three') k += ' void-suit';
    if (canDiscard && tpMap[c]) k += ' tenpai-can';

    return tileWithSafety(c, k, `data-i="${i}" data-c="${c}"`);
  });
  if (v.drawn) {
    let k = 'hand';
    if (canDiscard) k += ' can';
    if (selected.includes('drawn')) k += ' sel';
    if (vs && v.drawn.slice(-1) === vs) k += ' void-suit';
    if (canDiscard && tpMap[v.drawn]) k += ' tenpai-can';
    items.push('<span class="drawn-gap"></span>' + tileWithSafety(v.drawn, k, `data-i="drawn" data-c="${v.drawn}"`));
  }
  return items.join('');
}

function actionsHtml() {
  const v = view;
  const d = v.decision;
  if (replay) return `<div class="actions"><button class="btn-act" onclick="load()">回到当前</button></div>`;
  if (v.finished) return '';
  if (!d) {
    const meWon = v.seats[0].won;
    return meWon ? `<div class="actions"><button class="btn-act pass" onclick="toggleFast()">${fastForward ? '恢复正常速度' : '快进到结束'}</button></div>` : '';
  }
  if (d.swap) {
    const n = selected.length;
    return `<div class="prompt">选三张<b>同一花色</b>的牌换给${esc(swapTarget())}(点辅助栏里的方案可一键选中)
  <div class="row"><button class="btn-act" ${n === 3 ? '' : 'disabled'} onclick="confirmSwap()">换出 (${n}/3)</button></div></div>`;
  }
  if (d.void.length) {
    const counts = { W: 0, T: 0, B: 0 };
    v.hand.forEach(c => counts[c.slice(-1)]++);
    return `<div class="prompt">定缺:选一门这局不要的花色
  <div class="row">${d.void.map(s => `<button class="suitbtn ${s}" onclick="declareVoid('${s}')">缺${SUIT_CN[s]}<small>手里 ${counts[s]} 张</small></button>`).join('')}</div></div>`;
  }
  const hasWin = d.buttons.some(b => b.kind === 'win');
  const hasPong = d.buttons.some(b => b.kind === 'pong');
  const passBtn = d.buttons.find(b => b.kind === 'pass');
  const pendingTile = (v.pending && v.pending.seat !== 0) ? v.pending.tile : null;
  const winnersDone = Array.isArray(v.pending?.winners_done) ? v.pending.winners_done : [];
  const isMultiRon = hasWin && winnersDone.length > 0;
  const isReconsider = isMultiRon && Boolean(v.pending?.reconsider);
  const doneNames = winnersDone.map(s => ['我', '下家', '对家', '上家'][s]).join('、');
  const inHandCnt = pendingTile ? (v.hand || []).filter(c => c === pendingTile).length : 0;
  const canPongAfterPass = hasWin && !isMultiRon && !hasPong && !!passBtn && !v.seats[0].won && inHandCnt >= 2;
  const canKongAfterPass = canPongAfterPass && inHandCnt >= 3 && (v.wall || 0) > 1;

  const btnParts = [];
  for (const b of d.buttons) {
    if (b.kind === 'pass' && canPongAfterPass) {
      btnParts.push(`<button class="btn-act" title="先弃胡并立即碰此张（注意：弃胡后本圈触发过水胡锁，下巡摸牌解锁）" onclick="passWinThenAct(${passBtn.index}, 'pong')">碰<small style="font-size:10px;opacity:.85;display:block;line-height:1;margin-top:2px">弃胡改碰</small></button>`);
      if (canKongAfterPass) {
        btnParts.push(`<button class="btn-act" title="先弃胡并立即明杠此张（注意：弃胡后本圈触发过水胡锁，下巡摸牌解锁）" onclick="passWinThenAct(${passBtn.index}, 'kong')">杠<small style="font-size:10px;opacity:.85;display:block;line-height:1;margin-top:2px">弃胡改杠</small></button>`);
      }
    }
    const k = ['win', 'self_win', 'rob_kong_win'].includes(b.kind) ? 'win' : b.kind === 'pass' ? 'pass' : '';
    let btnHtml = esc(b.label);
    let titleAttr = (b.kind === 'pass' && canPongAfterPass) ? ' title="先弃胡（下一步可继续选碰或过）"' : '';
    if (isMultiRon && b.kind === 'win') {
      const sub = isReconsider ? `${doneNames}已胡·改跟双响` : `${doneNames}已胡·一炮双响`;
      btnHtml = `双响胡<small style="font-size:10px;opacity:.92;display:block;line-height:1.1;margin-top:2px">${esc(sub)}</small>`;
      titleAttr = ` title="${esc(`${doneNames}已胡此张，点击可一炮双响一起胡牌`)}"`;
    } else if (isMultiRon && b.kind === 'pass') {
      btnHtml = isReconsider ? '坚持过' : '过';
      titleAttr = ` title="${esc(`${doneNames}已胡此张，选择过牌继续贪牌（触发过胡锁且由胡牌者下家摸牌）`)}"`;
    }
    btnParts.push(`<button class="btn-act ${k}"${titleAttr} onclick="pressButton(${b.index})">${btnHtml}</button>`);
  }
  const btns = btnParts.join('');
  const gv = (hasWin && typeof winGreedVerdict === 'function') ? winGreedVerdict() : null;
  const greedBadge = gv
    ? `<div class="greed-pill ${gv.level}" title="${esc(gv.title + '：' + gv.detail)}">${gv.dot} ${esc(gv.short)}</div>`
    : '';

  return `<div class="actions">${greedBadge}${btns}</div>`;
}
function swapTarget() {
  const d = view.swap_direction;
  if (d == null) return "其他玩家";
  const to = ((0 - d) % 4 + 4) % 4;
  return ['自己', '下家', '对家', '上家'][to];
}

function showDiscardPop(e) {
  if (!e.tile || fastForward) return;
  document.querySelectorAll('.discard-pop').forEach(x => x.remove());
  const stage = document.querySelector('.stage');
  if (!stage) return;
  const dur = Math.max(900, Math.min(2600, Math.round(delay * 0.90)));
  const el = document.createElement('div');
  el.className = `discard-pop s-${e.seat}`;
  el.style.setProperty('--pop-dur', dur + 'ms');
  const who = ['自己', '下家', '对家', '上家'][e.seat] || '';
  const cnTile = e.tile.slice(0, -1) + (SUIT_CN[e.tile.slice(-1)] || '');
  el.innerHTML = `<div class="who-lbl">${esc(who)} 打出 ${esc(cnTile)}</div>${tileHtml(e.tile)}`;
  stage.appendChild(el);
  setTimeout(() => el.remove(), dur + 50);
}
function showCallout(e) {
  if (fastForward) return;
  document.querySelectorAll('.callout').forEach(x => x.remove());
  const stage = document.querySelector('.stage');
  if (!stage) return;
  const isPong = e.kind === 'pong';
  const el = document.createElement('div');
  el.className = `callout ${isPong ? 'pong' : 'kong'} s-${e.seat}`;
  const who = ['自己', '下家', '对家', '上家'][e.seat] || '';
  const word = isPong ? '碰!' : (e.text && e.text.includes('暗杠') ? '暗杠!' : (e.text && e.text.includes('补杠') ? '补杠!' : '杠!'));
  const tilePart = e.tile ? tileHtml(e.tile) : '';
  el.innerHTML = `<span class="word">${word}</span><div><div class="sub">${esc(who)}</div></div>${tilePart}`;
  stage.appendChild(el);
  setTimeout(() => el.remove(), 1400);
}

function burst(e) {
  const el = document.createElement('div');
  el.className = 'burst';
  const word = { win: '胡', self_win: '自摸', rob_kong_win: '抢杠胡' }[e.kind];
  el.innerHTML = `${word}<small>${esc(['自己', '下家', '对家', '上家'][e.seat])}</small>`;
  document.querySelector('.stage').appendChild(el);
  setTimeout(() => el.remove(), 1600);
}

function setDelay(ms) {
  delay = Math.max(500, Math.min(4000, Math.round(Number(ms) / 100) * 100));
  try { localStorage.setItem('mj.delay.v3', String(delay)); } catch (e) { }
  const rng = document.getElementById('speedRange');
  const lbl = document.getElementById('speedVal');
  if (rng) rng.value = String(delay);
  if (lbl) lbl.textContent = (delay / 1000).toFixed(1) + 's';
  document.querySelectorAll('#speed button').forEach(x => x.classList.toggle('on', Number(x.dataset.v) === delay));
}

// ---------- 顶栏 ----------
function renderTop() {
  const v = view;
  document.getElementById('topinfo').innerHTML =
    `<span>第 <b>${v.hand_no}</b> 局</span><span>对手 <b>${esc(v.ai_name)}</b></span><span>规则 <b>自摸${v.rules.self_draw_mode === 'add_fan' ? '加番' : '加底'} · ${v.rules.max_fan}番封顶</b></span>` +
    (v.dice ? `<span>骰子 <b>${v.dice.join(' + ')}</b> · 换牌给${esc(swapTarget())}</span>` : '');
  document.getElementById('scoreboard').innerHTML = v.seats.map(s =>
    `<span class="scorechip ${s.seat === 0 ? 'me' : ''}" title="${scoreHidden() ? '打牌期间不公布分数 · 结算后公布' : '累计得分'}">${esc(s.name)} ${scoreHidden() ? '<b class="masked">—</b>' : `<b class="${cls(s.total)}">${signed(s.total)}</b>`}</span>`).join('');
}

// ---------- 结算 ----------
function showResult() {
  const v = view;
  const rows = [0, 1, 2, 3].map(i => {
    const s = v.seats[i];
    const rawHand = s.revealed_hand || s.hand || [];
    const hand = rawHand.slice().sort((a, b) => SUIT_ORDER[a.slice(-1)] * 10 + +a.slice(0, -1) - SUIT_ORDER[b.slice(-1)] * 10 - +b.slice(0, -1));
    if (s.win?.how === '自摸' && hand.includes(s.win.tile)) hand.splice(hand.indexOf(s.win.tile), 1);
    const melds = s.melds.map(m => `<span class="sep"></span>${tileHtml(m.tile, 'mini').repeat(m.kind === 'kong' ? 4 : 3)}`).join('');
    const win = s.win ? `<span class="sep"></span>${s.win.tile ? tileHtml(s.win.tile, 'mini won-tile') : ''}<span style="margin-left:6px;color:#ff8a70">${esc(s.win.how)}</span>` : '';
    const pat = s.settlement_pattern ? `<span class="res-pat">${esc(s.settlement_pattern)}</span>` : '';
    const aiTag = s.ai_tag ? `<small style="color:#ffd36a;margin-left:4px">[${esc(s.ai_tag)}]</small>` : '';
    const tilesHtml = hand.length ? hand.map(c => tileHtml(c, 'mini')).join('') : (i ? '<span class="private-hand">暗手未公开</span>' : '');
    return `<div class="res-row"><div class="nm">${esc(s.name)}${v.dealer === i ? ' <span class="badge-dealer">庄</span>' : ''}${aiTag}<small>${s.void ? '缺' + SUIT_CN[s.void] : ''}</small></div>
  <div class="res-tiles">${tilesHtml}${melds}${win}${pat}</div>
  <div class="delta ${cls(s.score)}">${signed(s.score)}</div><div class="tot">累计 <b class="${cls(s.total)}">${signed(s.total)}</b></div></div>`;
  }).join('');
  const anyWin = v.seats.some(s => s.won);
  document.getElementById('layer').innerHTML = `<div class="overlay"><div class="modal"><h3>${anyWin ? '本局结算' : '流局'}</h3>${rows}
<div class="foot"><button class="btn-act pass" onclick="closeLayer()">看牌桌</button><button class="btn-act pass" style="border-color:#ff7b5c;color:#ffb4a2" onclick="openFeedback()">🚩 反馈本局</button><button class="btn-act" onclick="nextHand()">下一局</button></div></div></div>`;
}
function closeLayer() {
  document.getElementById('layer').innerHTML = view.finished ? `<div class="result-buttons"><button class="btn-act" onclick="showResult()">结算</button> <button class="btn-act" onclick="nextHand()">下一局</button></div>` : '';
}
