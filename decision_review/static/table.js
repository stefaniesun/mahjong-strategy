"use strict";

const $ = id => document.getElementById(id);
const suits = {W:"万", T:"条", B:"筒"};
const names = ["我","下家","对家","上家"];
const kinds = {pong:"碰", kong:"杠", self_win:"自摸", self_draw:"自摸", win:"胡", rob_kong:"抢杠胡", rob_kong_win:"抢杠胡", pass:"过", discard:"打"};
const routes = {pure_suit_W:"清一色·万",pure_suit_T:"清一色·条",pure_suit_B:"清一色·筒",all_triplets:"碰碰胡",seven_pairs:"七对",ordinary_fast_win:"平胡快攻",defense_fallback:"优先防守"};
const modes = {attack:"进攻", defense:"防守", balanced:"攻守平衡", pursue_big_hand:"冲大牌", switch_fast_win:"转快胡"};
const phases = {swap_three:"换三张",declare_void:"定缺",play:"行牌",finished:"本局结算"};
const paths = {
  download:"M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
  help:"M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 1 1 5 2c-1 1-2 1-2 3m0 3v.05",
  history:"M3 11a9 9 0 1 1 2 7M3 5v6h6m3-4v5l4 2",
  prev:"m14 6-6 6 6 6",close:"m6 6 12 12M6 18 18 6",
  flag:"M5 21V4q3-2 7 0t7 0v10q-3 2-7 0t-7 0",
  spark:"M10 3q0 9 8 9-8 0-8 9 0-9-8-9 8 0 8-9Zm9-1v6m-3-3h6",
};
function icon(key) {
  return `<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${paths[key]}"/></svg>`;
}
document.querySelectorAll("[data-icon]").forEach(el=>el.insertAdjacentHTML("afterbegin",icon(el.dataset.icon)));
const esc = v => String(v??"").replace(/[&<>"']/g, c=>({"&":"&amp;","<":"&lt;",">":"&gt;","'":"&#39;",'"':"&quot;"}[c]));
const tileName = c => c ? c[0]+suits[c[1]] : "";
const list = codes => codes.map(tileName).join(" ");
const signed = n => (n>0?"+":"")+n;
const tile = code => tileHtml(code, "mini");
const tiles = codes => codes.map(c=>tile(c)).join("");
const tileIdxOf = code => code ? ["W","T","B"].indexOf(code[1])*9 + (+code[0]-1) : -1;
const PURE_SUIT_WATCH = 0.45;
const PURE_SUIT_DANGER = 0.65;
const SEVEN_PAIRS_WATCH = 0.35;
const SEVEN_PAIRS_DANGER = 0.55;
const TENPAI_WATCH = 0.45;
const TENPAI_DANGER = 0.72;
const TENPAI_ENDGAME_UNREADY = 0.35;
const nnAdvisor = () => ctx?.neural_advisor?.available ? ctx.neural_advisor : null;
function tenpaiStatus(seatId) {
  const s = view?.seats?.[seatId];
  if (!s) return null;
  if (s.won) {
    return { seat: seatId, name: names[seatId], won: true, prob: 0, nnProb: null, ruleProb: null, level: "won", label: "已胡", exactUnready: false };
  }
  const e = ctx?.endgame_enumeration;
  const isProvenUnready = Array.isArray(e?.proven_unready_seats) && e.proven_unready_seats.includes(seatId);
  const holdsKnownVoid = Boolean(s.void && (s.known_tiles || []).some(t => t.endsWith(s.void)));
  const w = ctx?.opponent_wait?.find(r => r.player_id === seatId);
  const ruleProb = typeof w?.tenpai_probability === "number" ? Math.max(0, Math.min(1, w.tenpai_probability)) : null;
  const nnRaw = nnAdvisor()?.opp_tenpai?.[String(seatId)];
  const nnProb = typeof nnRaw === "number" ? Math.max(0, Math.min(1, nnRaw)) : null;
  if (isProvenUnready || holdsKnownVoid) {
    return {
      seat: seatId, name: names[seatId], won: false,
      prob: 0, nnProb: 0, ruleProb,
      level: "unready_exact",
      label: holdsKnownVoid ? "握缺·0%听" : "明确未听",
      exactUnready: true,
    };
  }
  const prob = nnProb !== null ? nnProb : (ruleProb ?? 0);
  const wall = Number(view?.wall ?? 99);
  let level = "low";
  let label = "低听";
  if (prob >= TENPAI_DANGER) {
    level = "danger";
    label = "高危已听";
  } else if (prob >= TENPAI_WATCH) {
    level = "watch";
    label = "疑听牌";
  } else if (wall <= 18 && prob < TENPAI_ENDGAME_UNREADY) {
    level = "unready";
    label = "疑未听·防喂碰";
  }
  return {
    seat: seatId, name: names[seatId], won: false,
    prob, nnProb, ruleProb,
    level, label, exactUnready: false,
  };
}
function winGreedVerdict() {
  if (!Array.isArray(candidates) || !view || view.finished) return null;
  const winCand = candidates.find(c => c.action.kind === "win");
  const passCand = candidates.find(c => c.action.kind === "pass");
  if (!winCand || !passCand) return null;
  const nn = nnAdvisor();
  const rawW = nn?.action_probs?.[String(winCand.action_id)];
  const rawP = nn?.action_probs?.[String(passCand.action_id)];
  const tactic = ctx?.strategy?.tactics?.find(t => t.action_id === winCand.action_id || t.action_id === passCand.action_id);
  const fan = tactic?.fan;
  const payPts = tactic?.score_per_payer;
  const fromSeat = view.pending?.seat;
  const fromName = fromSeat != null ? names[fromSeat] : "对手";
  const wall = Number(view.wall) || 0;
  const activeOpps = (view.seats || []).slice(1).filter(s => !s.won).length;

  let winProb = null, passProb = null;
  if (typeof rawW === "number" && typeof rawP === "number" && (rawW + rawP) > 1e-6) {
    winProb = rawW / (rawW + rawP);
    passProb = rawP / (rawW + rawP);
  } else {
    const recWin = ctx?.recommended_action_ids?.[0] === winCand.action_id;
    winProb = recWin ? 0.85 : 0.35;
    passProb = 1 - winProb;
  }

  const valPts = typeof nn?.value_pts === "number" ? nn.value_pts : null;
  const winPct = Math.round(winProb * 100);
  const passPct = Math.round(passProb * 100);
  const winnersDone = Array.isArray(view.pending?.winners_done) ? view.pending.winners_done : [];
  const isMultiRon = winnersDone.length > 0;
  const isReconsider = Boolean(view.pending?.reconsider);
  const tileTxt = view.pending?.tile ? tileName(view.pending.tile) : "该牌";
  const doneNames = winnersDone.map(s => names[s]).join("、");
  let nextDrawerNote = "";
  if (isMultiRon) {
    const lastW = winnersDone[winnersDone.length - 1];
    let nxt = (lastW + 1) % 4;
    for (let k = 0; k < 4; k++) {
      if (!view.seats?.[nxt]?.won) break;
      nxt = (nxt + 1) % 4;
    }
    nextDrawerNote = nxt === 0
      ? "过牌后仍由你下巡摸牌解锁，"
      : `若继续过牌，下巡摸牌将跳至${names[nxt]}（失去紧邻摸牌权且扛过胡锁），`;
  }
  const lockWarn = isMultiRon
    ? `${doneNames}已胡${tileTxt}！${nextDrawerNote}`
    : (fromSeat !== 3 ? `${fromName}供牌过掉需扛过胡锁 · ` : "");
  const ptsNote = payPts != null ? `+${payPts} 分` : "点炮分";

  if (isMultiRon) {
    const tagPrefix = isReconsider ? `⚡ ${doneNames}已胡${tileTxt}（见胡可跟）` : `⚡ 一炮双响窗口（${doneNames}已胡${tileTxt}）`;
    if (passProb >= 0.50) {
      return {
        level: "go",
        dot: "🟢",
        short: `${doneNames}已胡 · 冠军 ${passPct}% 仍贪`,
        title: `${tagPrefix} · 冠军建议仍可继续贪`,
        detail: `${nextDrawerNote}在场尚余 ${activeOpps} 家对手、余墙 ${wall} 张，冠军在明知${doneNames}已胡后仍估期望 ${valPts != null ? signed(valPts.toFixed(2)) + " 分" : "高于直胡"} vs 跟胡 ${ptsNote}。`,
        winProb, passProb, valPts, payPts, fan, isMultiRon: true, isReconsider,
      };
    }
    return {
      level: winProb >= 0.85 ? "must_win" : "stop",
      dot: winProb >= 0.85 ? "🔴" : "🟠",
      short: `${doneNames}已胡 · 冠军 ${winPct}% 跟胡`,
      title: `${tagPrefix} · 建议顺水一炮双响`,
      detail: `${nextDrawerNote}场上仅剩 ${activeOpps} 家可付自摸钱（余墙 ${wall} 张），冠军 ${winPct}% 建议直接跟胡收下 ${ptsNote} 落袋为安！`,
      winProb, passProb, valPts, payPts, fan, isMultiRon: true, isReconsider,
    };
  }

  if (passProb >= 0.50) {
    const unlockNote = fromSeat === 3 ? "上家供牌过完即摸自动解锁，" : "";
    return {
      level: "go",
      dot: "🟢",
      short: `可搏自摸 · 冠军 ${passPct}% 过`,
      title: "贪牌窗口开启 · 可搏自摸 / 换好叫",
      detail: `${unlockNote}余墙 ${wall} 张（${activeOpps} 家在场），冠军估算局面期望 ${valPts != null ? signed(valPts.toFixed(2)) + " 分" : "高于直胡"} vs 直胡 ${ptsNote}，可贪一手但下巡若墙深警报亮起须及时收手。`,
      winProb, passProb, valPts, payPts, fan,
    };
  }
  if (winProb < 0.72) {
    return {
      level: "caution",
      dot: "🟡",
      short: `临界莫贪 · 冠军 ${winPct}% 胡`,
      title: "贪牌临界区 · 建议见好就收",
      detail: `${lockWarn}余墙 ${wall} 张，自摸收益与踏空风险已近临界，冠军 ${winPct}% 倾向直接收下 ${ptsNote} 落袋为安。`,
      winProb, passProb, valPts, payPts, fan,
    };
  }
  if (winProb < 0.90) {
    return {
      level: "stop",
      dot: "🟠",
      short: `止盈收手 · 冠军 ${winPct}% 胡`,
      title: "贪牌窗口已关 · 立即止盈收手",
      detail: `${lockWarn}余墙仅 ${wall} 张且对手听牌威胁上升，继续贪自摸期望已明显低于直胡 ${ptsNote}，切勿留恋！`,
      winProb, passProb, valPts, payPts, fan,
    };
  }
  return {
    level: "must_win",
    dot: "🔴",
    short: `严禁再贪 · 冠军 ${winPct}% 必胡`,
    title: "高危止盈红线 · 严禁再贪（必胡！）",
    detail: `${lockWarn}余墙仅剩 ${wall} 张！此刻弃胡极易被对手抢先自摸大牌反杀，必须立刻胡牌收下 ${ptsNote} 并压制点炮方！`,
    winProb, passProb, valPts, payPts, fan,
  };
}
function riskHue(riskScore) {
  const s = 100 - Math.max(0, Math.min(100, Number(riskScore) || 0));
  return s <= 50 ? Math.round((s / 50) * 42) : Math.round(42 + ((s - 50) / 50) * 98);
}
function riskColors(riskScore) {
  const h = riskHue(riskScore);
  const s = Math.max(0, Math.min(100, Number(riskScore) || 0));
  const solidL = s >= 35 && s <= 65 ? 36 : 38;
  return {
    hue: h,
    solid: `hsl(${h}, 78%, ${solidL}%)`,
    softBg: `hsla(${h}, 82%, 46%, 0.14)`,
    softBorder: `hsla(${h}, 74%, 38%, 0.42)`,
    text: `hsl(${h}, 78%, 28%)`,
  };
}
function riskLabel(riskScore) {
  if (riskScore <= 10) return "极安全";
  if (riskScore <= 25) return "较安全";
  if (riskScore <= 45) return "留意";
  if (riskScore <= 65) return "偏危";
  if (riskScore <= 85) return "高危";
  return "极危";
}
function safetyForCandidate(c) {
  if (!c || c.action.kind !== "discard") return null;
  const code = c.action.tile;
  const idx = tileIdxOf(code);
  const e = ctx?.endgame_enumeration;
  const stratRow = ctx?.strategy?.discards?.find(r => r.action_id === c.action_id);
  const v2Prob = stratRow?.dealin_prob;
  const baseRule = c.defense?.multi_ron_probability ?? 0;
  const ruleProb = typeof v2Prob === "number" ? Math.max(baseRule, v2Prob) : baseRule;
  const nn = nnAdvisor();
  const nnProb = (Array.isArray(nn?.dealin_prob) && idx >= 0 && typeof nn.dealin_prob[idx] === "number")
    ? Math.max(0, Math.min(1, nn.dealin_prob[idx]))
    : null;
  const nnPongTrap = (Array.isArray(nn?.pong_trap_prob) && idx >= 0 && typeof nn.pong_trap_prob[idx] === "number")
    ? Math.max(0, Math.min(1, nn.pong_trap_prob[idx]))
    : null;
  const nnBigDealin = (Array.isArray(nn?.big_dealin_prob) && idx >= 0 && typeof nn.big_dealin_prob[idx] === "number")
    ? Math.max(0, Math.min(1, nn.big_dealin_prob[idx]))
    : null;
  let prob = ruleProb;
  let source = "综合风险";
  if (e?.status === "complete" && idx >= 0 && Array.isArray(e.weighted_dealin_prob)) {
    prob = e.weighted_dealin_prob[idx] ?? 0;
    const pongTrap = Array.isArray(e.pong_into_tenpai_prob) ? (e.pong_into_tenpai_prob[idx] ?? 0) : 0;
    if (pongTrap >= 0.35) prob = Math.max(prob, pongTrap * 0.35);
    source = "尾局精确";
  } else {
    const activeOpps = (view?.seats || []).slice(1).filter(s => !s.won);
    const unreadySet = new Set(e?.proven_unready_seats || []);
    const allKnownSafe = activeOpps.length > 0 && activeOpps.every(s =>
      unreadySet.has(s.seat) || (s.void && (s.known_tiles || []).some(t => t.endsWith(s.void)))
    );
    if (allKnownSafe) {
      prob = 0;
      source = "全员未听";
    } else if (Array.isArray(nn?.exact_safe_tiles) && nn.exact_safe_tiles.includes(code)) {
      prob = 0;
      source = "绝对安全";
    } else if (nnProb !== null) {
      prob = nnProb;
      source = `${nn?.gen_tag || "Gen4"} 读牌网`;
    }
  }
  prob = Math.max(0, Math.min(1, Number(prob) || 0));
  const score = prob <= 0.002 ? 0 : Math.max(0, Math.min(100, Math.round(100 * (1 - Math.pow(1 - prob, 3.6)))));
  return { score, prob, nnProb, nnPongTrap, nnBigDealin, ruleProb, label: riskLabel(score), source, colors: riskColors(score) };
}
function safetyByTileMap() {
  const map = {};
  if (!Array.isArray(candidates)) return map;
  for (const c of candidates) {
    if (c.action.kind === "discard") map[c.action.tile] = safetyForCandidate(c);
  }
  return map;
}
function pureSuitStatus(seatId) {
  const s = view?.seats?.[seatId];
  if (!s) return null;
  const codes = ["W", "T", "B"];
  if (s.won) {
    const wb = ctx?.winner_beliefs?.find(r => r.player_id === seatId);
    if (!wb || !Array.isArray(wb.pure_suit)) {
      return { seat: seatId, name: names[seatId], won: true, suit: null, suitName: "", prob: 0, gap: 0, level: "won", label: "已胡", impossible: false, expectedSuits: null, exact: false };
    }
    const ranked = wb.pure_suit.map((p, i) => ({
      suit: codes[i],
      suitName: suits[codes[i]],
      prob: Math.max(0, Math.min(1, Number(p) || 0)),
    })).sort((a, b) => b.prob - a.prob);
    const top = ranked[0];
    const second = ranked[1]?.prob ?? 0;
    const gap = top.prob - second;
    const exact = wb.status === "complete";
    const zeroPure = exact && top.prob <= 1e-6;
    let level = "won";
    let label = zeroPure ? "已胡·非清" : "已胡·常规";
    if (top.prob >= PURE_SUIT_DANGER && (gap >= 0.15 || top.prob >= 0.70)) {
      level = "danger";
      label = `已胡·高危${top.suitName}清`;
    } else if (top.prob >= PURE_SUIT_WATCH && gap >= 0.12) {
      level = "watch";
      label = `已胡·疑似${top.suitName}清`;
    }
    return {
      seat: seatId, name: names[seatId], won: true,
      suit: top.prob > 0 ? top.suit : (wb.win_tile ? wb.win_tile.slice(-1) : null),
      suitName: top.prob > 0 ? top.suitName : (wb.win_tile ? suits[wb.win_tile.slice(-1)] : ""),
      prob: top.prob, secondProb: second, gap,
      level, label, impossible: zeroPure,
      expectedSuits: wb.expected_suit_counts || null,
      exact,
      exactCandidates: wb.exact_candidates ?? null,
    };
  }
  const b = ctx?.opponent_hand_type?.find(r => r.player_id === seatId);
  if (!b || !Array.isArray(b.pure_suit)) {
    return { seat: seatId, name: names[seatId], won: false, suit: null, suitName: "", prob: 0, gap: 0, level: "normal", label: "常规", impossible: false, expectedSuits: null, exact: false };
  }
  const e = ctx?.endgame_enumeration;
  const knownSuits = new Set((s.known_tiles || []).map(t => t.slice(-1)).filter(Boolean));
  const impossibleSuits = new Set([
    ...((e?.isolated_suits || []).filter(x => x.seat === seatId && x.pure_suit_status === "impossible_insufficient_tiles").map(x => x.suit)),
    ...((e?.pure_suit_scenarios || []).filter(x => x.seat === seatId && x.pure_suit_status === "impossible_insufficient_tiles").map(x => x.suit)),
    ...codes.filter(c => [...knownSuits].some(ks => ks !== c)),
  ]);
  const unreadyPureSuits = new Set([
    ...((e?.isolated_suits || []).filter(x => x.seat === seatId && x.pure_suit_status === "pure_unready").map(x => x.suit)),
    ...((e?.pure_suit_scenarios || []).filter(x => x.seat === seatId && x.pure_suit_status === "pure_unready").map(x => x.suit)),
  ]);
  const ranked = b.pure_suit.map((p, i) => {
    const imp = impossibleSuits.has(codes[i]);
    const rp = imp ? 0 : Math.max(0, Math.min(1, Number(p) || 0));
    const nnRow = nnAdvisor()?.opp_pure_suit?.[String(seatId)];
    const np = (!imp && Array.isArray(nnRow) && typeof nnRow[i] === "number")
      ? Math.max(0, Math.min(1, nnRow[i]))
      : null;
    let fused = rp;
    if (!imp && np !== null) {
      if (np >= 0.45) fused = Math.max(rp, np);
      else if (np <= 0.05) fused = 0.35 * rp + 0.65 * np;
      else fused = 0.45 * rp + 0.55 * np;
    }
    return {
      suit: codes[i],
      suitName: suits[codes[i]],
      prob: fused,
      nnProb: np,
      ruleProb: rp,
      impossible: imp,
      pureUnready: unreadyPureSuits.has(codes[i]),
    };
  }).sort((a, b) => b.prob - a.prob);
  const top = ranked[0];
  const second = ranked[1]?.prob ?? 0;
  const gap = top.prob - second;
  let level = "normal";
  let label = "常规";
  if (top.pureUnready) {
    if (top.prob >= 0.30) {
      level = "watch";
      label = `疑似${top.suitName}清(无叫)`;
    }
  } else if (top.prob >= PURE_SUIT_DANGER && (gap >= 0.15 || top.prob >= 0.70 || (top.nnProb ?? 0) >= 0.60)) {
    level = "danger";
    label = `高危${top.suitName}清`;
  } else if (top.prob >= PURE_SUIT_WATCH && (gap >= 0.12 || (top.nnProb ?? 0) >= 0.38)) {
    level = "watch";
    label = `疑似${top.suitName}清`;
  } else if (impossibleSuits.size > 0 && top.prob < 0.20) {
    level = "safe";
    label = "已证非清";
  }
  return {
    seat: seatId, name: names[seatId], won: false,
    suit: top.suit, suitName: top.suitName, prob: top.prob,
    nnProb: top.nnProb, ruleProb: top.ruleProb,
    secondProb: second, gap,
    level, label, impossible: impossibleSuits.size > 0,
    expectedSuits: null, exact: false,
  };
}
function sevenPairsStatus(seatId) {
  const s = view?.seats?.[seatId];
  if (!s) return null;
  const hasMelds = Array.isArray(s.melds) && s.melds.length > 0;
  const nnSp = nnAdvisor()?.opp_seven_pairs?.[String(seatId)] || null;
  if (s.won) {
    const wb = ctx?.winner_beliefs?.find(r => r.player_id === seatId);
    const p = hasMelds ? 0 : Math.max(0, Math.min(1, Number(nnSp?.prob ?? wb?.seven_pairs ?? 0) || 0));
    const exact = Boolean(nnSp?.exact || wb?.status === "complete");
    let level = "won", label = hasMelds ? "有副露" : (exact && p <= 1e-6 ? "非七对" : "常规");
    if (!hasMelds && p >= SEVEN_PAIRS_DANGER) { level = "danger"; label = "已胡·高危七对"; }
    else if (!hasMelds && p >= SEVEN_PAIRS_WATCH) { level = "watch"; label = "已胡·疑七对"; }
    return { seat: seatId, name: names[seatId], won: true, prob: p, pairSlots: null, impossible: hasMelds || (exact && p <= 1e-6), deadWaitOnly: false, hasMelds, level, label, exact };
  }
  if (hasMelds) {
    return { seat: seatId, name: names[seatId], won: false, prob: 0, pairSlots: 0, impossible: true, deadWaitOnly: false, hasMelds: true, level: "safe", label: "有副露·0%", exact: true };
  }
  const b = ctx?.opponent_hand_type?.find(r => r.player_id === seatId);
  const ruleP = Math.max(0, Math.min(1, Number(b?.seven_pairs) || 0));
  const prob = nnSp ? Math.max(0, Math.min(1, Number(nnSp.prob) || 0)) : ruleP;
  const pairSlots = typeof nnSp?.pair_slots === "number" ? nnSp.pair_slots : null;
  const impossible = Boolean(nnSp?.impossible);
  const deadWaitOnly = Boolean(nnSp?.dead_wait_only);
  let level = "normal", label = "常规";
  if (impossible) {
    level = "safe";
    label = "池缺·非七对";
  } else if (deadWaitOnly) {
    level = "normal";
    label = "余6对·无活胡";
  } else if (prob >= SEVEN_PAIRS_DANGER) {
    level = "danger";
    label = "高危七对";
  } else if (prob >= SEVEN_PAIRS_WATCH) {
    level = "watch";
    label = "疑似七对";
  }
  return { seat: seatId, name: names[seatId], won: false, prob, pairSlots, impossible, deadWaitOnly, hasMelds: false, level, label, exact: false };
}
function label(a) {
  if (!a) return "—";
  if (a.kind==="swap_three") return "换出 "+list(a.tiles);
  if (a.kind==="declare_void") return "缺"+suits[a.suit];
  const name = ({added:a.tile===view.drawn?"明杠":"补杠",concealed:"暗杠",exposed:"直明杠"})[a.kong_kind] || kinds[a.kind];
  return (name||a.kind)+(a.tile?" "+tileName(a.tile):"");
}

let view, ctx, snapshot, candidates, hand, selected=[], tab="advice", pending=false, replay=false;
let toastTimer;
function notify(text) {
  $("toast").textContent=text; $("toast").hidden=false;
  clearTimeout(toastTimer);
  toastTimer=setTimeout(()=>$("toast").hidden=true,2700);
}
async function request(url, payload) {
  const res=await fetch(url,{cache:"no-store",signal:AbortSignal.timeout(20000),...(payload===undefined ? {} : {
    method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)
  })});
  const data=await res.json();
  if (!res.ok) throw Error(typeof data.detail==="string"?data.detail:"请求未成功，请重新同步");
  return data;
}
let adviceMode = "nn";
try {
  const savedMode = localStorage.getItem("mj.advice_mode.v1");
  if (savedMode === "nn" || savedMode === "rule") adviceMode = savedMode;
} catch {}
const byId = id => candidates.find(c=>c.action_id===id);
const ruleTopPick = () => byId(ctx.recommended_action_ids[0]);
const nnTopPick = () => {
  const id = nnAdvisor()?.recommended_action_id;
  return id != null ? byId(id) : null;
};
const usingNNPrimary = () => adviceMode === "nn" && Boolean(nnTopPick());
const topPick = () => (usingNNPrimary() ? nnTopPick() : ruleTopPick()) || ruleTopPick();
const sameTiles = (a,b) => [...a].sort().join() === [...b].sort().join();
function chosenCandidate() {
  const codes=selected.map(codeAt);
  return candidates.find(({action:a})=>a.kind==="swap_three" ? sameTiles(a.tiles,codes)
    : a.kind==="discard" && codes.length===1 && codes[0]===a.tile);
}

const codeAt = key => key==="drawn"?view.drawn:hand[key];
let paused=false, fastForward=false, delay=1800, lastDiscardSeat=null, timer, resultTimer;
try { delay=Number(localStorage.getItem("mj.delay.v3"))||delay; } catch {}
function decisionForTable() {
  if (replay || view.finished || view.automatic || !candidates.length) return null;
  const options=kind=>candidates.filter(c=>c.action.kind===kind);
  return {
    swap:options("swap_three").length>0,
    void:options("declare_void").map(c=>c.action.suit),
    discard:options("discard").map(c=>c.action.tile),
    buttons:candidates.filter(c=>!["swap_three","declare_void","discard"].includes(c.action.kind)).map(c=>{
      const a=c.action;
      const text=a.kind==="kong"?label(a):kinds[a.kind];
      return {kind:a.kind,index:c.action_id,label:text};
    })
  };
}

// Only the public snapshot feeds the classic floating panels.
function tableHints() {
  if (view.phase!=="play") return null;
  const nn=nnAdvisor();
  const rows=ctx.tile_location.map((r,idx)=>{
    const slots=["next","across","previous"];
    const count=r.unresolved_count;
    const pLoc=(Array.isArray(nn?.tile_location) && nn.tile_location[idx] && count>0)
      ? nn.tile_location[idx]
      : r.probabilities;
    const winner=slots.reduce((s,k,i)=>s+(view.seats[i+1].won?(pLoc[k]??0)*count:0),0);
    const wall=(pLoc.wall??0)*count;
    return {code:r.tile,tile:tileName(r.tile),rank:Number(r.tile[0]),unseen:count,remaining:count,
      wall_expected:wall,winner_expected:winner,active_opp_expected:Math.max(0,count-wall-winner)};
  });
  const waits=(codes,key)=>codes.map(code=>({...rows.find(r=>r.code===code),fan:view.wait_fans?.[key]?.[code]}));
  const own=ctx.own_hand_structure;
  const ordered=[...new Set([...ctx.recommended_action_ids,...candidates.map(c=>c.action_id)])].map(byId);
  const options=ordered.filter(c=>c.action.kind==="discard"&&c.hand_shape.keeps_ting).map(c=>({
    tile:tileName(c.action.tile),shanten_after:0,waits:waits(c.extensions.useful_tiles,c.action.tile)
  }));
  const pong=ctx.strategy?.tactics.find(t=>t.waits_after?.length);
  const suit_inference=Object.keys(suits).map(suit=>{
    const tiles=rows.filter(r=>r.code[1]===suit);
    const sum=key=>tiles.reduce((s,r)=>s+r[key],0);
    const void_seats=view.seats.slice(1).filter(s=>s.void===suit&&!s.won).map(s=>s.name);
    return {suit,label:suits[suit],tiles,is_my_void:view.seats[0].void===suit,void_seats,opp_void_count:void_seats.length,
      wall_expected:sum("wall_expected"),wall_share:sum("wall_expected")/Math.max(1,view.wall),
      winner_expected:sum("winner_expected"),active_opp_expected:sum("active_opp_expected")};
  });
  const opp_waits=ctx.opponent_wait.map(w=>{
    const s=view.seats[w.player_id];
    const ts=tenpaiStatus(w.player_id);
    const tProb=ts?ts.prob:w.tenpai_probability;
    return {seat:s.seat,name:s.name,hidden:s.hidden,n_melds:s.melds.length,tenpai_prob:tProb,
      unready_exact:Boolean(ts?.exactUnready),unready_likely:ts?.level==="unready",
      waits:ts?.exactUnready?[]:w.tile_probabilities.map((prob,i)=>({tile:rows[i].tile,prob})).filter(x=>x.prob>0)
        .sort((a,b)=>b.prob-a.prob).slice(0,4)};
  });
  return {opp_waits,suit_inference,own_info:{
    mode:view.decision?.discard.length?"discard":"wait",shanten:own.shanten,
    waits:waits(own.ting_tiles,"current"),candidates:options
  },pong};
}

function renderHistory() {
  const history=view.history;
  const index=replay?history.findIndex(x=>x.id===view.position_id):history.length;
  $("history").innerHTML='<option value="">当前牌局</option>'+[...history].reverse().map(item=>
    `<option value="${esc(item.id)}" ${item.id===view.position_id?"selected":""}>${item.disagreement?"分歧 · ":""}${item.critical?"★ ":""}第 ${item.step} 步 · ${label(item.action)}</option>`).join("");
  $("prev").disabled=index<=0;
  $("prev").onclick=()=>load("/api/state?position_id="+history[index-1].id);
  $("live").disabled=!replay;
  $("count").textContent=view.review_count;
  $("rules").textContent=`对手为 ${view.ai_name}，自摸${view.rules.self_draw_mode==="add_fan"?"加番":"加底"}，${view.rules.max_fan} 番封顶。`;
  const sw=view.swap_info;
  const opening=sw?`换给${names[sw.given_to]} ${list(sw.given)}，从${names[sw.received_from]}换入 ${list(sw.received)}`:"";
  $("events").innerHTML=(opening?`<p>${opening}</p>`:"")+[...snapshot.public.events].reverse().map(e=>{
    const mode=e.mode==="tsumogiri"?"摸切":e.mode==="tedashi"?"手切":"";
    const action=e.kong_kind==="added"?"加杠 "+tileName(e.tile):label({kind:e.kind,tile:e.tile,kong_kind:e.kong_kind});
    return `<p>${e.sequence+1}　${names[e.player_id]} ${action}　${mode}</p>`;
  }).join("");
}

function apply(data, animate) {
  const prev=view;
  view=data.view; ctx=data.review_context; snapshot=data.decision_snapshot;
  replay=view.position_id!==view.live_id;
  candidates=ctx.candidate_table.candidates;
  hand=view.hand; selected=[];
  if (!prev || prev.hand_no!==view.hand_no) {
    fastForward=false; suitHudSelected=null; tab="advice";
  }
  if (view.finished) tab="advice";
  view.seats=view.seats.map((seat,i)=>({
    ...seat,name:names[i],is_ai:i!==0,total:view.totals[i],
    hidden:Math.max(0,seat.hidden-(seat.known_tiles?.length||0)-(seat.inferred_tiles?.length||0)-(seat.win?.how==="自摸"&&seat.win.tile?1:0)),
    melds:seat.melds.map(m=>({...m,tile:m.tiles[0],concealed:!m.exposed}))
  }));
  view.seats[0].hand=hand;
  view.swap_direction??=snapshot.public.swap_direction?.value;
  view.events??=snapshot.public.events.map(e=>({seat:e.player_id,kind:e.kind,tile:e.tile,
    text:names[e.player_id]+label({kind:e.kind,tile:e.tile,kong_kind:e.kong_kind})}));
  const events=animate && prev?view.events.filter(e=>e.n>prev.step):[];
  const last=[...view.events].reverse().find(e=>["discard","pong","kong"].includes(e.kind));
  lastDiscardSeat=last?.kind==="discard"?last.seat:null;
  freshSeats=new Set(events.filter(e=>e.kind==="discard").map(e=>e.seat));
  view.decision=decisionForTable();
  view.hints=tableHints();
  $("layer").replaceChildren();
  document.querySelectorAll(".burst,.discard-pop,.callout").forEach(el=>el.remove());
  document.body.classList.toggle("reviewing",replay);
  renderHistory(); renderTop(); renderTable(); renderAnalysis(); renderPacing();
  for (const e of events) {
    if (e.kind==="discard") showDiscardPop(e);
    if (e.kind==="kong" || e.kind==="pong") showCallout(e);
    if (e.kind.includes("win") && !fastForward) burst(e);
  }
  if (view.finished) resultTimer=setTimeout(showResult,events.some(e=>e.kind.includes("win"))?1600:450);
  return events;
}

function renderPacing() {
  $("pauseBtn").classList.toggle("paused",paused);
  $("pauseBtn").textContent=paused?"▶ 继续":"⏸ 暂停";
  $("stepBtn").hidden=!paused;
  $("stepBtn").disabled=!view?.automatic || replay || pending;
  $("pauseBtn").disabled=replay || view?.finished;
}

function schedule(events=[]) {
  clearTimeout(timer);
  if (!view?.automatic || replay || paused || pending || document.querySelector("dialog[open]") || !$("error").hidden) return;
  let ms=delay;
  if (events.some(e=>e.kind.includes("win"))) ms+=750;
  else if (events.some(e=>["pong","kong"].includes(e.kind))) ms+=450;
  else if (view.phase!=="play") ms*=.65;
  timer=setTimeout(()=>{ if (!document.querySelector("dialog[open]")) advance(); },fastForward?0:ms);
}
function advance() {
  if (view?.automatic && !replay) load("/api/advance",{position_id:view.position_id});
}
function toggleFast() {
  fastForward=!fastForward;
  if (fastForward) paused=false;
  renderPacing(); renderTable(); schedule();
}
async function load(url="/api/state", payload) {
  if (pending) return false;
  clearTimeout(timer); clearTimeout(resultTimer);
  pending=true; $("error").hidden=true; $("toast").hidden=true;
  $("felt").inert=true; $("navigation").inert=true;
  let events=[];
  try {
    const data=await request(url,payload);
    events=apply(data,Boolean(payload));
    return true;
  } catch (err) {
    $("error").querySelector("span").textContent=err.message;
    $("error").hidden=false;
    if (view?.finished) closeLayer();
    return false;
  } finally {
    pending=false; $("felt").inert=false; $("navigation").inert=false;
    renderPacing(); schedule(events);
  }
}

function act(id) {
  if (pending || replay || !view.decision || !byId(id)) return;
  return load("/api/act",{position_id:view.position_id,action_id:id,paced:true});
}
function declareVoid(suit) { act(candidates.find(c=>c.action.suit===suit)?.action_id); }
function confirmSwap() { if (selected.length===3) act(chosenCandidate()?.action_id); }
function pressButton(id) { act(id); }
async function passWinThenAct(passId,kind) {
  const original=view.pending;
  if (!await act(passId)) return;
  // Earlier responders may still be passing. A single paced step stops at
  // the first visible action, or when our own pending choice becomes legal.
  if (view.automatic && view.pending?.seat===original.seat) {
    if (!await load("/api/advance",{position_id:view.position_id})) return;
  }
  const follow=candidates.find(c=>c.action.kind===kind&&c.action.tile===original.tile);
  if (view.pending?.seat===original.seat && follow) act(follow.action_id);
}
function nextHand() { if (view.finished&&!replay) load("/api/new_hand",{}); }

function preview(id) {
  if (pending || replay || !view.decision) return;
  const a=byId(id)?.action;
  if (!a) return;
  document.querySelector(".aside").classList.remove("open");
  if (a.kind==="declare_void") return declareVoid(a.suit);
  if (!["swap_three","discard"].includes(a.kind)) return;
  selected=[];
  for (const code of a.tiles||[a.tile]) {
    const idx=hand.findIndex((c,i)=>c===code&&!selected.includes(i));
    if (idx>=0) selected.push(idx);
    else if (view.drawn===code) selected.push("drawn");
  }
  updateChoice();
}
function updateChoice() {
  // Retain the hand nodes so the second click can land on the raised tile.
  document.querySelectorAll("#hand [data-i]").forEach(el=>{
    const on=selected.includes(slot(el));
    el.classList.toggle("sel",on); el.setAttribute("aria-pressed",String(on));
  });
  const swap=$("felt").querySelector(".prompt .btn-act");
  if (swap) {swap.disabled=!chosenCandidate();swap.textContent=`换出 (${selected.length}/3)`;}
  updateTenpaiPreview(null);
  if (view.hints) renderSuitHudDock();
  if ($("comparison")) $("comparison").innerHTML=compareSelection();
  document.querySelectorAll("[data-preview]").forEach(el=>{
    el.classList.toggle("focus",Number(el.dataset.preview)===chosenCandidate()?.action_id);
  });
  if ($("choiceDetail")) $("choiceDetail").innerHTML=choiceDetail();
}
const slot = el => el.dataset.i==="drawn"?"drawn":Number(el.dataset.i);
function onTileClick(key,code) {
  const d=view.decision;
  if (pending||replay||!d) return;
  if (d.swap) {
    if (selected.includes(key)) selected=selected.filter(i=>i!==key);
    else {
      selected=selected.filter(i=>codeAt(i)[1]===code[1]);
      if (selected.length<3) selected.push(key);
    }
  } else if (d.discard.includes(code)) {
    if (selected[0]===key) return act(chosenCandidate()?.action_id);
    selected=[key];
  } else return;
  updateChoice();
}
function bindHand() {
  document.querySelectorAll("#hand .tile.can").forEach(el=>{
    const code=el.dataset.c;
    el.setAttribute("role","button"); el.tabIndex=0;
    el.insertAdjacentHTML("beforeend",'<span class="hit-area" aria-hidden="true"></span>');
    el.setAttribute("aria-label",tileName(code));
    el.onclick=()=>onTileClick(slot(el),code);
    el.onkeydown=e=>{
      if (!e.repeat && ["Enter"," "].includes(e.key)) {e.preventDefault();el.click();}
    };
    const hover=on=>{
      document.querySelectorAll("#analysis [data-preview]").forEach(btn=>{
        btn.closest("tr")?.classList.toggle("hl",on && byId(+btn.dataset.preview)?.action.tile===code);
      });
      document.querySelector(`#analysis [data-remaining="${code}"]`)?.classList.toggle("hl",on);
      updateTenpaiPreview(on?code:null);
    };
    el.onmouseenter=()=>hover(true);
    el.onmouseleave=()=>hover(false);
  });
}

$("pauseBtn").onclick=()=>{paused=!paused;renderPacing();schedule();};
$("stepBtn").onclick=advance;
$("speedRange").oninput=e=>{setDelay(e.target.value);schedule();};
document.querySelectorAll("#speed button").forEach(btn=>btn.onclick=()=>{setDelay(btn.dataset.v);schedule();});
setDelay(delay);
$("history").onchange=e=>load("/api/state?position_id="+encodeURIComponent(e.target.value));
$("live").onclick=$("retry").onclick=()=>load();
$("guideBtn").onclick=()=>$("guide").showModal();
$("logBtn").onclick=()=>$("logDialog").showModal();
$("panelBtn").onclick=()=>document.querySelector(".aside").classList.toggle("open");
$("panelClose").onclick=()=>document.querySelector(".aside").classList.remove("open");
document.querySelectorAll("[data-close]").forEach(el=>el.onclick=()=>el.closest("dialog").close());
document.querySelectorAll("dialog").forEach(el=>el.onclose=()=>schedule());
window.addEventListener("DOMContentLoaded",()=>load());
