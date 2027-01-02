"use strict";

const pct = (n,d=1) => n==null?"—":(n*100).toFixed(d)+"%";
const fixed = (n,d=2) => n==null?"—":n.toFixed(d);
const shanten = n => n==null?"—":n<0?"已成胡":n===0?"听牌":n+" 向听";
const tileIdx = code => code ? ["W","T","B"].indexOf(code[1])*9 + (+code[0]-1) : -1;
function knownVoidTilesFor(seat) {
  const s = view.seats[seat];
  if (!s || s.won || !s.void || !s.known_tiles?.length) return [];
  return s.known_tiles.filter(t => t.endsWith(s.void));
}
const title = (name,hint="") => `<h3>${name}<small>${hint}</small></h3>`;
const hint = text => `<p class="hint">${text}</p>`;
function grid(head, rows,cls="") {
  const tr=(row,tag)=>`<tr>${row.map(x=>`<${tag}>${x}</${tag}>`).join("")}</tr>`;
  return `<table class="${cls}"><thead>${tr(head,"th")}</thead><tbody>${rows.map(r=>tr(r,"td")).join("")}</tbody></table>`;
}
const metrics = rows=>`<div class="metrics">${rows.map(([k,v])=>`<div>${k}<strong>${v}</strong></div>`).join("")}</div>`;
let wallMode = "nn";
function renderAnalysis() {
  const t=ctx.inference_trace;
  const source=view.automatic?"行牌中":ctx.strategy?strategyNames[ctx.strategy.source]:"简化版";
  const nn=nnAdvisor();
  const nnTag=nn?`${nn.gen_tag || "Gen3"}${nn.unified_beliefs?" 全能":" 双核"} · `:"";
  $("source").textContent=`${nnTag}${source} · ${({fast:"快速", standard:"标准",deep:"深入"})[t.budget]}推断 ${t.depth} 层`;
  $("step").innerHTML=replay?`回看 · 实选 ${label(view.actual_action)}`:
    `第 ${view.hand_no} 局 · 第 ${view.step} 步 ${ctx.decision_importance.critical?'<b>关键决策</b>':""}`;
  document.querySelectorAll("[data-tab]").forEach(b=>{
    b.classList.toggle("active",b.dataset.tab===tab);
    b.setAttribute("aria-pressed",b.dataset.tab===tab);
  });
  const content=({advice:advicePanel, opponents:opponentsPanel, wall:wallPanel, trace:tracePanel})[tab]();
  $("analysis").innerHTML=content;
  updateChoice();
  $("analysis").scrollTop=0;
}
function safetyPill(c, withPrefix=false) {
  const s = safetyForCandidate(c);
  if (!s) return "";
  const extra = typeof s.nnProb === "number" ? ` · NN ${pct(s.nnProb,1)} / 规则 ${pct(s.ruleProb,1)}` : "";
  const bigTxt = typeof s.nnBigDealin === "number" && s.nnBigDealin >= 0.01 ? ` · 大炮(≥2番) ${pct(s.nnBigDealin,1)}` : "";
  const pongTxt = typeof s.nnPongTrap === "number" && s.nnPongTrap >= 0.03 ? ` · 喂碰进听 ${pct(s.nnPongTrap,1)}` : "";
  const tip = `风险度 ${s.score}/100（0 最安全 · 100 最危险 · ${s.label} · ${s.source} ${pct(s.prob, 1)}${extra}${bigTxt}${pongTxt}）`;
  return `<span class="safe-pill" style="--safe-bg:${s.colors.softBg};--safe-bd:${s.colors.softBorder};--safe-fg:${s.colors.text};--safe-dot:${s.colors.solid}" title="${esc(tip)}"><i></i>${withPrefix?"风险 ":""}${s.score}</span>`;
}
function safetyMeter(c) {
  const s = safetyForCandidate(c);
  if (!s) return "";
  const sub = typeof s.nnProb === "number" && s.source !== "尾局精确" && s.source !== "全员未听"
    ? `${s.source} ${pct(s.nnProb,1)} · 规则参考 ${pct(s.ruleProb,1)}`
    : `${s.source} ${pct(s.prob,1)}`;
  return `<div class="safe-meter">
    <div class="safe-meter-head"><span>点炮风险 <small>${esc(sub)}</small></span><strong style="color:${s.colors.text}">${s.score} / 100 · ${s.label}</strong></div>
    <div class="safe-track"><span class="safe-knob" style="left:${s.score}%;background:${s.colors.solid}"></span></div>
  </div>`;
}
function choiceDetail() {
  const c=chosenCandidate()||topPick();
  if (!c || c.action.kind!=="discard") return "";
  const useful=c.extensions.useful_tiles;
  const unreadySeats=ctx.endgame_enumeration?.proven_unready_seats || [];
  const risks=ctx.opponent_wait.map((w,i)=>{
    const isUnready=unreadySeats.includes(w.player_id);
    const hasVoid=knownVoidTilesFor(w.player_id).length>0;
    return names[w.player_id]+" "+(isUnready?"0%（未听）":hasVoid?"0%（握缺门）":pct(c.defense.opponent_probabilities[i]));
  }).join("　");
  const e=ctx.endgame_enumeration;
  const idx=tileIdx(c.action.tile);
  let exactCostNote="";
  if (e?.status==="complete" && idx>=0 && Array.isArray(e.expected_dealin_cost)) {
    const totalProb=e.weighted_dealin_prob?.[idx] ?? 0;
    const totalCost=e.expected_dealin_cost[idx] ?? 0;
    const bySeatProb=e.dealin_by_seat || {};
    const bySeatCost=e.expected_dealin_cost_by_seat || {};
    const seatParts=view.seats.slice(1).filter(s=>!s.won).map(s=>{
      const k=String(s.seat);
      if (unreadySeats.includes(s.seat)) return `${names[s.seat]} 0%（未听）`;
      const sp=bySeatProb[k]?.[idx] ?? 0;
      const sc=bySeatCost[k]?.[idx] ?? 0;
      return sc>0.005 ? `${names[s.seat]} ${pct(sp,1)} / ${fixed(sc,2)}分` : `${names[s.seat]} ${pct(sp,1)}`;
    }).join("　");
    exactCostNote=`<div class="exact-cost ${totalCost>0.005?"warn":"safe"}"><b>尾局精确炮损</b>　合计 ${pct(totalProb,1)}${totalCost>0.005?` · 期望失 <b>${fixed(totalCost,2)}</b> 分`:" · 0 分"}${seatParts?`<br><small>${seatParts}</small>`:""}</div>`;
  }
  const trap=(ctx.endgame_enumeration?.pong_traps || []).filter(t=>t.tile===c.action.tile);
  const nn=nnAdvisor();
  const gTag=esc(nn?.gen_tag || "Gen4");
  const nnPong=(idx>=0 && Array.isArray(nn?.pong_trap_prob)) ? nn.pong_trap_prob[idx] : null;
  const nnBig=(idx>=0 && Array.isArray(nn?.big_dealin_prob)) ? nn.big_dealin_prob[idx] : null;
  const trapNote=trap.length
    ? `<div class="pong-warn">⚠ 喂碰进听：打出 ${tileName(c.action.tile)} 有 ${trap.map(t=>`${names[t.seat]} ${pct(t.prob,0)}${t.post_waits?.length?"（碰后听 "+t.post_waits.map(tileName).join("、")+"）":""}`).join("；")} 概率让未听牌对手碰牌直接进听。</div>`
    : (typeof nnPong==="number" && nnPong>=0.12
      ? `<div class="pong-warn">⚠ 喂碰预警：${gTag} 读牌网估打出 ${tileName(c.action.tile)} 有 <b>${pct(nnPong,1)}</b> 概率喂未听对手碰牌直接进听。</div>`
      : "");
  const bigNote=(e?.status!=="complete" && typeof nnBig==="number" && nnBig>=0.035)
    ? `<div class="exact-cost warn"><b>💥 大炮警戒（≥2番）</b>　${gTag} 读牌网估点大牌概率 <b>${pct(nnBig,1)}</b></div>`
    : "";
  const nnP=nn?.action_probs?.[String(c.action_id)];
  const nnBadge=typeof nnP==="number"?` · <span class="nn-prob-tag ${nnP>=0.25?"hi":""}">冠军偏好 ${pct(nnP,1)}</span>`:"";
  return `<div class="detail"><b>${label(c.action)} 后</b>　${shanten(c.hand_shape.post_shanten)} · 进张 ${c.hand_shape.useful_live_count} 张${nnBadge}
    ${safetyMeter(c)}<p>${useful?.length?list(useful):"暂无有效进张"}</p><small>各家点炮(规)　${risks||"—"}</small>${exactCostNote}${bigNote}${trapNote}${scoreDetail(c)}</div>`;
}
function compareSelection() {
  const alt=chosenCandidate() || byId(view.actual_action?.action_id);
  const best=topPick();
  if (!best || !alt || alt===best) return "";
  const name=label(alt.action);
  if (best.action.kind!==alt.action.kind || !["discard","swap_three","declare_void"].includes(best.action.kind))
    return `<div class="compare">${replay?"实选":"已选"} ${name}，建议 ${label(best.action)}。</div>`;
  let difference;
  if (ctx.strategy && ctx.opening.length) {
    const a=openingOf(alt.action_id), b=openingOf(best.action_id);
    difference=`开局总代价 ${signed(+(a.total_cost-b.total_cost).toFixed(4))}`;
  } else if (ctx.opening.length) {
    const a=ctx.opening.find(x=>x.action_id===alt.action_id),b=ctx.opening[0];
    difference=`保留牌型向听 ${signed(a.retained_shanten-b.retained_shanten)}，进张种类 ${signed(a.useful_kinds-b.useful_kinds)}`;
  } else {
    const delta=(alt.defense.multi_ron_probability-best.defense.multi_ron_probability)*100;
    difference=`向听 ${signed(alt.hand_shape.post_shanten-best.hand_shape.post_shanten)}，进张 ${signed(alt.hand_shape.useful_live_count-best.hand_shape.useful_live_count)} 张，点炮 ${signed(+delta.toFixed(2))} 个百分点`;
    if (scoreOf(alt.action_id)) difference+=`，战术基线分 ${signed(+(scoreOf(alt.action_id).ev_score-scoreOf(best.action_id).ev_score).toFixed(4))}`;
  }
  return `<div class="compare"><b>${replay?"实选":"已选"} ${name}</b><br>与建议相比，${difference}。</div>`;
}

// Surface limitations next to the relevant decision. No scores are changed here.
function reviewChecks() {
  const issues=[];
  const c=topPick(),h=ctx.own_hand_structure;
  if (view.finished) return issues;
  if (c?.action.kind==="discard" && c.hand_shape.useful_live_count===0)
    issues.push(["wait","建议打出后没有未见进张，请核对是否已绝张。"]);
  if (c?.action.kind==="discard" && h.void_tile_count && !c.action.tile.endsWith(h.void_suit))
    issues.push(["bad_action",`建议打出后还剩 ${h.void_tile_count} 张定缺牌，需要清缺后才能胡。`]);
  if (ctx.strategy?.disagreement)
    issues.push(["bad_action",`战术基线建议${label(byId(ctx.strategy.legacy_action_id).action)}，新策略改为${label(c.action)}，请核对取舍。`]);
  if (!ctx.strategy && candidates.some(x=>["win","self_win","rob_kong_win","pong","kong"].includes(x.action.kind)))
    issues.push(["missing_feature","碰、杠、胡与其他选择还未统一比较收益。"]);
  if (view.seats.slice(1).some(s=>s.melds.some(m=>!m.tiles.length)))
    issues.push(["missing_feature","旧快照缺少已宣告的杠牌牌面，余牌估计可能有误。"]);
  if (!ctx.strategy && view.phase==="swap_three")
    issues.push(["missing_feature","开局排序只比较保留的手牌，未模拟换入牌和送牌风险。"]);
  if (view.phase==="play" && candidates.some(x=>x.score.expected_score==null))
    issues.push(["missing_feature","候选动作没有精确的结算收益估计。"]);
  return issues;
}
function checkList() {
  const issues=reviewChecks();
  if (!issues.length) return "";
  return title("待核对项","点选可直接标记")+issues.map(([tag,text],i)=>
    `<button class="check" data-check="${i}">${text}${icon("flag")}</button>`).join("");
}
function actionPreview(c) {
  const a=c.action;
  const body=a.tiles?tiles(a.tiles):a.tile?tile(a.tile):label(a);
  const top=c===topPick();
  const id=c.action_id;
  const enabled=!replay && ["declare_void","discard","swap_three"].includes(a.kind);
  return `<button class="option ${top?"preferred":""}" ${enabled?`data-preview="${id}"`:"disabled"} aria-label="${label(a)}">${body}${top?"<b>荐</b>":""}</button>`;
}
function actionTable() {
  if (ctx.strategy?.opening_scores.length) return openingTable();
  if (ctx.opening.length) {
    const swap=view.phase==="swap_three";
    const rows=ctx.opening.map(row=>[actionPreview(byId(row.action_id)),shanten(row.retained_shanten),row.same_suit_left+" 张",row.useful_kinds+" 种"]);
    const head=[swap?"换出":"定缺","保留牌型",swap?"同门余牌":"缺门张数","进张"];
    return title("候选对比",swap && !replay?"点牌面预选":"按开局规则排序")+
      grid(head,rows.slice(0,4))+(rows.length>4?`<details><summary>其余 ${rows.length-4} 种选择</summary>${grid(head,rows.slice(4))}</details>`:"");
  }
  const rankedRaw=ctx.recommended_action_ids.filter(id=>byId(id)?.action.kind==="discard");
  const tp=topPick();
  const ranked=(tp?.action.kind==="discard" && !rankedRaw.includes(tp.action_id))
    ? [tp.action_id, ...rankedRaw]
    : (tp?.action.kind==="discard" && rankedRaw[0]!==tp.action_id)
      ? [tp.action_id, ...rankedRaw.filter(id=>id!==tp.action_id)]
      : rankedRaw;
  const discards=candidates.filter(c=>c.action.kind==="discard");
  if (!discards.length) return "";
  const first=ranked.map(byId);
  const scored=ctx.strategy?.discards.length>0;
  const order=scored?ctx.strategy.discards.map(r=>byId(r.action_id)):discards;
  const others=order.filter(c=>!ranked.includes(c.action_id));
  const fast=scored||ctx.big_hand_assist.reasons.includes("fast_win_draw_risk");
  const e=ctx.endgame_enumeration;
  const hasExact=e?.status==="complete" && Array.isArray(e.expected_dealin_cost) && Array.isArray(e.weighted_dealin_prob);
  const nn=nnAdvisor();
  const hasNN=Boolean(nn && nn.action_probs && Object.keys(nn.action_probs).length);
  const nnCell=c=>{
    const p=nn?.action_probs?.[String(c.action_id)];
    if (typeof p!=="number") return "—";
    return `<span class="nn-prob-tag ${p>=0.25?"hi":""}">${pct(p,0)}</span>`;
  };
  const dealinCell=c=>{
    if (!hasExact) {
      const s=safetyForCandidate(c);
      return pct(s?s.prob:c.defense.multi_ron_probability,1);
    }
    const idx=tileIdx(c.action.tile);
    const p=e.weighted_dealin_prob[idx] ?? 0;
    const cost=e.expected_dealin_cost[idx] ?? 0;
    if (p<=0 && cost<=0.005) return '<span class="exact-zero">0%</span>';
    return pct(p,1)+(cost>0.005?`<span class="cost-tag">${fixed(cost,1)}分</span>`:"");
  };
  const row=c=>[actionPreview(c),shanten(c.hand_shape.post_shanten),c.hand_shape.useful_live_count+" 张",
    ...(hasNN?[nnCell(c)]:fast?[pct(c.future.wall_draw_probability)]:[]),safetyPill(c),dealinCell(c),
    ...(scored?[fixed(scoreOf(c.action_id).ev_score)]:[])];
  const head=["打出","牌型","进张",...(hasNN?["冠军"]:fast?["摸进率"]:[]),"风险度",hasExact?"精确点炮":"点炮",...(scored?["战术分"]:[])];
  return title("弃牌对比",replay?"出牌前估算":"点牌面查看进张")+
    (first.length?grid(head,first.map(row),"scores"):"")+`<div id="choiceDetail">${choiceDetail()}</div>`+
    (others.length?`<details><summary>${ranked.length?"其余":"全部"} ${others.length} 种弃牌 · ${scored?"按战术分顺序":"按牌序"}</summary>${grid(head,others.map(row),"scores")}</details>`:"");
}
function adviceHero() {
  const pick=topPick();
  const a=pick?.action;
  const swap=view.phase==="swap_three";
  const special=candidates.filter(c=>!["discard","declare_void","swap_three"].includes(c.action.kind));
  const nn=nnAdvisor();
  const nnPick=nnTopPick();
  const rulePick=ruleTopPick();
  const nnPrimary=usingNNPrimary();
  const gTag=esc(nn?.gen_tag || "Gen3");
  const modeSwitch=nnPick
    ? `<div class="advice-switch" role="group" aria-label="主推荐引擎">
        <button type="button" data-advice-mode="nn" class="${nnPrimary?"on":""}">${gTag} 冠军${nnPrimary?" ✓":""}</button>
        <button type="button" data-advice-mode="rule" class="${!nnPrimary?"on":""}">规则底座${!nnPrimary?" ✓":""}</button>
      </div>`
    : "";
  let heading,body,reason,select=false,crossNote="";
  if (nnPrimary && a) {
    const discard=a.kind==="discard";
    const nnTopProb=nn?.top_actions?.[0]?.prob;
    const valTxt=typeof nn?.value_pts==="number"?` · 局面期望 ${signed(nn.value_pts.toFixed(2))} 分`:"";
    heading=`${gTag} 冠军 · ${swap?"建议换出":a.kind==="declare_void"?"建议定缺":discard?"建议打出":"建议操作"}`;
    body=swap?tiles(a.tiles):discard?tile(a.tile)+tileName(a.tile):label(a);
    const probTxt=typeof nnTopProb==="number"?`冠军首选置信度 ${pct(nnTopProb,1)}${valTxt}。`:"";
    if (discard) {
      const sInfo=safetyForCandidate(pick);
      const riskTxt=sInfo?`${sInfo.source}点炮 ${pct(sInfo.prob,1)}` : `点炮风险 ${pct(pick.defense.multi_ron_probability,2)}`;
      const deadTxt=pick.hand_shape.post_shanten===0 && pick.hand_shape.useful_live_count===0?"（绝张死听，需靠后续换听）":"";
      reason=`${probTxt}打出后 ${shanten(pick.hand_shape.post_shanten)}${deadTxt}，未见进张 ${pick.hand_shape.useful_live_count} 张，${riskTxt}。`;
    } else if (ctx.strategy) {
      reason=`${probTxt}${strategyReason(pick)}`;
    } else {
      reason=probTxt||"由神经网络冠军综合全桌信息直接推荐。";
    }
    select=swap||discard;
    const arb=nn?.endgame_arbiter;
    const arbNote=arb && byId(arb.from_action_id)
      ? `<div class="hero-cross ok">🛡️ 尾局精确穷举仲裁：原神经直觉选 <b>${label(byId(arb.from_action_id).action)}</b>，经全合法世界精确验证改为更优安全解 <b>${label(pick.action)}</b></div>`
      : "";
    if (rulePick && rulePick.action_id!==pick.action_id) {
      crossNote=arbNote+`<div class="hero-cross diff">⚡ 与规则底座分歧：规则首选 <b>${label(rulePick.action)}</b>（可点右上角切换对照）</div>`;
    } else if (rulePick) {
      crossNote=arbNote+`<div class="hero-cross ok">✓ 双核共识：${gTag} 冠军与规则底座一致首选 <b>${label(pick.action)}</b></div>`;
    }
  } else if (ctx.strategy && a) {
    const discard=a.kind==="discard";
    heading=swap?"建议换出":a.kind==="declare_void"?"建议定缺":discard?"建议打出":"建议操作";
    body=swap?tiles(a.tiles):discard?tile(a.tile)+tileName(a.tile):label(a);
    reason=strategyReason(pick);
    select=swap||discard;
    if (nnPick && nnPick.action_id!==pick.action_id) {
      crossNote=`<div class="hero-cross diff">⚡ ${gTag} 冠军首选 <b>${label(nnPick.action)}</b>（${pct(nn?.top_actions?.[0]?.prob,1)}），点右上角可切回冠军优先</div>`;
    }
  } else if (ctx.opening.length) {
    const alt=ctx.opening[0];
    heading=swap?"建议换出":"建议定缺";
    body=swap?tiles(a.tiles):"缺"+suits[a.suit];
    reason=swap?`换出后余 ${alt.same_suit_left} 张${suits[a.tiles[0][1]]}，保留牌型 ${shanten(alt.retained_shanten)}。尚未计入换回的三张。`:
      `排除 ${alt.same_suit_left} 张${suits[a.suit]}后，余牌 ${shanten(alt.retained_shanten)}，有 ${alt.useful_kinds} 种进张。`;
    select=swap;
  } else if (a) {
    heading=special.length?"若选择打牌":"建议打出";
    body=tile(a.tile)+tileName(a.tile);
    select=true;
    const b=ctx.big_hand_assist;
    const route=b.recommended_mode==="defense"?"优先防守":`${modes[b.recommended_mode]}，${routes[b.recommended_route]}`;
    const h=ctx.own_hand_structure;
    const clear=b.reasons.includes("clear_void_first");
    const priority=clear?`优先清缺。手里还有 ${h.void_tile_count} 张${suits[h.void_suit]}，${h.void_tile_count===1?"打出即可清完":"清完才能胡牌"}。`:route+"。";
    reason=`${priority}打出后 ${shanten(pick.hand_shape.post_shanten)}，未见进张 ${pick.hand_shape.useful_live_count} 张，估计点炮风险 ${pct(pick.defense.multi_ron_probability,2)}。`;
  } else {
    heading="待你判断";
    body=special.map(c=>label(c.action)).join(" / ");
    reason="底座目前只列出响应后果，尚未给出优先顺序。";
  }
  const previewBtn=select&&!replay?`<button class="btn" data-preview="${pick.action_id}">选中建议</button>`:"";
  const all=ctx.big_hand_assist.routes;
  const fast=all.find(x=>x.route==="ordinary_fast_win");
  const big=all.filter(x=>x!==fast).sort((x,y)=>y.score_value-x.score_value)[0];
  const routeLink=fast&&big?`<button class="routeLink" data-routes>完成估计　${routes[big.route]} ${pct(big.completion_probability)}　快胡 ${pct(fast.completion_probability)}<span>详情 ↓</span></button>`:"";
  const consequences=special.map(c=>{
    const ext=c.extensions;
    const note=ext.terminal?"胡牌后离场":ext.pass_hu_lock?"过胡将受限":ext.requires_replacement_draw?"杠后补摸一张":c.action.kind==="pong"?"亮出一组，随后出牌":"放弃本次响应";
    return `<div class="line"><b>${label(c.action)}</b>${note}</div>`;
  }).join("");
  const heroSafe=a?.kind==="discard"?safetyPill(pick,true):"";
  return `<div class="hero ${nnPrimary?"nn-primary":""}"><div class="hero-top"><b>${heading}</b>${modeSwitch}</div><div class="line"><strong>${body}</strong>${heroSafe}${previewBtn}</div><p>${reason}</p>${crossNote}
    ${consequences?`<div class="extra">${consequences}</div>`:""}${routeLink}</div>
    <div id="comparison">${compareSelection()}</div>
    ${reviewChecks().slice(0,1).map(([tag,text])=>tag==="missing_feature"?"":`<button class="check" data-check="0">${text}${icon("flag")}</button>`).join("")}`;
}
function routePanel() {
  const b=ctx.big_hand_assist;
  const sorted=[...b.routes].sort((x,y)=>y.score_value-x.score_value);
  const modeNote=b.single_way?" · 单行道":"";
  return '<div id="routeTable">'+title("做牌路线",modes[b.recommended_mode]+modeNote+" · 置信度 "+pct(b.confidence,0))+
    grid(["路线","倾向","完成","估番","期望分","评分"],sorted.map(r=>[
      `<span class="${r.route===b.recommended_route?"green":""}">${routes[r.route]}${r.route===b.recommended_route?" ✓":""}</span>`,
      pct(r.probability),pct(r.completion_probability),fixed(r.expected_fan,1),fixed(r.expected_score,2),fixed(r.score_value)
    ]))+hint("各路线可能重叠。期望分已按本局番数、封顶和自摸底分换算，仍是路线估计，不是已结算分。")+'</div>';
}
function remainingPanel() {
  // The location model counts visible tiles. The board also knows which
  // exchanged copies are still held, and the fourth tile of a pending kong.
  const recipient=view.swap_info && view.seats[view.swap_info.given_to];
  const known=recipient?.known_tiles ?? [];
  const inferredBySeat=view.seats.slice(1).filter(s=>s.inferred_tiles?.length);
  const allInferred=inferredBySeat.flatMap(s=>s.inferred_tiles);
  const added=view.pending?.rob?view.pending.tile:null;
  const own=[...view.hand,view.drawn];
  const rivers=view.seats.flatMap(s=>s.river);
  const melds=view.seats.flatMap(s=>s.melds.flatMap(m=>m.tiles));
  const lockByTile=Object.fromEntries((nnAdvisor()?.wall_locks || []).map(x=>[x.tile,x]));
  const cells=ctx.tile_location.map(r=>{
    const count=tiles=>tiles.filter(code=>code===r.tile).length;
    const unseen=r.tile===added?0:r.unresolved_count;
    const heldSwap=Math.min(unseen,count(known));
    const heldInf=Math.min(unseen-heldSwap,count(allInferred));
    const held=heldSwap+heldInf;
    const left=unseen-held;
    const lock=left>0 ? lockByTile[r.tile] : null;
    const tip=[tileName(r.tile)+" · 余 "+left+" 张"];
    const hand=count(own),river=count(rivers),meld=count(melds);
    const shown=4-unseen-hand-river-meld;
    if (hand) tip.push("手牌 "+hand);
    if (river) tip.push("牌河 "+river);
    if (meld) tip.push("碰杠 "+meld);
    if (shown>0) tip.push((r.tile===added?"补杠 ":"胡牌 ")+shown);
    if (heldSwap) tip.push("换出后仍在"+recipient.name+"手中 "+heldSwap+" 张");
    for (const s of inferredBySeat) {
      const n=count(s.inferred_tiles);
      if (n) tip.push("反推已胡"+s.name+"必持 "+n+" 张");
    }
    if (lock) tip.push((lock.level==="exact"?"必在牌墙 100%：":"锁在牌墙 "+pct(lock.wall_prob,0)+"：")+lock.reason);
    const state=left===0?"zero":lock?"wall-lock":left===1?"last":"";
    const lockTag=lock?`<em class="rem-wall-tag" title="${esc(lock.reason)}">墙</em>`:"";
    return `<div class="rem-cell ${state}" data-remaining="${r.tile}" title="${esc(tip.join(" · "))}">
      ${lockTag}${tile(r.tile)}<b>${left===0?(held?"锁绝":"绝"):left}</b></div>`;
  });
  return title("已知余牌","含对手未知手牌 · 悬停看明细")+
    `<div class="rem-grid">${cells.join("")}</div>`;
}
const countText = n=>n.toLocaleString("zh-CN");
function greedBannerHtml() {
  const gv = typeof winGreedVerdict === "function" ? winGreedVerdict() : null;
  if (!gv) return "";
  return `<div class="greed-banner ${gv.level}">
    <div class="greed-head"><span>${gv.dot} <b>${esc(gv.title)}</b></span><strong>冠军 ${(gv.winProb >= gv.passProb ? `胡 ${Math.round(gv.winProb*100)}%` : `过 ${Math.round(gv.passProb*100)}%`)}</strong></div>
    <p>${esc(gv.detail)}</p>
  </div>`;
}
function haidiBanner() {
  if (view.phase!=="play" || view.finished || view.wall!==0) return "";
  return `<div class="haidi-banner"><div><span class="badge-haidi">海底最后一打</span> <b>牌墙已空（0 张）</b></div><p>本步点炮计海底捞月 <b>+1 番翻倍</b>，后续无摸牌进张，仅计保叫 / 查叫与避炮收益。</p></div>`;
}
function wallLockBanner() {
  if (view.phase!=="play" || view.finished) return "";
  const locks=nnAdvisor()?.wall_locks || [];
  if (!locks.length) return "";
  const rows=locks.map(x=>{
    const tag=x.level==="exact"?"100% 必在墙":`${x.dead_isolated?"死孤在墙":"锁墙"} ${pct(x.wall_prob,0)}`;
    const cls=x.level==="exact"?"exact":"near";
    return `<div class="wall-lock-row">
      <span class="wall-lock-tile">${tile(x.tile)}<b>${tileName(x.tile)}</b></span>
      <span class="wall-lock-badge ${cls}">${tag}</span>
      <small>${esc(x.reason)}</small>
    </div>`;
  }).join("");
  return `<div class="wall-lock-banner">
    <div class="wall-lock-head"><b>🔒 牌墙锁定推断</b><small>基于绝边死孤 / 已胡排除 / 定缺约束</small></div>
    ${rows}
  </div>`;
}
function unreadyBanner() {
  const e=ctx.endgame_enumeration;
  const parts=[];
  for (const wb of (ctx.winner_beliefs || [])) {
    if (wb.certain_tiles?.length) {
      const opp=names[wb.player_id];
      parts.push(`<div class="iso-banner"><div><span class="badge-iso">已胡必持反推</span> <b>${opp}</b></div><p>根据公开牌池与胡牌张（${tileName(wb.win_tile)}）反推：${opp}暗手<b>100% 必持 ${list(wb.certain_tiles)}</b>（已在牌桌与已知余牌扣除）。</p></div>`);
    }
  }
  if (!e) return parts.join("");
  const unready=e.proven_unready_seats || [];
  if (unready.length) {
    const who=unready.map(s=>names[s]).join("、");
    const legalTiles=new Set(candidates.filter(c=>c.action.kind==="discard").map(c=>c.action.tile));
    const traps=(e.pong_traps || []).filter(t=>!legalTiles.size || legalTiles.has(t.tile));
    const trapHtml=traps.length
      ? `<div class="pong-warn"><b>⚠ 防喂碰进听</b>　打出 ${traps.map(t=>`${tileName(t.tile)}（${names[t.seat]} ${pct(t.prob,0)}${t.post_waits?.length?" → 听 "+t.post_waits.map(tileName).join("、"):""}）`).join("；")} 会让未听牌对手碰牌直接进听。</div>`
      : "";
    parts.push(`<div class="unready-banner"><div><span class="badge-unready">明确未听牌</span> <b>${who}</b></div><p>剩余牌池守恒已证明 ${who} 当前 0 种听牌组合（点炮风险 0%，可保听查叫）。</p>${trapHtml}</div>`);
  }
  if (e.status==="complete" && e.next_draw_zimo_prob>=0.45 && e.next_draw_seat!=null) {
    const opp=names[e.next_draw_seat];
    parts.push(`<div class="danger-banner"><div><span class="badge-danger">高危自摸预警</span> <b>${opp}</b></div><p>尾局精确枚举：若放过牌墙，${opp} 下巡摸牌自摸概率达 <b>${pct(e.next_draw_zimo_prob,0)}</b>${view.wall===1?"（海底牌）":""}！</p></div>`);
  }
  if (e.status==="complete" && Number(e.worlds)>0) {
    const idxToCode=i=>`${(i%9)+1}${["W","T","B"][Math.floor(i/9)]}`;
    const wallLines=[];
    if (Number(view.wall)>0 && Array.isArray(e.expected_wall_copies)) {
      const sr=Array.isArray(e.suit_ranges)?e.suit_ranges:null;
      const zeroSuits=sr?["万","条","筒"].filter((_,si)=>Array.isArray(sr[si]) && sr[si][1]===0):[];
      const topWall=e.expected_wall_copies
        .map((cnt,i)=>({code:idxToCode(i),cnt:Number(cnt)||0,p:Number(e.weighted_wall_prob?.[i])||0}))
        .filter(x=>x.cnt>0.01)
        .sort((a,b)=>b.cnt-a.cnt)
        .slice(0,5);
      if (topWall.length) {
        const wDesc=Number(view.wall)===1
          ? topWall.map(x=>`<b>${tileName(x.code)} ${pct(x.p,1)}</b>`).join(" · ")
          : topWall.map(x=>`<b>${tileName(x.code)}</b>(${fixed(x.cnt,1)}张/${pct(x.p,0)})`).join(" · ");
        const zNote=zeroSuits.length?`（牌墙 0 张${zeroSuits.join("/")}）`:"";
        wallLines.push(`<div><b>${Number(view.wall)===1?"海底牌精确锁定":"余墙精确分布"}</b>${zNote}：${wDesc}</div>`);
      }
    }
    const oppWaitLines=[];
    for (const s of view.seats.slice(1)) {
      if (s.won) continue;
      if (unready.includes(s.seat)) {
        oppWaitLines.push(`<div><b>${names[s.seat]}</b>：已证 0% 听牌（必无叫）</div>`);
        continue;
      }
      const ds=e.dealin_by_seat?.[String(s.seat)];
      if (Array.isArray(ds)) {
        const topW=ds.map((p,i)=>({code:idxToCode(i),p:Number(p)||0}))
          .filter(x=>x.p>=0.02)
          .sort((a,b)=>b.p-a.p)
          .slice(0,5);
        const zimoP=e.draw_win_prob_by_seat?.[String(s.seat)];
        const zTxt=typeof zimoP==="number"?` · 下摸自摸 ${pct(zimoP,0)}`:"";
        if (topW.length) {
          oppWaitLines.push(`<div><b>${names[s.seat]}</b>：听 ${topW.map(x=>`<b>${tileName(x.code)}</b>(${pct(x.p,0)})`).join(" / ")}${zTxt}</div>`);
        }
      }
    }
    if (wallLines.length || oppWaitLines.length) {
      parts.push(`<div class="iso-banner"><div><span class="badge-iso">🔍 残局精确透视</span> <b>穷举 ${e.worlds} 个合法世界</b></div><div style="margin-top:4px;line-height:1.6;font-size:12.5px">${wallLines.concat(oppWaitLines).join("")}</div></div>`);
    }
  }
  for (const iso of (e.isolated_suits || [])) {
    const opp=names[iso.seat], sName=suits[iso.suit], vWho=(iso.void_seats||[]).map(s=>names[s]).join("、");
    if (iso.pure_suit_status==="impossible_insufficient_tiles") {
      parts.push(`<div class="iso-banner"><div><span class="badge-iso">单门守恒 · 非清一色</span> <b>${opp}（${sName}）</b></div><p>${vWho}均缺${sName}，未见${sName}仅 ${iso.unseen_suit_count} 张 &lt; ${opp}暗牌 ${iso.target_hidden_count} 张，已证${opp}<b>绝非${sName}清一色</b>。</p></div>`);
    } else if (iso.pure_suit_status==="pure_zero_wall_outs") {
      const waits=(iso.pure_suit_waits||[]).map(tileName).join("、");
      parts.push(`<div class="iso-banner"><div><span class="badge-iso">单门守恒</span> <b>${opp}（${sName}）</b></div><p>${vWho}均缺${sName}，未见${sName}恰好 ${iso.unseen_suit_count} 张 = ${opp}暗牌 ${iso.target_hidden_count} 张（${iso.unseen_suit_count} &lt; ${iso.target_hidden_count+1}）：若做${sName}清一色则牌墙 0 张活${sName}（大概率非清一色）；若真为清一色，必听 <b>${waits}</b>（最高 ${iso.pure_suit_max_fan} 番）。</p></div>`);
    } else if (iso.pure_suit_status==="pure_unready") {
      parts.push(`<div class="iso-banner"><div><span class="badge-iso">单门守恒</span> <b>${opp}（${sName}）</b></div><p>${vWho}均缺${sName}，未见 ${iso.unseen_suit_count} 张${sName}对${opp}暗牌 ${iso.target_hidden_count} 张<b>无任何清一色听牌组合</b>（若做清一色必无叫）。</p></div>`);
    }
  }
  const isoKeys=new Set((e.isolated_suits || []).map(x=>x.seat+":"+x.suit));
  for (const sc of (e.pure_suit_scenarios || [])) {
    if (unready.includes(sc.seat)) continue;
    const opp=names[sc.seat], sName=suits[sc.suit], oName=suits[sc.other_suit];
    const basis=`已弃 ${sc.other_suit_discards} 张${oName}${sc.target_suit_melds?`、亮出 ${sc.target_suit_melds} 组${sName}副露`:""}${sc.target_suit_discards===0?`且未打${sName}`:""}`;
    if (sc.pure_suit_status==="pure_unready") {
      const legalTiles=new Set(candidates.filter(c=>c.action.kind==="discard").map(c=>c.action.tile));
      const traps=(sc.pong_traps || []).filter(t=>!legalTiles.size || legalTiles.has(t.tile));
      const trapHtml=traps.length
        ? `<div class="pong-warn"><b>⚠ 若为${sName}清防喂碰</b>　打出 ${traps.map(t=>`${tileName(t.tile)}（${pct(t.prob,0)}${t.post_waits?.length?" → 听 "+t.post_waits.map(tileName).join("、"):""}）`).join("；")} 会喂${opp}碰牌进听。</div>`
        : "";
      parts.push(`<div class="iso-banner"><div><span class="badge-iso">清一色条件推演 · 疑似${sName}清</span> <b>${opp}（置信 ${pct(sc.pure_confidence,0)}）</b></div><p>${opp}${basis}：<b>若为${sName}清一色，当前 0 种听牌组合（必无叫）</b>！</p>${trapHtml}</div>`);
    } else if (sc.pure_suit_status==="impossible_insufficient_tiles" && !isoKeys.has(sc.seat+":"+sc.suit)) {
      parts.push(`<div class="iso-banner"><div><span class="badge-iso">清一色证伪</span> <b>${opp}（${sName}）</b></div><p>${opp}牌河似做${sName}清，但未见${sName}仅 ${sc.unseen_suit_count} 张 &lt; 暗牌 ${sc.target_hidden_count} 张，<b>已证绝非清一色</b>。</p></div>`);
    } else if ((sc.pure_suit_status==="pure_zero_wall_outs" || sc.pure_suit_status==="pure_tenpai") && !isoKeys.has(sc.seat+":"+sc.suit)) {
      const waits=(sc.pure_suit_waits||[]).slice(0,5).map(tileName).join("、");
      parts.push(`<div class="iso-banner"><div><span class="badge-iso">清一色条件推演 · 疑似${sName}清</span> <b>${opp}（置信 ${pct(sc.pure_confidence,0)}）</b></div><p>${opp}${basis}：若为${sName}清一色，可能听 <b>${waits}</b>（最高 ${sc.pure_suit_max_fan} 番）。</p></div>`);
    }
  }
  for (const s of view.seats.slice(1)) {
    if (s.won || unready.includes(s.seat)) continue;
    const rh=opponentRhythm(s.seat);
    if (rh?.suddenTedashi && rh.prevTsumo>=4) {
      parts.push(`<div class="rhythm-banner"><div><span class="badge-rhythm">节奏突变</span> <b>${names[s.seat]}</b></div><p>${names[s.seat]}在连续 <b>${rh.prevTsumo}</b> 巡摸切后突然手切 <b>${list(rh.tailTedashiTiles)}</b>（疑进听或换听，同手过胡锁已重置）。</p></div>`);
    }
  }
  if (view.phase==="play" && !view.finished && view.wall>0 && view.wall<=16 && e?.status!=="complete") {
    const nnLoc=nnAdvisor()?.tile_location;
    const wallCandidates=(ctx.tile_location || []).map((r,idx)=>{
      const dead=(r.evidence || []).includes("dead_isolated_wall_prior");
      const np=Array.isArray(nnLoc)&&nnLoc[idx]?nnLoc[idx].wall:null;
      const wp=typeof np==="number"?(dead?Math.max(np,0.65*np+0.35*r.probabilities.wall):np):r.probabilities.wall;
      return {...r, _wp:wp, _np:np, _dead:dead};
    }).filter(r=>r.unresolved_count>0 && (
        r._wp>=0.50 || (r._dead && r._wp>=0.40)
      ))
      .sort((a,b)=>b._wp-a._wp)
      .slice(0,5);
    if (wallCandidates.length) {
      const chips=wallCandidates.map(r=>{
        const nnTip=typeof r._np==="number"?`（NN ${pct(r._np,1)} / 规则 ${pct(r.probabilities.wall,1)}）`:`（牌墙概率 ${pct(r._wp,1)}）`;
        const tip=r._dead
          ? `${tileName(r.tile)} 仅余 1 张且邻张已绝，无法成对成顺${nnTip}`
          : `${tileName(r.tile)} 余 ${r.unresolved_count} 张${nnTip}`;
        return `<span class="opp-chip ${r._dead?"dead-iso":"known"}" title="${esc(tip)}">${tileName(r.tile)} ${pct(r._wp,0)}${r._dead?" · 死孤":""}</span>`;
      }).join("");
      parts.push(`<div class="iso-banner wall-hint"><div><span class="badge-iso">牌墙高概率牌</span> <b>余墙 ${view.wall} 张</b></div><div class="opp-chip-row">${chips}</div></div>`);
    }
  }
  return parts.join("");
}
function opponentRhythm(seatId) {
  const evs=(snapshot?.public?.events || []).filter(ev=>ev.kind==="discard" && ev.player_id===seatId && ev.tile && ev.mode);
  if (!evs.length) return null;
  const recent=evs.slice(-6);
  let i=evs.length-1;
  const tailTedashiTiles=[];
  while (i>=0 && evs[i].mode==="tedashi") { tailTedashiTiles.unshift(evs[i].tile); i--; }
  let prevTsumo=0;
  if (tailTedashiTiles.length) {
    while (i>=0 && evs[i].mode==="tsumogiri") { prevTsumo++; i--; }
  }
  let tailTsumo=0;
  if (!tailTedashiTiles.length) {
    let j=evs.length-1;
    while (j>=0 && evs[j].mode==="tsumogiri") { tailTsumo++; j--; }
  }
  return {
    recent,
    tailTedashiTiles,
    prevTsumo,
    tailTsumo,
    suddenTedashi: tailTedashiTiles.length>0 && prevTsumo>=3
  };
}
function enumInsightsHtml(e, tenpaiLive) {
  if (!e || e.status!=="complete") return "";
  const chips=[];
  const activePick=chosenCandidate() || topPick();
  const waitCodes=activePick?.action.kind==="discard" && activePick.hand_shape.keeps_ting
    ? (activePick.extensions.useful_tiles || [])
    : (ctx.own_hand_structure?.ting_tiles || []);
  if (view.wall>0 && waitCodes.length && Array.isArray(e.expected_wall_copies)) {
    const sumWall=waitCodes.reduce((acc,code)=>{
      const idx=tileIdx(code);
      return acc+(idx>=0?(e.expected_wall_copies[idx]||0):0);
    },0);
    if (sumWall<=0.001) {
      chips.push(`<span class="enum-chip warn">听口 ${list(waitCodes)} 牌墙 0% · 纯保叫</span>`);
    } else {
      chips.push(`<span class="enum-chip ok">听口牌墙期望 ${fixed(sumWall,2)} 张</span>`);
    }
  }
  if (view.wall>0 && e.next_draw_seat!=null && e.next_draw_zimo_prob<=0.05) {
    const nextSeatRow=tenpaiLive.find(s=>s.seat===e.next_draw_seat);
    const noWallRatio=nextSeatRow && e.worlds>0 ? nextSeatRow.no_wall_outs/e.worlds : 0;
    if (noWallRatio>=0.70) {
      chips.push(`<span class="enum-chip ok">${names[e.next_draw_seat]}下巡自摸 ${pct(e.next_draw_zimo_prob,1)}（${pct(noWallRatio,0)} 牌墙无胡张）</span>`);
    }
  }
  if (view.wall>0 && Array.isArray(e.weighted_wall_prob)) {
    const highWall=e.weighted_wall_prob.map((p,i)=>[ctx.tile_location[i]?.tile,p])
      .filter(([c,p])=>c && p>=0.70)
      .sort((a,b)=>b[1]-a[1])
      .slice(0,4);
    if (highWall.length) {
      chips.push(`<span class="enum-chip info">高概率牌墙：${highWall.map(([c,p])=>`${tileName(c)} ${pct(p,0)}`).join(" · ")}</span>`);
    }
  }
  return chips.length ? `<span class="enum-insights">${chips.join("")}</span>` : "";
}
function enumerationPanel(explain=false) {
  const e=ctx.endgame_enumeration;
  if (!e) return "";
  if (e.status==="unready_detected") {
    const unready=e.proven_unready_seats || [];
    const who=unready.map(s=>names[s]).join("、");
    return `<details class="enumeration" open>
      <summary><span>尾局验证 · <strong>${who}</strong> 明确未听牌</span>
        <span>0 种听牌组合</span>
        <span class="enum-stats"><span>牌池守恒已证未听牌</span></span></summary>
      <div class="enum-body">
        ${grid(["座位","状态","独立听牌数"],e.seats.map(s=>[
          names[s.seat],
          s.won?"已胡":s.readiness==="proven_unready"?'<span class="badge-unready">明确未听牌</span>':"假设已听",
          s.readiness==="proven_unready"?"0":countText(s.independent)
        ]))}
        ${hint("剩余牌池对已证未听牌座位不存在任何合法听牌组合，其余对手手牌组合超出联合枚举预算。")}
      </div></details>`;
  }
  if (e.status!=="complete") {
    const reason=e.status==="no_match"?"假设其余在场对手都已听牌，找不到与当前牌面相符的组合。":
      e.status==="incomplete"?"公开牌张信息不足，无法核对总数。":
      e.reason==="worlds" ? `联合组合超过 ${countText(e.limit)} 种，已停止枚举。` :
      "候选手牌或配对规模超出计算预算，未得出完整总数。";
    return explain?title("尾局枚举")+hint(reason):"";
  }
  const live=e.seats.filter(s=>!s.won);
  const unreadyLive=live.filter(s=>s.readiness==="proven_unready");
  const tenpaiLive=live.filter(s=>s.readiness!=="proven_unready");
  const assumption=unreadyLive.length
    ? (tenpaiLive.length
        ? `${unreadyLive.map(s=>names[s.seat]).join("、")}已证未听 · ${tenpaiLive.map(s=>names[s.seat]).join("、")}假设已听`
        : "在场对手均已证未听牌")
    : (live.length===1?"假设"+names[live[0].seat]+"已听":"假设在场对手均已听");
  const stats=e.seats.map(s=>`<span>${names[s.seat]} <b>${s.readiness==="proven_unready"?"未听":countText(s.compatible)}</b></span>`).join("");
  const range=e.suit_ranges.map(([lo,hi],i)=>Object.values(suits)[i]+" "+(lo===hi?lo:lo+"–"+hi)).join("　");
  const groups=tenpaiLive.map(s=>{
    const note=s.no_wall_outs===e.worlds?`所有组合中，牌墙都没有${names[s.seat]}当前的胡张。`:
      `有 ${countText(s.no_wall_outs)} 种联合组合的牌墙中没有${names[s.seat]}当前的胡张。`;
    return `<details><summary>${names[s.seat]} · ${s.wait_groups} 组听口</summary>
      <div class="wait-groups">${s.waits.map(g=>`<span>${list(g.tiles)} <b>×${countText(g.hands)}</b></span>`).join("")}</div>
      ${hint("× 表示对应的不同暗手数，包含死听。"+(view.wall?note:""))}</details>`;
  }).join("");
  const allocations=e.allocations?.map((a,i)=>`<div class="allocation"><b>组合 ${i+1}</b>
    ${a.hands.map((h,j)=>`<div>${names[e.seats[j].seat]}　${list(h)||"无"}</div>`).join("")}
    <div>牌墙　${list(a.wall)||"已空"}</div></div>`).join("");
  const highWallNote=view.wall && Array.isArray(e.weighted_wall_prob)
    ? e.weighted_wall_prob.map((p,i)=>[ctx.tile_location[i]?.tile,p]).filter(([c,p])=>c && p>=0.70).sort((a,b)=>b[1]-a[1]).slice(0,6)
    : [];
  const insights=enumInsightsHtml(e,tenpaiLive);
  return `<details class="enumeration" ${explain?"open":""}>
    <summary><span>尾局枚举 <strong>${countText(e.worlds)}</strong> 种</span>
      <span>${view.wall?"牌墙 "+countText(e.walls)+" 种":"牌墙已空"}</span>
      <span class="enum-stats"><span>${assumption}</span>${stats}</span>${insights}</summary>
    <div class="enum-body">
      ${grid(["座位","状态","独立手牌","联合后"],e.seats.map(s=>[
        names[s.seat],
        s.won?"已胡":s.readiness==="proven_unready"?'<span class="badge-unready">明确未听牌</span>':"假设已听",
        countText(s.independent),
        countText(s.compatible)
      ]))}
      ${hint("按三家暗手的搭配计数，同牌不分副本，牌墙不计顺序。组合数不代表实战概率。")}
      ${view.wall?hint("牌墙张数　"+range+(e.certain_wall.length?"<br>必在牌墙　"+list(e.certain_wall):"")+(highWallNote.length?"<br>高概率在墙　"+highWallNote.map(([c,p])=>`${tileName(c)} ${pct(p,0)}`).join("　"):"")):""}
      ${groups}
      ${allocations?`<details><summary>全部 ${e.worlds} 种搭配</summary>${hint("只列未亮出的暗手，不含副露和已亮胡牌张。")}${allocations}</details>`:""}
    </div></details>`;
}
function opponentsMonitorPanel() {
  if (view.phase!=="play" || view.finished) return "";
  // Ordered by physical table layout: Left (上家=3) -> Top/Center (对家=2) -> Right (下家=1)
  const seatOrder=[3,2,1];
  const posLabels={3:"左",2:"上",1:"右"};
  const rows=seatOrder.map(seatId=>{
    const s=view.seats[seatId];
    if (!s) return null;
    const tp=typeof tenpaiStatus==="function" ? tenpaiStatus(seatId) : null;
    const fl=pureSuitStatus(seatId);
    const qd=typeof sevenPairsStatus==="function" ? sevenPairsStatus(seatId) : null;
    return { seatId, seat:s, pos:posLabels[seatId], tp, fl, qd };
  }).filter(Boolean);
  if (!rows.length) return "";

  const wall=Number(view.wall ?? 99);
  const unreadyList=rows.filter(r=>r.tp && !r.tp.won && (r.tp.level==="unready_exact" || r.tp.level==="unready"));
  const endgameTip=(wall<=16 && unreadyList.length)
    ? `<div class="tp-endgame-bar"><b>尾局查叫/防喂碰</b>：${unreadyList.map(r=>`${r.tp.name} ${Math.round(r.tp.prob*100)}%`).join("、")} 疑似未听 —— 少打对手未弃生张防喂碰进听；我方听牌无摸胡可换高番安全口查大叫。</div>`
    : "";

  const alerts=[];
  for (const r of rows) {
    if (r.fl && (r.fl.level==="danger" || r.fl.level==="watch")) {
      alerts.push({level:r.fl.level, html:`<span><b>${r.fl.level==="danger"?"⚠ ":""}${r.fl.name}</b> ${r.fl.label} <b>${pct(r.fl.prob,0)}</b></span>`});
    }
    if (r.qd && (r.qd.level==="danger" || r.qd.level==="watch")) {
      const tip=!r.qd.won?"（防生张单钓）":"";
      alerts.push({level:r.qd.level, qidu:true, html:`<span><b>${r.qd.level==="danger"?"⚠ ":""}${r.qd.name}</b> ${r.qd.label} <b>${pct(r.qd.prob,0)}</b>${tip}</span>`});
    }
  }
  const hasDanger=alerts.some(a=>a.level==="danger") || rows.some(r=>r.tp && !r.tp.won && r.tp.level==="danger");
  const hasWatch=alerts.length>0;
  const alertLine=alerts.length
    ? `<div class="flush-alert-bar ${alerts.some(a=>a.level==="danger")?"danger":alerts.every(a=>a.qidu)?"qidu":"watch"}">${alerts.map(a=>a.html).join("　")}</div>`
    : "";

  const cards=rows.map(({seatId,seat,pos,tp,fl,qd})=>{
    const voidTag=seat.void?`<em class="om-void v-${seat.void}">缺${suits[seat.void]}</em>`:"";
    const wonTag=seat.won?'<em class="won-mini">已胡</em>':"";

    // 1) Tenpai metric row
    const tpPct=tp ? Math.round(tp.prob*100) : 0;
    const tpStr=seat.won ? "已胡" : (tp ? `${tpPct}%` : "—");
    const tpLv=seat.won ? "won" : (tp?.level || "low");
    const tpSub=(!seat.won && tp && typeof tp.nnProb==="number" && typeof tp.ruleProb==="number")
      ? `NN ${pct(tp.nnProb,0)} / 规 ${pct(tp.ruleProb,0)}` : (tp?.label || "");
    const tpHtml=`<div class="om-metric tp-${tpLv}" title="${esc(`${names[seatId]} 听牌率 ${tpStr}${tpSub?"（"+tpSub+"）":""}`)}">
      <div class="om-row"><span>听牌</span><b>${tpStr}</b></div>
      <div class="om-bar"><i style="width:${seat.won?0:tpPct}%"></i></div>
      <small>${esc(tp?.label || "—")}</small>
    </div>`;

    // 2) Pure-suit metric row
    const flPct=fl ? Math.round(fl.prob*100) : 0;
    const flPctStr=fl ? ((fl.prob>1e-6 && flPct===0)?"<1%":`${flPct}%`) : "—";
    const flTitle=fl?.suitName ? `${fl.suitName}清` : "清一色";
    let lockNote="";
    if (fl?.won && Array.isArray(fl.expectedSuits)) {
      const topSuits=["万","条","筒"].map((nm,i)=>[nm,fl.expectedSuits[i]||0]).filter(([,n])=>n>=0.5).sort((a,b)=>b[1]-a[1]);
      if (topSuits.length) lockNote=` · 扣${topSuits[0][0]}${topSuits[0][1].toFixed(1)}`;
    }
    const flLv=fl?.level || "normal";
    const flTip=fl?`${names[seatId]} ${flTitle} ${flPctStr}（${fl.label}${!fl.won&&typeof fl.nnProb==="number"?` · NN ${pct(fl.nnProb,1)} / 规 ${pct(fl.ruleProb,1)}`:""}）`:"";
    const flHtml=`<div class="om-metric fl-${flLv}" title="${esc(flTip)}">
      <div class="om-row"><span>${flTitle}</span><b>${flPctStr}</b></div>
      <div class="om-bar"><i style="width:${flPct}%"></i></div>
      <small>${esc((fl?.label || "常规")+lockNote)}</small>
    </div>`;

    // 3) Seven-pairs metric row
    const qPct=qd ? Math.round(qd.prob*100) : 0;
    const qStr=qd ? (qd.hasMelds||qd.impossible ? "0%" : (qd.prob>1e-6 && qPct===0 ? "<1%" : `${qPct}%`)) : "—";
    const qSlot=(qd && !qd.won && !qd.hasMelds && qd.pairSlots!=null) ? `·${qd.pairSlots}槽` : "";
    const qLv=qd ? ((qd.level==="danger"||qd.level==="watch") ? qd.level : "normal") : "normal";
    const qTip=qd?`${names[seatId]} 七对 ${qStr}（${qd.label}${qd.pairSlots!=null?`，非缺门余牌可凑 ${qd.pairSlots} 对槽`:""}）· 警戒≥35% · 高危≥55%`:"";
    const qHtml=`<div class="om-metric qd-${qLv}" title="${esc(qTip)}">
      <div class="om-row"><span>七对${qSlot}</span><b>${qStr}</b></div>
      <div class="om-bar"><i style="width:${!qd||qd.hasMelds||qd.impossible?0:qPct}%"></i></div>
    </div>`;

    const cardDanger=(!seat.won && tpLv==="danger") || flLv==="danger" || qLv==="danger";
    const cardWatch=flLv==="watch" || qLv==="watch";
    const cardUnready=!seat.won && wall<=16 && (tpLv==="unready_exact" || tpLv==="unready");
    const cardCls=[
      "om-card",
      seat.won ? (cardDanger||cardWatch ? "is-won" : "won") : "",
      cardDanger ? "is-danger" : (qLv==="watch"&&flLv!=="watch" ? "is-qidu" : (cardWatch ? "is-watch" : (cardUnready ? "is-unready" : ""))),
    ].filter(Boolean).join(" ");

    return `<div class="${cardCls}">
      <div class="om-head"><b><em class="om-pos">${pos}</em>${names[seatId]}</b><span>${wonTag}${voidTag}</span></div>
      ${tpHtml}${flHtml}${qHtml}
    </div>`;
  }).join("");

  const boxCls=hasDanger?"has-danger":(hasWatch?"has-watch":(unreadyList.length&&wall<=16?"has-unready":""));
  return `<div class="opp-monitor ${boxCls}">
    <div class="flush-monitor-head"><b>各家状态监控</b><small>左·上家 / 中·对家 / 右·下家</small></div>
    ${endgameTip}${alertLine}
    <div class="om-grid">${cards}</div>
  </div>`;
}
function advicePanel() {
  if (view.automatic) {
    const note=view.seats[0].won?"你已胡牌，可以继续看牌或快进到结束。":"轮到你操作时，这里会显示本步建议。";
    return `<div class="hero"><b>${names[view.current]||"牌桌"} · ${phases[view.phase]}</b><p>${note}</p></div>`+
      opponentsMonitorPanel()+wallLockBanner()+remainingPanel()+(view.phase==="play"?pressure()+routePanel():"");
  }
  if (view.finished) return `<div class="hero"><b>本局结算</b><div class="line"><strong>${signed(view.seats[0].score)} 分</strong></div>选择牌局记录中的任一步，可回看当时的手牌和建议。</div>`+
    title("四家得分")+grid(["玩家","牌型 / 胡牌","本局","累计"],view.seats.map(s=>[
      names[s.seat],
      (s.won?s.win.how+" "+tileName(s.win.tile)+(s.settlement_pattern?" · "+s.settlement_pattern:""):(s.settlement_pattern||"未胡")),
      signed(s.score),
      signed(view.totals[s.seat])
    ]));
  const h=ctx.own_hand_structure,s=ctx.strategy_context;
  const shape=title("我的牌型",h.tile_count+" 张暗牌")+metrics([["当前牌型",shanten(h.shanten)],["对子",h.pair_count+" 组"],["刻子",h.triplet_count+" 组"],["万 / 条 / 筒",h.suit_counts.join(" / ")]])+
    (h.ting_tiles.length?hint("听牌　"+list(h.ting_tiles)):"");
  const strategy=title("攻守判断",modes[s.recommended_mode])+metrics([["胡牌估计",pct(s.own_win_probability)],["进攻值",fixed(s.own_attack_value)],["对手威胁",fixed(s.opponent_threat_score)],["局面风险",pct(s.deal_in_risk)]]);
  return adviceHero()+greedBannerHtml()+haidiBanner()+opponentsMonitorPanel()+wallLockBanner()+unreadyBanner()+enumerationPanel()+remainingPanel()+modelPanel()+tacticPanel()+(ctx.opening.length?actionTable()+shape:actionTable()+strategy+shape)+routePanel()+
    (ctx.opening.length?strategy:"");
}
function pressure() {
  return title("定缺势力","仅统计在场玩家")+
    grid(["花色","我持有","未见","定缺","进攻值","防守值"],Object.values(ctx.suit_pressure).map(s=>[
      suits[s.suit],s.own_count,s.remaining_count,view.phase==="play"||view.finished?s.active_void_count:"—",fixed(s.attack_value),fixed(s.defense_value)
    ]));
}
function opponentsPanel() {
  const lookup=(key,id)=>ctx[key].find(r=>r.player_id===id);
  const unreadySeats=ctx.endgame_enumeration?.proven_unready_seats || [];
  const allTraps=ctx.endgame_enumeration?.pong_traps || [];
  const allIso=ctx.endgame_enumeration?.isolated_suits || [];
  const data=view.seats.slice(1).map(s=>{
    const id=s.seat;
    const w=lookup("opponent_wait",id), b=lookup("opponent_hand_type",id), st=lookup("opponent_hand_structure",id), ev=lookup("opponent_discard_evidence",id);
    const isProvenUnready=!s.won && unreadySeats.includes(id);
    const knownTiles=s.known_tiles || [];
    const knownVoidTiles=knownVoidTilesFor(id);
    const holdsKnownVoid=!s.won && knownVoidTiles.length>0;
    const confirmedUnready=isProvenUnready || holdsKnownVoid;
    const flushSt=pureSuitStatus(id);
    const qiduSt=typeof sevenPairsStatus==="function" ? sevenPairsStatus(id) : null;
    const badges=[
      isProvenUnready?'<span class="badge-unready">明确未听牌</span>':"",
      holdsKnownVoid?'<span class="badge-unready">握换出缺门 · 0%听</span>':"",
      flushSt?.level==="danger"?`<span class="badge-danger">⚠ ${flushSt.label} ${pct(flushSt.prob,0)}</span>`:
      flushSt?.level==="watch"?`<span class="badge-rhythm">${flushSt.label} ${pct(flushSt.prob,0)}</span>`:"",
      qiduSt?.level==="danger"?`<span class="badge-qidu danger">⚠ ${qiduSt.label} ${pct(qiduSt.prob,0)}</span>`:
      qiduSt?.level==="watch"?`<span class="badge-qidu">${qiduSt.label} ${pct(qiduSt.prob,0)}</span>`:""
    ].filter(Boolean).join(" ");
    const head=title(names[id]+(s.void?" · 缺"+suits[s.void]:"")+(badges?" "+badges:""),s.won?"已胡":"暗牌 "+s.hidden+" 张");
    if (s.won) {
      const wb=(ctx.winner_beliefs || []).find(r=>r.player_id===id);
      const winDesc=s.win?`已${s.win.how} ${tileName(s.win.tile)}（第 ${s.win.order} 家离场），暗手锁牌不参与后续摸打。`:"已离场。";
      const flushMeter=flushSt
        ? `<div class="opp-flush-row ${flushSt.level}"><span>已胡清一色推演${flushSt.suitName?`（${flushSt.suitName}）`:""}${flushSt.exact?` · ${countText(flushSt.exactCandidates)}种组合`:""}</span><b>${pct(flushSt.prob,0)} · ${flushSt.label}</b><div class="flush-bar"><i style="width:${Math.round(flushSt.prob*100)}%"></i></div></div>`
        : "";
      const certainRow=wb?.certain_tiles?.length
        ? `<div class="opp-chip-row"><span class="opp-chip-label">反推必持</span>${wb.certain_tiles.map(t=>`<span class="opp-chip known">${tileName(t)}</span>`).join("")}</div>`
        : "";
      const highRow=wb?.high_tiles?.length
        ? `<div class="opp-chip-row"><span class="opp-chip-label">高概率持牌</span>${wb.high_tiles.map(x=>`<span class="opp-chip safe">${tileName(x.tile)} ${pct(x.prob,0)}</span>`).join("")}</div>`
        : "";
      const lockRow=flushSt?.expectedSuits
        ? metrics([["扣万(估)",fixed(flushSt.expectedSuits[0],1)+" 张"],["扣条(估)",fixed(flushSt.expectedSuits[1],1)+" 张"],["扣筒(估)",fixed(flushSt.expectedSuits[2],1)+" 张"],["清一色率",pct(flushSt.prob,0)]])
        : "";
      return head+flushMeter+certainRow+highRow+lockRow+hint(winDesc);
    }
    if (!w) return head+hint("已退出本局后续决策。");
    const top=w.tile_probabilities.map((v,i)=>[ctx.tile_location[i].tile,v]).sort((a,b)=>b[1]-a[1]).slice(0,4);
    const retained=Object.values(suits).filter((_,i)=>ev.early_suit_retention[i]===1);
    const known=s.melds.filter(m=>!m.exposed&&m.tiles.length).map(m=>tileName(m.tiles[0])).join("、");
    const passedTiles=[...new Set(ev.passed_since_tedashi || [])];
    const seatTraps=allTraps.filter(t=>t.seat===id);
    const seatIso=allIso.filter(x=>x.seat===id);
    const seatPure=(ctx.endgame_enumeration?.pure_suit_scenarios || []).filter(x=>x.seat===id);
    const knownVoidNote=holdsKnownVoid
      ? `<div class="unready-banner compact"><p>换出给${names[id]}的缺门牌 <b>${list(knownVoidTiles)}</b> 尚未打出，规则上确定未清缺（0% 听牌、0% 点炮）。</p></div>`
      : "";
    const knownChips=knownTiles.length
      ? `<div class="opp-chip-row"><span class="opp-chip-label">已知仍持换牌</span>${knownTiles.map(t=>`<span class="opp-chip known">${tileName(t)}</span>`).join("")}</div>`
      : "";
    const passedChips=passedTiles.length
      ? `<div class="opp-chip-row" title="最近一次手切或鸣牌后放过未胡的牌（含1/9端张过水筋推断）"><span class="opp-chip-label">同手已过水</span>${passedTiles.map(t=>`<span class="opp-chip safe">${tileName(t)}</span>`).join("")}</div>`
      : "";
    const rh=opponentRhythm(id);
    const rhythmAlert=rh?.suddenTedashi
      ? `<div class="rhythm-banner compact"><p>⚡ 连续 <b>${rh.prevTsumo}</b> 巡摸切后突然手切 <b>${list(rh.tailTedashiTiles)}</b>（疑进听/换听，过胡锁已重置）。</p></div>`
      : rh && rh.tailTsumo>=3
      ? `<div class="opp-chip-row"><span class="opp-chip-label">切牌节奏</span><span class="opp-chip safe">近 ${rh.tailTsumo} 巡连续摸切（手牌定型）</span></div>`
      : "";
    const recentStrip=rh?.recent?.length
      ? `<div class="opp-chip-row"><span class="opp-chip-label">近期牌河</span>${rh.recent.map(ev=>`<span class="rhythm-chip ${ev.mode==="tedashi"?"tedashi":"tsumo"}">${ev.mode==="tedashi"?"手":"摸"} ${tileName(ev.tile)}</span>`).join("")}</div>`
      : "";
    const isoNote=seatIso.map(iso=>{
      const sName=suits[iso.suit];
      if (iso.pure_suit_status==="impossible_insufficient_tiles")
        return `<div class="iso-banner compact"><p>单门守恒：未见${sName}仅 ${iso.unseen_suit_count} 张 &lt; 暗牌 ${iso.target_hidden_count} 张，<b>绝非${sName}清一色</b>。</p></div>`;
      if (iso.pure_suit_status==="pure_zero_wall_outs")
        return `<div class="iso-banner compact"><p>单门守恒：未见${sName} ${iso.unseen_suit_count} 张 = 暗牌数，若做清一色则牌墙 0 活张且必听 <b>${(iso.pure_suit_waits||[]).map(tileName).join("、")}</b>（最高 ${iso.pure_suit_max_fan} 番）。</p></div>`;
      if (iso.pure_suit_status==="pure_unready")
        return `<div class="iso-banner compact"><p>单门守恒：未见 ${iso.unseen_suit_count} 张${sName}无法组成清一色听牌（若做清一色必无叫）。</p></div>`;
      return "";
    }).join("")+(!isProvenUnready ? seatPure.map(sc=>{
      const sName=suits[sc.suit];
      if (sc.pure_suit_status==="pure_unready") {
        const traps=(sc.pong_traps || []);
        return `<div class="iso-banner compact"><p>疑似${sName}清条件推演（置信 ${pct(sc.pure_confidence,0)}）：若为${sName}清，当前 <b>0 种听牌组合（无叫）</b>。</p>${
          traps.length ? `<div class="pong-warn">⚠ 防喂碰：打出 ${traps.map(t=>`${tileName(t.tile)}（${pct(t.prob,0)}${t.post_waits?.length?" → 听 "+t.post_waits.map(tileName).join("、"):""}）`).join("、")} 会喂碰进听。</div>` : ""
        }</div>`;
      }
      return "";
    }).join("") : "");
    const unreadyNote=isProvenUnready
      ? `<div class="unready-banner compact"><p>残局牌池守恒证明该家当前 <b>0 种听牌组合</b>，点炮风险 0%（启发式原估 ${pct(w.tenpai_probability)}）。</p>${
          seatTraps.length ? `<div class="pong-warn">⚠ 防喂碰进听：打出 ${seatTraps.map(t=>`${tileName(t.tile)}（${pct(t.prob,0)}${t.post_waits?.length?" → 听 "+t.post_waits.map(tileName).join("、"):""}）`).join("、")} 会让该家碰牌直接进听。</div>` : ""
        }</div>`
      : "";
    const flushMeterHtml=flushSt && !flushSt.won
      ? `<div class="opp-flush-row ${flushSt.level}"><span>清一色指标${flushSt.suitName?`（${flushSt.suitName}）`:""}</span><b>${pct(flushSt.prob,0)} · ${flushSt.label}</b><div class="flush-bar"><i style="width:${Math.round(flushSt.prob*100)}%"></i></div></div>`
      : "";
    const nn=nnAdvisor();
    const nnTenpai=nn?.opp_tenpai?.[String(id)];
    const nnPureRow=nn?.opp_pure_suit?.[String(id)];
    const oppProf=nn?.opponent_profiles?.[String(id)] || null;
    const evTagsHtml=oppProf?.evidence_tags?.length
      ? `<div class="chip-row">${oppProf.evidence_tags.map(t=>`<span class="chip">${esc(t)}</span>`).join("")}</div>`
      : "";
    const gen6ProgHtml=(()=>{
      if (!oppProf || oppProf.won) return "";
      const parts=[];
      if (oppProf.shanten_probs) {
        const sp=oppProf.shanten_probs;
        parts.push(`向听分布：听 ${pct(sp["0"],0)} / 1向 ${pct(sp["1"],0)} / 2向 ${pct(sp["2"],0)} / 3+向 ${pct(sp["3+"],0)}`);
      }
      if (typeof oppProf.expected_fan_if_tenpai==="number") {
        parts.push(`若听预计 ${oppProf.expected_fan_if_tenpai.toFixed(1)} 番`);
      }
      if (oppProf.suspected_waits?.length) {
        parts.push("疑听张：" + oppProf.suspected_waits.map(x=>`${tileName(x.tile)} ${pct(x.prob,0)}`).join(" · "));
      }
      if (oppProf.suspected_hand_tiles?.length) {
        parts.push("疑暗持：" + oppProf.suspected_hand_tiles.map(x=>`${tileName(x.tile)}×${x.exp_copies.toFixed(1)}`).join(" · "));
      }
      return parts.length ? hint("【Gen6 递进读牌】" + parts.join(" ｜ ")) : "";
    })();
    const tenpaiVal=confirmedUnready
      ? "0% · 未听"
      : (typeof nnTenpai==="number"
          ? `${pct(nnTenpai,0)}<small class="sub-metric">规 ${pct(w.tenpai_probability,0)}</small>`
          : pct(w.tenpai_probability));
    return head+knownVoidNote+unreadyNote+rhythmAlert+isoNote+flushMeterHtml+evTagsHtml+gen6ProgHtml+knownChips+passedChips+recentStrip+(known?hint(`已暗杠 ${known}，每种四张均已计入已见。`):"")+metrics([["听牌(NN)",tenpaiVal],["换听",confirmedUnready?"0%":pct(w.changed_wait_probability)],["七对",pct(b.seven_pairs)],["碰碰胡",pct(b.all_triplets)]])+
      grid(["花色","弃出","暗手占比",...(Array.isArray(nnPureRow)?["NN清一色"]:[]),"规则清"],Object.values(suits).map((name,i)=>[name,ev.suit_counts[i],pct(st.suit_distribution[i]),...(Array.isArray(nnPureRow)?[pct(nnPureRow[i],1)]:[]),pct(b.pure_suit[i])]))+
      hint(`手切 ${ev.tedashi_count} 次 · 摸切 ${ev.tsumogiri_count} 次 · 重复打出 ${ev.repeated_tile_count} 次`)+
      (retained.length && ev.discard_count>=4?hint(`前 ${Math.min(6,ev.discard_count)} 次出牌没有打过${retained.join("、")}。`):"")+
      hint(`对子 ${pct(st.pair_probability)}　刻子 ${pct(st.triplet_probability)}　顺子 ${pct(st.sequence_probability)}`)+
      (!confirmedUnready && ev.discard_count?hint("可能听张　"+top.map(([c,v])=>tileName(c)+" "+pct(v)).join("　")):"");
  });
  return hint("按公开弃牌和定缺估算。摸切按摸到后打出同种牌识别，无法区分同牌的不同副本。")+pressure()+data.join("");
}
function wallPanel() {
  const e=ctx.endgame_analysis;
  const nn=nnAdvisor();
  const hasNNLoc=Array.isArray(nn?.tile_location) && nn.tile_location.length===27;
  const mode=hasNNLoc?wallMode:"rule";
  const known=view.seats.some(s=>s.known_tiles?.length)?"这里的「未见」包含换出后仍在对手手中的已知牌，「当前建议」已扣除这些牌。":"";
  const switcher=hasNNLoc
    ? `<div class="wall-switch" role="group" aria-label="余牌预测模型">
        <button type="button" data-wall-mode="nn" class="${mode==="nn"?"on":""}">Oracle 读牌网 ✓</button>
        <button type="button" data-wall-mode="blend" class="${mode==="blend"?"on":""}">双模融合</button>
        <button type="button" data-wall-mode="rule" class="${mode==="rule"?"on":""}">规则底座</button>
      </div>`
    : "";
  const lockByTile=Object.fromEntries((nn?.wall_locks || []).map(x=>[x.tile,x]));
  return title("牌张去向",hasNNLoc?"盲测 Brier -23%":"共 27 种")+switcher+hint(known+"每张未见牌落在牌墙或另外三家的概率。悬停牌墙数字可对比 NN 与规则原值。")+
    grid(["牌","未见","牌墙","下家","对家","上家","点炮"],ctx.tile_location.map((r,idx)=>{
      const rp=r.probabilities;
      const np=hasNNLoc?nn.tile_location[idx]:null;
      const pick=k=>mode==="nn"&&np?np[k]:mode==="blend"&&np?(0.65*np[k]+0.35*rp[k]):rp[k];
      const dead=r.unresolved_count>0 && (r.evidence || []).includes("dead_isolated_wall_prior");
      const lock=r.unresolved_count>0 ? lockByTile[r.tile] : null;
      const tip=np&&r.unresolved_count?` title="${esc(`NN 墙 ${pct(np.wall,1)} · 规则墙 ${pct(rp.wall,1)}${lock?" · "+lock.reason:""}`)}"`:"";
      const lockBadge=lock?`<em class="wall-lock-tag" title="${esc(lock.reason)}">${lock.level==="exact"?"必在墙":"锁墙"}</em>`:"";
      const wallCell=r.unresolved_count?(`<span${tip}>${pct(pick("wall"),0)}</span>`+(lockBadge||(dead?'<em class="dead-tag" title="余1张且邻张已绝，无法成对成顺">死孤</em>':""))):"—";
      const nnRisk=Array.isArray(nn?.dealin_prob)?nn.dealin_prob[idx]:null;
      const riskVal=mode!=="rule"&&typeof nnRisk==="number"?nnRisk:e.risk_by_tile_named[r.tile];
      return [tile(r.tile),r.unresolved_count,wallCell,...["next","across","previous"].map(k=>r.unresolved_count?pct(pick(k),0):"—"),pct(riskVal,1)];
    }),"wallGrid")+pressure();
}
function tracePanel() {
  const t=ctx.inference_trace,e=ctx.endgame_analysis,imp=ctx.decision_importance;
  const reasons={forced_action:"仅一个选项",changes_shanten:"向听变化",risk_reward_gap:"风险差距",strategy_mode_pressure:"攻守侧重",endgame_pressure:"尾局压力",multiple_legal_actions:"多项选择"};
  const received=view.swap_info;
  return enumerationPanel(true)+checkList()+title("输入与推断",ctx.contract_version)+
    metrics([["推断深度",t.depth+" 层"],["样本数",t.sample_count],["置信度",pct(t.confidence)],["重要性",fixed(imp.score)]])+
    hint("判断依据　"+imp.reasons.map(k=>reasons[k]||k).join("、"))+
    hint(`已录入 ${snapshot.public.events.length} 个公开动作。${received?`已记录本人换入和换出（换给${names[received.given_to]}的 ${list(received.given)} 已纳入持牌与听口约束）。`:"尚无换牌结果。"}`)+
    title("建议来源与排序")+
    (ctx.strategy?strategyTrace():hint("当前建议由 decision_core 启发式规则生成。旧辅助器的综合评分和 v7 PPO 均未参与出牌排序。对手模型只负责另外三家的动作。")+
    (ctx.big_hand_assist.reasons.includes("clear_void_first")?hint("先清定缺花色。本次只推荐缺门牌，其他合法选择仍可展开比较。"):"")+
    hint(ctx.opening.length?"依次比较保留牌型向听数、该花色余张数、进张种类数。相同时按动作编号排序。":
      ctx.big_hand_assist.reasons.includes("fast_win_draw_risk")?
      "快胡先比较向听数。同向听时按「摸进率 − 2 × 点炮风险」从高到低排序，平分时优先进张多的牌。摸进率是有效牌在估计牌墙中的占比。":
      "弃牌先比较向听、点炮风险和路线偏好组成的代价，再比较未见进张数。响应动作单列。"))+
    hint("听牌、定缺势力、七对与牌河/换牌邻张风险均已完成离线强桌实证校准；残局支持精确组合枚举与番数加权炮损。速度、风险惩罚和评分为不同的模型指标。")+
    title("路线分解")+grid(["路线","速度","风险惩罚","期望分","评分"],ctx.big_hand_assist.routes.map(r=>[routes[r.route],fixed(r.speed_value,3),fixed(r.risk_penalty,3),fixed(r.expected_score,3),fixed(r.score_value,3)]))+
    title("尾局分析")+metrics([["估计听牌",fixed(e.likely_tenpai_opponents,1)+" 家"],["听张风险峰值",pct(e.max_wait_tile_risk)],["尾张压力",pct(e.last_tile_pressure)],["深入推断",e.deep_analysis_required?"需要":"未触发"]])+
    (snapshot.metadata.inference_steps.length?grid(["传播深度","最大位置变化","最大听张变化"],snapshot.metadata.inference_steps.map(x=>[x.depth,pct(x.max_location_delta,2),pct(x.max_wait_delta,2)])):"")+
    hint("推断方法　"+esc(t.method))+
    `<details><summary>查看完整公开快照</summary>${hint("对手手牌候选仅为模型假设。")}<pre>${esc(JSON.stringify(snapshot,null,2))}</pre></details>`;
}
$("tabs").onclick=e=>{
  const btn=e.target.closest("[data-tab]");
  if (btn) {tab=btn.dataset.tab;renderAnalysis();}
};
$("analysis").onclick=e=>{
  const am=e.target.closest("[data-advice-mode]");
  if (am) {
    adviceMode=am.dataset.adviceMode;
    try { localStorage.setItem("mj.advice_mode.v1", adviceMode); } catch {}
    renderAnalysis();
    return;
  }
  const wm=e.target.closest("[data-wall-mode]");
  if (wm) { wallMode=wm.dataset.wallMode; renderAnalysis(); return; }
  if (e.target.closest("[data-routes]")) return $("routeTable").scrollIntoView({block:"nearest"});
  const check=e.target.closest("[data-check]");
  if (check) return openFeedback(reviewChecks()[+check.dataset.check]);
  const btn=e.target.closest("[data-preview]") || e.target.closest("tr")?.querySelector("[data-preview]");
  if (btn) preview(+btn.dataset.preview);
};
const tags={missing_feature:"缺失信息",bad_probability:"概率不合理",bad_action:"动作不合理",bad_route:"攻守与路线",opponent:"对手读牌",wait:"听牌与换听",good_case:"值得保留"};
$("tags").insertAdjacentHTML("beforeend",Object.entries(tags).map(([key,name])=>
  `<label><input type="checkbox" name="tags" value="${key}">${name}</label>`).join(""));
$("mark").onclick=()=>openFeedback();
function openFeedback(issue) {
  const form=$("noteForm");
  form.reset();
  form.dataset.id=view.position_id;
  if (issue) {
    form.querySelector(`input[value="${issue[0]}"]`).checked=true;
    form.elements.note.value=issue[1];
  }
  const picked=chosenCandidate()?.action||view.actual_action;
  if (picked) form.elements.expected_action.value=label(picked);
  $("target").textContent=`第 ${view.hand_no} 局 · 第 ${view.step} 步　${topPick()?"建议 "+label(topPick().action):"无动作排序"}${view.actual_action?"　实选 "+label(view.actual_action):""}`;
  $("feedbackHint").textContent="绑定当前牌面、建议和实际选择";
  $("feedback").showModal();
};
$("noteForm").onsubmit=async e=>{
  e.preventDefault();
  const form=e.currentTarget;
  const data=new FormData(form);
  const btn=form.querySelector("[type=submit]");
  btn.disabled=true;
  try {
    const result=await request("/api/review/feedback",{
      position_id:form.dataset.id,section:tab,status:data.get("status"),tags:data.getAll("tags"),
      expected_action:data.get("expected_action"),note:data.get("note")
    });
    $("feedback").close();
    $("count").textContent=result.count;
    notify(`已标记第 ${view.hand_no} 局第 ${view.step} 步`);
  } catch(err) {
    $("feedbackHint").textContent=err.message;
  } finally { btn.disabled=false; }
};
