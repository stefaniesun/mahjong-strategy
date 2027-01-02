"use strict";

const strategyNames = {
  swap_v2:"换三张 v2", void_v3:"定缺 v3", discard_v2:"弃牌 v2", kong:"杠牌判断",
  pong:"碰牌判断", pass:"过牌判断", win_or_pass:"胡过判断", forced:"唯一选择", none:"结算"
};
const scoreOf = id => ctx.strategy?.discards.find(r=>r.action_id===id);
const openingOf = id => ctx.strategy?.opening_scores.find(r=>r.action_id===id);

function nnPanelHtml(current) {
  const nn=nnAdvisor();
  if (!nn || nn.recommended_action_id==null) return "";
  const nnPick=byId(nn.recommended_action_id);
  if (!nnPick) return "";
  const agree=Boolean(current && nnPick.action_id===current.action_id);
  const valTxt=typeof nn.value_pts==="number"?`${nn.value_pts>=0?"+":""}${nn.value_pts.toFixed(2)} 分`:"—";
  const topRows=(nn.top_actions || []).slice(0,3).map((item,idx)=>{
    const cand=byId(item.action_id);
    if (!cand) return "";
    const p=Math.max(0,Math.min(1,Number(item.prob)||0));
    const w=Math.max(2,Math.round(p*100));
    const canClick=!replay && ["declare_void","discard","swap_three"].includes(cand.action.kind);
    const isRule=current && cand.action_id===current.action_id;
    return `<button type="button" class="nn-bar-row ${idx===0?"top":""}" ${canClick?`data-preview="${cand.action_id}"`:"disabled"}>
      <span class="nn-act">${label(cand.action)}${idx===0?'<em class="nn-tag">冠军荐</em>':""}${isRule&&idx>0?'<em class="nn-tag rule">规则荐</em>':""}</span>
      <span class="nn-bar-track"><i style="width:${w}%"></i></span>
      <strong class="nn-pct">${pct(p,1)}</strong>
    </button>`;
  }).join("");
  const gTag=esc(nn.gen_tag || "Gen3");
  const consensus=agree
    ? `<div class="nn-consensus ok">✓ 双核共识：${gTag} 总冠军与规则新策略均首选 <b>${label(nnPick.action)}</b></div>`
    : `<div class="nn-consensus warn">⚡ 冠军分歧：${gTag} 首选 <b>${label(nnPick.action)}</b>（${pct(nn.top_actions?.[0]?.prob,1)}），规则首选 <b>${current?label(current.action):"—"}</b></div>`;
  return `<div class="nn-card ${agree?"agree":"diff"}">
    <div class="nn-head">
      <span><b class="nn-badge">${gTag} AI</b> ${esc(nn.ppo_label || "v7 PPO")}</span>
      <span class="nn-val" title="冠军价值网络评估当前局面期望净得分">局面期望 <b>${valTxt}</b></span>
    </div>
    ${consensus}
    <div class="nn-bars">${topRows}</div>
  </div>`;
}

function modelPanel() {
  const s=ctx.strategy;
  if (!s) return "";
  const current=ruleTopPick(), reference=byId(s.legacy_action_id), simple=byId(s.simple_action_id);
  const nn=nnAdvisor();
  const nnPick=nn?.recommended_action_id!=null?byId(nn.recommended_action_id):null;
  const simplified=simple ? label(simple.action) : "未排序";
  const different=s.disagreement || (simple && simple!==current) || (nnPick && nnPick!==current);
  const cell=(name,text,marked)=>`<div class="${marked?"changed":""}">${name}<strong>${text}</strong></div>`;
  const gTag=esc(nn?.gen_tag || "Gen3");
  const cols=nnPick
    ? `${cell(`${gTag} 冠军`,label(nnPick.action),nnPick!==current)}${cell("规则新策略",label(current.action))}${cell("战术基线",label(reference.action),s.disagreement)}`
    : `${cell("新策略",label(current.action))}${cell("战术基线",label(reference.action),s.disagreement)}${cell("简化版",simplified,simple&&simple!==current)}`;
  const compare=nnPanelHtml(current)+title("同局对照",nnPick&&nnPick!==current?"冠军与规则首选不同":s.disagreement?"新策略调整了首选":different?"简化版选择不同":"双核与基线一致")+
    `<div class="metrics models">${cols}</div>`;
  if (s.disagreement && s.arbitration?.reason==="core_dominance") {
    const delta=(a,b)=>pct(a,2)+" → "+pct(b,2);
    return compare+`<div class="reason">基线前两名评分相差 ${fixed(s.arbitration.gap,4)}，向听相同。新底座估计摸进率 ${delta(reference.future.wall_draw_probability,current.future.wall_draw_probability)}，点炮风险 ${delta(reference.defense.multi_ron_probability,current.defense.multi_ron_probability)}。</div>`;
  }
  if (s.disagreement && (s.arbitration?.reason==="exact_endgame_avoid_pong_tenpai" || s.arbitration?.reason==="pure_suit_avoid_pong_tenpai")) {
    return compare+`<div class="reason">尾局推演发现基线首选 ${label(reference.action)} 会喂未听牌对手碰牌进听（破坏查叫），改打同向听安全张 ${label(current.action)}。</div>`;
  }
  if (s.disagreement && ["exact_endgame_zero_risk","exact_endgame_risk_reduction","exact_endgame_dead_wait_safety","exact_endgame_dominance","isolated_pure_suit_defense"].includes(s.arbitration?.reason)) {
    return compare+`<div class="reason">尾局精确推演调整首选：由 ${label(reference.action)} 改为风险更优的 ${label(current.action)}。</div>`;
  }
  if (s.tactics.length && !s.discards.length)
    return compare+hint(simple?"简化版只给出放弃特殊操作后的弃牌参考。":"简化版未对本次响应做选择。");
  return compare;
}

function tacticPanel() {
  const s=ctx.strategy;
  if (!s?.tactics.length) return "";
  const rows=s.tactics.map(row=>{
    let info="";
    if (row.best_discard) {
      info=grid(["方案","牌型","有效张","评分"],[
        ["过",shanten(row.sh_no),row.live_no,fixed(row.pass_ev,3)],
        ["碰后打 "+esc(row.best_discard),shanten(row.sh_yes),row.live_yes,fixed(row.pong_ev,3)]
      ])+hint("碰后弃牌风险 "+pct(row.discard_risk)+"。综合判断另计碰牌后的出牌次序和手牌灵活性。");
      if (row.endgame_pong) {
        const p=row.endgame_pong;
        const optRows=(p.options||[]).map(o=>[
          "打 "+tileName(o.discard),
          pct(o.imm_dealin_prob,1),
          o.keeps_tenpai?(o.waits?.length?o.waits.map(tileName).join("、"):"听牌"):"未听",
          pct(o.lose_prob,1),
          fixed(o.ev,2)
        ]);
        info+=metrics([
          ["过牌期望",fixed(p.pass_ev,2)],
          ["碰牌期望",fixed(p.pong_ev,2)],
          ["输牌率对比",pct(p.pass_lose_prob,0)+"→"+pct(p.pong_lose_prob,0)],
          ["扣炮保听率",pct(p.pass_hold_safe_prob,0)+"→"+pct(p.pong_hold_safe_prob,0)]
        ])+(optRows.length
          ? `<details ${row.endgame_override?"open":""}><summary>尾局碰牌精确推演（差值 ${p.delta_ev>=0?"+":""}${fixed(p.delta_ev,2)} 分）</summary>${grid(["碰后弃牌","即时点炮","听口","总输牌率","期望分"],optRows,"scores")}</details>`
          : "");
      }
    } else if (row.kind) {
      info=hint(`不杠 ${shanten(row.before)}，杠后补摸前 ${shanten(row.after)}。`);
      if (row.endgame_kong) {
        const k=row.endgame_kong;
        const planRows=(k.draw_plan||[]).map(p=>[
          tileName(p.draw),
          pct(p.prob,1),
          p.outcome==="win"?"杠上开花":(p.best_discard?"打 "+tileName(p.best_discard):"—"),
          p.outcome==="win"?"直接自摸":p.outcome==="tenpai"?(p.waits?.length?p.waits.map(tileName).join("、"):"听牌"):"未听",
          pct(p.dealin_prob,1)
        ]);
        const openPlan=k.next_draw_zimo_prob>=0.45 || row.endgame_override;
        info+=metrics([
          ["下巡对手自摸",pct(k.next_draw_zimo_prob,0)],
          ["杠后安全保听",pct(k.post_kong_safe_tenpai_prob,0)],
          ["杠上开花",pct(k.kong_win_prob,0)],
          ["抢杠风险",pct(k.rob_kong_prob,0)]
        ])+(planRows.length
          ? `<details ${openPlan?"open":""}><summary>尾局杠后补摸推演（共 ${planRows.length} 种摸牌）</summary>${grid(["补摸","概率","安全应对","听口","点炮"],planRows,"scores")}</details>`
          : "");
      }
    } else if (row.ev) {
      info=hint(`直接胡 ${fixed(row.ev.ev_win)} 分，过牌估计 ${fixed(row.ev.ev_pass)} 分。`);
    }
    const reasons=row.reasons?.length?`<details><summary>判断细节</summary>${row.reasons.map(r=>hint(esc(r))).join("")}</details>`:"";
    return `<div class="evidence"><b>${label(byId(row.action_id).action)} · ${esc(row.verdict)}</b>　${esc(row.summary)}</div>${info}${reasons}`;
  });
  return title("操作依据","按胡、杠、碰的顺序判断")+rows.join("");
}

function strategyReason(c) {
  const s=ctx.strategy, o=openingOf(c.action_id);
  if (o && c.action.kind==="swap_three") {
    return `模拟换入后平均 ${fixed(o.exp_shanten)} 向听，预计需清缺 ${fixed(o.exp_void_cnt)} 张。送牌代价 ${fixed(o.gift_cost,3)}，已计入换牌方向和接收方庄闲。`;
  }
  if (o) return `需清缺 ${o.void_cnt} 张，保留牌型 ${shanten(o.shanten)}，有效进张 ${o.live} 张。${esc(o.ctx_note)}`;
  const score=scoreOf(c.action_id);
  if (score) {
    const h=ctx.own_hand_structure;
    const why=s.arbitration.reason==="clear_void"
      ? `优先清缺。手里还有 ${h.void_tile_count} 张${suits[h.void_suit]}，${h.void_tile_count===1?"打出即可清完":"清完才能胡牌"}。`
      : s.disagreement && s.arbitration.reason==="exact_endgame_avoid_pong_tenpai"
      ? "尾局防喂碰进听：避开会让未听牌对手碰牌进听的弃牌，保住查叫。"
      : score.ev_push ? "保留清一色机会。" : s.disagreement ? "两张牌评分接近，新底座调整了首选。" : "";
    return why+`打出后 ${shanten(c.hand_shape.post_shanten)}，未见进张 ${c.hand_shape.useful_live_count} 张，估计摸进率 ${pct(c.future.wall_draw_probability,2)}，点炮风险 ${pct(c.defense.multi_ron_probability,2)}。`;
  }
  const chosen=s.tactics.find(row=>row.action_id===c.action_id) || s.tactics.at(-1);
  if (!chosen) return "当前只有一个合法动作。";
  return esc(chosen.summary||chosen.verdict)+(chosen.best_discard&&c.action.kind==="pong"?`　碰后建议打 ${esc(chosen.best_discard)}。`:"");
}

function openingTable() {
  const swap=view.phase==="swap_three", scores=ctx.strategy.opening_scores;
  const nn=nnAdvisor();
  const hasNN=Boolean(nn && nn.action_probs && Object.keys(nn.action_probs).length);
  const nnCell=id=>{
    const p=nn?.action_probs?.[String(id)];
    if (typeof p!=="number") return "—";
    return `<span class="nn-prob-tag ${p>=0.25?"hi":""}">${pct(p,0)}</span>`;
  };
  const head=swap
    ?["换出",...(hasNN?["冠军"]:[]),"预计向听","送牌代价","总代价"]
    :["定缺",...(hasNN?["冠军"]:[]),"缺门张数","向听","有效张","总代价"];
  const rows=scores.map(r=>[actionPreview(byId(r.action_id)),...(hasNN?[nnCell(r.action_id)]:[]),...(swap
    ?[fixed(r.exp_shanten),fixed(r.gift_cost,3)]
    :[r.void_cnt,shanten(r.shanten),r.live]),fixed(r.total_cost,3)]);
  return title("开局对比","总代价越低越好")+grid(head,rows.slice(0,4),"scores")+
    (rows.length>4?`<details><summary>其余 ${rows.length-4} 种选择</summary>${grid(head,rows.slice(4),"scores")}</details>`:"");
}

const adjKinds = {
  late_tedashi_neighbor: ["晚切靠张↑", "up"],
  early_isolated_neighbor: ["早切孤张邻张↓", "down"],
  swap_floor_adj1: ["换牌紧邻警戒↑", "up"],
  swap_floor_adj2: ["换牌嵌张警戒↑", "up"],
};

function scoreDetail(candidate) {
  const r=scoreOf(candidate.action_id);
  if (!r) return "";
  const clear=ctx.strategy.arbitration?.reason==="clear_void";
  const note=clear?(candidate.action.tile.endsWith(ctx.own_hand_structure.void_suit)
    ?"清缺顺序考虑生熟张、中张、缺门对子与点炮风险。":"未清缺，基线会对打出其他花色施加排序惩罚。")
    :esc(r.ev_push_note||r.ev_reason).replaceAll("100%安全","基线判为安全");
  const adjHtml=r.risk_adjustments?.length
    ? `<div class="adj-row"><span class="opp-chip-label">防守因子</span>${r.risk_adjustments.map(a=>{
        const [text,dir]=adjKinds[a.kind] || [a.kind,"up"];
        return `<span class="adj-chip ${dir}">${names[a.seat]}${text} ×${fixed(a.factor,2)}</span>`;
      }).join("")}</div>`
    : "";
  return `<div class="evidence"><b>战术基线分 ${fixed(r.ev_score,4)}</b>　攻 ${fixed(r.ev_offense,3)}　番 ${fixed(r.ev_fan,3)}　防 ${fixed(r.ev_defense,3)}<br>${note}</div>`+
    adjHtml+
    hint(`基线估计摸进率 ${pct(r.p_next,2)}，点炮风险 ${pct(r.dealin_prob,2)}（已融合早晚切/换牌邻张防守与海底规则）。评分用于排序，不能直接换算为结算分。`);
}

function strategyTrace() {
  const s=ctx.strategy, a=s.arbitration;
  const why={
    clear_void:"手里还有缺门牌，沿用旧版清缺顺序。",
    protected:"只有一个候选，或涉及冲大牌的判断，保留原顺序。",
    ev_gap:"前两名评分差距超过比较范围。",
    shape_or_fan:"两种选择的向听、进张或番型条件不满足调整要求。",
    unknown:"摸进率或点炮风险信息不足。",
    no_dominance:"次选未能在当前攻守方向上改善，同时保持另一项不变差。",
    core_dominance:"次选在当前攻守方向上有优势，且另一项没有变差。",
    preserve_triplet_kong:"旧版首选会拆掉三张暗刻。替代牌向听相同，摸进率和点炮风险没有明显变差，因此保留潜在暗杠机会。",
    single_way_big_hand:"只有一条高价值大牌路线达到可执行门槛。路线收益按本局番数换算为结算分，并计入三家缺门带来的供牌增益。",
    single_way_big_hand_wait_priority:"单行道目标花色已经保留，随后按听牌张数、摸进率和点炮风险比较同花色弃牌。",
    exact_endgame_zero_risk:"尾局精确枚举发现原首选存在高点炮风险，改打同向听 0% 点炮安全张。",
    exact_endgame_risk_reduction:"尾局精确枚举发现同向听次选大幅降低点炮风险。",
    exact_endgame_avoid_pong_tenpai:"尾局精确枚举发现原首选会喂未听牌对手碰牌直接进听（破坏查叫），改打同向听不喂碰的安全张。",
    pure_suit_avoid_pong_tenpai:"疑似清一色条件推演发现对手若为清一色则必无叫，且原首选会喂碰进听，改打不喂碰的同向听安全张。",
    isolated_pure_suit_defense:"单花色隔离/疑似清一色推演发现原首选命中 3 番以上高危清一色炮张，改打同向听且进张不降的安全张。",
    exact_endgame_dead_wait_safety:"尾局精确枚举下，首选与备选均为 0% 摸胡的保叫死听，直接改打精确点炮风险更低的安全张。",
    exact_endgame_dominance:"尾局精确枚举下，次选在速度与安全两项上严格帕累托占优。"
  };
  const rules={
    swap_v2:"按换入牌组合估算向听、有效张、清缺负担及清一色潜力，再计入送牌代价。",
    void_v3:"比较清缺负担、保留牌型和进张。接近时再看换入、换出和换牌方向。",
    win_or_pass:"自摸和抢杠胡直接胡。点炮胡仅在零番、可过、余牌至少 24 张且仍有至少两家对手时，评估过胡搏大。",
    discard_v2:"战术基线综合进张、牌型、听口质量、大番潜力、早晚切/换牌邻张防守及海底规则，保留清缺顺序与清一色专项判断。"
  };
  const nn=nnAdvisor();
  const has6Heads=Array.isArray(nn?.pong_trap_prob);
  const headDesc=has6Heads?"6 路读牌头（点炮/牌墙/听牌/清一色/防喂碰/防大炮）":"4 路读牌头（点炮/牌墙/听牌/清一色）";
  const genDesc=nn?.unified_beliefs
    ? `${esc(nn.gen_tag || "Gen4")} 单权重全能架构：同台展示 ${esc(nn.ppo_label || "v8 PPO")} 的策略/价值与在线校准 ${headDesc}，主推荐支持一键切换神经总冠军与规则底座对照。`
    : `${esc(nn?.gen_tag || "Gen2")} 双核架构：同台展示总冠军策略/价值与 Oracle 校准 ${headDesc}，主推荐保留规则新策略与尾局精确守恒仲裁供对照。`;
  return hint(`${esc(s.version)} · ${strategyNames[s.source]}。${genDesc}`)+
    hint(rules[s.source]||"先评估杠牌，再考虑碰牌后的弃牌、进张与风险。未通过判断时过牌或出牌。")+
    (a?hint(`基线前两名评分差不超过 ${fixed(a.max_gap)} 时进一步比较新底座；尾局命中精确防炮/防喂碰条件时直接仲裁。${why[a.reason]}`):"")+
    hint("路线表与攻守判断来自新底座。战术基线另算进张和风险，两个估计可能不同。公开过牌只作参考，不使用对手是否能胡的内部数据。")+
    `<details><summary>查看本步策略与分项</summary><pre>${esc(JSON.stringify(s,null,2))}</pre></details>`;
}
