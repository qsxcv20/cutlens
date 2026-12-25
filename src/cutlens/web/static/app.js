const streamEl = document.getElementById("stream");
const assetsEl = document.getElementById("assets");
const connEl = document.getElementById("conn");
const pauseBtn = document.getElementById("pause-btn");
const assetCountEl = document.getElementById("asset-count");
const metaEl = document.getElementById("video-meta");

const reviewOverlayEl = document.getElementById("review-overlay");
const reviewBodyEl = document.getElementById("review-body");
const reviewErrorEl = document.getElementById("review-error");
const reviewOutNameEl = document.getElementById("review-out-name");
const reviewRecipeEl = document.getElementById("review-recipe");
const reviewRecipeBadgeEl = document.getElementById("review-recipe-badge");
const reviewFlowRecipeEl = document.getElementById("review-flow-recipe");
const reviewPlayerEl = document.getElementById("review-player");
const reviewVerdictEl = document.getElementById("review-verdict");
const reviewDurationEl = document.getElementById("review-duration");
const reviewTimelineEl = document.getElementById("review-timeline");
const reviewTipEl = document.getElementById("review-tip");
const reviewFlowEl = document.getElementById("review-flow");
const reviewBillEl = document.getElementById("review-bill");
const reviewMovesEl = document.getElementById("review-moves");
const reviewNextEl = document.getElementById("review-next");
const openReviewBtn = document.getElementById("open-review-btn");
const reviewCloseBtn = document.getElementById("review-close-btn");

let autoScroll = true;
pauseBtn.addEventListener("click", () => {
  autoScroll = !autoScroll;
  pauseBtn.textContent = autoScroll ? "暂停滚动" : "恢复滚动";
});

function esc(s) {
  return String(s ?? "").replace(/[&<>"]/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;",
  }[c]));
}

function f1(n) {
  return Number(n ?? 0).toFixed(1);
}

function f2(n) {
  return Number(n ?? 0).toFixed(2);
}

function pct(t, dur) {
  if (!(dur > 0)) return "0%";
  const v = Math.max(0, Math.min(100, (Number(t ?? 0) / dur) * 100));
  return `${v.toFixed(3)}%`;
}

function labelEdge(t, dur) {
  if (!(dur > 0)) return "";
  const p = (Number(t ?? 0) / dur) * 100;
  if (p > 88) return " rv-label-right";
  if (p < 6) return " rv-label-left";
  return "";
}

function frameUrl(videoId, name) {
  return `/frames/${encodeURIComponent(videoId)}/${encodeURIComponent(name)}`;
}

function thumbs(evidence, videoId) {
  if (!evidence || !evidence.length) return "";
  const items = evidence.slice(0, 4).map((e) => {
    const vid = e.video_id || videoId || "";
    const img = vid && e.path
      ? `<img src="${frameUrl(vid, e.path)}" alt="${esc(e.t)}" loading="lazy" />`
      : "";
    const label = [
      e.t !== undefined ? `${Number(e.t).toFixed(1)}s` : "",
      e.score !== undefined ? `sim ${Number(e.score).toFixed(3)}` : "",
      e.role ? e.role : "",
    ].filter(Boolean).join(" · ");
    return `<div class="thumb">${img}<div class="cap">${esc(label)}</div></div>`;
  });
  return `<div class="thumbs">${items.join("")}</div>`;
}

function renderEvent(ev, videoId) {
  const div = document.createElement("div");
  div.className = `ev level-${esc(ev.level)}`;
  div.innerHTML = `
    <div class="row1">
      <span class="ts">${esc(ev.ts.slice(11, 23))}</span>
      <span class="step">${esc(ev.step)}</span>
    </div>
    <p class="msg">${esc(ev.message)}</p>
    ${thumbs(ev.evidence, videoId)}
  `;
  return div;
}

/* ── 成片验收页 ─────────────────────────────────────────────────────── */

const reviewState = {
  out: null,
  recipe: "high-energy",
  data: null,
  videoLoadedFor: null,
};

function showReviewError(msg) {
  reviewErrorEl.textContent = msg;
  reviewErrorEl.classList.remove("hidden");
  reviewBodyEl.classList.add("hidden");
}

function clearReviewError() {
  reviewErrorEl.classList.add("hidden");
  reviewErrorEl.textContent = "";
  reviewBodyEl.classList.remove("hidden");
}

async function loadReview(opts = {}) {
  if (!opts.keepVideo) reviewOutNameEl.textContent = "加载验收数据…";
  const params = new URLSearchParams();
  params.set("recipe", reviewState.recipe || "high-energy");
  if (reviewState.out) params.set("out", reviewState.out);
  try {
    const res = await fetch(`/api/review?${params.toString()}`);
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const body = await res.json();
        if (body && body.detail) detail = String(body.detail);
      } catch (_err) {
        /* ignore non-JSON error body */
      }
      showReviewError(detail);
      return;
    }
    const data = await res.json();
    reviewState.out = data.out.path;
    reviewState.recipe = data.recipe.name;
    reviewState.data = data;
    clearReviewError();
    renderReview(data, opts);
  } catch (err) {
    showReviewError(`验收数据加载失败：${err && err.message ? err.message : err}`);
  }
}

function openReview(out) {
  reviewState.out = out || null;
  reviewState.videoLoadedFor = null;
  reviewOverlayEl.classList.remove("hidden");
  document.body.classList.add("review-open");
  loadReview({ keepVideo: false });
}

function closeReview() {
  reviewOverlayEl.classList.add("hidden");
  document.body.classList.remove("review-open");
  reviewTipEl.classList.add("hidden");
  if (reviewPlayerEl) reviewPlayerEl.pause();
}

function fillRecipes(data) {
  if (reviewRecipeEl.options.length !== (data.recipes || []).length) {
    reviewRecipeEl.innerHTML = (data.recipes || []).map(
      (r) => `<option value="${esc(r.name)}">${esc(r.title)}（${esc(r.name)}）</option>`
    ).join("");
  }
  reviewRecipeEl.value = data.recipe.name;
}

function renderReview(data, opts = {}) {
  const segCount = (data.timeline || []).filter((p) => p.type === "seg").length;
  const dur = Number(data.out.duration) || 0;
  reviewOutNameEl.textContent =
    `${data.out.name} · ${dur.toFixed(1)}s · ${segCount} 段`
    + (data.cuts && data.cuts.schema_version === 2 ? "" : " · 旧版 cuts.json（吸附/拍点标注可能缺失）");
  fillRecipes(data);
  reviewRecipeBadgeEl.textContent = `${data.recipe.title}（${data.recipe.name}）`;
  reviewFlowRecipeEl.textContent =
    `当前配方：${data.recipe.title}（${data.recipe.name}）· 换配方只重评不改片`;

  if (!opts.keepVideo || reviewState.videoLoadedFor !== data.out.path) {
    reviewPlayerEl.src = data.out.url;
    reviewState.videoLoadedFor = data.out.path;
  }

  reviewVerdictEl.textContent = data.flow.verdict;
  reviewVerdictEl.className = "rv-verdict " + (
    data.flow.findings && data.flow.findings.length ? "rv-verdict-warn" : "rv-verdict-ok"
  );
  reviewDurationEl.textContent = `${dur.toFixed(1)}s · ${segCount} 段`;

  renderTimeline(data);
  renderFlow(data);
  renderBill(data);
  renderMoves(data);
  renderNext(data);
  updatePlayhead();
}

function renderTimeline(data) {
  const dur = Number(data.out.duration) || 0;
  const parts = data.timeline || [];
  const findings = (data.flow && data.flow.findings) || [];
  let h = '<div class="rv-track">';

  for (const p of parts) {
    if (p.type === "seg") {
      const srcRange = (p.src_start_t !== null && p.src_end_t !== null)
        ? `${f1(p.src_start_t)}–${f1(p.src_end_t)}s` : "?";
      const tip = `${p.source_name} · 源 ${srcRange} → 出片 `
        + `${p.out_start.toFixed(1)}–${p.out_end.toFixed(1)}s · ${p.dur.toFixed(1)}s`
        + (p.reason ? ` · ${p.reason}` : "");
      h += `<div class="rv-seg" style="left:${pct(p.out_start, dur)};width:${pct(p.dur, dur)};background:${esc(p.color)}"`
        + ` data-tip="${esc(tip)}" title="${esc(tip)}" data-seek="${p.out_start}" aria-label="${esc(tip)}">`
        + `<span class="rv-seg-label">段${p.seg}</span></div>`;
    } else if (p.type === "transition") {
      const tip = `转场：${p.asset_name || p.label} · 出片 `
        + `${p.out_start.toFixed(1)}–${p.out_end.toFixed(1)}s · ${p.dur.toFixed(1)}s`;
      h += `<div class="rv-trans" style="left:${pct(p.out_start, dur)};width:${pct(p.dur, dur)}"`
        + ` data-tip="${esc(tip)}" title="${esc(tip)}"></div>`;
    } else if (p.type === "black") {
      const tip = `结尾黑屏 · 出片 ${p.out_start.toFixed(1)}–${p.out_end.toFixed(1)}s · ${p.dur.toFixed(1)}s`;
      h += `<div class="rv-black" style="left:${pct(p.out_start, dur)};width:${pct(p.dur, dur)}"`
        + ` data-tip="${esc(tip)}" title="${esc(tip)}">黑屏</div>`;
    }
  }

  if (data.music) {
    const m = data.music;
    const tip = `BGM：${m.name || "配乐"} · ${m.replace ? "替换原声" : "混入原声"}`
      + ` · 音量 ${m.volume ?? "-"} · 淡入 ${m.fade_in ?? 0}s / 淡出 ${m.fade_out ?? 0}s`
      + (m.start ? ` · 起点 ${m.start}s` : "");
    h += `<div class="rv-bgm-bar" style="left:0%;width:100%" data-tip="${esc(tip)}" title="${esc(tip)}"></div>`;
    h += `<div class="rv-bgm-label">BGM：${esc(m.name || "")}</div>`;
  }

  for (const t of (data.beats_film || [])) {
    const tv = Number(t);
    if (!(tv >= 0 && tv <= Math.max(dur, 1e-6))) continue;
    h += `<div class="rv-beat" style="left:${pct(tv, dur)}" data-tip="BGM 拍点 @${tv.toFixed(2)}s"></div>`;
  }

  for (const f of findings) {
    const t = Number(f.out_t ?? f.t ?? 0);
    const edge = labelEdge(t, dur);
    if (f.kind === "pace") {
      const seg = (data.timeline || []).find((x) => x.type === "seg" && x.seg === f.seg);
      if (seg) {
        const msg = String(f.message || "");
        const label = msg.includes("拖沓") ? "拖沓" : (msg.includes("过碎") ? "过碎" : "节奏");
        h += `<div class="rv-pace" style="left:${pct(seg.out_start, dur)};width:${pct(seg.dur, dur)}"`
          + ` data-tip="${esc(msg)}" title="${esc(msg)}" data-seek="${seg.out_start}"><span>${label}</span></div>`;
      }
    } else if (f.kind === "jump") {
      const db = f.db !== undefined ? `+${Number(f.db).toFixed(1)}dB` : "跳变";
      h += `<div class="rv-jump-line" style="left:${pct(t, dur)}" data-tip="${esc(f.message)}"></div>`;
      h += `<div class="rv-jump-label${edge}" style="left:${pct(t, dur)}" data-tip="${esc(f.message)}"`
        + ` title="${esc(f.message)}">${esc(db)}</div>`;
    } else if (f.kind === "splice") {
      h += `<div class="rv-splice-line" style="left:${pct(t, dur)}" data-tip="${esc(f.message)}"></div>`;
    }
  }

  for (const sn of (data.snaps || [])) {
    const snapped = sn.status === "snapped";
    if (snapped) {
      if (Math.abs(Number(sn.out_before) - Number(sn.out_after)) > 1e-4) {
        const tipBefore = `段 ${sn.seg} ${sn.cut_label} 吸附前剪口 ${f2(sn.before)}s（灰虚线）`;
        h += `<div class="rv-snap-before" style="left:${pct(sn.out_before, dur)}"`
          + ` data-tip="${esc(tipBefore)}" title="${esc(tipBefore)}"></div>`;
      }
      const tipOk = `段 ${sn.seg} ${sn.cut_label} 吸附成功：${sn.label}`
        + `（位移 ${Number(sn.shift) >= 0 ? "+" : ""}${f2(sn.shift)}s · ${sn.reason_text || sn.reason}）`;
      const snapEdge = labelEdge(sn.out_after, dur);
      h += `<div class="rv-snap-after" style="left:${pct(sn.out_after, dur)}"`
        + ` data-tip="${esc(tipOk)}" title="${esc(tipOk)}"></div>`;
      h += `<div class="rv-snap-label${snapEdge}" style="left:${pct(sn.out_after, dur)}"`
        + ` data-tip="${esc(tipOk)}">${esc(sn.label)}</div>`;
    } else {
      const tipNo = `段 ${sn.seg} ${sn.cut_label} 越界放弃吸附：候选 ${f2(sn.candidate)}s，`
        + `保持 ${f2(sn.before)}s（${sn.reason_text || sn.reason}）`;
      h += `<div class="rv-snap-abandoned" style="left:${pct(sn.out_t, dur)}"`
        + ` data-tip="${esc(tipNo)}" title="${esc(tipNo)}">!</div>`;
    }
  }

  h += '<div id="review-playhead" class="rv-playhead"></div>';
  h += "</div>";
  reviewTimelineEl.innerHTML = h;
  reviewTipEl.classList.add("hidden");
}

function renderFlow(data) {
  const flow = data.flow || {};
  const findings = flow.findings || [];
  let h = `<div class="rv-flow-head">`
    + `<span class="rv-score">${esc(flow.verdict)}</span>`
    + `<span class="rv-flow-recipe">评分配方：<b>${esc(flow.recipe_title || "")}</b>（${esc(flow.recipe_name || "")}）</span>`
    + "</div>";
  if (!findings.length) {
    h += `<div class="rv-empty">按当前配方未发现响度跳变或节奏问题。</div>`;
  } else {
    for (const f of findings) {
      const t = Number(f.out_t ?? f.t ?? 0);
      const kind = esc(f.kind || "other");
      h += `<button class="rv-finding rv-finding-${kind}" data-seek="${t}"`
        + ` title="点击跳到成片 ${f2(t)}s">`
        + `<span class="rv-rule">${esc(f.rule)}</span>`
        + `<span class="rv-finding-t">@${f2(t)}s</span>`
        + `<span class="rv-finding-msg">${esc(f.message)}</span></button>`;
    }
  }
  reviewFlowEl.innerHTML = h;
}

function renderBill(data) {
  const b = data.bill || {};
  reviewBillEl.innerHTML = `<div class="rv-bill-main">${esc(b.line || "")}</div>`
    + `<div class="rv-bill-sub">内容账估算 ${Math.round(Number(b.tokens_est || 0)).toLocaleString()} token`
    + ` · 直接喂视频基线 ${Math.round(Number(b.native_video_baseline_tokens || 0)).toLocaleString()} token`
    + ` · 同素材基线 ${b.ratio_same_footage_est ?? "-"}×`
    + ` · ${b.measured ? "实测" : "估算（未标定）"}</div>`;
}

function renderMoves(data) {
  const moves = data.moves || [];
  if (data.moves_error) {
    reviewMovesEl.innerHTML = `<div class="rv-empty">${esc(data.moves_error)}</div>`;
    return;
  }
  if (!moves.length) {
    reviewMovesEl.innerHTML = `<div class="rv-empty">暂无可挪剪点。</div>`;
    return;
  }
  let h = "";
  for (const m of moves) {
    const cls = m.suggested ? "rv-move rv-move-suggested" : "rv-move rv-move-keep";
    h += `<div class="${cls}" data-seek="${m.out_t}" title="点击跳到成片 ${f2(m.out_t)}s">`
      + `<div class="rv-move-main">`
      + `<span class="rv-move-seg">段${m.seg} ${esc(m.kind_label)} · 出片 ${f2(m.out_t)}s</span>`
      + `<span class="rv-move-line">${esc(m.line)}</span>`
      + `</div>`;
    if (m.suggested) {
      h += `<button class="ghost rv-adopt" disabled`
        + ` title="v1 只展示不自动改片；预留采纳并重渲按钮位">采纳并重渲</button>`;
    }
    h += "</div>";
  }
  reviewMovesEl.innerHTML = h;
}

async function copyToClipboard(text) {
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch (_err) {
    /* fall through */
  }
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(ta);
    return ok;
  } catch (_err) {
    return false;
  }
}

function renderNext(data) {
  let h = "";
  for (const step of (data.next || [])) {
    if (step.id === "replan") {
      h += `<div class="rv-next-item">`
        + `<div class="rv-next-title">${esc(step.label)}</div>`
        + `<div class="rv-next-hint">${esc(step.hint)}</div>`
        + `<code class="rv-plan-path">${esc(step.plan_path || "（未找到计划文件）")}</code>`
        + `<button class="ghost rv-copy-cmd" data-copy="${esc(step.hint)}">复制重渲命令</button>`
        + `</div>`;
    } else if (step.id === "recipe") {
      h += `<div class="rv-next-item">`
        + `<div class="rv-next-title">${esc(step.label)}</div>`
        + `<div class="rv-next-hint">${esc(step.hint)}</div>`
        + `<button class="ghost rv-focus-recipe">去顶部换配方</button>`
        + `</div>`;
    } else {
      h += `<div class="rv-next-item">`
        + `<div class="rv-next-title">${esc(step.label)}</div>`
        + `<div class="rv-next-hint">${esc(step.hint)}</div>`
        + `<button class="ghost rv-close-inline">关闭验收页</button>`
        + `</div>`;
    }
  }
  reviewNextEl.innerHTML = h;
  for (const btn of reviewNextEl.querySelectorAll(".rv-copy-cmd")) {
    btn.addEventListener("click", async () => {
      const ok = await copyToClipboard(btn.dataset.copy || "");
      btn.textContent = ok ? "已复制" : "复制失败，请手动复制";
      setTimeout(() => { btn.textContent = "复制重渲命令"; }, 1800);
    });
  }
  const focusBtn = reviewNextEl.querySelector(".rv-focus-recipe");
  if (focusBtn) {
    focusBtn.addEventListener("click", () => {
      reviewRecipeEl.focus();
    });
  }
  const closeBtn = reviewNextEl.querySelector(".rv-close-inline");
  if (closeBtn) closeBtn.addEventListener("click", closeReview);
}

function updatePlayhead() {
  const ph = document.getElementById("review-playhead");
  if (!ph || !reviewState.data) return;
  const dur = Number(reviewState.data.out.duration) || 0;
  ph.style.left = pct(reviewPlayerEl.currentTime || 0, dur);
}

reviewPlayerEl.addEventListener("timeupdate", updatePlayhead);
reviewPlayerEl.addEventListener("seeked", updatePlayhead);
reviewPlayerEl.addEventListener("loadedmetadata", updatePlayhead);

reviewTimelineEl.addEventListener("click", (e) => {
  const target = e.target.closest("[data-seek]");
  if (!target) return;
  const t = Number(target.dataset.seek || 0);
  try {
    reviewPlayerEl.currentTime = t;
  } catch (_err) {
    /* metadata not loaded yet */
  }
});

reviewTimelineEl.addEventListener("mousemove", (e) => {
  const target = e.target.closest("[data-tip]");
  if (!target) {
    reviewTipEl.classList.add("hidden");
    return;
  }
  const text = target.dataset.tip || "";
  if (!text) {
    reviewTipEl.classList.add("hidden");
    return;
  }
  const card = reviewTimelineEl.parentElement;
  const rect = card.getBoundingClientRect();
  const x = Math.max(8, Math.min(rect.width - 260, e.clientX - rect.left + 12));
  const y = Math.max(4, e.clientY - rect.top + 16);
  reviewTipEl.textContent = text;
  reviewTipEl.style.left = `${x}px`;
  reviewTipEl.style.top = `${y}px`;
  reviewTipEl.classList.remove("hidden");
});

reviewTimelineEl.addEventListener("mouseleave", () => {
  reviewTipEl.classList.add("hidden");
});

reviewFlowEl.addEventListener("click", (e) => {
  const target = e.target.closest("[data-seek]");
  if (!target) return;
  try {
    reviewPlayerEl.currentTime = Number(target.dataset.seek || 0);
  } catch (_err) {
    /* ignore */
  }
});

reviewMovesEl.addEventListener("click", (e) => {
  const card = e.target.closest(".rv-move");
  if (!card) return;
  try {
    reviewPlayerEl.currentTime = Number(card.dataset.seek || 0);
  } catch (_err) {
    /* ignore */
  }
});

reviewRecipeEl.addEventListener("change", () => {
  reviewState.recipe = reviewRecipeEl.value;
  loadReview({ keepVideo: true });
});

openReviewBtn.addEventListener("click", () => openReview(null));
reviewCloseBtn.addEventListener("click", closeReview);
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !reviewOverlayEl.classList.contains("hidden")) {
    closeReview();
  }
});

function connect() {
  const es = new EventSource("/api/stream");
  es.onopen = () => {
    connEl.className = "dot on";
    metaEl.textContent = "事件流已连接";
  };
  es.onerror = () => {
    connEl.className = "dot off";
    metaEl.textContent = "连接断开，重连中…";
  };
  es.addEventListener("log", (msg) => {
    const ev = JSON.parse(msg.data);
    streamEl.appendChild(renderEvent(ev, ev.video_id));
    if (autoScroll) streamEl.scrollTop = streamEl.scrollHeight;
    if (ev.step && ev.step.startsWith("asset.")) refreshAssets();
    if (ev.step === "index.done") {
      metaEl.textContent = ev.message;
    }
    if (ev.step === "render.done") {
      metaEl.textContent = ev.message;
      const age = Date.now() - Date.parse(ev.ts || 0);
      if (!Number.isNaN(age) && age < 15000) {
        openReview(null);
      }
    }
  });
}

async function refreshAssets() {
  const res = await fetch("/api/assets");
  const list = await res.json();
  assetsEl.innerHTML = "";
  if (!list.length) {
    assetsEl.innerHTML = `<div class="empty">素材库为空。<br/>运行 <code>cutlens asset import 素材目录 -r</code></div>`;
  } else {
    for (const a of list) {
      const div = document.createElement("div");
      div.className = "asset";
      const img = a.has_preview
        ? `<img src="/assets/${encodeURIComponent(a.id)}/preview" loading="lazy" alt="${esc(a.name)}" />`
        : `<div class="thumb-none"></div>`;
      div.innerHTML = `
        ${img}
        <div>
          <div><span class="k">${esc(a.kind)}</span> <span class="n">${esc(a.name)}</span></div>
          <div class="sub">${esc(a.id)}${a.tags && a.tags.length ? " · " + esc(a.tags.join(",")) : ""}</div>
        </div>
      `;
      assetsEl.appendChild(div);
    }
  }
  assetCountEl.textContent = String(list.length);
}

refreshAssets();
connect();
