/* ==========================================================================
   DRIVE Momentum Screener v2 — Client Controller & Interactive RS Charts
   ========================================================================== */

(function () {
  "use strict";

  const state = {
    data: null,
    snapshotData: null,
    activeJobId: null,
    activeTab: "stocks",
    scanMode: "custom",
    sortField: "drive_score",
    sortAsc: false,
    searchQuery: "",
    industryFilter: "",
    filters: {
      stage2: false,
      vcp: false,
      bluedot: false,
      mvp: false,
      ind1: false,
      lowext: false,
    },
    etfSearch: "",
    etfStage2Only: true,
    etfVcpOnly: false,
  };

  // DOM helpers
  const $ = (id) => document.getElementById(id);

  function fmtNum(v, decimals = 2) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "N/A";
    return Number(v).toFixed(decimals);
  }

  function fmtPct(v, decimals = 1, plusSign = true) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "N/A";
    const n = Number(v);
    const sign = plusSign && n > 0 ? "+" : "";
    return `${sign}${n.toFixed(decimals)}%`;
  }

  function fmtDvol(v) {
    if (!v || v <= 0) return "$0";
    if (v >= 1e9) return `$${(v / 1e9).toFixed(2)}B`;
    if (v >= 1e6) return `$${(v / 1e6).toFixed(1)}M`;
    return `$${(v / 1e3).toFixed(0)}K`;
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function rsClass(val) {
    if (val >= 90) return "rs-90";
    if (val >= 80) return "rs-80";
    return "rs-low";
  }

  function scoreClass(val) {
    if (val >= 72) return "score-high";
    if (val >= 60) return "score-mid";
    return "score-low";
  }

  // --------------------------------------------------------------------------
  // Render Pillar D: Market Timing & Internal Breadth
  // --------------------------------------------------------------------------
  function renderMarket(data) {
    const m = data.market || {};
    const f = data.funnel || {};
    const meta = data.meta || {};

    const subText = `${meta.label || "DRIVE Screener"} · 資料日期 ${meta.as_of_date || "--"} · ${
      meta.elapsed_seconds ? `耗時 ${meta.elapsed_seconds}s` : ""
    }`;
    $("dataset-subtitle").textContent = subText;
    $("btn-back-snapshot").classList.toggle("hidden", !!meta.is_full_us);

    // SPY card
    $("d-bench-sym").textContent = m.benchmark || "SPY";
    const spyBadge = $("d-spy-badge");
    spyBadge.textContent = m.status_label || "UNKNOWN";
    spyBadge.className = `status-tag ${m.buy_window_open ? "tag-bull" : "tag-bear"}`;
    $("d-spy-close").textContent = m.close != null ? fmtNum(m.close, 2) : "--";
    $("d-spy-ma").textContent = `20MA ${m.sma_20 != null ? fmtNum(m.sma_20, 2) : "--"} (${
      m.above_sma_20 ? "上方" : "下方"
    })`;
    $("d-spy-meta").textContent = `派發日 ${m.distribution_days_1m ?? 0}/5 (${
      m.expired_dist_days ?? 0
    } 失效) · FTD ${m.ftd_detected ? m.ftd_date || "Yes" : "No"} · PowerTrend ${
      m.power_trend ? "ON" : "OFF"
    }`;

    // QQQ & Risk-on card
    const q = m.qqq;
    const qBadge = $("d-qqq-badge");
    if (q) {
      qBadge.textContent = q.status_label || "--";
      qBadge.className = `status-tag ${q.buy_window_open ? "tag-bull" : "tag-bear"}`;
      $("d-qqq-close").textContent = fmtNum(q.close, 2);
      $("d-qqq-dist").textContent = `Dist ${q.distribution_days_1m}/5 · PT ${q.power_trend ? "ON" : "OFF"}`;
    } else {
      qBadge.textContent = "單指數";
      qBadge.className = "status-tag tag-neutral";
      $("d-qqq-close").textContent = "--";
      $("d-qqq-dist").textContent = "未載入 QQQ";
    }
    const ro = m.risk_on;
    $("d-riskon-meta").textContent = ro
      ? `XLY/XLP ${fmtNum(ro.ratio, 3)} vs 50MA ${fmtNum(ro.sma50, 3)} → ${ro.regime}`
      : "XLY/XLP 風險偏好比：僅全市場掃描計算";

    // Breadth card
    const b = m.breadth;
    const bBadge = $("d-breadth-badge");
    const bBar = $("d-breadth-bar");
    if (b && b.pct_above_50ma != null) {
      const pct = Number(b.pct_above_50ma);
      $("d-above50").textContent = `${pct.toFixed(1)}%`;
      bBar.style.width = `${Math.max(0, Math.min(100, pct))}%`;
      const isBear = pct <= 47.5;
      const isBull = pct >= 55.0;
      bBar.className = `breadth-bar-fill ${isBear ? "bear" : isBull ? "" : "warn"}`;
      bBadge.textContent = b.breadth_label || (isBear ? "Bearish" : isBull ? "Bullish" : "Neutral");
      bBadge.className = `status-tag ${isBear ? "tag-bear" : isBull ? "tag-bull" : "tag-warn"}`;
      $("d-breadth-meta").textContent = `>200MA ${fmtNum(b.pct_above_200ma, 1)}% · Stage 2 ${fmtNum(
        b.pct_stage2_pass,
        1
      )}% · NH/NL ${b.new_highs_52w}/${b.new_lows_52w}`;
    } else {
      $("d-above50").textContent = "--";
      bBar.style.width = "0%";
      bBadge.textContent = "自訂清單";
      bBadge.className = "status-tag tag-neutral";
      $("d-breadth-meta").textContent = "全美股內部廣度僅在全市場模式顯示";
    }

    // External breadth reference (thetrading.tools)
    renderExternalBreadth(b && b.external ? b.external : null);

    // Funnel card
    $("d-asof-date").textContent = m.as_of_date || "--";
    $("f-inst").textContent = (f.inst_stocks ?? 0).toLocaleString();
    $("f-s2").textContent = (f.stage2_pass ?? 0).toLocaleString();
    $("f-vcp").textContent = (f.vcp_tight ?? 0).toLocaleString();
    $("f-etf").textContent = (f.etfs_eligible ?? 0).toLocaleString();
  }

  function fmtPp(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "--";
    const n = Number(val);
    return `${n > 0 ? "+" : ""}${n.toFixed(1)}pp`;
  }

  function renderExternalBreadth(ext) {
    const panel = $("ext-breadth-panel");
    if (!panel) return;
    if (!ext || (!ext.ma_breadth && !ext.market_breadth)) {
      panel.classList.add("hidden");
      return;
    }
    panel.classList.remove("hidden");
    $("ext-breadth-asof").textContent = ext.as_of ? `資料日期 ${ext.as_of}` : "最新收盤";

    const ma = ext.ma_breadth;
    const maAll = ma && ma.all_us ? ma.all_us : null;
    const maBadge = $("ext-ma-badge");
    if (maAll) {
      $("ext-ma-10").textContent = maAll.pct_above_10d != null ? `${maAll.pct_above_10d.toFixed(1)}%` : "--";
      $("ext-ma-50").textContent = maAll.pct_above_50d != null ? `${maAll.pct_above_50d.toFixed(1)}%` : "--";
      $("ext-ma-100").textContent = maAll.pct_above_100d != null ? `${maAll.pct_above_100d.toFixed(1)}%` : "--";
      $("ext-ma-200").textContent = maAll.pct_above_200d != null ? `${maAll.pct_above_200d.toFixed(1)}%` : "--";
      $("ext-ma-ratio").textContent = maAll.ratio_50_200 != null ? `${maAll.ratio_50_200.toFixed(2)}` : "--";
      $("ext-ma-count").textContent = maAll.market_stocks ? `n=${Number(maAll.market_stocks).toLocaleString()}` : "";

      const setChg = (id, v) => {
        const el = $(id);
        el.textContent = v != null ? `${fmtPp(v)} / 5d` : "--";
        el.className = `ext-metric-sub mono ${v > 0 ? "delta-pos" : v < 0 ? "delta-neg" : ""}`;
      };
      setChg("ext-ma-10-chg", maAll.chg_5d_10d);
      setChg("ext-ma-50-chg", maAll.chg_5d_50d);
      setChg("ext-ma-100-chg", maAll.chg_5d_100d);
      setChg("ext-ma-200-chg", maAll.chg_5d_200d);

      const tone = maAll.tone || "UNKNOWN";
      maBadge.textContent = tone;
      maBadge.className = `status-tag ${
        tone === "STRONG" || tone === "HEALTHY" ? "tag-bull" : tone === "WEAK" ? "tag-warn" : "tag-bear"
      }`;
    }

    const mb = ext.market_breadth;
    const mbAll = mb && mb.all_us ? mb.all_us : null;
    const mbBadge = $("ext-mb-badge");
    const mbBar = $("ext-mb-bar");
    if (mbAll && mbAll.pct_5y != null) {
      const p5 = Number(mbAll.pct_5y);
      $("ext-mb-5y").textContent = `${p5.toFixed(1)}th`;
      const chg = mbAll.chg_5d;
      const chgEl = $("ext-mb-chg");
      if (chg != null) {
        const arrow = chg > 0 ? "▲" : chg < 0 ? "▼" : "—";
        chgEl.textContent = `${arrow} ${chg > 0 ? "+" : ""}${chg.toFixed(1)} / 5d`;
        chgEl.className = `ext-mb-chg mono ${chg > 0 ? "delta-pos" : chg < 0 ? "delta-neg" : ""}`;
      } else {
        chgEl.textContent = "";
      }
      mbBar.style.width = `${Math.max(0, Math.min(100, p5))}%`;
      mbBar.className = `breadth-bar-fill ${p5 < 35 ? "bear" : p5 >= 60 ? "" : "warn"}`;

      const tone = mbAll.tone || "MIDDLING";
      mbBadge.textContent = tone;
      mbBadge.className = `status-tag ${
        p5 >= 65 ? "tag-bull" : p5 >= 40 ? "tag-warn" : "tag-bear"
      }`;

      const labelMap = {
        osc: "McClellan",
        nhnl: "10d NH-NL",
        bpi: "BPI",
        up: "上漲股",
        ew3m: "等權/市值 3M",
      };
      const chips = (mb.sub_indicators || [])
        .filter((s) => labelMap[s.key])
        .map(
          (s) =>
            `<span class="ext-sub-chip" title="${escapeHtml(s.name || "")}">${labelMap[s.key]} <strong class="mono">${escapeHtml(
              s.display || "--"
            )}</strong></span>`
        )
        .join("");
      $("ext-mb-subs").innerHTML = chips;
    }

    const uniRow = $("ext-universe-row");
    const maUnis = (ma && ma.universes) || [];
    const mbMap = {};
    ((mb && mb.universes) || []).forEach((u) => {
      mbMap[u.key] = u;
    });
    uniRow.innerHTML = maUnis
      .map((u) => {
        const comp = mbMap[u.key];
        const compStr = comp && comp.pct_5y != null ? ` · 市寬 ${comp.pct_5y.toFixed(0)}th` : "";
        return `<span class="ext-uni-pill"><span class="ext-uni-name">${escapeHtml(u.label)}</span><span class="mono">50MA ${
          u.pct_50d != null ? u.pct_50d.toFixed(1) + "%" : "--"
        } / 200MA ${u.pct_200d != null ? u.pct_200d.toFixed(1) + "%" : "--"}${compStr}</span></span>`;
      })
      .join("");
  }

  // --------------------------------------------------------------------------
  // Tab 1: Stocks Leaderboard
  // --------------------------------------------------------------------------
  function populateIndustryDropdown(industries) {
    const sel = $("industry-filter");
    const prev = state.industryFilter;
    sel.innerHTML = `<option value="">全部 MSCI GICS 行業 (${industries.length})</option>`;
    industries.forEach((g) => {
      const opt = document.createElement("option");
      opt.value = g.industry;
      opt.textContent = `#${g.rank} ${g.industry} (${g.count})`;
      sel.appendChild(opt);
    });
    sel.value = prev;
  }

  function getFilteredStocks() {
    const stocks = (state.data && state.data.stocks) || [];
    const q = state.searchQuery.trim().toLowerCase();
    const f = state.filters;

    const filtered = stocks.filter((s) => {
      if (q) {
        const hay = `${s.ticker} ${s.industry} ${s.gics_industry_group || ""} ${s.sector} ${s.gics_code || ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      if (state.industryFilter && s.industry !== state.industryFilter) return false;
      if (f.stage2 && !s.uptrend_template_pass) return false;
      if (f.vcp && !s.vcp_tight) return false;
      if (f.bluedot && !s.rs_new_high_before_price) return false;
      if (f.mvp && !(s.mvp_status || "").startsWith("Green")) return false;
      if (f.ind1 && !s.is_industry_leader) return false;
      if (f.lowext && (s.ext_from_50ma_atr > 4.0 || s.is_extended)) return false;
      return true;
    });

    const field = state.sortField;
    const mult = state.sortAsc ? 1 : -1;
    filtered.sort((a, b) => {
      const va = a[field];
      const vb = b[field];
      if (typeof va === "string" || typeof vb === "string") {
        return String(va || "").localeCompare(String(vb || "")) * mult;
      }
      const na = va === null || va === undefined ? -1e9 : Number(va);
      const nb = vb === null || vb === undefined ? -1e9 : Number(vb);
      return (na - nb) * mult;
    });
    return filtered;
  }

  function buildSignalBadges(s) {
    const out = [];
    if (s.is_industry_leader) out.push(`<span class="sig-badge tag-info">Ind #1</span>`);
    if (s.rs_new_high_before_price) out.push(`<span class="sig-badge tag-info">Blue Dot</span>`);
    if (s.vcp_tight) out.push(`<span class="sig-badge tag-bull">VCP</span>`);
    if (s.pocket_pivot) out.push(`<span class="sig-badge tag-bull">PP</span>`);
    if ((s.mvp_status || "").startsWith("Green")) out.push(`<span class="sig-badge tag-bull">Full MVP</span>`);
    if (s.code_33) out.push(`<span class="sig-badge tag-bull">Code 33</span>`);
    if (s.eps_turnaround) out.push(`<span class="sig-badge tag-neutral">Turnaround</span>`);
    if (s.is_extended) out.push(`<span class="sig-badge tag-warn">EXTENDED</span>`);
    if (s.earnings_soon) out.push(`<span class="sig-badge tag-bear">Earn Soon</span>`);
    if (s.rs_trend === "Step-Down Warning") out.push(`<span class="sig-badge tag-bear">Step-Down</span>`);
    return out.join("");
  }

  function renderSma200TrendCell(s) {
    const days = Number(s.sma200_rising_days || 0);
    const tier = s.sma200_slope_tier || "Weak (<1M)";
    const s1m = s.sma200_slope_1m_pct;
    const s3m = s.sma200_slope_3m_pct;
    const tipParts = [`SMA200 連續向上 ${days} 個交易日 (${tier})`];
    if (s1m != null) tipParts.push(`1M斜率 ${s1m >= 0 ? "+" : ""}${Number(s1m).toFixed(2)}%`);
    if (s3m != null) tipParts.push(`3M斜率 ${s3m >= 0 ? "+" : ""}${Number(s3m).toFixed(2)}%`);
    const tip = escapeHtml(tipParts.join(" · "));

    let cls = "tag-neutral";
    let label = "<1M";
    if (days >= 84) {
      cls = "tag-bull";
      label = "4M+";
    } else if (days >= 63) {
      cls = "tag-bull";
      label = "3M+";
    } else if (days >= 21) {
      cls = "tag-neutral";
      label = "1M+";
    } else {
      cls = "tag-warn";
      label = "<1M";
    }
    const arrow = days > 0 ? "↑" : "→";
    return `<div title="${tip}"><span class="mono">${arrow} ${days}d</span><div style="margin-top:2px"><span class="sig-badge ${cls}">${label}</span></div></div>`;
  }

  function renderStocksTable() {
    const list = getFilteredStocks();
    const tbody = $("stocks-tbody");
    $("count-stocks").textContent = list.length;

    const anyFilter =
      !!state.searchQuery ||
      !!state.industryFilter ||
      Object.values(state.filters).some(Boolean);
    $("btn-reset-filters").classList.toggle("hidden", !anyFilter);

    if (!list.length) {
      tbody.innerHTML = `<tr><td colspan="12" class="empty-state">沒有符合目前篩選條件的個股，請放寬條件或清除篩選。</td></tr>`;
      return;
    }

    tbody.innerHTML = list
      .map((s, idx) => {
        const d1m = s.rs_delta_1m;
        const d1mStr = d1m == null ? "--" : `${d1m > 0 ? "+" : ""}${d1m}`;
        const d1mCls = d1m == null ? "delta-flat" : d1m > 0 ? "delta-pos" : d1m < 0 ? "delta-neg" : "delta-flat";
        const extCls = s.is_extended ? "delta-neg" : s.ext_from_50ma_atr <= 2.5 ? "delta-pos" : "";
        const epsStr = s.eps_turnaround ? "Turn" : fmtPct(s.latest_eps_yoy_pct, 0);
        const revStr = fmtPct(s.latest_sales_yoy_pct, 0);
        const grpTxt = s.industry_group_rank ? `Grp#${s.industry_group_rank} · ` : "";
        const s2Dot = s.uptrend_template_pass
          ? `<span class="sig-badge tag-bull">S2</span>`
          : `<span class="sig-badge tag-neutral">FAIL</span>`;

        return `<tr data-ticker="${escapeHtml(s.ticker)}" data-kind="stock">
          <td class="col-rank mono">${idx + 1}</td>
          <td>
            <div class="ticker-cell">
              <div class="ticker-top">
                <span class="ticker-sym">${escapeHtml(s.ticker)}</span>
                ${s2Dot}
              </div>
              <span class="ticker-ind" title="${escapeHtml(s.sector)} › ${escapeHtml(s.gics_industry_group || "")} › ${escapeHtml(s.industry)} (${escapeHtml(s.gics_code || "")})">${grpTxt}${escapeHtml(s.industry)}</span>
            </div>
          </td>
          <td class="num"><span class="score-pill mono ${scoreClass(s.drive_score)}">${fmtNum(s.drive_score, 1)}</span></td>
          <td class="num mono">${fmtNum(s.close, 2)}</td>
          <td class="num mono">${fmtDvol(s.avg_dollar_vol_50)}</td>
          <td class="num mono">
            <span class="rs-triplet">
              <span class="rs-val ${rsClass(s.rs_rating)}">${s.rs_rating}</span>
              <span class="muted-text">/</span>
              <span class="${rsClass(s.rs_6m || 0)}">${s.rs_6m ?? "-"}</span>
              <span class="muted-text">/</span>
              <span class="${rsClass(s.rs_3m || 0)}">${s.rs_3m ?? "-"}</span>
            </span>
          </td>
          <td class="num mono ${d1mCls}">${d1mStr}</td>
          <td class="num mono ${extCls}">${s.ext_from_50ma_atr >= 0 ? "+" : ""}${fmtNum(s.ext_from_50ma_atr, 1)}x</td>
          <td class="num">${renderSma200TrendCell(s)}</td>
          <td class="num mono">${fmtNum(s.up_down_vol_ratio_50, 2)}x</td>
          <td class="num mono">
            <div>${epsStr}</div>
            <div class="muted-text">${revStr}</div>
          </td>
          <td><div class="sig-list">${buildSignalBadges(s)}</div></td>
        </tr>`;
      })
      .join("");
  }

  // --------------------------------------------------------------------------
  // Tab 2: Official MSCI GICS Sub-Industries
  // --------------------------------------------------------------------------
  function renderIndustriesTable() {
    const list = (state.data && state.data.industries) || [];
    $("count-industries").textContent = list.length;
    const tbody = $("industries-tbody");
    if (!list.length) {
      tbody.innerHTML = `<tr><td colspan="8" class="empty-state">目前資料集尚無 MSCI GICS 行業統計。</td></tr>`;
      return;
    }

    tbody.innerHTML = list
      .map(
        (g) => `<tr data-industry="${escapeHtml(g.industry)}">
          <td class="col-rank mono">#${g.rank}</td>
          <td>
            <div><strong>${escapeHtml(g.industry)}</strong></div>
            ${g.gics_code ? `<div class="mono muted-text" style="font-size:11px">GICS ${escapeHtml(g.gics_code)}</div>` : ""}
          </td>
          <td style="font-size:12.5px;color:var(--ink-secondary)">${escapeHtml(g.gics_industry_group || "--")}</td>
          <td><span class="sig-badge tag-neutral">${escapeHtml(g.sector)}</span></td>
          <td class="num mono">${g.count}</td>
          <td class="num mono">
            <div class="ind-rs-cell">
              <div class="ind-bar"><div class="ind-bar-fill" style="width:${Math.min(100, g.avg_rs)}%"></div></div>
              <span class="rs-val ${rsClass(g.avg_rs)}">${fmtNum(g.avg_rs, 1)}</span>
            </div>
          </td>
          <td class="num mono"><strong>${fmtNum(g.avg_score, 1)}</strong></td>
          <td class="mono">
            <span class="sig-badge tag-info">${escapeHtml(g.leader)}</span>
            <span class="muted-text" style="margin-left:6px">${escapeHtml((g.top_tickers || []).slice(1, 5).join(", "))}</span>
          </td>
        </tr>`
      )
      .join("");
  }

  // --------------------------------------------------------------------------
  // Tab 3: ETFs & Top 5 Correlated Spotlight
  // --------------------------------------------------------------------------
  function renderEtfsTab() {
    const etfs = (state.data && state.data.etfs) || [];
    const corr = (state.data && state.data.correlated_etfs) || [];
    $("count-etfs").textContent = etfs.length;

    const corrSec = $("correlated-etf-section");
    if (corr.length) {
      corrSec.classList.remove("hidden");
      $("correlated-etf-grid").innerHTML = corr
        .map(
          (e) => `<article class="etf-card" data-ticker="${escapeHtml(e.ticker)}" data-kind="etf">
            <div class="etf-card-head">
              <span class="etf-card-sym">${escapeHtml(e.ticker)}</span>
              <span class="status-tag ${e.uptrend_template_pass ? "tag-bull" : "tag-warn"}">${
                e.uptrend_template_pass ? "Stage 2" : "觀察"
              }</span>
            </div>
            <div class="etf-card-theme">${escapeHtml(e.linked_industry)}</div>
            <div class="etf-card-metrics mono">
              <span>RS <strong class="${rsClass(e.rs_rating)}">${e.rs_rating}/${e.rs_6m ?? "-"}/${e.rs_3m ?? "-"}</strong></span>
              <span>${e.ext_from_50ma_atr >= 0 ? "+" : ""}${fmtNum(e.ext_from_50ma_atr, 2)} ATR</span>
            </div>
            <div class="etf-card-rationale">${escapeHtml(e.rationale)}</div>
          </article>`
        )
        .join("");
    } else {
      corrSec.classList.add("hidden");
    }

    const q = state.etfSearch.trim().toLowerCase();
    const filtered = etfs.filter((e) => {
      if (q && !e.ticker.toLowerCase().includes(q)) return false;
      if (state.etfStage2Only && !e.uptrend_template_pass) return false;
      if (state.etfVcpOnly && !e.vcp_tight) return false;
      return true;
    });

    const tbody = $("etfs-tbody");
    if (!filtered.length) {
      tbody.innerHTML = `<tr><td colspan="10" class="empty-state">目前沒有符合條件的 ETF（可取消「僅顯示 Stage 2 PASS」檢視更多）。</td></tr>`;
      return;
    }

    tbody.innerHTML = filtered
      .map(
        (e, idx) => `<tr data-ticker="${escapeHtml(e.ticker)}" data-kind="etf">
          <td class="col-rank mono">${idx + 1}</td>
          <td class="mono"><strong>${escapeHtml(e.ticker)}</strong> ${
            e.vcp_tight ? `<span class="sig-badge tag-bull" style="margin-left:4px">VCP</span>` : ""
          }</td>
          <td><span class="sig-badge ${e.uptrend_template_pass ? "tag-bull" : "tag-neutral"}">${
            e.uptrend_template_pass ? "PASS" : "FAIL"
          }</span></td>
          <td class="num mono">${fmtNum(e.close, 2)}</td>
          <td class="num mono">${fmtDvol(e.avg_dollar_vol_50)}</td>
          <td class="num mono"><span class="rs-val ${rsClass(e.rs_rating)}">${e.rs_rating}</span> / ${e.rs_6m ?? "-"} / ${e.rs_3m ?? "-"}</td>
          <td class="num mono ${e.return_12m_pct >= 0 ? "delta-pos" : "delta-neg"}">${fmtPct(e.return_12m_pct, 1)}</td>
          <td class="num mono">${e.ext_from_50ma_atr >= 0 ? "+" : ""}${fmtNum(e.ext_from_50ma_atr, 2)}x</td>
          <td><span class="sig-badge ${
            e.rs_trend === "Accelerating"
              ? "tag-bull"
              : e.rs_trend === "Step-Down Warning"
              ? "tag-bear"
              : "tag-neutral"
          }">${escapeHtml(e.rs_trend)}</span></td>
          <td class="mono muted-text" style="font-size:11.5px">${escapeHtml(e.rs_trajectory)}</td>
        </tr>`
      )
      .join("");
  }

  // --------------------------------------------------------------------------
  // Tab 4: RS Step-Down Warnings
  // --------------------------------------------------------------------------
  function renderStepDownsTab() {
    const list = (state.data && state.data.step_downs) || [];
    $("count-stepdowns").textContent = list.length;
    const tbody = $("stepdowns-tbody");
    if (!list.length) {
      tbody.innerHTML = `<tr><td colspan="8" class="empty-state">目前掃描結果中沒有 RS 階梯下滑警示個股。</td></tr>`;
      return;
    }

    tbody.innerHTML = list
      .map(
        (d, idx) => `<tr data-ticker="${escapeHtml(d.ticker)}" data-kind="stepdown">
          <td class="col-rank mono">${idx + 1}</td>
          <td class="mono"><strong>${escapeHtml(d.ticker)}</strong></td>
          <td class="num mono">${fmtNum(d.close, 2)}</td>
          <td class="num mono">${fmtDvol(d.avg_dollar_vol_50)}</td>
          <td class="num mono ${d.return_12m_pct >= 0 ? "delta-pos" : "delta-neg"}">${fmtPct(d.return_12m_pct, 1)}</td>
          <td class="num mono">${d.rs_rating} / ${d.rs_6m ?? "-"} / ${d.rs_3m ?? "-"}</td>
          <td class="num mono"><span class="sig-badge tag-bear">${d.rs_delta_1m}</span></td>
          <td class="mono" style="font-size:12px">${escapeHtml(d.rs_trajectory)}</td>
        </tr>`
      )
      .join("");
  }

  // --------------------------------------------------------------------------
  // Side Detail Drawer + Interactive 60-Day SVG RS Chart
  // --------------------------------------------------------------------------
  function renderRsChart(ticker) {
    const box = $("rs-chart-box");
    const readout = $("rs-chart-readout");
    const hist = state.data && state.data.rs_history;
    const dates = (hist && hist.dates) || [];
    const pts = (hist && hist.series && hist.series[ticker]) || null;

    if (!pts || !dates.length) {
      box.innerHTML = `<div class="empty-state" style="padding:48px 12px">此標的無 60 日滾動 RS 歷史資料</div>`;
      readout.textContent = "";
      return;
    }

    // Collect valid points
    const valid = [];
    for (let i = 0; i < dates.length; i++) {
      const p = pts[i];
      if (p && (p[0] != null || p[1] != null || p[2] != null)) {
        valid.push({ date: dates[i], r12: p[0], r6: p[1], r3: p[2] });
      }
    }
    if (valid.length < 2) {
      box.innerHTML = `<div class="empty-state" style="padding:48px 12px">歷史資料點不足，無法繪製曲線</div>`;
      readout.textContent = "";
      return;
    }

    const W = 490;
    const H = 165;
    const padL = 32;
    const padR = 12;
    const padT = 12;
    const padB = 22;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const xOf = (i) => padL + (i / (valid.length - 1)) * plotW;
    const yOf = (val) => padT + ((100 - Math.max(0, Math.min(100, val))) / 100) * plotH;

    const buildPath = (key) => {
      let d = "";
      valid.forEach((p, i) => {
        if (p[key] == null) return;
        d += `${d ? "L" : "M"}${xOf(i).toFixed(1)},${yOf(p[key]).toFixed(1)}`;
      });
      return d;
    };

    const y80 = yOf(80).toFixed(1);
    const y50 = yOf(50).toFixed(1);
    const firstDt = valid[0].date.slice(5);
    const midDt = valid[Math.floor(valid.length / 2)].date.slice(5);
    const lastDt = valid[valid.length - 1].date.slice(5);

    box.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" id="rs-svg" role="img" aria-label="${escapeHtml(ticker)} 60日滾動 RS 圖表">
        <line x1="${padL}" y1="${y80}" x2="${W - padR}" y2="${y80}" stroke="#94a3b8" stroke-dasharray="4 3" stroke-width="1" />
        <line x1="${padL}" y1="${y50}" x2="${W - padR}" y2="${y50}" stroke="#e2e8f0" stroke-width="1" />
        <text x="4" y="${Number(y80) + 3}" fill="#64748b" font-size="10" font-family="JetBrains Mono, monospace">80</text>
        <text x="4" y="${Number(y50) + 3}" fill="#94a3b8" font-size="10" font-family="JetBrains Mono, monospace">50</text>
        <text x="4" y="${padT + 8}" fill="#94a3b8" font-size="10" font-family="JetBrains Mono, monospace">99</text>
        <path d="${buildPath("r3")}" fill="none" stroke="#b06500" stroke-width="1.5" stroke-dasharray="3 2" opacity="0.85" />
        <path d="${buildPath("r6")}" fill="none" stroke="#0b7251" stroke-width="1.8" opacity="0.9" />
        <path d="${buildPath("r12")}" fill="none" stroke="#1d4ed8" stroke-width="2.4" />
        <line id="rs-crosshair" x1="0" y1="${padT}" x2="0" y2="${H - padB}" stroke="#0f172a" stroke-width="1" stroke-dasharray="2 2" opacity="0" />
        <circle id="rs-dot-12" cx="0" cy="0" r="4" fill="#1d4ed8" stroke="#fff" stroke-width="1.5" opacity="0" />
        <text x="${padL}" y="${H - 4}" fill="#64748b" font-size="10" font-family="JetBrains Mono, monospace">${firstDt}</text>
        <text x="${(padL + plotW / 2).toFixed(0)}" y="${H - 4}" text-anchor="middle" fill="#64748b" font-size="10" font-family="JetBrains Mono, monospace">${midDt}</text>
        <text x="${W - padR}" y="${H - 4}" text-anchor="end" fill="#64748b" font-size="10" font-family="JetBrains Mono, monospace">${lastDt}</text>
        <rect id="rs-hit" x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="transparent" style="cursor:crosshair" />
      </svg>
    `;

    const last = valid[valid.length - 1];
    const showPoint = (p, idx) => {
      readout.textContent = `${p.date}  |  RS 12M: ${p.r12 ?? "-"}  ·  RS 6M: ${p.r6 ?? "-"}  ·  RS 3M: ${p.r3 ?? "-"}`;
      const ch = $("rs-crosshair");
      const dot = $("rs-dot-12");
      if (ch && dot && idx != null) {
        const cx = xOf(idx).toFixed(1);
        ch.setAttribute("x1", cx);
        ch.setAttribute("x2", cx);
        ch.setAttribute("opacity", "0.55");
        if (p.r12 != null) {
          dot.setAttribute("cx", cx);
          dot.setAttribute("cy", yOf(p.r12).toFixed(1));
          dot.setAttribute("opacity", "1");
        }
      }
    };
    showPoint(last, valid.length - 1);

    const hit = $("rs-hit");
    const svg = $("rs-svg");
    hit.addEventListener("mousemove", (ev) => {
      const rect = svg.getBoundingClientRect();
      const relX = ((ev.clientX - rect.left) / rect.width) * W;
      const frac = Math.max(0, Math.min(1, (relX - padL) / plotW));
      const idx = Math.round(frac * (valid.length - 1));
      showPoint(valid[idx], idx);
    });
  }

  function renderVcpChart(ticker, stockObj) {
    const sec = $("vcp-chart-section");
    const box = $("vcp-chart-box");
    const badge = $("vcp-chart-badge");
    const chipsEl = $("vcp-meta-chips");
    if (!sec || !box) return;

    const chart = state.data && state.data.vcp_charts ? state.data.vcp_charts[ticker] : null;
    if (!chart || !Array.isArray(chart.c) || chart.c.length < 10) {
      sec.classList.add("hidden");
      return;
    }
    sec.classList.remove("hidden");

    const isPass = !!(chart.pass || (stockObj && stockObj.vcp_classic_pass));
    const waves = Array.isArray(chart.waves) ? chart.waves : [];
    const tCount = waves.length || (stockObj && stockObj.vcp_t_count) || 0;

    badge.textContent = isPass ? `VCP PASS · ${tCount}T` : tCount >= 2 ? `收斂觀察 · ${tCount}T` : "未達 VCP";
    badge.className = `sig-badge ${isPass ? "tag-bull" : tCount >= 2 ? "tag-info" : "tag-neutral"}`;

    const depths = waves.length
      ? waves.map((w) => `${Number(w.d).toFixed(1)}%`).join(" → ")
      : (stockObj && stockObj.vcp_depths) || "--";
    const pivotVal = chart.pivot != null ? Number(chart.pivot) : stockObj && stockObj.vcp_pivot;
    const stopVal = chart.stop != null ? Number(chart.stop) : stockObj && stockObj.vcp_stop_ref;
    const distPct = stockObj && stockObj.vcp_dist_pivot_pct != null ? Number(stockObj.vcp_dist_pivot_pct) : null;
    const riskPct = stockObj && stockObj.vcp_risk_pct != null ? Number(stockObj.vcp_risk_pct) : null;

    const chipItems = [];
    chipItems.push(`<span class="vcp-chip">收縮: <strong class="mono">${escapeHtml(depths)}</strong></span>`);
    if (pivotVal != null) {
      const distStr = distPct != null ? ` (${distPct >= 0 ? "+" : ""}${distPct.toFixed(1)}%)` : "";
      chipItems.push(`<span class="vcp-chip">Pivot: <strong class="mono">$${fmtNum(pivotVal, 2)}${distStr}</strong></span>`);
    }
    if (stopVal != null) {
      const rStr = riskPct != null ? ` (-${riskPct.toFixed(1)}%)` : "";
      chipItems.push(`<span class="vcp-chip">Stop: <strong class="mono">$${fmtNum(stopVal, 2)}${rStr}</strong></span>`);
    }
    chipItems.push(`<span class="vcp-chip">縮量: <strong>${chart.vol_ok ? "Yes ✓" : "—"}</strong></span>`);
    chipItems.push(`<span class="vcp-chip">Base: <strong class="mono">${chart.base_days || 0}d</strong></span>`);
    chipsEl.innerHTML = chipItems.join("");

    // SVG layout
    const W = 460;
    const H = 195;
    const padL = 8;
    const padR = 54;
    const padT = 18;
    const padB = 22;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const highs = chart.h || chart.c;
    const lows = chart.l || chart.c;
    const closes = chart.c;
    const dates = chart.dates || [];
    const n = closes.length;

    let minP = Math.min(...lows);
    let maxP = Math.max(...highs);
    if (pivotVal != null) maxP = Math.max(maxP, pivotVal);
    if (stopVal != null) minP = Math.min(minP, stopVal);
    const span = Math.max(maxP - minP, minP * 0.02, 0.01);
    minP -= span * 0.08;
    maxP += span * 0.12;
    const ySpan = maxP - minP;

    const xOf = (i) => padL + (n > 1 ? (i / (n - 1)) * plotW : plotW / 2);
    const yOf = (p) => padT + ((maxP - p) / ySpan) * plotH;

    // Subtle high-low range polygon
    const upperPts = highs.map((p, i) => `${xOf(i).toFixed(1)},${yOf(p).toFixed(1)}`);
    const lowerPts = lows
      .slice()
      .reverse()
      .map((p, i) => `${xOf(n - 1 - i).toFixed(1)},${yOf(p).toFixed(1)}`);
    const bandPoly = [...upperPts, ...lowerPts].join(" ");

    // Close line path
    const closePath = closes
      .map((p, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yOf(p).toFixed(1)}`)
      .join(" ");

    // Contraction wave overlays (T1, T2, T3...)
    const waveColors = ["#6366f1", "#0ea5e9", "#10b981", "#f59e0b", "#ec4899"];
    const waveSvg = waves
      .map((w, idx) => {
        const col = waveColors[idx % waveColors.length];
        const x1 = xOf(Math.max(0, Math.min(n - 1, w.pi)));
        const y1 = yOf(w.pp);
        const x2 = xOf(Math.max(0, Math.min(n - 1, w.ti)));
        const y2 = yOf(w.tp);
        const xm = (x1 + x2) / 2;
        const ym = Math.min(y1, y2) - 4;
        return `
          <line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${col}" stroke-width="2" stroke-opacity="0.85" />
          <circle cx="${x1.toFixed(1)}" cy="${y1.toFixed(1)}" r="2.8" fill="${col}" />
          <circle cx="${x2.toFixed(1)}" cy="${y2.toFixed(1)}" r="2.8" fill="${col}" />
          <text x="${xm.toFixed(1)}" y="${Math.max(11, ym).toFixed(1)}" text-anchor="middle" font-size="9.5" font-weight="600" fill="${col}">${escapeHtml(w.label)} -${Number(w.d).toFixed(0)}%</text>
        `;
      })
      .join("");

    // Pivot neckline (horizontal dashed blue)
    let pivotSvg = "";
    if (pivotVal != null) {
      const py = yOf(pivotVal);
      pivotSvg = `
        <line x1="${padL}" y1="${py.toFixed(1)}" x2="${W - padR}" y2="${py.toFixed(1)}" stroke="#2563eb" stroke-width="1.5" stroke-dasharray="4 3" />
        <text x="${(W - padR + 4).toFixed(1)}" y="${(py + 3).toFixed(1)}" font-size="9.5" font-weight="600" fill="#2563eb">$${Number(pivotVal).toFixed(2)}</text>
      `;
    }

    // Stop reference (horizontal dashed rose)
    let stopSvg = "";
    if (stopVal != null) {
      const sy = yOf(stopVal);
      stopSvg = `
        <line x1="${padL}" y1="${sy.toFixed(1)}" x2="${W - padR}" y2="${sy.toFixed(1)}" stroke="#dc2626" stroke-width="1.2" stroke-dasharray="3 3" stroke-opacity="0.8" />
        <text x="${(W - padR + 4).toFixed(1)}" y="${(sy + 3).toFixed(1)}" font-size="9" fill="#dc2626">$${Number(stopVal).toFixed(2)}</text>
      `;
    }

    const startLbl = dates[0] ? dates[0].slice(5) : "";
    const endLbl = dates[n - 1] ? dates[n - 1].slice(5) : "";

    box.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" role="img" aria-label="${escapeHtml(ticker)} VCP 逐浪收縮與頸線圖">
        <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="none" stroke="rgba(148,163,184,0.2)" />
        <polygon points="${bandPoly}" fill="rgba(100,116,139,0.12)" />
        <path d="${closePath}" fill="none" stroke="#0f172a" stroke-width="1.6" stroke-linejoin="round" />
        ${waveSvg}
        ${pivotSvg}
        ${stopSvg}
        <text x="${padL}" y="${H - 5}" font-size="9.5" fill="#64748b">${escapeHtml(startLbl)}</text>
        <text x="${W - padR}" y="${H - 5}" text-anchor="end" font-size="9.5" fill="#64748b">${escapeHtml(endLbl)}</text>
      </svg>
    `;
  }

  function openDetailDrawer(ticker, kind) {
    const stocks = (state.data && state.data.stocks) || [];
    const etfs = (state.data && state.data.etfs) || [];
    const stepdowns = (state.data && state.data.step_downs) || [];

    const stockObj = stocks.find((x) => x.ticker === ticker);
    const etfObj = etfs.find((x) => x.ticker === ticker);
    const sdObj = stepdowns.find((x) => x.ticker === ticker);

    $("drawer-title").textContent = ticker;
    const scoreEl = $("drawer-score");

    if (stockObj && kind !== "etf") {
      scoreEl.textContent = `DRIVE ${fmtNum(stockObj.drive_score, 1)}`;
      scoreEl.className = `drawer-score-badge mono ${scoreClass(stockObj.drive_score)}`;
      $("drawer-subtitle").textContent = `${stockObj.sector} · ${stockObj.industry}${
        stockObj.industry_group_rank ? ` (Grp#${stockObj.industry_group_rank}, 產業內 #${stockObj.industry_stock_rank || "-"})` : ""
      }`;

      const epsHist = (stockObj.eps_yoy_history || []).map((v) => fmtPct(v, 1)).join(" → ") || "N/A";
      const revHist = (stockObj.sales_yoy_history || []).map((v) => fmtPct(v, 1)).join(" → ") || "N/A";
      const mrgHist = (stockObj.margin_history || []).map((v) => fmtPct(v, 1, false)).join(" → ") || "N/A";

      renderVcpChart(ticker, stockObj);

      const vcpClassicStr = stockObj.vcp_t_count
        ? `${stockObj.vcp_classic_pass ? "PASS ✓" : "形成中"} · ${stockObj.vcp_t_count}T (${stockObj.vcp_depths || "--"})`
        : "N/A";
      const vcpPivotStr =
        stockObj.vcp_pivot != null
          ? `$${fmtNum(stockObj.vcp_pivot, 2)} (${stockObj.vcp_dist_pivot_pct != null ? (stockObj.vcp_dist_pivot_pct >= 0 ? "+" : "") + fmtNum(stockObj.vcp_dist_pivot_pct, 1) + "%" : "--"})`
          : "N/A";

      $("drawer-pillars").innerHTML = `
        <div class="pillar-block">
          <h4>D — 價格結構與均線排列（Stage 2）</h4>
          <div class="kv-grid">
            <div class="kv-item"><span class="kv-k">Stage 2 檢核</span><span class="kv-v">${stockObj.uptrend_template_pass ? "PASS ✓" : "FAIL"}</span></div>
            <div class="kv-item"><span class="kv-k">最新收盤價</span><span class="kv-v mono">$${fmtNum(stockObj.close, 2)}</span></div>
            <div class="kv-item"><span class="kv-k">50 / 150 / 200 MA</span><span class="kv-v mono">${fmtNum(stockObj.sma_50, 1)} / ${fmtNum(stockObj.sma_150, 1)} / ${fmtNum(stockObj.sma_200, 1)}</span></div>
            <div class="kv-item"><span class="kv-k">200MA 連續上升</span><span class="kv-v mono">↑ ${stockObj.sma200_rising_days || 0}d (${escapeHtml(stockObj.sma200_slope_tier || "Weak (<1M)")})</span></div>
            <div class="kv-item"><span class="kv-k">距 52 週高 / 低點</span><span class="kv-v mono">-${fmtNum(stockObj.dist_from_52w_high_pct, 1)}% / +${fmtNum(stockObj.above_52w_low_pct, 0)}%</span></div>
            <div class="kv-item"><span class="kv-k">50 日均成交額</span><span class="kv-v mono">${fmtDvol(stockObj.avg_dollar_vol_50)}</span></div>
          </div>
        </div>

        <div class="pillar-block">
          <h4>R — Rank-of-Ranks 相對強度與路徑平滑度</h4>
          <div class="kv-grid">
            <div class="kv-item"><span class="kv-k">RS 12M / 6M / 3M</span><span class="kv-v mono">${stockObj.rs_rating} / ${stockObj.rs_6m ?? "-"} / ${stockObj.rs_3m ?? "-"}</span></div>
            <div class="kv-item"><span class="kv-k">RS 趨勢狀態</span><span class="kv-v">${escapeHtml(stockObj.rs_trend)}</span></div>
            <div class="kv-item"><span class="kv-k">Frog-in-the-Pan</span><span class="kv-v mono">${escapeHtml(stockObj.fip_label)} (${stockObj.fip_id != null ? fmtNum(stockObj.fip_id, 2) : "N/A"})</span></div>
            <div class="kv-item"><span class="kv-k">RS 領先創高 (Blue Dot)</span><span class="kv-v">${stockObj.rs_new_high_before_price ? "Yes (Blue Dot)" : stockObj.rs_line_new_high ? "RS Line High" : "No"}</span></div>
          </div>
          <div class="muted-text mono" style="margin-top:8px">${escapeHtml(stockObj.rs_trajectory)}</div>
        </div>

        <div class="pillar-block">
          <h4>I — MSCI GICS® 行業分類</h4>
          <div class="kv-grid">
            <div class="kv-item"><span class="kv-k">GICS 板塊 (Sector)</span><span class="kv-v">${escapeHtml(stockObj.sector)}</span></div>
            <div class="kv-item"><span class="kv-k">GICS 行業組 (Group)</span><span class="kv-v">${escapeHtml(stockObj.gics_industry_group || "Unknown")}</span></div>
            <div class="kv-item"><span class="kv-k">GICS 行業 (74)</span><span class="kv-v">${escapeHtml(stockObj.industry)}</span></div>
            <div class="kv-item"><span class="kv-k">GICS 6 碼代碼</span><span class="kv-v mono">${escapeHtml(stockObj.gics_code || "N/A")}</span></div>
          </div>
        </div>

        <div class="pillar-block">
          <h4>V — 量價收斂、籌碼與乖離風控</h4>
          <div class="kv-grid">
            <div class="kv-item"><span class="kv-k">MVP Ants 訊號</span><span class="kv-v">${escapeHtml(stockObj.mvp_status)}</span></div>
            <div class="kv-item"><span class="kv-k">50 日上漲/下跌量比</span><span class="kv-v mono">${fmtNum(stockObj.up_down_vol_ratio_50, 2)}x</span></div>
            <div class="kv-item"><span class="kv-k">VCP Tight (代理)</span><span class="kv-v mono">${stockObj.vcp_tight ? "PASS" : "No"} (10dRng ${fmtNum(stockObj.range_10d_pct, 1)}%, VDU ${fmtNum(stockObj.vdu_ratio, 2)})</span></div>
            <div class="kv-item"><span class="kv-k">正統 VCP 浪數</span><span class="kv-v mono">${escapeHtml(vcpClassicStr)}</span></div>
            <div class="kv-item"><span class="kv-k">Pivot 頸線 (距今)</span><span class="kv-v mono">${escapeHtml(vcpPivotStr)}</span></div>
            <div class="kv-item"><span class="kv-k">Pocket Pivot</span><span class="kv-v">${stockObj.pocket_pivot ? "Yes ✓" : "No"}</span></div>
            <div class="kv-item"><span class="kv-k">50MA / 21EMA 乖離</span><span class="kv-v mono">${fmtNum(stockObj.ext_from_50ma_atr, 1)} / ${fmtNum(stockObj.ext_from_21ema_atr, 1)} ATR ${stockObj.is_extended ? "(高乖離警示)" : ""}</span></div>
            <div class="kv-item"><span class="kv-k">14 日 ATR 波動率</span><span class="kv-v mono">${fmtNum(stockObj.atr_pct, 2)}%</span></div>
          </div>
        </div>

        <div class="pillar-block">
          <h4>E — 季度基本面與資料來源</h4>
          <div class="kv-grid">
            <div class="kv-item"><span class="kv-k">最新季 EPS YoY</span><span class="kv-v mono">${stockObj.eps_turnaround ? "Turnaround (轉虧為盈)" : fmtPct(stockObj.latest_eps_yoy_pct, 1)}</span></div>
            <div class="kv-item"><span class="kv-k">最新季營收 YoY</span><span class="kv-v mono">${fmtPct(stockObj.latest_sales_yoy_pct, 1)}</span></div>
            <div class="kv-item"><span class="kv-k">Code 33 加速</span><span class="kv-v">${stockObj.code_33 ? "PASS ✓" : "No"}</span></div>
            <div class="kv-item"><span class="kv-k">資料來源</span><span class="kv-v mono">${escapeHtml(stockObj.fundamentals_provider)}</span></div>
          </div>
          <div class="muted-text mono" style="margin-top:8px">EPS 趨勢：${epsHist}</div>
          <div class="muted-text mono" style="margin-top:4px">營收趨勢：${revHist}</div>
          <div class="muted-text mono" style="margin-top:4px">營益率：${mrgHist}</div>
        </div>
      `;
    } else if (etfObj) {
      const vcpSec = $("vcp-chart-section");
      if (vcpSec) vcpSec.classList.add("hidden");
      scoreEl.textContent = `ETF RS ${etfObj.rs_rating}`;
      scoreEl.className = `drawer-score-badge mono ${etfObj.uptrend_template_pass ? "score-high" : "score-mid"}`;
      $("drawer-subtitle").textContent = `Pool 2 獨立 ETF / ETN 群組 · ${etfObj.rs_trend}`;
      $("drawer-pillars").innerHTML = `
        <div class="pillar-block">
          <h4>ETF 技術結構與動能指標</h4>
          <div class="kv-grid">
            <div class="kv-item"><span class="kv-k">Stage 2 排列</span><span class="kv-v">${etfObj.uptrend_template_pass ? "PASS ✓" : "FAIL"}</span></div>
            <div class="kv-item"><span class="kv-k">最新收盤價</span><span class="kv-v mono">$${fmtNum(etfObj.close, 2)}</span></div>
            <div class="kv-item"><span class="kv-k">RS 12M / 6M / 3M</span><span class="kv-v mono">${etfObj.rs_rating} / ${etfObj.rs_6m ?? "-"} / ${etfObj.rs_3m ?? "-"}</span></div>
            <div class="kv-item"><span class="kv-k">12 個月漲幅</span><span class="kv-v mono">${fmtPct(etfObj.return_12m_pct, 1)}</span></div>
            <div class="kv-item"><span class="kv-k">50 日均成交額</span><span class="kv-v mono">${fmtDvol(etfObj.avg_dollar_vol_50)}</span></div>
            <div class="kv-item"><span class="kv-k">距 50MA 乖離</span><span class="kv-v mono">${fmtNum(etfObj.ext_from_50ma_atr, 2)} ATR</span></div>
            <div class="kv-item"><span class="kv-k">VCP Tight</span><span class="kv-v">${etfObj.vcp_tight ? "Yes ✓" : "No"}</span></div>
            <div class="kv-item"><span class="kv-k">技術初篩分</span><span class="kv-v mono">${fmtNum(etfObj.tech_score, 1)}</span></div>
          </div>
        </div>
      `;
    } else if (sdObj) {
      scoreEl.textContent = `1M ${sdObj.rs_delta_1m}`;
      scoreEl.className = "drawer-score-badge mono tag-bear";
      $("drawer-subtitle").textContent = "前任領漲股出現 RS 階梯式下滑警示";
      $("drawer-pillars").innerHTML = `
        <div class="pillar-block">
          <h4>轉弱風險剖析</h4>
          <div class="kv-grid">
            <div class="kv-item"><span class="kv-k">最新收盤價</span><span class="kv-v mono">$${fmtNum(sdObj.close, 2)}</span></div>
            <div class="kv-item"><span class="kv-k">50 日均成交額</span><span class="kv-v mono">${fmtDvol(sdObj.avg_dollar_vol_50)}</span></div>
            <div class="kv-item"><span class="kv-k">RS 12M / 6M / 3M</span><span class="kv-v mono">${sdObj.rs_rating} / ${sdObj.rs_6m ?? "-"} / ${sdObj.rs_3m ?? "-"}</span></div>
            <div class="kv-item"><span class="kv-k">12 個月報酬</span><span class="kv-v mono">${fmtPct(sdObj.return_12m_pct, 1)}</span></div>
          </div>
          <div class="muted-text mono" style="margin-top:8px">${escapeHtml(sdObj.rs_trajectory)}</div>
        </div>
      `;
    }

    renderRsChart(ticker);
    $("drawer-backdrop").classList.remove("hidden");
    $("detail-drawer").classList.remove("hidden");
  }

  function closeDetailDrawer() {
    $("drawer-backdrop").classList.add("hidden");
    $("detail-drawer").classList.add("hidden");
  }

  // --------------------------------------------------------------------------
  // Load & Apply Complete Dataset
  // --------------------------------------------------------------------------
  function applyDataset(data, jobId = null) {
    state.data = data;
    state.activeJobId = jobId;
    state.industryFilter = "";
    renderMarket(data);
    populateIndustryDropdown(data.industries || []);
    renderStocksTable();
    renderIndustriesTable();
    renderEtfsTab();
    renderStepDownsTab();
  }

  async function loadInitialSnapshot() {
    try {
      const resp = await fetch("/api/snapshot");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      state.snapshotData = data;
      applyDataset(data, null);
      refreshExternalBreadth();
    } catch (err) {
      $("dataset-subtitle").textContent = `無法載入全美股快照：${err.message}`;
    }
  }

  async function refreshExternalBreadth() {
    try {
      const resp = await fetch("/api/breadth");
      if (!resp.ok) return;
      const ext = await resp.json();
      if (ext && (ext.ma_breadth || ext.market_breadth)) {
        renderExternalBreadth(ext);
      }
    } catch (_) {
      // Keep snapshot fallback quietly if external refresh fails
    }
  }

  // --------------------------------------------------------------------------
  // Live Cloud Run Screening Flow
  // --------------------------------------------------------------------------
  async function runLiveScan(ev) {
    ev.preventDefault();
    const statusBox = $("scan-status-box");
    const statusText = $("scan-status-text");
    const spinner = $("scan-spinner");
    const runBtn = $("btn-run-scan");

    const payload = {
      mode: state.scanMode,
      tickers: $("input-tickers").value.trim(),
      benchmark: $("input-benchmark").value,
      min_price: parseFloat($("input-min-price").value) || 0,
      min_dollar_vol: (parseFloat($("input-min-dvol").value) || 0) * 1_000_000,
      max_fundamentals: parseInt($("input-max-fund").value, 10) || 50,
      fundamentals_provider: $("input-provider").value,
    };

    statusBox.classList.remove("hidden", "error");
    spinner.classList.remove("hidden");
    statusText.textContent = "已送出即時掃描請求…";
    runBtn.disabled = true;

    try {
      const startResp = await fetch("/api/screen", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const startJson = await startResp.json();
      if (!startResp.ok) {
        throw new Error(startJson.detail || `HTTP ${startResp.status}`);
      }

      const jobId = startJson.job_id;
      while (true) {
        await new Promise((r) => setTimeout(r, 1500));
        const pollResp = await fetch(`/api/jobs/${jobId}`);
        const pollJson = await pollResp.json();
        if (!pollResp.ok) throw new Error(pollJson.detail || `HTTP ${pollResp.status}`);

        statusText.textContent = `${pollJson.message} (${pollJson.elapsed_seconds}s)`;

        if (pollJson.status === "completed" && pollJson.result) {
          spinner.classList.add("hidden");
          applyDataset(pollJson.result, jobId);
          switchTab("stocks");
          setTimeout(() => $("scan-panel").classList.add("hidden"), 900);
          break;
        }
        if (pollJson.status === "error") {
          throw new Error(pollJson.error || "掃描執行失敗");
        }
      }
    } catch (err) {
      spinner.classList.add("hidden");
      statusBox.classList.add("error");
      statusText.textContent = `錯誤：${err.message}`;
    } finally {
      runBtn.disabled = false;
    }
  }

  // --------------------------------------------------------------------------
  // Navigation & Event Wiring
  // --------------------------------------------------------------------------
  function switchTab(tabName) {
    state.activeTab = tabName;
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `panel-${tabName}`);
    });
  }

  function wireEvents() {
    // Tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    // Live Scan panel toggle
    $("btn-toggle-scan").addEventListener("click", () => {
      $("scan-panel").classList.toggle("hidden");
    });
    $("btn-close-scan").addEventListener("click", () => {
      $("scan-panel").classList.add("hidden");
    });
    $("btn-back-snapshot").addEventListener("click", () => {
      if (state.snapshotData) applyDataset(state.snapshotData, null);
    });
    $("btn-export-csv").addEventListener("click", () => {
      const url = state.activeJobId
        ? `/api/export/csv?job_id=${encodeURIComponent(state.activeJobId)}`
        : "/api/export/csv";
      window.location.href = url;
    });

    // Scan mode segmented buttons
    $("mode-selector").addEventListener("click", (ev) => {
      const btn = ev.target.closest(".seg-btn");
      if (!btn) return;
      state.scanMode = btn.dataset.mode;
      document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      $("custom-tickers-row").classList.toggle("hidden", state.scanMode !== "custom");
    });

    // Quick-fill ticker chips
    document.querySelectorAll(".chip-link").forEach((chip) => {
      chip.addEventListener("click", () => {
        $("input-tickers").value = chip.dataset.tickers;
      });
    });

    $("live-scan-form").addEventListener("submit", runLiveScan);

    // Stock search & filters
    $("stock-search").addEventListener("input", (ev) => {
      state.searchQuery = ev.target.value;
      renderStocksTable();
    });
    $("industry-filter").addEventListener("change", (ev) => {
      state.industryFilter = ev.target.value;
      renderStocksTable();
    });
    $("stock-filters").addEventListener("click", (ev) => {
      const chip = ev.target.closest(".filter-chip");
      if (!chip) return;
      const key = chip.dataset.filter;
      state.filters[key] = !state.filters[key];
      chip.classList.toggle("active", state.filters[key]);
      renderStocksTable();
    });
    $("btn-reset-filters").addEventListener("click", () => {
      state.searchQuery = "";
      state.industryFilter = "";
      $("stock-search").value = "";
      $("industry-filter").value = "";
      Object.keys(state.filters).forEach((k) => (state.filters[k] = false));
      document.querySelectorAll("#stock-filters .filter-chip").forEach((c) => c.classList.remove("active"));
      renderStocksTable();
    });

    // Table sorting
    document.querySelectorAll("#stocks-table th.sortable").forEach((th) => {
      th.addEventListener("click", () => {
        const field = th.dataset.sort;
        if (state.sortField === field) {
          state.sortAsc = !state.sortAsc;
        } else {
          state.sortField = field;
          state.sortAsc = field === "ticker";
        }
        document.querySelectorAll("#stocks-table th.sortable").forEach((h) => {
          h.classList.remove("active-sort", "asc");
          if (h.dataset.sort === state.sortField) {
            h.classList.add("active-sort");
            if (state.sortAsc) h.classList.add("asc");
          }
        });
        renderStocksTable();
      });
    });

    // ETF search & chips
    $("etf-search").addEventListener("input", (ev) => {
      state.etfSearch = ev.target.value;
      renderEtfsTab();
    });
    $("etf-stage2-only").addEventListener("click", (ev) => {
      state.etfStage2Only = !state.etfStage2Only;
      ev.currentTarget.classList.toggle("active", state.etfStage2Only);
      renderEtfsTab();
    });
    $("etf-vcp-only").addEventListener("click", (ev) => {
      state.etfVcpOnly = !state.etfVcpOnly;
      ev.currentTarget.classList.toggle("active", state.etfVcpOnly);
      renderEtfsTab();
    });

    // Click row -> Open Detail Drawer
    const handleTickerClick = (ev) => {
      const target = ev.target.closest("[data-ticker]");
      if (!target) return;
      openDetailDrawer(target.dataset.ticker, target.dataset.kind || "stock");
    };
    $("stocks-tbody").addEventListener("click", handleTickerClick);
    $("etfs-tbody").addEventListener("click", handleTickerClick);
    $("correlated-etf-grid").addEventListener("click", handleTickerClick);
    $("stepdowns-tbody").addEventListener("click", handleTickerClick);

    // Click industry row -> jump to filtered Stocks tab
    $("industries-tbody").addEventListener("click", (ev) => {
      const row = ev.target.closest("tr[data-industry]");
      if (!row) return;
      state.industryFilter = row.dataset.industry;
      $("industry-filter").value = state.industryFilter;
      renderStocksTable();
      switchTab("stocks");
    });

    // Drawer close
    $("btn-close-drawer").addEventListener("click", closeDetailDrawer);
    $("drawer-backdrop").addEventListener("click", closeDetailDrawer);
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") closeDetailDrawer();
    });
  }

  wireEvents();
  loadInitialSnapshot();
})();
