// @ecogym/dsh-plugin, browser half: the 生态进化 panel of the DSH web app.
//
// A row in the sidebar's global panel list opens the panel in DSH's main column (the slot keyed "ecogym").
// Everything shown comes from the ecogym service through the host half's same-origin proxy at /api/ecogym/.
// Rendered with DSH's own primitives and design tokens; plain React (no build step), so it stays one file.
//
// Sections, in order: style · data (the Api table of every call, api(), useResource polling, catalog, model
// routes) · toasts · formatting and status labels · primitives · backend state · evolution runs (list, run
// page and its cards) · new evolution · episodes · experts · training data · tasks · about (the 介绍 page) ·
// panel (top bar, navigation, registration). docs/architecture.md describes the layers behind it.
window.__ModuleLoader__.load({
  id: "@ecogym/dsh-plugin",
  factory: (require) => {
    const module = { exports: {} };
    const exports = module.exports;
    Object.defineProperty(exports, Symbol.toStringTag, { value: "Module" });

    const React = require("react");
    let P = {};
    try {
      P = require("@deepseek-ai/dsh-client-ui-primitives") || {};
    } catch {
      P = {};
    }
    const { useState, useEffect, useRef, useMemo, useCallback } = React;
    const h = React.createElement;
    const Fragment = React.Fragment;

    const PANEL = "ecogym";
    const API = "/api/ecogym/";
    const MINUS = "−";
    let host = null; // the client plugin context (DSH remote services for the model list)

    /* ---- style ------------------------------------------------------------------------------------------- */

    const css = `
.eg{--eg-fill:var(--dsw-alias-bg-module-platform,var(--dsw-alias-bg-layer-1));height:100%;display:flex;flex-direction:column;min-height:0;background:var(--dsw-alias-bg-base);color:var(--dsw-alias-label-primary);font-family:var(--dsw-font-family,inherit);font-size:14px;line-height:1.5;position:relative}
.eg *{box-sizing:border-box}
.eg a{color:var(--dsw-alias-link,var(--dsw-alias-state-business-primary));text-decoration:none}
.eg a:hover{text-decoration:underline}
.eg-bar{flex:none;height:56px;display:flex;align-items:center;gap:12px;padding:0 20px 0 24px;border-bottom:.5px solid var(--dsw-alias-border-l2)}
.eg-brand{display:inline-flex;align-items:center;gap:8px;font-size:15px;font-weight:600;white-space:nowrap}
.eg-tabs{display:flex;gap:2px;margin-left:12px;min-width:0;overflow-x:auto}
.eg-tab{height:30px;padding:0 12px;border:0;border-radius:15px;background:transparent;color:var(--dsw-alias-label-secondary);font:inherit;font-size:13px;cursor:pointer;white-space:nowrap;display:inline-flex;align-items:center;gap:6px}
.eg-tab:hover{background:var(--dsw-alias-interactive-bg-hover)}
.eg-tab[aria-current=page]{background:var(--dsw-alias-interactive-bg-active);color:var(--dsw-alias-label-primary);font-weight:500}
.eg-count{min-width:18px;height:18px;padding:0 5px;border-radius:9px;background:var(--dsw-alias-state-warn-primary);color:#fff;font-size:11px;line-height:18px;text-align:center}
.eg-spacer{flex:1}
.eg-pill{display:inline-flex;align-items:center;gap:6px;font-size:12px;color:var(--dsw-alias-label-tertiary);white-space:nowrap}
.eg-scroll{flex:1;min-height:0;overflow:auto;--dsh-scrollbar-thumb:var(--dsw-alias-scrollbar-bg-l2)}
.eg-page{max-width:1120px;margin:0 auto;padding:24px 32px 72px}
.eg-head{display:flex;align-items:flex-start;gap:16px;margin-bottom:16px}
.eg-head h1{margin:0;font-size:20px;font-weight:600;line-height:28px}
.eg-head p{margin:4px 0 0;color:var(--dsw-alias-label-secondary);font-size:13px;max-width:780px}
.eg-head-main{flex:1;min-width:0}
.eg-title-line{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.eg-actions{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.eg-back{border:0;background:transparent;color:var(--dsw-alias-label-secondary);font:inherit;font-size:13px;cursor:pointer;padding:4px 8px;margin:-4px 0 8px -8px;border-radius:8px}
.eg-back:hover{background:var(--dsw-alias-interactive-bg-hover);color:var(--dsw-alias-label-primary)}
.eg-card{border:.5px solid var(--dsw-alias-border-l4);border-radius:16px;padding:16px 18px;margin-top:12px;background:transparent}
.eg-card-head{display:flex;align-items:flex-start;gap:12px;margin-bottom:10px}
.eg-card-head h2{margin:0;font-size:15px;font-weight:600;line-height:22px}
.eg-card-head p{margin:2px 0 0;color:var(--dsw-alias-label-secondary);font-size:12.5px}
.eg-hint{color:var(--dsw-alias-label-secondary);font-size:13px}
.eg-faint{color:var(--dsw-alias-label-tertiary)}
.eg-mono{font-family:var(--ds-font-family-code,ui-monospace,SFMono-Regular,Menlo,monospace);font-size:12px}
.eg-good{color:var(--dsw-alias-state-success-primary)}
.eg-bad{color:var(--dsw-alias-state-error-primary)}
.eg-warn{color:var(--dsw-alias-state-warn-primary)}
.eg-stats{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px;margin-top:12px}
.eg-stat{background:var(--eg-fill);border-radius:12px;padding:12px 14px;min-width:0}
.eg-stat-label{font-size:12px;color:var(--dsw-alias-label-tertiary)}
.eg-stat-value{font-size:20px;font-weight:600;line-height:28px;font-variant-numeric:tabular-nums;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.eg-stat-sub{font-size:12px;color:var(--dsw-alias-label-secondary);overflow-wrap:anywhere}
.eg-progress{height:4px;border-radius:2px;background:var(--dsw-alias-border-l2);margin-top:8px;overflow:hidden}
.eg-progress i{display:block;height:100%;background:var(--dsw-alias-state-business-primary)}
.eg-list{display:flex;flex-direction:column;gap:8px}
.eg-row{display:flex;align-items:flex-start;gap:12px;width:100%;padding:12px 14px;border:.5px solid var(--dsw-alias-border-l4);border-radius:14px;background:transparent;color:inherit;font:inherit;text-align:left;cursor:pointer}
.eg-row:hover{background:var(--dsw-alias-interactive-bg-hover)}
.eg-row-dot{padding-top:6px;flex:none;display:inline-flex}
.eg-row-main{flex:1;min-width:0}
.eg-row-title{font-weight:500;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.eg-row-meta{font-size:12.5px;color:var(--dsw-alias-label-secondary);overflow-wrap:anywhere}
.eg-row-side{flex:none;display:flex;flex-direction:column;align-items:flex-end;gap:4px;font-size:12px;color:var(--dsw-alias-label-tertiary)}
.eg-tag{display:inline-flex;align-items:center;height:20px;padding:0 7px;border-radius:6px;font-size:12px;white-space:nowrap;background:var(--dsw-alias-bg-layer-2);color:var(--dsw-alias-label-secondary)}
.eg-tag[data-tone=success]{color:var(--dsw-alias-state-success-primary)}
.eg-tag[data-tone=danger]{color:var(--dsw-alias-state-error-primary)}
.eg-tag[data-tone=warning]{color:var(--dsw-alias-state-warn-primary)}
.eg-tag[data-tone=info]{color:var(--dsw-alias-state-business-primary)}
.eg-dot{width:8px;height:8px;border-radius:50%;display:inline-block;background:var(--dsw-alias-label-tertiary)}
.eg-dot[data-state=ongoing]{background:var(--dsw-alias-state-business-primary)}
.eg-dot[data-state=done]{background:var(--dsw-alias-state-success-primary)}
.eg-dot[data-state=error]{background:var(--dsw-alias-state-error-primary)}
.eg-dot[data-state=warning]{background:var(--dsw-alias-state-warn-primary)}
.eg-btn{height:32px;padding:0 14px;border-radius:16px;border:.5px solid var(--dsw-alias-border-l4);background:transparent;color:var(--dsw-alias-label-primary);font:inherit;font-size:13px;cursor:pointer;white-space:nowrap}
.eg-btn:hover:not(:disabled){background:var(--dsw-alias-interactive-bg-hover)}
.eg-btn:disabled{opacity:.5;cursor:default}
.eg-btn[data-variant=primary]{background:var(--dsw-alias-button-primary-fill,var(--dsw-alias-brand-primary));border-color:transparent;color:var(--dsw-alias-label-primary-inverted,#fff)}
.eg-table-wrap{overflow-x:auto}
.eg-table{width:100%;border-collapse:collapse;font-size:13px}
.eg-table th{font-size:12px;font-weight:500;color:var(--dsw-alias-label-tertiary);text-align:left;padding:6px 10px;border-bottom:.5px solid var(--dsw-alias-border-l2);white-space:nowrap}
.eg-table td{padding:7px 10px;border-bottom:.5px solid var(--dsw-alias-border-l2);vertical-align:top}
.eg-table tr:last-child td{border-bottom:0}
.eg-table .num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.eg-table tr.eg-click{cursor:pointer}
.eg-table tr.eg-click:hover td{background:var(--dsw-alias-interactive-bg-hover)}
.eg-table tfoot td{border-top:.5px solid var(--dsw-alias-border-l3);font-weight:600}
.eg-chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
.eg-chip{display:inline-flex;align-items:center;gap:4px;height:22px;padding:0 8px;border-radius:11px;background:var(--eg-fill);font-size:12px;color:var(--dsw-alias-label-secondary);white-space:nowrap}
.eg-kv{display:grid;grid-template-columns:max-content 1fr;gap:6px 16px;margin:0;font-size:13px}
.eg-kv dt{color:var(--dsw-alias-label-tertiary)}
.eg-kv dd{margin:0;min-width:0;overflow-wrap:anywhere}
.eg-meta{display:flex;flex-wrap:wrap;gap:4px 18px;margin-top:6px;font-size:12.5px;color:var(--dsw-alias-label-secondary)}
.eg-meta b{font-weight:400;color:var(--dsw-alias-label-tertiary);margin-right:6px}
.eg-facts{color:var(--dsw-alias-label-primary)}
.eg-flowline{display:flex;flex-wrap:wrap;align-items:center;gap:6px 8px;margin:10px 0 6px;font-size:12.5px;color:var(--dsw-alias-label-secondary)}
.eg-flowline span{display:inline-flex;align-items:center;gap:6px;background:var(--eg-fill);border-radius:10px;padding:5px 10px}
.eg-flowline i{font-style:normal;flex:none;display:inline-flex;align-items:center;justify-content:center;width:18px;height:18px;border-radius:50%;background:var(--dsw-alias-state-business-primary);color:#fff;font-size:11px}
.eg-flowline em{font-style:normal;color:var(--dsw-alias-label-tertiary)}
.eg-section-title{margin:22px 0 8px;font-size:14px;font-weight:600}
.eg-sections{display:flex;gap:4px;margin:14px 0 2px;padding-bottom:8px;border-bottom:.5px solid var(--dsw-alias-border-l2);overflow-x:auto}
.eg-live{display:flex;align-items:center;gap:12px;flex-wrap:wrap;font-size:13px;margin-bottom:10px}
.eg-live .eg-progress{flex:0 0 220px;margin-top:0}
.eg-checks{display:flex;flex-direction:column;gap:8px;margin-top:14px}
.eg-alert{border-radius:12px;padding:10px 14px;margin-top:12px;font-size:13px;background:var(--eg-fill)}
.eg-alert[data-tone=danger]{background:color-mix(in srgb,var(--dsw-alias-state-error-primary) 10%,transparent)}
.eg-alert[data-tone=warning]{background:color-mix(in srgb,var(--dsw-alias-state-warn-primary) 12%,transparent)}
.eg-alert[data-tone=info]{background:color-mix(in srgb,var(--dsw-alias-state-business-primary) 10%,transparent)}
.eg-alert b{font-weight:600}
.eg-pre{margin:8px 0 0;padding:10px 12px;border-radius:10px;background:var(--eg-fill);font-family:var(--ds-font-family-code,ui-monospace,monospace);font-size:12px;line-height:1.55;white-space:pre-wrap;overflow-wrap:anywhere;max-height:420px;overflow:auto}
.eg-diff{margin:8px 0 0;padding:8px 0;border-radius:10px;background:var(--eg-fill);font-family:var(--ds-font-family-code,ui-monospace,monospace);font-size:12px;line-height:1.5;max-height:420px;overflow:auto}
.eg-diff span{display:block;padding:0 12px;white-space:pre-wrap;overflow-wrap:anywhere}
.eg-diff .add{background:color-mix(in srgb,var(--dsw-alias-state-success-primary) 14%,transparent)}
.eg-diff .del{background:color-mix(in srgb,var(--dsw-alias-state-error-primary) 12%,transparent)}
.eg-diff .meta{color:var(--dsw-alias-label-tertiary)}
.eg-md{font-size:13.5px;overflow-wrap:anywhere}
.eg .eg-md h1,.eg .eg-md h2{font-size:15px;line-height:22px;margin:14px 0 6px}
.eg .eg-md h3,.eg .eg-md h4,.eg .eg-md h5{font-size:14px;line-height:21px;margin:12px 0 4px}
.eg .eg-md>div>:first-child{margin-top:0}
.eg-details{margin-top:8px}
.eg-subsection{margin-top:16px;padding-top:12px;border-top:.5px solid var(--dsw-alias-border-l2)}
.eg-subsection h3{margin:0 0 4px;font-size:14px;font-weight:600;line-height:21px}
.eg-subsection>.eg-hint{margin:0 0 8px}
.eg-details>summary{cursor:pointer;font-size:13px;color:var(--dsw-alias-label-secondary);list-style:none;display:inline-flex;align-items:center;gap:6px;padding:2px 0}
.eg-details>summary::-webkit-details-marker{display:none}
.eg-details>summary::before{content:"";width:6px;height:6px;border-right:1.5px solid currentColor;border-bottom:1.5px solid currentColor;transform:rotate(-45deg);transition:transform .15s}
.eg-details[open]>summary::before{transform:rotate(45deg)}
.eg-round{border:.5px solid var(--dsw-alias-border-l4);border-radius:14px;margin-top:8px}
.eg-round>summary{list-style:none;cursor:pointer;display:flex;align-items:center;gap:10px;padding:11px 14px;border-radius:14px}
.eg-round>summary::-webkit-details-marker{display:none}
.eg-round>summary:hover{background:var(--dsw-alias-interactive-bg-hover)}
.eg-round-no{font-weight:600;white-space:nowrap}
.eg-round-sum{flex:1;min-width:0;font-size:12.5px;color:var(--dsw-alias-label-secondary);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.eg-round-body{padding:4px 14px 14px}
.eg-cand{border-radius:12px;background:var(--eg-fill);padding:12px 14px;margin-top:10px}
.eg-cand[data-adopted=true]{box-shadow:inset 3px 0 0 var(--dsw-alias-state-success-primary)}
.eg-cand-head{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.eg-cand-summary{margin-top:6px;font-size:13px;overflow-wrap:anywhere}
.eg-forest{display:grid;grid-template-columns:max-content minmax(160px,1fr) max-content;gap:8px 14px;align-items:center;font-size:12.5px}
.eg-track{position:relative;height:22px}
.eg-track i{position:absolute;top:50%}
.eg-track .zero{top:0;bottom:0;width:1px;background:var(--dsw-alias-border-l3)}
.eg-track .gate{top:0;bottom:0;width:0;border-left:1px dashed var(--dsw-alias-state-warn-primary)}
.eg-track .ci{height:4px;margin-top:-2px;border-radius:2px;background:var(--dsw-alias-label-tertiary)}
.eg-track .dot{width:10px;height:10px;margin:-5px 0 0 -5px;border-radius:50%;background:var(--dsw-alias-label-secondary)}
.eg-track[data-adopted=true] .ci,.eg-track[data-adopted=true] .dot{background:var(--dsw-alias-state-success-primary)}
.eg-axis{position:relative;height:16px;font-size:11px;color:var(--dsw-alias-label-tertiary)}
.eg-axis span{position:absolute;transform:translateX(-50%);white-space:nowrap}
.eg-panel{border-radius:12px;background:var(--eg-fill);padding:12px 14px;min-width:0}
.eg-panel h3{margin:0 0 6px;font-size:13.5px;font-weight:600}
.eg-matrix{display:grid;gap:4px;font-size:12px}
.eg-mc{border-radius:8px;padding:8px 10px;background:var(--eg-fill);font-variant-numeric:tabular-nums}
.eg-mc b{display:block;font-size:15px;font-weight:600}
.eg-mh{color:var(--dsw-alias-label-tertiary);padding:2px 10px;align-self:end}
.eg-form{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:14px 16px}
.eg-field{display:flex;flex-direction:column;gap:5px;min-width:0}
.eg-field>span{font-size:12.5px;color:var(--dsw-alias-label-secondary)}
.eg-field small{font-size:12px;color:var(--dsw-alias-label-tertiary)}
.eg-input{box-sizing:border-box;width:100%;border:.5px solid var(--dsw-alias-border-l4);background:var(--dsw-alias-bg-layer-1);color:var(--dsw-alias-label-primary);font:inherit;font-size:13px;border-radius:10px;padding:8px 12px;outline:none}
.eg-input:focus{border-color:var(--dsw-alias-brand-primary)}
textarea.eg-input{resize:vertical;min-height:72px;line-height:1.5}
.eg-check{display:inline-flex;align-items:center;gap:8px;font-size:13px;cursor:pointer}
.eg-empty{text-align:center;padding:56px 24px;color:var(--dsw-alias-label-secondary)}
.eg-empty h2{margin:12px 0 6px;font-size:16px;font-weight:600;color:var(--dsw-alias-label-primary)}
.eg-empty p{margin:0 auto 16px;max-width:560px;font-size:13px}
.eg-log{margin-top:10px;max-height:260px}
.eg-toasts{position:absolute;right:20px;bottom:20px;display:flex;flex-direction:column;gap:8px;z-index:5;pointer-events:none}
.eg-toast{pointer-events:auto;max-width:420px;padding:10px 14px;border-radius:12px;font-size:13px;background:var(--dsw-alias-bg-layer-3,var(--dsw-alias-bg-layer-2));box-shadow:var(--dsw-elevation-panel,0 4px 16px rgba(0,0,0,.18));border:.5px solid var(--dsw-alias-border-l3)}
.eg-toast[data-tone=danger]{border-color:var(--dsw-alias-state-error-primary)}
.eg-q{font-weight:500;overflow-wrap:anywhere}
.eg-note{padding:8px 0;border-bottom:.5px solid var(--dsw-alias-border-l2);font-size:13px;overflow-wrap:anywhere}
.eg-note:last-child{border-bottom:0}
.eg-flow{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:8px}
.eg-step{border-radius:12px;background:var(--eg-fill);padding:10px 12px;min-width:0}
.eg-step b{display:flex;align-items:center;gap:7px;font-size:13.5px;font-weight:600}
.eg-step i{font-style:normal;flex:none;display:inline-flex;align-items:center;justify-content:center;width:18px;height:18px;border-radius:50%;background:var(--dsw-alias-state-business-primary);color:#fff;font-size:11px}
.eg-step p{margin:5px 0 0;font-size:12.5px;color:var(--dsw-alias-label-secondary)}
.eg-timeline{position:relative;height:30px;border-radius:8px;background:var(--dsw-alias-bg-layer-2);overflow:hidden}
.eg-seg{position:absolute;top:0;bottom:0;display:flex;align-items:center;padding:0 6px;font-size:11.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.eg-seg[data-kind=visible],.eg-swatch[data-kind=visible]{background:color-mix(in srgb,var(--dsw-alias-state-business-primary) 22%,transparent)}
.eg-seg[data-kind=local],.eg-swatch[data-kind=local]{background:color-mix(in srgb,var(--dsw-alias-state-business-primary) 45%,transparent)}
.eg-seg[data-kind=hidden],.eg-swatch[data-kind=hidden]{background:color-mix(in srgb,var(--dsw-alias-state-warn-primary) 38%,transparent)}
.eg-seg[data-kind=sealed],.eg-swatch[data-kind=sealed]{background:color-mix(in srgb,var(--dsw-alias-state-error-primary) 24%,transparent)}
.eg-swatch{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:7px;vertical-align:-1px}
.eg-summary{font-size:13.5px;line-height:1.75}
.eg-summary-head{font-size:16px;font-weight:600;line-height:24px;margin-bottom:8px}
.eg-summary p{margin:6px 0 0;overflow-wrap:anywhere}
.eg-summary p b{font-weight:600}
.eg-summary .eg-read{color:var(--dsw-alias-label-secondary);font-size:12.5px}
.eg-chart{overflow-x:auto}
.eg-chart>svg{display:block;width:100%;min-width:720px;height:auto}
.eg-legend.eg-chart svg{flex:none}
.eg-chart text{fill:var(--dsw-alias-label-secondary);font-size:11.5px;font-family:inherit}
.eg-chart text.strong{fill:var(--dsw-alias-label-primary);font-size:12px;font-weight:600}
.eg-chart text.note{fill:var(--dsw-alias-state-success-primary);font-size:11.5px}
.eg-chart text.ref-t{fill:var(--dsw-alias-label-tertiary)}
.eg-chart .grid{stroke:var(--dsw-alias-border-l2);stroke-width:1}
.eg-chart .zero{stroke:var(--dsw-alias-border-l3);stroke-width:1}
.eg-chart .sep{stroke:var(--dsw-alias-border-l3);stroke-dasharray:2 4}
.eg-chart .ref{stroke:var(--dsw-alias-label-tertiary);stroke-width:1.2;stroke-dasharray:2 4}
.eg-chart .trunk{stroke:var(--dsw-alias-label-primary);stroke-width:3;stroke-linecap:round;cursor:pointer}
.eg-chart .before{fill:none;stroke:var(--dsw-alias-state-success-primary);stroke-width:2;stroke-dasharray:6 5}
.eg-chart .before-dot{fill:var(--dsw-alias-state-success-primary)}
.eg-chart .adopt{fill:none;stroke:var(--dsw-alias-state-success-primary);stroke-width:2.5}
.eg-chart .cand{cursor:pointer}
.eg-chart .cand line{stroke:var(--dsw-alias-label-tertiary);stroke-width:1.6}
.eg-chart .cand circle{fill:var(--dsw-alias-bg-base);stroke:var(--dsw-alias-label-secondary);stroke-width:2}
.eg-chart .cand[data-side=above] line,.eg-chart .cand[data-side=above] circle{stroke:var(--dsw-alias-state-success-primary)}
.eg-chart .cand[data-side=promising] line,.eg-chart .cand[data-side=promising] circle{stroke:var(--dsw-alias-state-warn-primary)}
.eg-chart .cand[data-side=below] line,.eg-chart .cand[data-side=below] circle{stroke:var(--dsw-alias-state-error-primary)}
.eg-chart .cand[data-adopted=true] circle{fill:var(--dsw-alias-state-success-primary)}
.eg-chart .cand[data-relay=true]{opacity:.78}
.eg-chart .cand[data-relay=true] line{stroke-dasharray:2 2;stroke-width:1.2}
.eg-chart .cand:hover circle,.eg-chart .cand:hover rect{stroke-width:3}
.eg-chart .cand text{fill:var(--dsw-alias-label-secondary);font-size:11px}
.eg-chart .cand text.delta{font-size:10px;fill:var(--dsw-alias-label-tertiary)}
.eg-chart .cand[data-side=above] text.delta{fill:var(--dsw-alias-state-success-primary)}
.eg-chart .cand[data-side=promising] text.delta{fill:var(--dsw-alias-state-warn-primary);font-weight:500}
.eg-chart .cand[data-side=below] text.delta{fill:var(--dsw-alias-state-error-primary)}
.eg-chart .cand[data-live=true]{opacity:.85}
.eg-chart .cand[data-live=true] line{stroke-dasharray:3 3}
.eg-chart .cand[data-live=true] circle{stroke-dasharray:3 2}
.eg-chart .frontier{fill:none;stroke:var(--dsw-alias-state-business-primary);stroke-width:1.8;stroke-dasharray:5 3;opacity:.85}
.eg-chart .base-link{fill:none;stroke:var(--dsw-alias-state-business-primary);stroke-width:1.3;stroke-dasharray:3 3;opacity:.55}
.eg-chart .relay-link{fill:none;stroke:var(--dsw-alias-label-tertiary);stroke-width:1.2;stroke-dasharray:2 3;opacity:.7}
.eg-chart .gate-band{stroke:var(--dsw-alias-state-success-primary);stroke-width:1;stroke-dasharray:3 4;opacity:.55}
.eg-chart .inc-round{fill:var(--dsw-alias-bg-base);stroke:var(--dsw-alias-label-primary);stroke-width:1.6}
.eg-chart .clip-mark{fill:var(--dsw-alias-label-tertiary);font-size:10px}
.eg-chart .ep-dot{cursor:pointer}
.eg-chart .ep-dot:hover{stroke-width:2.6;opacity:1}
.eg-chart .ep-stem{stroke:var(--dsw-alias-border-l3);stroke-width:1.4}
.eg-chart .ep-mean{stroke-width:2.4;stroke-linecap:round}
.eg-chart .ep-inc-line{fill:none;stroke:var(--dsw-alias-label-primary);stroke-width:2.2}
.eg-chart .ep-best-line{fill:none;stroke:var(--dsw-alias-state-business-primary);stroke-width:1.8;stroke-dasharray:5 3}
.eg-chart .live-link{fill:none;stroke:var(--dsw-alias-state-business-primary);stroke-width:2;stroke-dasharray:4 4;opacity:.8}
.eg-chart .live-link[data-side=above]{stroke:var(--dsw-alias-state-success-primary)}
.eg-chart .live-link[data-side=below]{stroke:var(--dsw-alias-state-error-primary)}
.eg-chart .trunk[data-live=true]{stroke-dasharray:5 4;opacity:.75}
.eg-kpi-strip{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:8px;margin-bottom:12px}
.eg-kpi{background:var(--eg-fill);border-radius:10px;padding:8px 11px;min-width:0}
.eg-kpi-label{font-size:11.5px;color:var(--dsw-alias-label-tertiary)}
.eg-kpi-val{font-size:14px;font-weight:600;line-height:20px;font-variant-numeric:tabular-nums;margin-top:1px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.eg-kpi-sub{font-size:11.5px;color:var(--dsw-alias-label-secondary);margin-top:1px;overflow-wrap:anywhere}
.eg-chart-controls{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-bottom:10px}
.eg-diag{margin-top:10px;display:flex;flex-direction:column;gap:6px}
.eg-diag .eg-alert{margin-top:0;padding:8px 12px;font-size:12.5px}
.eg-heat-block{outline:1.5px solid var(--dsw-alias-state-warn-primary);outline-offset:-2px;border-radius:4px}
.eg-live-scores{margin-top:12px;padding-top:10px;border-top:.5px solid var(--dsw-alias-border-l2)}
.eg-live-row{display:flex;flex-wrap:wrap;align-items:center;gap:6px 10px;font-size:12.5px;margin-top:6px}
.eg-score[data-live=true]{color:var(--dsw-alias-state-business-primary);border:.5px dashed var(--dsw-alias-state-business-primary);background:transparent}
.eg-graph{overflow-x:auto;padding-bottom:4px}
.eg-graph svg{display:block}
.eg-graph text{fill:var(--dsw-alias-label-primary);font-size:12px;font-family:inherit}
.eg-graph text.sub{fill:var(--dsw-alias-label-secondary);font-size:11.5px}
.eg-graph text.head{fill:var(--dsw-alias-label-tertiary)}
.eg-graph .good{fill:var(--dsw-alias-state-success-primary)}
.eg-graph .bad{fill:var(--dsw-alias-state-error-primary)}
.eg-graph .node rect{fill:var(--eg-fill);stroke:var(--dsw-alias-border-l3);stroke-width:1}
.eg-graph .node[data-pick=true]{cursor:pointer}
.eg-graph .node[data-pick=true]:hover rect,.eg-graph .node:focus-visible rect{stroke:var(--dsw-alias-label-secondary)}
.eg-graph .node:focus{outline:none}
.eg-graph .node[data-kind=trunk] rect{fill:var(--dsw-alias-bg-layer-2)}
.eg-graph .node[data-kind=external] rect{fill:transparent;stroke-dasharray:3 3}
.eg-graph .node[data-tone=adopted] rect{fill:color-mix(in srgb,var(--dsw-alias-state-success-primary) 16%,transparent);stroke:var(--dsw-alias-state-success-primary);stroke-width:1.5}
.eg-graph .node[data-tone=success] rect{stroke:var(--dsw-alias-state-success-primary);stroke-width:1.5}
.eg-graph .node[data-tone=info] rect{stroke:var(--dsw-alias-state-business-primary);stroke-width:1.5}
.eg-graph .node[data-tone=danger] rect{stroke:var(--dsw-alias-state-error-primary);stroke-dasharray:4 3}
.eg-graph .node[data-tone=warning] rect{stroke:var(--dsw-alias-state-warn-primary);stroke-dasharray:4 3}
.eg-graph .edge{fill:none;stroke:var(--dsw-alias-border-l3);stroke-width:1.5}
.eg-graph .edge[data-kind=trunk]{stroke:var(--dsw-alias-label-tertiary);stroke-width:2}
.eg-graph .edge[data-kind=base]{stroke:var(--dsw-alias-state-business-primary);stroke-dasharray:5 4;opacity:.7}
.eg-graph .edge[data-kind=external]{stroke:var(--dsw-alias-state-business-primary);stroke-dasharray:5 4;opacity:.7}
.eg-graph .edge[data-kind=adopt]{stroke:var(--dsw-alias-state-success-primary);stroke-width:2.5}
.eg-legend{display:flex;flex-wrap:wrap;gap:6px 18px;margin-top:10px;font-size:12px;color:var(--dsw-alias-label-secondary)}
.eg-legend span{display:inline-flex;align-items:center;gap:6px}
.eg-legend svg{flex:none}
.eg-steps{margin-top:6px}
.eg-story{position:relative;padding:0 0 18px 36px}
.eg-story::before{content:"";position:absolute;left:11px;top:26px;bottom:0;width:1px;background:var(--dsw-alias-border-l3)}
.eg-story:last-child{padding-bottom:4px}
.eg-story:last-child::before{display:none}
.eg-story-no{position:absolute;left:0;top:0;width:23px;height:23px;border-radius:50%;background:var(--dsw-alias-state-business-primary);color:#fff;font-size:12px;font-weight:600;display:flex;align-items:center;justify-content:center}
.eg-story h3{margin:0;font-size:14px;font-weight:600;line-height:23px}
.eg-story-sub{margin-top:2px;font-size:12.5px;color:var(--dsw-alias-label-secondary)}
.eg-story-body{margin-top:8px}
.eg-label{font-size:12px;color:var(--dsw-alias-label-tertiary);margin:10px 0 2px}
.eg-reads{display:grid;grid-template-columns:max-content minmax(0,1fr);gap:6px 12px;align-items:baseline;font-size:12.5px;margin-top:6px}
.eg-reads>dt{color:var(--dsw-alias-label-tertiary);white-space:nowrap}
.eg-reads>dd{margin:0;display:flex;flex-wrap:wrap;gap:4px 6px}
.eg-reads .eg-chip{margin:0}
button.eg-chip{border:0;font:inherit;font-size:12px;cursor:pointer}
button.eg-chip:hover{color:var(--dsw-alias-label-primary);outline:.5px solid var(--dsw-alias-border-l3)}
.eg-clamp[data-open=false]{max-height:var(--eg-clamp,240px);overflow:hidden;-webkit-mask-image:linear-gradient(to bottom,#000 72%,transparent);mask-image:linear-gradient(to bottom,#000 72%,transparent)}
.eg-more{border:0;background:transparent;color:var(--dsw-alias-link,var(--dsw-alias-state-business-primary));font:inherit;font-size:12.5px;cursor:pointer;padding:2px 0}
.eg-more:hover{text-decoration:underline}
.eg-cand[data-focus=true]{outline:1.5px solid var(--dsw-alias-state-business-primary);outline-offset:2px}
.eg-switch{display:inline-flex;border:.5px solid var(--dsw-alias-border-l4);border-radius:8px;overflow:hidden;vertical-align:middle}
.eg-switch button{border:0;background:transparent;color:var(--dsw-alias-label-secondary);font:inherit;font-size:12px;padding:2px 9px;cursor:pointer}
.eg-switch button[aria-pressed=true]{background:var(--dsw-alias-interactive-bg-active);color:var(--dsw-alias-label-primary)}
.eg-cell-chips{display:flex;flex-wrap:wrap;gap:4px}
.eg-score{height:22px;padding:0 7px;border:0;border-radius:6px;background:var(--eg-fill);color:var(--dsw-alias-label-primary);font:inherit;font-size:12px;font-variant-numeric:tabular-nums;cursor:pointer}
.eg-score:hover{outline:1px solid var(--dsw-alias-border-l3)}
.eg-verdict{margin-top:8px;font-size:13px}
.eg-act{display:grid;grid-template-columns:76px minmax(0,1fr);gap:4px 10px;padding:7px 0;border-top:.5px solid var(--dsw-alias-border-l2);font-size:13px}
.eg-act:first-child{border-top:0}
.eg-act-main{min-width:0;overflow-wrap:anywhere}
.eg-where{border:0;background:transparent;padding:0;font:inherit;font-size:12px;color:var(--dsw-alias-link,var(--dsw-alias-state-business-primary));cursor:pointer;text-align:left;white-space:nowrap;font-variant-numeric:tabular-nums}
.eg-where:hover{text-decoration:underline}
.eg-kind{display:inline-flex;align-items:center;height:19px;padding:0 6px;margin-right:6px;border-radius:5px;background:var(--dsw-alias-bg-layer-2);color:var(--dsw-alias-label-secondary);font-size:11.5px;white-space:nowrap;vertical-align:1px}
.eg-kind[data-tool=ecogym]{color:var(--dsw-alias-state-business-primary)}
.eg-kind[data-tool=write]{color:var(--dsw-alias-state-warn-primary)}
.eg-thread-head{display:flex;align-items:baseline;gap:8px;flex-wrap:wrap;margin:16px 0 4px;font-size:13.5px;font-weight:600}
.eg-thread-head span{font-weight:400;font-size:12.5px;color:var(--dsw-alias-label-secondary)}
.eg-turn{display:grid;grid-template-columns:44px minmax(0,1fr);gap:0 8px;padding:8px 4px;border-top:.5px solid var(--dsw-alias-border-l2);border-radius:6px;transition:background .6s}
.eg-turn[data-flash=true]{background:color-mix(in srgb,var(--dsw-alias-state-business-primary) 12%,transparent)}
.eg-turn-no{font-size:12px;color:var(--dsw-alias-label-tertiary);font-variant-numeric:tabular-nums;padding-top:3px;white-space:nowrap}
.eg-turn-body{min-width:0}
.eg-turn-body>.eg-details:first-child{margin-top:0}
.eg-ctx{font-size:12px;color:var(--dsw-alias-label-tertiary);padding:2px 0}
.eg-prompt{border-radius:10px;background:var(--eg-fill);padding:8px 12px;margin:6px 0;font-size:12.5px}
.eg-prompt pre{margin:4px 0 0;white-space:pre-wrap;overflow-wrap:anywhere;font-family:inherit;font-size:12.5px}
.eg-think>summary{display:flex;align-items:baseline;min-width:0;max-width:100%}
.eg-think>summary b{flex:none;font-weight:500;margin-right:6px;color:var(--dsw-alias-label-secondary)}
.eg-think>summary em{font-style:normal;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:var(--dsw-alias-label-tertiary)}
.eg-call{margin-top:3px}
.eg-call>summary{display:flex;align-items:baseline;gap:6px;min-width:0;max-width:100%;color:var(--dsw-alias-label-primary)}
.eg-call>summary code{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-family:var(--ds-font-family-code,ui-monospace,monospace);font-size:12px}
.eg-call>summary small{flex:none;margin-left:auto;padding-left:8px;font-size:12px;color:var(--dsw-alias-label-tertiary)}
.eg-call>summary small.eg-bad{color:var(--dsw-alias-state-error-primary)}
.eg-call .eg-pre{max-height:360px}
.eg-call-result{font-size:12px;color:var(--dsw-alias-label-tertiary);margin-top:6px}
.eg-toggle-row{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:10px 12px;border-radius:12px;background:var(--eg-fill);cursor:pointer}
.eg-toggle-left{display:inline-flex;align-items:center;gap:10px;font-weight:500;font-size:13.5px;min-width:0}
.eg-toggle-switch{position:relative;display:inline-flex;align-items:center;width:36px;height:20px;border-radius:10px;background:var(--dsw-alias-border-l3);transition:background .15s;flex:none}
.eg-toggle-switch[data-on=true]{background:var(--dsw-alias-state-business-primary)}
.eg-toggle-switch input{position:absolute;inset:0;opacity:0;margin:0;cursor:pointer}
.eg-toggle-knob{width:16px;height:16px;border-radius:50%;background:#fff;transform:translateX(2px);transition:transform .15s;box-shadow:0 1px 2px rgba(0,0,0,.2)}
.eg-toggle-switch[data-on=true] .eg-toggle-knob{transform:translateX(18px)}
.eg-mt-bar{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px 12px;margin-top:12px;padding:10px 12px;border-radius:12px;background:var(--eg-fill);font-size:12.5px}
.eg-mt-bar-info{display:flex;align-items:center;flex-wrap:wrap;gap:6px 10px;min-width:0}
.eg-mt-groups{display:flex;flex-direction:column;gap:12px;margin-top:12px}
.eg-mt-group{border:.5px solid var(--dsw-alias-border-l3);border-radius:12px;padding:10px 12px}
.eg-mt-group-head{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:8px;font-size:13px;font-weight:600}
.eg-mt-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:8px}
.eg-mt-item{border:.5px solid var(--dsw-alias-border-l3);border-radius:10px;padding:9px 11px;background:transparent;display:flex;flex-direction:column;gap:4px}
.eg-mt-item[data-checked=true]{border-color:var(--dsw-alias-state-business-primary);background:color-mix(in srgb,var(--dsw-alias-state-business-primary) 6%,transparent)}
.eg-mt-item[data-dim=true]{opacity:.52}
.eg-mt-item-top{display:flex;align-items:flex-start;justify-content:space-between;gap:8px}
.eg-mt-item-check{display:inline-flex;align-items:center;gap:7px;font-size:13px;font-weight:500;cursor:pointer;min-width:0}
.eg-mt-item-desc{font-size:12px;color:var(--dsw-alias-label-secondary);line-height:1.4;overflow-wrap:anywhere}
.eg-mt-item-foot{display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap;margin-top:4px;font-size:11.5px;color:var(--dsw-alias-label-tertiary)}
.eg-mt-mini-btn{height:22px;padding:0 8px;border-radius:11px;border:.5px solid var(--dsw-alias-border-l4);background:transparent;color:var(--dsw-alias-label-primary);font:inherit;font-size:11.5px;cursor:pointer;white-space:nowrap}
.eg-mt-mini-btn:hover:not(:disabled){background:var(--dsw-alias-interactive-bg-hover)}
.eg-mt-mini-btn:disabled{opacity:.5;cursor:default}
.eg-artifact-chip{display:inline-flex;align-items:center;flex-wrap:wrap;gap:6px;max-width:100%;padding:4px 10px;border-radius:10px;border:.5px solid var(--dsw-alias-border-l3);background:var(--eg-fill);color:var(--dsw-alias-label-primary);font:inherit;font-size:12px;text-align:left;cursor:pointer}
.eg-artifact-chip:hover{border-color:var(--dsw-alias-state-business-primary);background:var(--dsw-alias-interactive-bg-hover)}
.eg-modal-backdrop{position:fixed;inset:0;background:rgba(0,0,0,.45);display:flex;align-items:center;justify-content:center;z-index:40;padding:20px}
.eg-modal{width:min(680px,100%);max-height:85vh;overflow:auto;border-radius:16px;background:var(--dsw-alias-bg-base);border:.5px solid var(--dsw-alias-border-l3);padding:18px 20px;box-shadow:0 12px 36px rgba(0,0,0,.28)}
.eg-modal-head{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:12px}
.eg-modal-head h2{margin:0;font-size:16px;font-weight:600}
.eg-suite-box{border-radius:12px;background:var(--eg-fill);padding:12px 14px;display:flex;flex-direction:column;gap:8px}
.eg-suite-head{display:flex;align-items:center;flex-wrap:wrap;gap:6px 8px}
.eg-suite-name{font-size:13.5px;font-weight:600;color:var(--dsw-alias-label-primary)}
.eg-suite-facts{display:grid;grid-template-columns:max-content 1fr;gap:4px 12px;margin:0;font-size:12.5px}
.eg-suite-facts dt{color:var(--dsw-alias-label-tertiary);white-space:nowrap}
.eg-suite-facts dd{margin:0;min-width:0;overflow-wrap:anywhere;color:var(--dsw-alias-label-secondary)}
.eg-suite-fetch{border-radius:9px;padding:8px 10px;background:color-mix(in srgb,var(--dsw-alias-state-warn-primary) 12%,transparent);font-size:12.5px;line-height:1.5;color:var(--dsw-alias-label-primary)}
.eg-suite-fetch-cmds{display:flex;flex-direction:column;gap:4px;margin-top:4px}
.eg-suite-fetch code{display:inline-block;padding:2px 6px;border-radius:6px;background:var(--dsw-alias-bg-layer-2);font-family:var(--ds-font-family-code,ui-monospace,monospace);font-size:11.5px;overflow-wrap:anywhere}
@media (max-width:900px){.eg-page{padding:20px 18px 64px}.eg-bar{padding:0 12px}}
`;
    const styleId = "@ecogym/dsh-plugin/client";
    if (typeof document !== "undefined" && !document.querySelector(`style[data-plugin-css="${styleId}"]`)) {
      const tag = document.createElement("style");
      tag.dataset.plugin = "@ecogym/dsh-plugin";
      tag.dataset.pluginCss = styleId;
      tag.textContent = css;
      document.head.append(tag);
    }

    /* ---- data --------------------------------------------------------------------------------------------- */

    // Every backend call the panel makes. "_status" and "_restart" are answered by the plugin's host half
    // (lib/index.js); the rest is forwarded to the ecogym service, whose ROUTES table (service.py, also
    // GET routes) lists every endpoint. Pages read with useResource (polling) and write with api(path, { body }).
    const enc = encodeURIComponent;
    const Api = {
      status: "_status", restart: "_restart",
      catalog: "catalog", events: "events", stages: (task) => `tasks/${enc(task)}/stages`,
      evolutions: "evolutions", evolution: (id) => `evolutions/${enc(id)}`,
      evolutionAction: (id, action) => `evolutions/${enc(id)}/${action}`,
      evolverSession: (id, generation, steps = true, stage = null, branch = null) => {
        const q = [steps ? "" : "steps=0", stage ? `stage=${enc(stage)}` : "", branch ? `branch=${enc(branch)}` : ""].filter(Boolean).join("&");
        return `evolutions/${enc(id)}/evolver/${enc(generation)}${q ? `?${q}` : ""}`;
      },
      episodes: "episodes", episode: (id) => `episodes/${enc(id)}`, episodeTranscript: (id) => `episodes/${enc(id)}/transcript`,
      episodesPage: (limit, offset = 0, status = "") => `episodes?limit=${enc(limit)}&offset=${enc(offset)}${status ? `&status=${enc(status)}` : ""}`,
      roundEpisodes: (evolution, generation) => `episodes?evolution=${enc(evolution)}&generation=${enc(generation)}`,
      harness: (ref) => `harnesses/${enc(ref)}`, harnessDiff: (before, after) => `harnesses/${enc(before)}/diff/${enc(after)}`,
      modelCheck: "models/check", modelBenchmark: "models/benchmark",
      modelTools: "models/tools", modelToolCheck: "models/tools/check",
      modelArtifacts: "models/artifacts", modelArtifactDetail: (digest) => `models/artifacts/${enc(digest)}`,
      expert: "expert", expertAnswer: "expert/answer", expertNote: "expert/note",
      exports: "exports", exportDetail: (id) => `exports/${enc(id)}`,
    };

    /* Shared SSE ledger push bus: triggers immediate refreshes when the ledger changes and lets polling relax. */
    const ledgerListeners = new Set();
    let ledgerSource = null;
    let ledgerConnected = false;
    let ledgerReconnect = null;
    let ledgerDisconnectedOnce = false;
    function connectLedgerEvents() {
      if (typeof EventSource === "undefined" || ledgerSource || !ledgerListeners.size) return;
      try {
        const es = new EventSource(API + Api.events);
        ledgerSource = es;
        es.addEventListener("sync", (ev) => {
          ledgerConnected = true;
          let reset = false;
          try {
            reset = Boolean(ev && ev.data && JSON.parse(ev.data).reset);
          } catch {}
          if (ledgerDisconnectedOnce || reset) {
            ledgerDisconnectedOnce = false;
            ledgerListeners.forEach((fn) => fn());
          }
        });
        es.addEventListener("update", () => {
          ledgerConnected = true;
          ledgerListeners.forEach((fn) => fn());
        });
        es.onerror = () => {
          ledgerConnected = false;
          ledgerDisconnectedOnce = true;
          es.close();
          if (ledgerSource === es) ledgerSource = null;
          if (ledgerListeners.size && !ledgerReconnect) {
            ledgerReconnect = setTimeout(() => {
              ledgerReconnect = null;
              connectLedgerEvents();
            }, 5000);
          }
        };
      } catch {
        ledgerConnected = false;
      }
    }
    function subscribeLedger(fn) {
      ledgerListeners.add(fn);
      connectLedgerEvents();
      return () => {
        ledgerListeners.delete(fn);
        if (!ledgerListeners.size) {
          clearTimeout(ledgerReconnect);
          ledgerReconnect = null;
          if (ledgerSource) { ledgerSource.close(); ledgerSource = null; }
          ledgerConnected = false;
        }
      };
    }

    async function api(path, options = {}) {
      const init = { method: options.method || "GET", headers: { accept: "application/json" }, credentials: "same-origin" };
      if (options.body !== undefined) {
        init.method = options.method || "POST";
        init.headers["content-type"] = "application/json";
        init.headers["x-ecogym"] = "1";
        init.body = JSON.stringify(options.body);
      }
      const response = await fetch(API + path, init);
      const text = await response.text();
      let value = null;
      try {
        value = text ? JSON.parse(text) : null;
      } catch {
        value = text;
      }
      if (!response.ok) {
        const error = new Error((value && value.error) || `HTTP ${response.status}`);
        error.status = response.status;
        error.body = value;
        throw error;
      }
      return value;
    }

    /** Poll a JSON resource; re-renders only when the payload changes. */
    function useResource(path, { interval = 0, enabled = true } = {}) {
      const [state, setState] = useState({ data: undefined, error: null, path });
      const [tick, setTick] = useState(0);
      const last = useRef({ path: null, text: "" });
      useEffect(() => {
        if (!enabled || !path) {
          if (last.current.path !== null) {
            last.current = { path: null, text: "" };
            setState({ data: undefined, error: null, path: null });
          }
          return undefined;
        }
        if (last.current.path !== path) {
          last.current = { path, text: "" };
          setState({ data: undefined, error: null, path });
        }
        let alive = true;
        let requestSeq = 0;
        let timer = null;
        let pushTimer = null;
        const schedule = () => {
          if (!alive || !interval) return;
          clearTimeout(timer);
          const delay = ledgerConnected && path !== Api.status ? Math.max(interval, 30000) : interval;
          timer = setTimeout(load, delay);
        };
        const load = async () => {
          if (document.hidden && last.current.text) {
            schedule();
            return;
          }
          const mySeq = ++requestSeq;
          try {
            const value = await api(path);
            if (!alive || mySeq !== requestSeq) return;
            const text = JSON.stringify(value);
            if (text !== last.current.text) {
              last.current.text = text;
              setState({ data: value, error: null, path });
            } else {
              setState((old) => (old.error ? { ...old, error: null } : old));
            }
          } catch (error) {
            if (!alive || mySeq !== requestSeq) return;
            setState((old) => (old.path === path ? { ...old, error } : { data: undefined, error, path }));
          }
          if (alive && mySeq === requestSeq) schedule();
        };
        const unsub = interval && path !== Api.status ? subscribeLedger(() => {
          if (!alive || document.hidden || pushTimer) return;
          pushTimer = setTimeout(() => {
            pushTimer = null;
            clearTimeout(timer);
            load();
          }, 300);
        }) : null;
        const onVisible = () => {
          if (!alive || document.hidden) return;
          clearTimeout(timer);
          load();
        };
        if (interval && typeof document !== "undefined") {
          document.addEventListener("visibilitychange", onVisible);
        }
        load();
        return () => {
          alive = false;
          clearTimeout(timer);
          clearTimeout(pushTimer);
          unsub?.();
          if (interval && typeof document !== "undefined") {
            document.removeEventListener("visibilitychange", onVisible);
          }
        };
      }, [path, interval, enabled, tick]);
      const reload = useCallback(() => setTick((value) => value + 1), []);
      return {
        data: state.path === path ? state.data : undefined,
        error: state.path === path ? state.error : null,
        reload,
      };
    }

    /** Re-render every few seconds while something runs, so elapsed times keep moving. */
    function useTick(enabled, ms = 5000) {
      const [, setTick] = useState(0);
      useEffect(() => {
        if (!enabled) return undefined;
        const timer = setInterval(() => setTick((value) => value + 1), ms);
        return () => clearInterval(timer);
      }, [enabled, ms]);
    }

    let catalogCache = null;
    let catalogCacheKey = null;
    const modelChecks = new Map();
    function invalidateBackendCaches() {
      catalogCache = null;
      catalogCacheKey = null;
      modelChecks.clear();
    }
    const CATALOG_RETRY_MS = [2000, 5000, 15000, 30000];
    /** The task catalog, read once per backend session; cleared on restart/disconnect and retried with backoff. */
    function useCatalog(ready, reloadKey = 0) {
      const [state, setState] = useState({ catalog: ready && catalogCacheKey === reloadKey ? catalogCache : null, error: null });
      useEffect(() => {
        if (!ready) {
          invalidateBackendCaches();
          setState((old) => (old.catalog !== null || old.error !== null ? { catalog: null, error: null } : old));
          return undefined;
        }
        if (catalogCache && catalogCacheKey === reloadKey) {
          setState((old) => (old.catalog === catalogCache && !old.error ? old : { catalog: catalogCache, error: null }));
          return undefined;
        }
        if (catalogCacheKey !== null && catalogCacheKey !== reloadKey) {
          invalidateBackendCaches();
        }
        let alive = true;
        let timer = null;
        let attempt = 0;
        setState((old) => (old.catalog !== null || old.error !== null ? { catalog: null, error: null } : old));
        const load = () => api(Api.catalog).then((value) => {
          if (!alive) return;
          catalogCache = value;
          catalogCacheKey = reloadKey;
          setState({ catalog: value, error: null });
        }).catch((error) => {
          if (!alive) return;
          setState({ catalog: null, error });
          timer = setTimeout(load, CATALOG_RETRY_MS[Math.min(attempt++, CATALOG_RETRY_MS.length - 1)]);
        });
        load();
        return () => {
          alive = false;
          clearTimeout(timer);
        };
      }, [ready, reloadKey]);
      return state;
    }

    function CatalogPending({ error, text = "正在读取…" }) {
      return error ? h(Alert, { tone: "warning" }, `读不到任务目录：${error.message}。稍后会自动重试。`)
        : hint(text);
    }

    /** DSH's Session Remote, read without an inject requirement: the panel still works on a host without it. */
    function dshSession() {
      try {
        const session = host && typeof host.get === "function" ? host.get("remote.session") : null;
        return session && typeof session.modelCatalog === "function" ? session : null;
      } catch {
        return null;
      }
    }

    function withTimeout(promise, ms) {
      return Promise.race([promise, new Promise((_, reject) => setTimeout(() => reject(new Error("timeout")), ms))]);
    }

    /**
     * DSH's model catalog ({ok, value}) over the same-origin RPC route, the typed Remote client as fallback. DSH
     * builds the catalog by asking every configured provider, so it can take long when one is unreachable.
     */
    async function dshModelCatalog() {
      const abort = new AbortController();
      const timer = setTimeout(() => abort.abort(), 8000);
      try {
        const rpcId = globalThis.crypto?.randomUUID?.() || `ecogym-${Date.now()}`;
        const response = await fetch("/api/session/modelCatalog", {
          method: "POST", credentials: "same-origin", headers: { "content-type": "application/json" }, signal: abort.signal,
          body: JSON.stringify({ type: "client-request", rpcId, method: "session/modelCatalog", payload: { args: {} } }),
        });
        const body = response.ok ? await response.json() : null;
        const result = body?.type === "server-response" ? body.result : body;
        if (result?.ok) return result;
      } catch (error) {
        if (error?.name === "AbortError") throw new Error("DSH did not answer within 8 s");
      } finally {
        clearTimeout(timer);
      }
      const session = dshSession();
      return session ? withTimeout(Promise.resolve().then(() => session.modelCatalog()), 8000) : null;
    }

    const DEEPSEEK = "deepseek-official";
    const DEEPSEEK_ID = /^deepseek-[a-z0-9.-]{1,40}$/;
    /** A model reference as the pickers store it: <provider>/<model>; a bare DeepSeek id is DeepSeek's own. */
    function modelRef(value) {
      const text = String(value || "").trim();
      return DEEPSEEK_ID.test(text) ? `${DEEPSEEK}/${text}` : text;
    }

    /**
     * Model routes for the pickers, from the service (it reads DSH's provider settings and knows which routes it
     * can run and whether their keys exist). DeepSeek's own model list comes from DSH's catalog when DSH answers.
     */
    function useModelRoutes(catalog) {
      const [deepseek, setDeepseek] = useState([]);
      useEffect(() => {
        let alive = true;
        dshModelCatalog().then((response) => {
          if (!response?.ok) throw new Error(response?.error?.message || "no catalog");
          const group = (response.value?.groups || []).find((item) => item.id === DEEPSEEK);
          const models = (group?.models || []).filter((model) => DEEPSEEK_ID.test(model.id));
          if (alive) setDeepseek(models.map((model) => ({ id: model.id, name: model.name || model.id })));
        }).catch((error) => console.warn("[ecogym] no DSH model catalog; DeepSeek shows ecogym's defaults:", error?.message));
        return () => {
          alive = false;
        };
      }, []);
      return useMemo(() => (catalog?.models?.routes || []).map((route) => {
        const models = route.provider === DEEPSEEK && deepseek.length ? deepseek : route.models.map((id) => ({ id, name: id }));
        return { ...route, options: models.map((model) => ({ value: `${route.provider}/${model.id}`, // provider shown: ids repeat across routes
          label: `${model.name && model.name !== model.id ? `${model.id}（${model.name}）` : model.id} · ${route.name}` })) };
      }), [catalog, deepseek]);
    }

    function routeNote(route) {
      const api = route.api === "deepseek" ? "DeepSeek 官方接口" : route.api;
      return `${route.name} · ${api} · ${route.host} · 密钥 ${route.key_env}${route.key_configured ? " 已配置" : " 未配置"}`;
    }

    /** The service's answer to "can this model run now?" (it sends one tiny request); only "yes" is kept here. */
    function useModelCheck(ref) {
      const [state, setState] = useState(() => modelChecks.get(ref) || null);
      useEffect(() => {
        if (!ref) {
          setState(null);
          return undefined;
        }
        if (modelChecks.has(ref)) {
          setState(modelChecks.get(ref));
          return undefined;
        }
        let alive = true;
        setState({ pending: true });
        const timer = setTimeout(() => api(Api.modelCheck, { body: { model: ref } }).then((value) => {
          if (value?.ok && value?.note === "ok") modelChecks.set(ref, value); // transient probe warnings retry next time
          if (alive) setState(value);
        }).catch((error) => {
          if (alive) setState({ ok: false, error: `测试失败：${error.message}` });
        }), 300);
        return () => {
          alive = false;
          clearTimeout(timer);
        };
      }, [ref]);
      return state;
    }

    /** One model picker: every route grouped by provider; routes that cannot run are shown but not selectable. */
    function ModelSelect({ label, value, onChange, routes, empty, note }) {
      const ref = modelRef(value);
      const route = routes.find((item) => ref.startsWith(`${item.provider}/`));
      const listed = routes.some((item) => item.options.some((option) => option.value === ref));
      const check = useModelCheck(listed && route?.runnable ? ref : "");
      let help = note;
      if (ref && !listed) help = "这个模型不在 DSH 当前的设置里，开始运行时会被拒绝；请换一个。";
      else if (ref && route) help = route.runnable ? routeNote(route) : `不可用：${route.problem}`;
      const tested = !check ? null : check.pending ? h("span", { className: "eg-faint" }, "正在测试能否调用…")
        : check.ok ? (check.note && check.note !== "ok"
          ? h("span", { className: "eg-warn" }, `测试请求：${check.note}`)
          : h("span", { className: "eg-good" }, "已测试：可以调用"))
          : h("span", { className: "eg-bad" }, check.error);
      return h("label", { className: "eg-field" }, h("span", null, label),
        h("select", { className: "eg-input", value: ref, onChange },
          empty ? h("option", { value: "" }, empty) : null,
          ref && !listed ? h("option", { value: ref }, `${ref}（当前不可用）`) : null,
          routes.map((item) => h("optgroup", { key: item.provider,
            label: `${item.name}${item.host ? ` · ${item.host}` : ""}${item.runnable ? "" : `（不可用：${item.problem}）`}` },
          item.options.map((option) => h("option", { key: option.value, value: option.value, disabled: !item.runnable }, option.label))))),
        help ? h("small", null, help) : null,
        tested ? h("small", null, tested) : null);
    }

    /** Pick an asymmetric fast-executor + strong-evolver pair from runnable routes (HarnessOpt-Bench pattern). */
    function pickAsymmetricModels(routes) {
      const options = (routes || []).filter((r) => r.runnable).flatMap((r) => r.options || []);
      if (!options.length) return null;
      const fastScore = (opt) => {
        const s = `${opt.value} ${opt.label || ""}`.toLowerCase();
        let score = 0;
        if (/flash|mini|lite|haiku|small|turbo/.test(s)) score += 3;
        if (/deepseek-v4\.1-flash|s2\.1-flash/.test(s)) score += 2;
        if (/pro|reasoner|opus|r1|thinking|max/.test(s)) score -= 2;
        return score;
      };
      const strongScore = (opt) => {
        const s = `${opt.value} ${opt.label || ""}`.toLowerCase();
        let score = 0;
        if (/pro|reasoner|opus|r1|thinking|gpt-5|o3|max/.test(s)) score += 4;
        if (/sonnet|v4-pro|v4\.1-pro|deepseek-reasoner/.test(s)) score += 2;
        if (/flash|mini|lite|haiku|small/.test(s)) score -= 2;
        return score;
      };
      const fast = [...options].sort((a, b) => fastScore(b) - fastScore(a))[0];
      const strongPool = options.filter((o) => o.value !== fast.value);
      if (!strongPool.length) return null;
      const strong = [...strongPool].sort((a, b) => strongScore(b) - strongScore(a))[0];
      return { fast: fast.value, fastLabel: fast.label || fast.value, strong: strong.value, strongLabel: strong.label || strong.value };
    }

    /** Side-by-side stability benchmark for candidate model routes (sequential + concurrent streamed tool calls). */
    function ModelBenchmarkBox({ routes, onApply }) {
      const runnableOptions = useMemo(
        () => routes.filter((r) => r.runnable).flatMap((r) => r.options),
        [routes]
      );
      const pickDefault = (preferred, fallbackIdx) => {
        const hit = runnableOptions.find((o) => preferred.some((p) => o.value.toLowerCase() === p.toLowerCase()));
        return hit ? hit.value : (runnableOptions[fallbackIdx]?.value || "");
      };
      const [first, setFirst] = useState(() => pickDefault(["pjlab/deepseek-v4.1-flash"], 0));
      const [second, setSecond] = useState(() => pickDefault(["token-plan/Sage-S2.1-Flash-Data", "token-plan/sage-s2.1-flash-data", "token-plan/Sage-S2.1-Flash", "token-plan/sage-s2.1-flash"], 1));
      const [probes, setProbes] = useState("6");
      const [running, setRunning] = useState(false);
      const [report, setReport] = useState(null);
      const [err, setErr] = useState("");
      useEffect(() => {
        if (!first && runnableOptions.length) setFirst(pickDefault(["pjlab/deepseek-v4.1-flash"], 0));
        if (!second && runnableOptions.length > 1) setSecond(pickDefault(["token-plan/Sage-S2.1-Flash-Data", "token-plan/sage-s2.1-flash-data", "token-plan/Sage-S2.1-Flash", "token-plan/sage-s2.1-flash"], 1));
      }, [runnableOptions]);
      const runBench = async () => {
        const chosen = [...new Set([first, second].filter(Boolean))];
        if (!chosen.length || running) return;
        setRunning(true);
        setErr("");
        try {
          const out = await api(Api.modelBenchmark, { body: { models: chosen, probes: Number(probes) || 6, concurrency: 3 } });
          setReport(out);
        } catch (failure) {
          setErr(failure.message);
        } finally {
          setRunning(false);
        }
      };
      const renderPicker = (labelText, val, setter) => h("label", { className: "eg-field" }, h("span", null, labelText),
        h("select", { className: "eg-input", value: val, onChange: (e) => setter(e.target.value) },
          routes.filter((r) => r.runnable).map((item) => h("optgroup", { key: item.provider, label: `${item.name} · ${item.host}` },
            item.options.map((opt) => h("option", { key: opt.value, value: opt.value }, opt.label))))));
      return h(Details, { summary: "模型稳定性实测对比（串行 + 并发流式工具调用）" },
        h("div", { className: "eg-form", style: { marginTop: "10px", gridTemplateColumns: "repeat(auto-fill, minmax(240px, 1fr))" } },
          renderPicker("对比模型 A", first, setFirst),
          renderPicker("对比模型 B", second, setSecond),
          h("label", { className: "eg-field" }, h("span", null, "每路测试请求数"),
            h("select", { className: "eg-input", value: probes, onChange: (e) => setProbes(e.target.value) },
              h("option", { value: "6" }, "6 次（2 串行 + 4 并发）"),
              h("option", { value: "10" }, "10 次（2 串行 + 8 并发）")))),
        h("div", { className: "eg-actions", style: { marginTop: "10px" } },
          h(Button, { variant: "outline", disabled: running || (!first && !second), onClick: runBench },
            running ? "正在实测流式与并发稳定性…" : "开始实测对比"),
          report?.recommended ? h(Button, { variant: "primary", onClick: () => {
            onApply(report.recommended);
            toast(`已选用更稳模型 ${report.recommended}`, "success");
          } }, `一键选用更稳模型（${report.recommended}）`) : null),
        err ? h(Alert, { tone: "danger" }, err) : null,
        report?.results?.length ? h("div", { style: { marginTop: "10px" } },
          h(Table, { head: ["模型路由", ["成功率", "num"], ["中位延迟", "num"], ["P90 延迟", "num"], "结论", "错误摘要"] },
            report.results.map((row) => h("tr", { key: row.model },
              h("td", null, h(Mono, null, row.model)),
              h("td", { className: `num ${row.success_rate >= 0.9 ? "eg-good" : row.success_rate >= 0.6 ? "eg-warn" : "eg-bad"}` },
                `${row.ok}/${row.total} (${Math.round(row.success_rate * 100)}%)`),
              h("td", { className: "num" }, row.median_seconds !== null ? `${row.median_seconds.toFixed(2)}s` : "–"),
              h("td", { className: "num" }, row.p90_seconds !== null ? `${row.p90_seconds.toFixed(2)}s` : "–"),
              h("td", null, report.recommended === row.model ? h(Tag, { tone: "success" }, "更稳推荐")
                : row.ok === 0 ? h(Tag, { tone: "danger" }, "不可用") : h(Tag, { tone: "neutral" }, "备选")),
              h("td", { className: "eg-faint" }, (row.errors || []).slice(0, 2).join("；") || "全部成功"))))) : null);
    }

    /* ---- toasts and confirmation ---------------------------------------------------------------------------- */

    const toastListeners = new Set();
    function toast(text, tone = "neutral") {
      for (const listener of toastListeners) listener({ id: Math.random(), text, tone });
    }
    function Toasts() {
      const [items, setItems] = useState([]);
      useEffect(() => {
        const add = (item) => {
          setItems((old) => [...old.slice(-3), item]);
          setTimeout(() => setItems((old) => old.filter((entry) => entry.id !== item.id)), 4500);
        };
        toastListeners.add(add);
        return () => toastListeners.delete(add);
      }, []);
      return h("div", { className: "eg-toasts", "aria-live": "polite" },
        items.map((item) => h("div", { key: item.id, className: "eg-toast", "data-tone": item.tone }, item.text)));
    }

    function useConfirm() {
      const [request, setRequest] = useState(null);
      const ask = useCallback((options) => {
        if (typeof P.Modal !== "function") return Promise.resolve(window.confirm(`${options.title}\n\n${options.text || ""}`));
        return new Promise((resolve) => setRequest({ ...options, resolve }));
      }, []);
      const close = (answer) => {
        request?.resolve(answer);
        setRequest(null);
      };
      const element = request && typeof P.Modal === "function" ? h(P.Modal, {
        open: true, onClose: () => close(false), title: request.title, closeLabel: "关闭", description: request.text,
        footer: h(Fragment, null,
          h(Button, { variant: "outline", onClick: () => close(false) }, "取消"),
          h(Button, { variant: "primary", onClick: () => close(true) }, request.confirm || "确定")),
      }, request.body || null) : null;
      return [element, ask];
    }

    /* ---- formatting ------------------------------------------------------------------------------------------ */

    const isNum = (value) => typeof value === "number" && Number.isFinite(value);
    function signed(value, digits = 4) {
      if (!isNum(value)) return "–";
      const text = Math.abs(value).toFixed(digits);
      if (Number(text) === 0) return (0).toFixed(digits);
      return (value > 0 ? "+" : MINUS) + text;
    }
    function plain(value, digits = 3) {
      return isNum(value) ? (value < 0 ? MINUS : "") + Math.abs(value).toFixed(digits) : "–";
    }
    /** Green above 0, red below; none for a value that shows as zero with ``digits`` decimals. */
    function toneClass(value, digits = 3) {
      if (!isNum(value) || Math.abs(value) < 0.5 * 10 ** -digits) return "";
      return value > 0 ? "eg-good" : "eg-bad";
    }
    function timeOf(value) {
      if (isNum(value)) return value * 1000;
      const time = Date.parse(value ?? "");
      return Number.isNaN(time) ? null : time;
    }
    const pad = (n) => String(n).padStart(2, "0");
    function when(value, year = false) {
      const time = timeOf(value);
      if (time === null) return "–";
      const d = new Date(time);
      return `${year ? `${d.getFullYear()}-` : ""}${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
    }
    function duration(seconds) {
      if (!isNum(seconds) || seconds < 0) return "–";
      const s = Math.round(seconds);
      if (s < 60) return `${s} 秒`;
      const m = Math.floor(s / 60);
      if (m < 60) return `${m} 分`;
      return m % 60 ? `${Math.floor(m / 60)} 小时 ${m % 60} 分` : `${Math.floor(m / 60)} 小时`;
    }
    function tokens(value) {
      if (!isNum(value) || value <= 0) return "–";
      if (value >= 1e6) return `${(value / 1e6).toFixed(value >= 1e7 ? 0 : 1)}M`;
      return value >= 1e3 ? `${Math.round(value / 1e3)}K` : String(value);
    }
    function bytes(value) {
      if (!isNum(value)) return "–";
      if (value >= 1 << 20) return `${(value / (1 << 20)).toFixed(1)} MB`;
      return value >= 1024 ? `${Math.round(value / 1024)} KB` : `${value} B`;
    }
    const short = (digest) => String(digest || "").slice(0, 12);
    const mean = (values) => (values.length ? values.reduce((a, b) => a + b, 0) / values.length : null);
    function copy(text) {
      navigator.clipboard?.writeText(text).then(() => toast(`已复制 ${text}`), () => toast(text));
    }
    /** A cell's background: green above 0, red below, stronger up to ``scale``; none for what shows as 0.000. */
    function mix(value, scale) {
      if (!isNum(value) || Math.abs(value) < 5e-4) return undefined;
      const share = Math.round(6 + Math.min(Math.abs(value) / scale, 1) * 26);
      const color = value > 0 ? "var(--dsw-alias-state-success-primary)" : "var(--dsw-alias-state-error-primary)";
      return `color-mix(in srgb, ${color} ${share}%, transparent)`;
    }

    const EVO_STATUS = {
      running: ["运行中", "info", "ongoing"], finished: ["已完成", "success", "done"], failed: ["失败", "danger", "error"],
      stopped: ["已停止", "warning", "warning"], interrupted: ["已中断", "warning", "warning"],
      elsewhere: ["运行中（其他进程）", "info", "ongoing"],
    };
    const EP_STATUS = {
      running: ["运行中", "info", "ongoing"], finished: ["已完成", "success", "done"], timeout: ["到时结束", "success", "done"],
      pruned: ["早剪跳过", "neutral", "done"],
      infra_failed: ["服务故障", "danger", "error"], interrupted: ["已中断", "warning", "warning"],
      error: ["出错", "danger", "error"], unfinished: ["未结束", "warning", "warning"],
    };
    const CAND_STATUS = {
      proposed: ["已提出", "neutral"], adopted: ["已采纳", "success"], passed: ["通过门槛", "success"],
      not_adopted: ["未采纳", "neutral"], invalid: ["未通过检查", "danger"], unchanged: ["没有改动", "neutral"],
      duplicate: ["与以往版本相同", "warning"], rejected: ["被拒绝", "danger"],
      budget_capped: ["超出配额", "neutral"], local_pruned: ["本地初筛未入围", "neutral"], carried: ["上段胜出对照", "info"],
    };
    const ROLE = { incumbent: "在任", candidate: "候选", holdout: "留出验证" };
    /** Which version an episode ran for its run (its ``context``): 在任, 候选 a, 留出验证. */
    const roleText = (context) => `${context?.relay_stage ? `接力${context.relay_stage} · ` : ""}${ROLE[context?.role] || context?.role || ""}${context?.candidate ? ` ${context.candidate}` : ""}`;
    const SCORED = ["finished", "timeout"];

    function evoKey(run) {
      if (run.active) return "running";
      if (run.status === "running") return run.stale ? "interrupted" : "elsewhere";
      return EVO_STATUS[run.status] ? run.status : "failed";
    }
    function epKey(item) {
      if (item.status !== "running") return EP_STATUS[item.status] ? item.status : "finished";
      if (item.orphaned) return "unfinished"; // its run is not running here and it started before this backend
      const started = timeOf(item.started_at);
      return started !== null && Date.now() - started > ((item.minutes || 30) + 20) * 60000 ? "unfinished" : "running";
    }

    function taskInfo(catalog, id) {
      const card = String(id || "").split(":")[0];
      return (catalog?.tasks || []).find((task) => task.id === card) || null;
    }
    function taskShort(catalog, id) {
      const [card, episode] = String(id || "").split(":");
      const task = taskInfo(catalog, card);
      if (!task) return String(id || "");
      return `${episode || task.episodes?.[0] || ""}（${task.dataset}）`;
    }
    const taskName = (catalog, id) => taskShort(catalog, id).split("（")[0];
    const HOST_SENSITIVE_SCORES = ["timeout", "fit_timeout", "crashed"];
    const scoreUsable = (entry) => !HOST_SENSITIVE_SCORES.includes(entry?.score_status) || Boolean(entry?.score_rejudged);
    function groupScoresByTask(entries, keep = null) {
      const byTask = new Map();
      for (const entry of entries || []) {
        if (!SCORED.includes(entry.status) || !scoreUsable(entry) || !isNum(entry.score) || (keep && !keep(entry))) continue;
        if (!byTask.has(entry.task)) byTask.set(entry.task, []);
        byTask.get(entry.task).push(entry.score);
      }
      return byTask;
    }
    function EpisodeScoreChip({ entry, catalog, go, back, rolePrefix = true }) {
      const who = entry.role === "candidate" ? `${rolePrefix ? "候选 " : ""}${entry.candidate}` : "在任";
      const ok = SCORED.includes(entry.status) && scoreUsable(entry) && isNum(entry.score);
      const statusLabel = !SCORED.includes(entry.status)
        ? (EP_STATUS[entry.status]?.[0] || entry.status)
        : !scoreUsable(entry) ? `裁判异常(${entry.score_status})` : "–";
      const disabled = !entry.episode || Boolean(entry.fast_track);
      return h("button", {
        key: entry.episode || `${entry.role}-${entry.candidate}-${entry.task}-${entry.replicate}`,
        type: "button", className: "eg-score", disabled,
        title: `${taskShort(catalog, entry.task)} · ${entry.role === "candidate" ? `候选 ${entry.candidate}` : "在任"} · `
          + `${entry.fast_track ? "快速通道模板直评 · " : ""}${ok ? `隐藏期 ${signed(entry.score, 4)}` : statusLabel}`,
        onClick: disabled ? undefined : () => go({ page: "episode", id: entry.episode, back }),
      }, `${who} · ${taskName(catalog, entry.task)} `,
      ok ? h("b", { className: toneClass(entry.score, 3) }, signed(entry.score, 3))
        : h("span", { className: "eg-bad" }, statusLabel));
    }
    /** A task as a column of a Table's head: its episode with the dataset below, the task id on hover. */
    function taskHead(catalog, id, kind = "num") {
      const [card, episode] = String(id || "").split(":");
      const task = taskInfo(catalog, card);
      return [task ? h(Fragment, null, episode || task.episodes?.[0] || "", h("div", { className: "eg-faint" }, task.dataset)) : String(id || ""), kind, id];
    }
    /** A task in a table cell: its episode, with the dataset in a quieter tone. */
    function TaskLabel({ catalog, id }) {
      const [card, episode] = String(id || "").split(":");
      const task = taskInfo(catalog, card);
      if (!task) return h("span", { title: id }, String(id || ""));
      return h("span", { title: id }, episode || task.episodes?.[0] || "", h("span", { className: "eg-faint" }, ` ${task.dataset}`));
    }
    function reasonText(catalog, reason) {
      if (!reason) return "";
      const fixed = { improved: "通过全部门槛", pareto_improvement: "快速通道上确定性地更好：没有任务变差", below_practical_delta: "平均增益没有超过实用门槛",
        interval_crosses_zero: "增益的置信区间包含 0", better: "更好", worse: "更差", within_uncertainty: "在不确定范围内",
        credible_regression: "可信地变差", unconfirmed_regression: "变差，但只有一个回合，不作否决",
        pruned_after_replicate_0: "第 1 轮重复显著落后，已早剪枝", nonfinite_score: "评分为非有限值（NaN/Inf）",
        relay_screening: "接力初筛", in_progress: "回合进行中" };
      if (fixed[reason]) return fixed[reason];
      const list = (text) => text.split(",").map((task) => taskShort(catalog, task)).join("、");
      if (reason.startsWith("task_regression:")) return `有任务可信变差：${list(reason.slice(16))}`;
      if (reason.startsWith("horizon_regression:")) return `超过预定退化上限的预报步长：${reason.slice(19)}`;
      if (reason.startsWith("missing_tasks:")) return `这些任务缺少可用回合：${list(reason.slice(14))}`;
      return reason;
    }
    function horizonText(task, horizon) {
      const match = /^(\d+)(min|h|d)$/.exec(task?.step || "");
      if (!match) return `${horizon} 步`;
      const n = Number(match[1]) * horizon;
      return match[2] === "d" ? `${n} 天` : `${n} ${match[2]}`;
    }
    const UNITS = { degC: "°C", percent: "%" };

    /* ---- primitives (DSH's own when present) -------------------------------------------------------------- */

    /** A component DSH exports: a function, or a memo / forwardRef object (MarkdownText is a memo). */
    const isComponent = (value) => typeof value === "function" || (typeof value === "object" && value !== null && "$$typeof" in value);
    function Button({ variant = "outline", onClick, disabled, title, children, type = "button" }) {
      if (isComponent(P.Button)) return h(P.Button, { variant, onClick, disabled, title, type }, children);
      return h("button", { type, className: "eg-btn", "data-variant": variant, onClick, disabled, title }, children);
    }
    function Tag({ tone = "neutral", children, title }) {
      if (isComponent(P.Tag)) return h(P.Tag, { tone, title }, children);
      return h("span", { className: "eg-tag", "data-tone": tone, title }, children);
    }
    function Dot({ state }) {
      if (isComponent(P.StateDot)) return h(P.StateDot, { state });
      return h("span", { className: "eg-dot", "data-state": state });
    }
    const MARKDOWN_LABELS = { code: { copyLabel: "复制", copiedLabel: "已复制" }, footnotes: "脚注" }; // one object: a new one re-parses the text
    function Markdown({ text }) {
      if (!text) return null;
      if (isComponent(P.MarkdownText)) return h("div", { className: "eg-md" }, h(P.MarkdownText, { text, labels: MARKDOWN_LABELS }));
      return h("pre", { className: "eg-pre" }, text);
    }
    function StatusTag({ map, keyName }) {
      const [text, tone] = map[keyName] || [keyName, "neutral"];
      return h(Tag, { tone }, text);
    }
    /** A page's title and what the page is for; ``children`` go below the text, ``actions`` sit on the right. */
    function PageHead({ title, text, actions, children }) {
      return h("div", { className: "eg-head" },
        h("div", { className: "eg-head-main" }, h("h1", null, title), text ? h("p", null, text) : null, children),
        actions ? h("div", { className: "eg-actions" }, actions) : null);
    }
    function Card({ title, hint, actions, children }) {
      return h("section", { className: "eg-card" },
        title || actions ? h("div", { className: "eg-card-head" },
          h("div", { className: "eg-head-main" }, title ? h("h2", null, title) : null, hint ? h("p", null, hint) : null),
          actions ? h("div", { className: "eg-actions" }, actions) : null) : null,
        children);
    }
    function Stat({ label, value, sub, progress }) {
      return h("div", { className: "eg-stat" },
        h("div", { className: "eg-stat-label" }, label),
        h("div", { className: "eg-stat-value" }, value),
        sub ? h("div", { className: "eg-stat-sub" }, sub) : null,
        isNum(progress) ? h("div", { className: "eg-progress" }, h("i", { style: { width: `${Math.min(100, progress * 100)}%` } })) : null);
    }
    /** A quiet paragraph: explanations, empty and loading states. */
    const hint = (...children) => h("p", { className: "eg-hint" }, ...children);
    function Alert({ tone = "info", children }) {
      return h("div", { className: "eg-alert", "data-tone": tone }, children);
    }
    function Empty({ title, text, action }) {
      return h("div", { className: "eg-empty" }, h(Leaf, { size: 40 }), h("h2", null, title), text ? h("p", null, text) : null, action || null);
    }
    function Details({ summary, children, open = false, className = "eg-details" }) {
      const [shown, setShown] = useState(open);
      return h("details", { className, open: shown, onToggle: (event) => setShown(event.currentTarget.open) },
        h("summary", null, summary), shown ? children : null);
    }
    /** Long content cut to a few lines, with a button to show all of it (only when it is longer). */
    function Clamp({ children, height = 240 }) {
      const box = useRef(null);
      const [open, setOpen] = useState(false);
      const [long, setLong] = useState(false);
      useEffect(() => {
        const element = box.current;
        if (element && !open) setLong(element.scrollHeight > element.clientHeight + 4);
      });
      return h(Fragment, null,
        h("div", { ref: box, className: "eg-clamp", "data-open": String(open), style: { "--eg-clamp": `${height}px` } }, children),
        long || open ? h("button", { type: "button", className: "eg-more", onClick: () => setOpen(!open) }, open ? "收起" : "展开全部") : null);
    }
    function Leaf({ size = 16 }) {
      return h("svg", { width: size, height: size, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor",
        strokeWidth: 1.7, strokeLinecap: "round", strokeLinejoin: "round", "aria-hidden": "true" },
      h("path", { d: "M5 19c0-8 5.5-13.5 14-14-.4 8.6-6 14-13 14.2" }),
      h("path", { d: "M5 19.5 13 11.5" }));
    }
    function Diff({ patch }) {
      const lines = String(patch || "").split("\n");
      return h("div", { className: "eg-diff" }, lines.map((line, index) => {
        const kind = line.startsWith("+++") || line.startsWith("---") || line.startsWith("@@") ? "meta"
          : line.startsWith("+") ? "add" : line.startsWith("-") ? "del" : "";
        return h("span", { key: index, className: kind }, line || " ");
      }));
    }
    function KV({ pairs }) {
      return h("dl", { className: "eg-kv" }, pairs.flatMap(([key, value]) => [h("dt", { key: `k${key}` }, key), h("dd", { key: `v${key}` }, value)]));
    }
    /** A table in its scroll wrapper. ``head``: column titles; ``[title, "num", tip]`` right-aligns a number column. */
    function Table({ head, children, style }) {
      return h("div", { className: "eg-table-wrap", style }, h("table", { className: "eg-table" },
        h("thead", null, h("tr", null, head.map((item, index) => {
          const [title, kind, tip] = Array.isArray(item) ? item : [item];
          return h("th", { key: index, className: kind === "num" ? "num" : undefined, title: tip }, title);
        }))),
        h("tbody", null, children)));
    }
    /** A link that moves within the panel. */
    function Link({ onClick, children }) {
      return h("a", { href: "#", onClick: (event) => {
        event.preventDefault();
        onClick();
      } }, children);
    }
    function Mono({ children, title }) {
      return h("span", { className: "eg-mono", title }, children);
    }

    /* ---- backend state ------------------------------------------------------------------------------------- */

    function BackendCard({ status, error, onRestart }) {
      let title = "正在连接生态进化后端…";
      let text = "DSH 启动时会一并启动 ecogym 服务。";
      let tone = "info";
      if (error) {
        title = "无法连接生态进化插件";
        text = error.status === 401 ? "DSH 登录已失效，请刷新页面。" : `插件的服务端没有响应（${error.message}）。请确认 DSH 是以安装了插件的 profile 启动的。`;
        tone = "danger";
      } else if (status?.state === "unconfigured") {
        title = "插件还没有配置 Python";
        text = "在装有 ecogym 的环境里运行 ecogym dsh install，再点重新启动后端。";
        tone = "warning";
      } else if (status?.state === "failed") {
        title = "生态进化后端多次启动失败";
        text = "下面是后端的最后输出。修复后点重新启动。";
        tone = "danger";
      } else if (status?.state === "exited") {
        title = "生态进化后端已退出，正在自动重启";
        text = "进行中的进化运行会停在最后一个完成的代，后端恢复后可以继续。";
        tone = "warning";
      }
      return h(Card, { title, hint: text, actions: status && ["failed", "exited", "unconfigured"].includes(status.state)
        ? h(Button, { variant: "primary", onClick: onRestart }, "重新启动后端") : null },
      h(Alert, { tone }, h(KV, { pairs: [
        ["状态", status?.state || "–"], ["Python", h(Mono, null, status?.python || "–")],
        ["ECOGYM_HOME", h(Mono, null, status?.home || "默认（~/.ecogym）")],
        ["设置", h(Mono, null, status?.settings || "–")],
      ] })),
      status?.log?.length ? h("pre", { className: "eg-pre eg-log" }, status.log.slice(-40).join("\n")) : null);
    }

    /* ---- evolution runs ------------------------------------------------------------------------------------ */

    /** The method in five steps: [name, its line on the landing page, what it does (the 介绍 page)]. */
    const FLOW = [
      ["回合", "研究智能体按一份工作说明（Harness）独立解每个预测任务",
        "一个 DSH 智能体按一版 Harness 独立解一个任务：看数据、查资料、写预测程序，用本地检验挑版本，然后提交。"],
      ["裁判", "宿主在智能体看不到的隐藏期上打分",
        "宿主在隐藏期上逐时刻运行被评分的程序，算出每格相对朴素基线的技能。被评分的是最后一次在本地明显好过起始程序（模板）的提交，没有就是模板本身。"],
      ["评审", "评审智能体读成绩和完整过程，改出新的 Harness（候选）",
        "评审智能体读各回合的成绩、代码、笔记和会话记录，以及以往的候选和运行，从在任版本或存档里的版本出发写出候选，宿主逐个检查。"],
      ["比较与采纳", "候选在多个任务上可信地更好，才换上",
        "候选和在任版本在每个训练任务上各跑几个回合，做多任务配对比较；通过门槛的候选成为新的在任版本。"],
      ["独立验证", "最后在没见过的任务和更晚的时期上验证",
        "进化结束后，起点和最终版本在留出任务上各跑一个回合，它们的程序再在更晚的封存时期上重新评分。"],
    ];
    const CHECK_NAMES = { holdout: "留出任务", validation: "封存 validation", final_test: "封存 final_test" };

    /** A run's independent verifications (its summary's ``verified``) as small tags: each gain and whether its
     * interval clears 0; a verification done on part of its plan reads "未完成" (it used to read "已验证"), one
     * with nothing to compare (one version) "无可比较"; null when none was done. */
    function GainTags({ verified, style }) {
      const gains = verified?.gains || {};
      const incomplete = new Set(verified?.incomplete || []);
      const done = Object.keys(CHECK_NAMES).filter((name) => gains[name] || (name === "holdout" ? verified?.holdout : (verified?.sealed || []).includes(name)));
      return done.length ? h("div", { className: "eg-chips", style }, done.map((name) => {
        const gain = gains[name];
        if (incomplete.has(name) || gain?.complete === false) {
          return h(Tag, { key: name, tone: "warning", title: "只评了计划的一部分：结论只代表评到的任务，见运行页的「独立验证」" }, `${CHECK_NAMES[name]} 未完成`);
        }
        if (!isNum(gain?.delta)) return h(Tag, { key: name, title: "只有一个版本（没有采纳过候选），或者没有可比较的任务" }, `${CHECK_NAMES[name]} 无可比较`);
        const side = credibility(gain.interval);
        return h(Tag, { key: name, tone: side === "above" ? "success" : side === "below" ? "danger" : "neutral",
          title: `${CHECK_NAMES[name]}：最终 − 起点 ${signed(gain.delta, 4)}，区间 [${signed(gain.interval?.[0], 3)}, ${signed(gain.interval?.[1], 3)}]，${CREDIBLE_TEXT[side]}` },
        `${CHECK_NAMES[name]} ${signed(gain.delta, 3)}`);
      })) : null;
    }

    function EvolutionList({ go }) {
      const { data, error } = useResource(Api.evolutions, { interval: 8000 });
      const runs = data || [];
      const latest = runs.find((run) => run.status === "finished" && run.adoptions);
      return h(Fragment, null,
        h(PageHead, { title: "Harness 进化", text: "让研究智能体的工作方式自己变好：每一代改出几个新版本，只有在多个任务上可信地更好才换上。" },
          h("div", { className: "eg-flowline" }, FLOW.map(([, text], index) => h(Fragment, { key: text },
            index ? h("em", null, "→") : null, h("span", null, h("i", null, index + 1), text))),
          h(Link, { onClick: () => go({ tab: "about", page: null }) }, "详细流程"))),
        latest ? h(Card, { title: "最近一次有结果的进化", hint: latest.label || latest.run_id,
          actions: h(Button, { onClick: () => go({ page: "evolution", id: latest.run_id }) }, "查看") },
        h("p", { style: { margin: 0 } }, `从 ${short(latest.seed?.digest)} 进化到 ${short(latest.incumbent)}：采纳 ${latest.adoptions} 次`,
          (latest.adoption_gains || []).length ? `（训练任务上每次 ${latest.adoption_gains.map((value) => signed(value, 3)).join("、")}）` : "", "。",
          Object.keys(latest.verified?.gains || {}).length ? "独立验证（最终 − 起点）：" : "还没有独立验证。"),
        h(GainTags, { verified: latest.verified })) : null,
        error ? h(Alert, { tone: "danger" }, `读取失败：${error.message}`) : null,
        data && !runs.length ? h(Empty, { title: "还没有进化运行", text: "选择任务组和预算，开始第一次 Harness 进化。运行在后台进行，可以随时离开这个页面。",
          action: h(Button, { variant: "primary", onClick: () => go({ page: "new" }) }, "新建进化") }) : null,
        runs.length ? h("h2", { className: "eg-section-title" }, `全部运行（${runs.length}）`) : null,
        h("div", { className: "eg-list" }, runs.map((run) => {
          const key = evoKey(run);
          const [text, tone, dot] = EVO_STATUS[key];
          return h("button", { key: run.run_id, className: "eg-row", onClick: () => go({ page: "evolution", id: run.run_id }) },
            h("span", { className: "eg-row-dot" }, h(Dot, { state: dot })),
            h("span", { className: "eg-row-main" },
              h("div", { className: "eg-row-title" }, run.label || run.run_id),
              h("div", { className: "eg-row-meta" }, [run.suite?.title || run.suite?.id, `第 ${run.rounds_finished ?? 0} / ${run.generations ?? "?"} 代`,
                `采纳 ${run.adoptions ?? 0} 次`, `${run.episodes ?? 0} 个回合${run.fast_evaluations ? ` · ${run.fast_evaluations} 次直评` : ""}`, run.tokens ? `${tokens(run.tokens)} token` : null, when(run.started_at)].filter(Boolean).join(" · ")),
              h(GainTags, { verified: run.verified, style: { marginTop: "4px" } })),
            h("span", { className: "eg-row-side" }, h(Tag, { tone }, text), run.ended_early ? h(Tag, { title: "停下后就此结束，剩下的代没有运行" }, "提前结束") : null,
              (run.verifying || (run.status === "finished" && run.active && run.auto_verify_on_finish !== false && run.config?.auto_verify_on_finish !== false)) ? h(Tag, { tone: "info" }, "验证中") : null));
        })));
    }

    /** What the service will do about a stopped run by itself (its ``resume_plan``), in words; "" when nothing. */
    function resumeText(plan) {
      if (!plan) return "";
      if (!plan.enabled) return "这个后端没有开启自动继续（ecogym serve --no-auto-resume），需要手动继续。";
      if (plan.left <= 0) return "自动继续的次数已经用完，需要手动继续。";
      const every = Math.round((plan.every_seconds || 300) / 60);
      if (plan.waiting_for?.length) return `后端在等 ${plan.waiting_for.join("、")} 恢复回复，恢复后自动继续（每 ${every} 分钟看一次）。`;
      if (plan.error) return `后端上次自动继续没有成功（${plan.error}），${every} 分钟后再试。`;
      return `后端会在 ${every} 分钟内自动继续这次运行（还能自动继续 ${plan.left} 次）。`;
    }

    const BOOTSTRAP_EXIT_REASONS = {
      reached_agent_baseline: "达到 Gen 0 智能体基线",
      plateau_hard_gates_passed: "平台期且硬门禁通过",
      max_steps_hard_gates_passed: "满步且硬门禁通过",
      no_progress: "连续 2 步无显著进展",
      below_half_agent_baseline: "低于基线 50%",
      hard_gates_not_passed: "硬门禁未通过",
    };

    function phaseOf(view, catalog) {
      const rounds = view.rounds || [];
      const round = rounds[rounds.length - 1];
      if (!round) return "准备中：读取任务数据和参考成绩";
      if (view.waiting) {
        const down = timeOf(view.waiting.since);
        return `第 ${round.generation} 代：模型服务 ${view.waiting.model} 没有回复，等它恢复${down === null ? "" : `（已等 ${duration((Date.now() - down) / 1000)}，`
          + `最多 ${view.waiting.limit_minutes ?? "?"} 分钟）`}；这段时间不开始新回合，被打断的回合恢复后重跑，不算失败`;
      }
      const bootSteps = Array.isArray(view.bootstrap_steps) ? view.bootstrap_steps : [];
      const activeBoot = bootSteps.find((st) => st && !st.finished);
      if (activeBoot && round.finished && round.generation === 0) {
        const bootSince = timeOf(activeBoot.started_at);
        const bootElapsed = bootSince === null ? "" : `（本步已进行 ${duration(Math.max(0, (Date.now() - bootSince) / 1000))}）`;
        const stepNum = isNum(activeBoot.step) ? activeBoot.step : bootSteps.length;
        const maxBoot = isNum(activeBoot.max_steps) ? activeBoot.max_steps
          : (isNum(view.config?.bootstrap_max_steps) ? view.config.bootstrap_max_steps : "?");
        return `模板引导第 ${stepNum}/${maxBoot} 步：评审智能体正在纯模板影子迭代（确定性验证，不直接采纳）${bootElapsed}`;
      }
      if (round.finished) {
        if (round.generation === 0 && view.bootstrap_completed && view.bootstrap_graduated) {
          return "模板引导已毕业，准备进入第 1 代正式全智能体对照门禁";
        }
        return `第 ${round.generation} 代已完成，准备下一代`;
      }
      const since = timeOf(round.started_at);
      const elapsed = since === null ? "" : `（这一代已进行 ${duration((Date.now() - since) / 1000)}）`;
      if (round.generation === 0) return `第 0 代基线：起点 Harness 正在各训练任务上运行${elapsed}`;
      if (round.generation === 1 && (round.bootstrap_graduation || round.plan?.bootstrap_graduation)) {
        if (!(round.episodes || []).length) {
          return `第 1 代 · 模板引导毕业门禁：毕业候选与种子正在全部训练任务上正式全智能体配对对比${elapsed}`;
        }
        return `第 1 代 · 模板引导毕业门禁：正在按官方 Wilcoxon 门槛比较毕业候选与种子${elapsed}`;
      }
      const relayTotal = relayCount(view.config, catalog);
      if (relayTotal > 1 && !round.plan) {
        const stages = round.relay_stages || [];
        const activeStage = stages.find((st) => !st.finished);
        if (activeStage?.plan_id) {
          return `第 ${round.generation} 代 · 接力阶段 ${activeStage.stage}/${relayTotal}：小批候选正在 ${(activeStage.tasks || []).length} 个分层任务上并行快筛${elapsed}`;
        }
        const nextStage = Math.min(relayTotal, stages.filter((st) => st.finished).length + 1);
        const basis = nextStage > 1 ? "正在读取上一阶段轨迹并基于优胜版本继续进化" : "正在阅读证据、编写首批接力候选";
        return `第 ${round.generation} 代 · 接力阶段 ${nextStage}/${relayTotal}：评审智能体${basis}${elapsed}`;
      }
      if (!round.evolver || round.evolver.rerun) return `第 ${round.generation} 代：评审智能体正在阅读证据、编写候选 Harness${round.evolver?.rerun ? "（服务故障后重新评审）" : ""}${elapsed}`;
      if (!(round.episodes || []).length) {
        return relayTotal > 1
          ? `第 ${round.generation} 代 · 全量终审：接力优胜候选与在任版本正在全部训练任务上正式配对对比${elapsed}`
          : `第 ${round.generation} 代：候选与在任版本正在各训练任务上运行回合${elapsed}`;
      }
      return `第 ${round.generation} 代：正在比较候选与在任版本${elapsed}`;
    }

    /** The run's numbers in one line: progress, adoptions, episodes, tokens, time. */
    function runFacts(view) {
      const rounds = view.rounds || [];
      const done = rounds.filter((round) => round.generation > 0 && round.finished).length;
      const seen = new Set();
      const allEntries = [];
      let prunedCount = 0;
      const collectEntries = (items) => {
        for (const item of items || []) {
          if (item.reused) continue;
          if (item.status === "pruned") { prunedCount += 1; continue; }
          if (item.episode && seen.has(item.episode)) continue;
          if (item.episode) seen.add(item.episode);
          allEntries.push(item);
        }
      };
      for (const round of rounds) {
        for (const stage of round.relay_stages || []) {
          collectEntries(stage.episodes);
        }
        collectEntries(round.episodes);
      }
      const agentEpisodes = allEntries.filter((item) => !item.fast_track);
      const fastCount = allEntries.filter((item) => item.fast_track).length;
      const failures = agentEpisodes.filter((item) => !SCORED.includes(item.status)).length;
      // what the run spent: every attempt and evolver session the service counted (view.spent), retries, rounds cut
      // short and holdout episodes included; the rounds alone hold only the episodes the comparisons used
      const spent = view.spent;
      const bootEvs = Array.isArray(view.bootstrap_evolvers) ? view.bootstrap_evolvers : [];
      const evSessions = rounds.flatMap((round) => {
        const earlier = round.earlier_evolvers || [];
        const relay = round.relay_evolvers || [];
        const beam = round.beam_evolvers || [];
        if (relay.length) {
          return [...earlier, ...relay, ...(round.evolver && round.evolver.relay_stage == null ? [round.evolver] : [])];
        }
        if (beam.length) {
          return [...earlier, ...beam, ...(round.evolver && round.evolver.beam_branch == null ? [round.evolver] : [])];
        }
        return [...earlier, round.evolver].filter(Boolean);
      });
      const used = isNum(spent?.tokens) ? spent.tokens
        : [...allEntries, ...evSessions, ...bootEvs].reduce((sum, item) => sum + (isNum(item?.tokens) ? item.tokens : 0), 0);
      const attempts = (spent?.episodes?.attempts ?? 0) + (spent?.verification?.attempts ?? 0);
      const fastText = fastCount ? `，另 ${fastCount} 次模板直评` : "";
      const prunedText = prunedCount ? `，早剪跳过 ${prunedCount} 个` : "";
      const extra = attempts > agentEpisodes.length ? `，共启动 ${attempts} 次真实回合（含重试、中断和留出验证）` : "";
      const bootSteps = Array.isArray(view.bootstrap_steps) ? view.bootstrap_steps : [];
      const bootDone = bootSteps.filter((st) => st && st.finished).length;
      const bootText = bootDone
        ? (view.bootstrap_graduated
          ? `模板引导 ${bootDone} 步（已毕业）`
          : view.bootstrap_completed
            ? `模板引导 ${bootDone} 步（已退出）`
            : `模板引导 ${bootDone} 步`)
        : null;
      const start = timeOf(view.started_at);
      const end = view.status === "running" ? Date.now() : timeOf(view.finished_at || view.updated_at);
      const wallSec = isNum(view.result?.wall_seconds) ? view.result.wall_seconds : (start !== null && end !== null ? (end - start) / 1000 : null);
      const activeSec = view.status !== "running" && isNum(view.result?.seconds) ? view.result.seconds : wallSec;
      const timeText = activeSec !== null
        ? `用时 ${duration(activeSec)}${wallSec !== null && wallSec - activeSec >= 300 ? `（含中断挂起总跨度 ${duration(wallSec)}）` : ""}`
        : null;
      return [`第 ${done} / ${view.config?.generations ?? "?"} 代`, `采纳 ${(view.adoptions || []).length} 次`,
        bootText,
        `${agentEpisodes.length} 个回合进入比较${failures ? `（${failures} 个故障或中断）` : ""}${prunedText}${fastText}${extra}`,
        used ? `${tokens(used)} token${spent ? "（全部尝试）" : ""}` : null,
        timeText].filter(Boolean);
    }

    const RUN_SECTIONS = [["overview", "概览"], ["process", "每一代"], ["versions", "版本与成绩"], ["settings", "设置"]];

    function EvolutionPage({ id, go, catalog, focus: initialFocus }) {
      const [confirmEl, ask] = useConfirm();
      const [live, setLive] = useState(true);
      const [focus, setFocus] = useState(initialFocus || null);
      const [section, setSection] = useState(initialFocus ? "process" : "overview");
      const [inspectedArtifact, setInspectedArtifact] = useState(null);
      const pick = useCallback((target) => {
        setFocus({ ...target, at: Date.now() });
        setSection("process");
      }, []);
      const { data: view, error, reload } = useResource(Api.evolution(id), { interval: live ? 5000 : 30000 });
      const running = view ? view.active || view.verifying || view.status === "running" : true;
      useEffect(() => setLive(Boolean(running)), [running]);
      useTick(Boolean(view?.active));
      const latestRound = view ? (view.rounds || [])[(view.rounds || []).length - 1] : null;
      const activeRound = view?.active && latestRound && !latestRound.finished ? latestRound : null;
      const { data: rawLiveEpisodes } = useResource(activeRound ? Api.roundEpisodes(view.run_id, activeRound.generation) : null, { interval: 8000 });
      const liveEpisodes = useMemo(() => (activeRound ? filterRoundEpisodes(activeRound, rawLiveEpisodes) : []), [activeRound, rawLiveEpisodes]);
      const liveInfo = useMemo(() => (view && activeRound ? liveRoundSummary(view, activeRound, liveEpisodes) : null), [view, activeRound, liveEpisodes]);
      if (error && !view) return h(Alert, { tone: "danger" }, `无法读取进化运行 ${id}：${error.message}`);
      if (!view) return hint("正在读取进化运行…");
      const key = evoKey(view);
      const [text, tone] = EVO_STATUS[key];
      const act = async (path, body, message) => {
        try {
          await api(Api.evolutionAction(view.run_id, path), { body: body || {} });
          toast(message);
          reload();
        } catch (failure) {
          toast(`操作失败：${failure.message}`, "danger");
        }
      };
      // a button's action: ask first, then post it
      const confirmed = (question, path, body, message) => async () => {
        if (await ask(question)) act(path, body, message);
      };
      const stop = confirmed({ title: "在本代结束后停止？", text: "当前这一代会跑完；已完成的代保留在账本里，之后可以继续。", confirm: "本代结束后停止" },
        "stop", {}, "将在当前这一代结束后停止");
      const abort = confirmed({ title: "立即中止？", text: "正在运行的智能体会被停止，这一代的工作作废；继续运行时从这一代重新开始。", confirm: "立即中止" },
        "abort", {}, "正在中止");
      const elsewhere = key === "elsewhere";
      const resume = confirmed({ title: "继续这次进化？", confirm: "继续运行", text: elsewhere
        ? "账本显示它仍在运行，但不是由这个后端运行的（可能在命令行里运行，也可能已经中断）。确认它已不在运行再继续，否则会重复运行。"
        : "从中断的代继续。有冻结计划时沿用它的候选，复用已核验的回合，只补缺项；数据、代码或运行环境变了时，这一代的回合全部重跑。" }, "resume", { force: elsewhere }, "已继续运行");
      const lastDone = lastAttempts(view).filter((round) => round.finished).pop();
      const left = lastDone ? (view.config?.generations ?? lastDone.generation) - lastDone.generation : 0;
      const finish = confirmed({ title: "就此结束这次进化？", confirm: "结束运行", text: lastDone ? `第 ${lastDone.generation} 代结束后的在任版本`
        + `（${versionAlias(view, lastDone.incumbent_after)} ${short(lastDone.incumbent_after)}）就是最终版本，`
        + `${left > 0 ? `剩下的 ${left} 代不再运行` : "没有剩下的代"}。结束后可以做独立验证，但不能再继续运行。` : "" }, "finish", {}, "已结束，可以验证了");
      const auto = resumeText(view.resume_plan);
      const choice = auto + (lastDone ? "可以继续运行，也可以就此结束、验证现在的在任版本。" : "可以继续运行。");
      const notice = key === "failed" ? h(Alert, { tone: "danger" }, h("b", null, "运行失败："), view.error || "没有记录原因", `。${choice}`)
        : key === "stopped" ? h(Alert, { tone: "warning" }, h("b", null, "已停止："), view.error || "按请求停止", `。已完成的代保留在账本中，${choice}`)
          : key === "interrupted" ? h(Alert, { tone: "warning" }, h("b", null, "已中断："), `运行它的进程已经退出（或很久没有新记录），${choice}`)
            : view.waiting && key === "running" ? h(Alert, { tone: "warning" }, h("b", null, "等待模型服务："), `${view.waiting.error || view.waiting.probe || "没有回复"}。`
              + `每分钟试一次，恢复后接着运行；等满 ${view.waiting.limit_minutes ?? "?"} 分钟还没恢复，运行停下${view.config?.auto_resume ? "，服务恢复后自动继续" : "，之后可以继续"}。`)
            : view.ended_early ? h(Fragment, null,
              h(Alert, { tone: "info" }, h("b", null, "提前结束："),
                `停在第 ${view.result?.last_generation ?? "?"} 代之后（计划 ${view.result?.planned_generations ?? "?"} 代），最终版本是那时的在任版本。`),
              view.error ? h(Alert, { tone: "warning" }, view.error) : null)
              : view.error ? h(Alert, { tone: "warning" }, view.error) : null;
      const artList = Array.isArray(view.model_artifacts) ? view.model_artifacts : [];
      const failList = Array.isArray(view.model_train_failures) ? view.model_train_failures : [];
      const acqEvents = Array.isArray(view.acquired_resources) ? view.acquired_resources : [];
      const bootSteps = Array.isArray(view.bootstrap_steps) ? view.bootstrap_steps : [];
      const bootBadge = bootSteps.length
        ? (!view.bootstrap_completed
          ? h(Tag, { tone: "info" }, `模板引导 ${bootSteps.length}/${view.config?.bootstrap_max_steps ?? "?"}`)
          : view.bootstrap_graduated
            ? h(Tag, { tone: "success" }, "模板引导已毕业")
            : h(Tag, { tone: "warning" }, "模板引导已退出"))
        : null;
      const artUsage = artList.length ? artifactUsageMap(view) : null;
      const artCardTitle = artList.length && failList.length
        ? `独立训练模型制品（${artList.length} · 失败/超时 ${failList.length}）`
        : artList.length
          ? `独立训练模型制品（${artList.length}）`
          : `独立模型训练记录（失败/超时 ${failList.length}）`;
      return h(Fragment, null, confirmEl,
        h("button", { className: "eg-back", onClick: () => go({ page: null }) }, "← 全部进化运行"),
        h("div", { className: "eg-head" },
          h("div", { className: "eg-head-main" },
            h("div", { className: "eg-title-line" }, h("h1", null, view.label || view.run_id), h(Tag, { tone }, text),
              bootBadge,
              (view.verifying || (view.status === "finished" && view.active && view.config?.auto_verify_on_finish !== false)) ? h(Tag, { tone: "info" }, "验证进行中") : null),
            h("div", { className: "eg-meta" },
              h("span", null, h("b", null, "任务组"), view.suite?.title || view.suite?.id),
              h("span", null, h("b", null, "起点 → 在任"), h(Mono, null, `${short(view.seed?.digest)} → ${short(view.incumbent)}`), ` ${versionAlias(view, view.incumbent)}`),
              h("span", null, h("b", null, "开始"), when(view.started_at, true)),
              (view.resumes || []).length ? h("span", null, h("b", null, "继续过"), `${view.resumes.length} 次`
                + (view.resumes.some((item) => item.by === "auto") ? `（后端自动 ${view.resumes.filter((item) => item.by === "auto").length} 次）` : "")) : null,
              h("span", null, h("b", null, "运行"), h(Mono, null, view.run_id))),
            h("div", { className: "eg-meta eg-facts" }, runFacts(view).map((item) => h("span", { key: item }, item)))),
          h("div", { className: "eg-actions" },
            view.active ? h(Button, { onClick: stop }, "本代结束后停止") : null,
            view.active ? h(Button, { onClick: abort }, "立即中止") : null,
            !view.active && ["stopped", "failed", "interrupted", "elsewhere"].includes(key) ? h(Button, { variant: "primary", onClick: resume }, "继续运行") : null,
            !view.active && !view.verifying && lastDone && ["stopped", "failed", "interrupted"].includes(key)
              ? h(Button, { onClick: finish, title: "以现在的在任版本作为最终版本结束运行，然后就能验证" }, "结束运行") : null,
            h(Button, { onClick: () => copy(view.run_id) }, "复制 ID"))),
        notice,
        h("div", { className: "eg-sections", role: "tablist", "aria-label": "运行的各部分" }, RUN_SECTIONS.map(([value, label]) => h("button", {
          key: value, type: "button", role: "tab", className: "eg-tab", "aria-selected": String(section === value),
          "aria-current": section === value ? "page" : undefined, onClick: () => setSection(value) }, label))),
        // every section stays mounted (hidden when not chosen), so opened generations and scroll targets survive a switch
        h("div", { hidden: section !== "overview" },
          view.active ? h(LiveCard, { view, catalog, go, liveEpisodes, liveInfo }) : null,
          h(RunSummary, { view, catalog, go }),
          bootSteps.length ? h(BootstrapCard, { view, go }) : null,
          (artList.length || failList.length) ? h(Card, {
            title: artCardTitle,
            hint: "在 Mode B 进化过程中严格基于 calibration_fit_prefix 独立训练的无 pickle 安全模型制品与避坑记录；点击徽章查看权重哈希、演进谱系、下游采纳/消融状态、训练脚本与样本外指标。",
          },
          artList.length ? h(ModelArtifactBadges, {
            artifacts: artList,
            usageMap: artUsage,
            onInspect: setInspectedArtifact,
          }) : null,
          failList.length ? h(Fragment, null,
            artList.length ? h("div", { className: "eg-label", style: { marginTop: "12px" } }, "失败/超时训练记录（避坑记忆，已退还配额）") : null,
            h(ModelTrainFailures, {
              failures: failList,
              artifacts: artList,
              onInspectArtifact: setInspectedArtifact,
            })) : null) : null,
          acqEvents.length ? h(Card, {
            title: `动态获取的框架与权重（${acqEvents.length}）`,
            hint: "由智能体在 Mode B 进化过程中于宿主机按需安装的 PyPI 包或下载的 HuggingFace 权重（沙箱全程无网只读复用）。",
          },
          h("div", { className: "eg-chip-row", style: { flexWrap: "wrap", gap: "6px" } }, acqEvents.map((ev, idx) => {
            const isPkg = ev.kind === "package";
            const label = isPkg
              ? (Array.isArray(ev.packages) ? ev.packages.join(", ") : "package")
              : `${ev.repo_id || "model"}${ev.revision ? `@${String(ev.revision).slice(0, 12)}` : ""}`;
            const detail = isPkg
              ? (ev.ok ? "已安装" : (ev.error || "失败"))
              : (ev.ok ? `${isNum(ev.size_mb) ? `${Number(ev.size_mb).toFixed(1)} MB` : "已下载"}${ev.cached ? " · 缓存" : ""}` : (ev.error || "失败"));
            return h(Tag, {
              key: `${ev.kind || "acq"}-${idx}`,
              tone: ev.ok ? "success" : "danger",
              title: ev.reason || ev.error || "",
            }, `G${ev.generation ?? "?"} · ${isPkg ? "PyPI" : "HF"} · ${label} (${detail})`);
          }))) : null,
          h(ScoreCard, { view, catalog, onPick: pick, go, liveInfo }),
          h(Verification, { view, catalog, ask, act })),
        h("div", { hidden: section !== "process" }, h(Process, { view, catalog, go, focus, liveInfo, onInspectArtifact: setInspectedArtifact })),
        h("div", { hidden: section !== "versions" },
          h(LineageCard, { view, catalog, onPick: pick }),
          h(Scoreboard, { view, catalog, liveInfo }),
          h(HarnessCard, { view })),
        h("div", { hidden: section !== "settings" }, h(ConfigCard, { view, catalog, go })),
        h(ArtifactDetailModal, {
          target: inspectedArtifact,
          view,
          onInspect: setInspectedArtifact,
          onClose: () => setInspectedArtifact(null),
        }));
    }

    function filterRoundEpisodes(round, episodes) {
      const list = episodes || [];
      if (!round) return [];
      const since = timeOf(round.started_at) ?? 0;
      const afterStart = (item) => {
        const started = timeOf(item.started_at);
        return started === null || started >= since - 1000;
      };
      if (round.plan) {
        return list.filter((item) => {
          if (item.context?.relay_stage != null) return false;
          if (item.context?.round_plan != null && round.plan.id) {
            return item.context.round_plan === round.plan.id;
          }
          return afterStart(item);
        });
      }
      const stages = round.relay_stages || [];
      const activeStage = stages.find((st) => !st.finished && st.plan_id);
      if (activeStage) {
        return list.filter((item) => {
          const epPlan = item.context?.round_plan;
          const epStage = item.context?.relay_stage;
          if (epPlan != null) {
            if (epPlan !== activeStage.plan_id) return false;
            if (epStage != null && Number(epStage) !== Number(activeStage.stage)) return false;
            return true;
          }
          return epStage != null && Number(epStage) === Number(activeStage.stage);
        });
      }
      if (stages.length > 0) return [];
      return list.filter((item) => item.context?.relay_stage == null && afterStart(item));
    }

    function toRoundEntry(item) {
      return {
        episode: item.episode,
        task: item.task_id,
        harness: typeof item.harness === "string" ? item.harness : (item.harness?.digest ?? null),
        role: item.context?.role,
        candidate: item.context?.candidate ?? null,
        replicate: item.context?.replicate ?? 0,
        relay_stage: item.context?.relay_stage ?? null,
        status: item.status,
        score: item.score,
        score_status: item.score_status,
        score_rejudged: Boolean(item.score_rejudged),
        tokens: item.tokens,
        seconds: item.seconds,
        started_at: item.started_at,
        error: item.error,
      };
    }

    /** Provisional intra-generation scores computed from completed episodes before the round writes its final decision. */
    function liveRoundSummary(view, round, mine) {
      const tasks = view.suite?.train || [];
      const entries = (mine || []).map(toRoundEntry);
      const scored = entries.filter((entry) => SCORED.includes(entry.status) && scoreUsable(entry) && isNum(entry.score));
      // Fallback per-task incumbent score from earlier finished rounds of the same incumbent digest.
      const priorIncByTask = groupScoresByTask(
        (view.rounds || []).filter((other) => other !== round && other.finished).flatMap((other) => other.episodes || []),
        (entry) => !entry.fast_track && !entry.reused && entry.status !== "pruned" && entry.harness === round.incumbent,
      );
      const incByTask = groupScoresByTask(scored, (entry) => entry.role === "incumbent");
      const incMeanOf = (task) => {
        const own = incByTask.get(task);
        if (own && own.length) return { value: mean(own), fromPrior: false };
        const prior = priorIncByTask.get(task);
        if (prior && prior.length) return { value: mean(prior), fromPrior: true };
        return null;
      };
      const incScoredTasks = tasks.map((task) => incByTask.get(task)).filter((vals) => vals && vals.length).map((vals) => mean(vals));
      const provisionalIncumbent = incScoredTasks.length ? mean(incScoredTasks) : null;
      const activeStage = !round.plan ? (round.relay_stages || []).find((st) => !st.finished && st.plan_id) : null;
      const stageTasks = activeStage && (activeStage.tasks || []).length ? activeStage.tasks : tasks;
      const trackedCandidates = activeStage ? (activeStage.candidates || []) : (round.candidates || []);
      const candidates = new Map();
      for (const candidate of trackedCandidates) {
        const candEntries = scored.filter((entry) => entry.role === "candidate" && entry.candidate === candidate.name);
        if (!candEntries.length) continue;
        const candByTask = groupScoresByTask(candEntries);
        const taskPoints = [];
        for (const task of tasks) {
          const vals = candByTask.get(task);
          if (!vals || !vals.length) continue;
          const cMean = mean(vals);
          const inc = incMeanOf(task);
          taskPoints.push({
            task,
            candidate: cMean,
            incumbent: inc ? inc.value : null,
            delta: inc ? cMean - inc.value : null,
            fromPrior: inc ? inc.fromPrior : false,
            episodes: vals.length,
          });
        }
        const paired = taskPoints.filter((item) => isNum(item.delta));
        const deltas = paired.map((item) => item.delta);
        const delta = deltas.length ? mean(deltas) : null;
        let interval = isNum(delta) ? [delta, delta] : null;
        if (deltas.length >= 3) {
          const variance = deltas.reduce((sum, item) => sum + (item - delta) ** 2, 0) / (deltas.length - 1);
          const half = 1.96 * Math.sqrt(variance / deltas.length);
          interval = [delta - half, delta + half];
        } else if (deltas.length === 2) {
          interval = [Math.min(...deltas), Math.max(...deltas)];
        }
        const ordered = [...candEntries].sort((a, b) => (timeOf(a.started_at) ?? 0) - (timeOf(b.started_at) ?? 0));
        let runningSum = 0;
        const trail = ordered.map((entry, idx) => {
          runningSum += entry.score;
          const inc = incMeanOf(entry.task);
          return {
            seq: idx + 1,
            episode: entry.episode,
            task: entry.task,
            score: entry.score,
            incumbent: inc ? inc.value : null,
            cumMean: runningSum / (idx + 1),
          };
        });
        const side = !interval ? "noise"
          : deltas.length >= 2 && interval[0] > 0 ? "above"
            : deltas.length >= 2 && interval[1] < 0 ? "below" : "noise";
        candidates.set(candidate.name, {
          round,
          candidate,
          provisional: true,
          delta,
          interval,
          side,
          before: paired.length ? mean(paired.map((item) => item.incumbent)) : null,
          after: paired.length ? mean(paired.map((item) => item.candidate)) : mean(taskPoints.map((item) => item.candidate)),
          paired: paired.length,
          totalTasks: stageTasks.length,
          better: paired.filter((item) => item.delta > 0).length,
          candScored: candEntries.length,
          incScored: scored.filter((entry) => entry.role === "incumbent").length,
          taskPoints,
          trail,
        });
      }
      return {
        generation: round.generation,
        round,
        entries,
        scored,
        provisionalIncumbent,
        incTasksDone: incScoredTasks.length,
        totalTasks: stageTasks.length,
        candidates,
      };
    }

    /** Shadow template bootstrap progress & Top-2 frontier summary (cold-start Gen 0 -> Gen 1). */
    function BootstrapCard({ view, go = null }) {
      const steps = Array.isArray(view.bootstrap_steps) ? view.bootstrap_steps : [];
      if (!steps.length) return null;
      const frontier = Array.isArray(view.bootstrap_frontier) ? view.bootstrap_frontier : [];
      const lastStep = steps[steps.length - 1] || {};
      const maxSteps = isNum(lastStep.max_steps) ? lastStep.max_steps
        : (isNum(view.config?.bootstrap_max_steps) ? view.config.bootstrap_max_steps : steps.length);
      const statusTag = !view.bootstrap_completed
        ? h(Tag, { tone: "info" }, `进行中（${steps.length}/${maxSteps} 步）`)
        : view.bootstrap_graduated
          ? h(Tag, { tone: "success" }, "已毕业 → 进入 Gen 1 官方门禁")
          : h(Tag, { tone: "warning" }, "已退出 → 回退常规进化");
      const exitLabel = view.bootstrap_exit_reason
        ? (BOOTSTRAP_EXIT_REASONS[view.bootstrap_exit_reason] || String(view.bootstrap_exit_reason))
        : null;
      const agentBase = isNum(lastStep.inc_agent_score) ? signed(lastStep.inc_agent_score, 3) : null;
      const tplBase = isNum(lastStep.inc_tpl_score) ? signed(lastStep.inc_tpl_score, 3) : null;
      return h(Card, {
        title: "冷启动模板引导（Shadow Bootstrap）",
        hint: "在 Gen 0 发现种子模板大幅落后智能体时，于 Gen 1 前执行纯模板影子迭代（确定性验证、不直接采纳），达标后送入官方全智能体 Wilcoxon 门禁。",
        actions: statusTag,
      },
      (agentBase !== null || exitLabel) ? h("div", { className: "eg-meta", style: { marginBottom: "8px" } },
        tplBase !== null ? h("span", null, h("b", null, "种子模板"), tplBase) : null,
        agentBase !== null ? h("span", null, h("b", null, "Gen 0 智能体基线"), agentBase) : null,
        exitLabel ? h("span", null, h("b", null, "状态说明"), exitLabel) : null) : null,
      h(Table, { head: ["步数", "状态", ["候选", "num"], ["最优确定性分", "num"], ["步增量", "num"], "前沿硬门禁", ["评审用时", "num"]] },
        steps.map((st, idx) => {
          const stepNum = isNum(st?.step) ? st.step : idx + 1;
          const stepMax = isNum(st?.max_steps) ? st.max_steps : maxSteps;
          const cands = Array.isArray(st?.candidates) ? st.candidates : [];
          const stepFrontier = Array.isArray(st?.frontier) ? st.frontier : [];
          const hardOk = stepFrontier.filter((f) => f && f.hard_gates_passed).length;
          const evSec = isNum(st?.evolver?.seconds) ? duration(st.evolver.seconds) : "–";
          const bootGen = isNum(st?.evolver?.generation) ? st.evolver.generation : 1;
          const openBootStep = typeof go === "function" && view?.run_id && st?.evolver?.trajectory?.dir
            ? () => go({
              page: "evolver",
              id: `${view.run_id}|${bootGen}|bootstrap_${stepNum}`,
              back: { page: "evolution", id: view.run_id },
            })
            : null;
          return h("tr", { key: `boot-${stepNum}` },
            h("td", null, openBootStep
              ? h(Link, { onClick: openBootStep }, `Step ${stepNum}/${stepMax} →`)
              : `Step ${stepNum}/${stepMax}`),
            h("td", null, st?.finished ? (st.graduated ? h(Tag, { tone: "success" }, "毕业") : h(Tag, { tone: "neutral" }, "完成"))
              : h(Tag, { tone: "info" }, "进行中")),
            h("td", { className: "num" }, String(cands.length)),
            h("td", { className: "num" }, isNum(st?.best_score) ? signed(st.best_score, 3) : "–"),
            h("td", { className: "num" }, isNum(st?.step_gain) ? signed(st.step_gain, 3) : "–"),
            h("td", null, stepFrontier.length ? `${hardOk}/${stepFrontier.length} 通过` : "–"),
            h("td", { className: "num" }, evSec));
        })),
      frontier.length ? h("div", { className: "eg-chip-row", style: { marginTop: "8px", flexWrap: "wrap", gap: "6px" } },
        frontier.map((item, idx) => {
          const scoreTxt = isNum(item?.det_score) ? signed(item.det_score, 3) : "–";
          const probeTxt = isNum(item?.probe_pass_rate) ? ` · probe ${Math.round(item.probe_pass_rate * 100)}%` : "";
          return h(Tag, {
            key: `boot-f-${item?.digest || idx}`,
            tone: item?.hard_gates_passed ? "success" : "neutral",
          }, `Top-${idx + 1} ${item?.label || short(item?.digest)} · ${scoreTxt}${probeTxt}`);
        })) : null);
    }

    /** What runs now: the current generation's episodes (polled while the run is active), with its progress. */
    function LiveCard({ view, catalog, go, liveEpisodes, liveInfo }) {
      const round = (view.rounds || [])[(view.rounds || []).length - 1];
      const roundFinished = Boolean(round?.finished);
      const bootSteps = Array.isArray(view.bootstrap_steps) ? view.bootstrap_steps : [];
      const activeBoot = bootSteps.find((st) => st && !st.finished);
      const mine = round && !roundFinished ? filterRoundEpisodes(round, liveEpisodes) : [];
      const relayTotal = relayCount(view.config, catalog);
      const activeStage = !roundFinished && !round?.plan && relayTotal > 1 ? (round?.relay_stages || []).find((st) => !st.finished && st.plan_id) : null;
      const resumed = timeOf(round?.resumed_at) ?? 0;
      const live = mine.filter((item) => item.status === "running" && (timeOf(item.started_at) ?? 0) >= resumed - 1000);
      // one slot per version, task and replicate: an episode tried again after a provider failure counts once, at its end
      const slot = (item) => [item.context?.role, item.context?.candidate, item.task_id, item.context?.replicate].join("|");
      const busy = new Set(live.map(slot));
      const isGraduation = Boolean(round?.bootstrap_graduation || round?.plan?.bootstrap_graduation);
      const inRelayReview = !roundFinished && !isGraduation && Boolean(round?.generation) && relayTotal > 1 && !round?.plan && !activeStage;
      const reviewing = !isGraduation && (inRelayReview || (!roundFinished && Boolean(round?.generation) && relayTotal <= 1 && (!round.evolver || round.evolver.rerun))); // no episodes until it ends
      const runnable = Array.isArray(round?.plan?.candidates)
        ? round.plan.candidates.length
        : (round?.candidates || []).filter((candidate) => candidate.status === "proposed" || (candidate.digest && candidate.decision)).length;
      const idle = !roundFinished && Boolean(round?.generation) && !reviewing && !activeStage && !runnable; // no candidate can run: the loop runs no episodes
      const observedIncSlots = activeStage ? new Set(mine.filter((item) => item.context?.role === "incumbent").map((item) => item.task_id)).size : 0;
      const plannedIncSlots = activeStage && Array.isArray(activeStage.incumbent_tasks) ? activeStage.incumbent_tasks.length : 0;
      const incSlots = activeStage ? Math.max(plannedIncSlots, observedIncSlots) : 0;
      const planReused = round?.incumbent_reused !== undefined ? Boolean(round.incumbent_reused) : Boolean(round?.plan?.incumbent_reused);
      const hasLiveInc = mine.some((item) => item.context?.role === "incumbent"
        && (!resumed || (timeOf(item.started_at) ?? 0) >= resumed - 1000));
      const incReused = planReused && !hasLiveInc;
      const incArm = incReused ? 0 : 1;
      const done = new Set(mine.filter((item) => (!activeStage && incReused && item.context?.role === "incumbent"
        ? false
        : (round?.plan || activeStage) ? SCORED.includes(item.status) : item.status !== "running"))
        .map(slot).filter((key) => !busy.has(key))).size;
      const plannedRepeats = round?.plan?.fast_track ? 1 : (view.config?.repeats || 1);
      const incPlannedReps = !incArm ? 0
        : (round?.generation === 0 && isNum(round?.plan?.incumbent_repeats)
          ? round.plan.incumbent_repeats
          : (round?.generation > 0 && isNum(round?.plan?.incumbent_refresh_repeats)
            ? round.plan.incumbent_refresh_repeats
            : plannedRepeats));
      const trainCount = (view.suite?.train || []).length;
      const total = activeStage
        ? (activeStage.tasks || []).length * (activeStage.candidates || []).length + incSlots
        : round && !roundFinished && !reviewing && !idle ? trainCount * (incPlannedReps + plannedRepeats * runnable) : 0;
      const scopeLabel = activeStage ? `接力阶段 ${activeStage.stage}/${relayTotal} ` : "这一代 ";
      const reuseNote = !activeStage && incReused ? "，已复用在任" : "";
      const quiet = activeBoot && roundFinished
        ? `正在执行模板引导第 ${activeBoot.step ?? bootSteps.length}/${activeBoot.max_steps ?? view.config?.bootstrap_max_steps ?? "?"} 步（纯模板影子迭代与确定性验证，不消耗全智能体回合）。`
        : roundFinished ? "本代已完成，正在整理诊断并准备下一代。"
          : reviewing ? "评审智能体正在读证据、写候选；它结束后回合才开始。"
            : idle ? "这一代没有可以运行的候选，不跑回合。" : "现在没有运行中的回合。";
      const scoredDone = (liveInfo?.scored || []).slice().sort((a, b) => (timeOf(b.started_at) ?? 0) - (timeOf(a.started_at) ?? 0));
      return h(Card, { title: "正在进行", hint: phaseOf(view, catalog) },
        total ? h("div", { className: "eg-live" },
          h("div", { className: "eg-progress" }, h("i", { style: { width: `${Math.min(100, (done / total) * 100)}%` } })),
          h("span", null, `${scopeLabel}${Math.min(done, total)} / ${total} 个回合已结束${live.length ? `，${live.length} 个正在运行` : ""}`
            + `${reuseNote}（同时最多 ${view.config?.concurrency ?? "?"} 个）`)) : null,
        live.length ? h(Table, { head: ["任务", "版本", "模型", ["已运行", "num"], "回合"] },
          live.map((item) => h("tr", { key: item.episode, className: "eg-click",
            onClick: () => go({ page: "episode", id: item.episode, back: { page: "evolution", id: view.run_id } }) },
            h("td", null, h(TaskLabel, { catalog, id: item.task_id })),
            h("td", null, roleText(item.context)),
            h("td", null, item.model || "–"),
            h("td", { className: "num" }, duration((Date.now() - (timeOf(item.started_at) || Date.now())) / 1000)),
            h("td", null, h(Mono, null, item.episode))))) : hint(quiet),
        scoredDone.length ? h("div", { className: "eg-live-scores" },
          h("div", { className: "eg-label", style: { marginTop: 0 } }, `本代已完结回合实时成绩（共 ${scoredDone.length} 个，点开看单回合时间线）`),
          h("div", { className: "eg-cell-chips", style: { marginTop: "6px" } },
            scoredDone.slice(0, 16).map((entry) => h(EpisodeScoreChip, {
              key: entry.episode, entry, catalog, go, back: { page: "evolution", id: view.run_id },
            })))) : null);
    }

    function Scoreboard({ view, catalog, liveInfo }) {
      const tasks = view.suite?.train || [];
      const table = new Map();
      const liveDigests = new Set();
      const seenEps = new Set();
      const addEntry = (entry) => {
        if (entry.reused || entry.status === "pruned") return;
        if (entry.episode && seenEps.has(entry.episode)) return;
        if (entry.episode) seenEps.add(entry.episode);
        if (!isNum(entry.score) || !SCORED.includes(entry.status) || !scoreUsable(entry)) return;
        if (!table.has(entry.harness)) table.set(entry.harness, new Map());
        const byTask = table.get(entry.harness);
        if (!byTask.has(entry.task)) byTask.set(entry.task, []);
        byTask.get(entry.task).push(entry.score);
      };
      for (const round of view.rounds || []) {
        for (const entry of round.episodes || []) addEntry(entry);
      }
      if (liveInfo && !(liveInfo.round?.episodes || []).length) {
        for (const entry of liveInfo.scored || []) {
          addEntry(entry);
          if (entry.harness) liveDigests.add(entry.harness);
        }
      }
      if (!table.size) return null;
      const start = table.get(view.seed?.digest);
      const base = (task) => (start?.get(task) ? mean(start.get(task)) : null);
      const refs = [...new Set(Object.values(view.task_references || {}).flatMap((item) => Object.keys(item)))].filter((name) => name !== "naive");
      return h(Card, { title: "各版本在每个训练任务上的成绩", hint: "隐藏期总技能（相对朴素基线，大于 0 更好）的各回合均值，括号里是回合数，悬停看每个回合。"
        + "底色表示比起点版本在这个任务上高（绿）还是低（红）。对照行是宿主内置的方法在同一批起点上的成绩。" },
        h(Table, { head: ["版本", ...tasks.map((task) => taskHead(catalog, task)), ["平均", "num"]] },
          [...table.entries()].map(([digest, byTask]) => {
            const means = [];
            return h("tr", { key: digest },
              h("td", { style: { whiteSpace: "nowrap" } }, `${versionAlias(view, digest)} `, h(Mono, null, short(digest)),
                digest === view.incumbent ? h(Fragment, null, " ", h(Tag, { tone: "success" }, "在任"))
                  : liveDigests.has(digest) ? h(Fragment, null, " ", h(Tag, { tone: "info" }, "进行中")) : null),
              tasks.map((task) => {
                const values = byTask.get(task) || [];
                if (!values.length) return h("td", { key: task, className: "num eg-faint" }, "–");
                const value = mean(values);
                means.push(value);
                return h("td", { key: task, className: "num", style: { background: isNum(base(task)) ? mix(value - base(task), 0.03) : undefined },
                  title: values.map((item) => signed(item)).join("、") }, signed(value, 3), h("span", { className: "eg-faint" }, ` (${values.length})`));
              }),
              h("td", { className: "num" }, h("b", null, means.length ? `${signed(mean(means), 3)}${means.length < tasks.length ? ` (${means.length}/${tasks.length})` : ""}` : "–")));
          }),
          refs.map((name) => {
            const values = tasks.map((task) => view.task_references?.[task]?.[name]);
            return h("tr", { key: `ref-${name}`, className: "eg-faint" }, h("td", { title: `宿主内置的预报方法 ${name}` }, `对照：${REFERENCE_NAMES[name] || name}`),
              values.map((value, index) => h("td", { key: tasks[index], className: "num" }, signed(value, 3))),
              h("td", { className: "num" }, signed(mean(values.filter(isNum)), 3)));
          })));
    }

    function niceTicks(lo, hi, count = 5) {
      const raw = (hi - lo) / count;
      const magnitude = 10 ** Math.floor(Math.log10(raw));
      const step = [1, 2, 2.5, 5, 10].map((m) => m * magnitude).find((s) => s >= raw) || raw;
      const ticks = [];
      for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-12; t += step) ticks.push(Number(t.toFixed(10)));
      return { ticks, digits: Math.max(0, -Math.floor(Math.log10(step)) + (step / magnitude === 2.5 ? 1 : 0)) };
    }

    function VersionsTable({ body, field, catalog }) {
      const versions = body.versions || {};
      const labels = ["seed", "final"].filter((label) => versions[label]);
      const tasks = [...new Set(labels.flatMap((label) => Object.keys(versions[label][field] || {})))].sort();
      return h(Table, { head: ["任务", ...labels.map((label) => [label === "seed" ? "起点" : "最终", "num"]), ...(labels.length > 1 ? [["最终 − 起点", "num"]] : []), "回合"] },
        tasks.map((task) => {
          const entries = labels.map((label) => versions[label][field]?.[task] || {});
          const scores = entries.map((entry) => (field === "episodes"
            ? (SCORED.includes(entry.status) && entry.infra_valid !== false && scoreUsable(entry) ? entry.score : null)
            : (scoreUsable(entry) ? entry.score : null)));
          const change = labels.length > 1 && isNum(scores[0]) && isNum(scores[1]) ? scores[1] - scores[0] : null;
          return h("tr", { key: task }, h("td", null, h(TaskLabel, { catalog, id: task })),
            scores.map((value, index) => h("td", { key: labels[index], className: `num ${toneClass(value)}` }, signed(value, 3))),
            labels.length > 1 ? h("td", { className: `num ${toneClass(change)}` }, signed(change, 3)) : null,
            h("td", { className: "eg-faint" }, entries.map((entry) => entry.episode
              ? `${(entry.episodes || []).length > 1 ? `${entry.episodes.length} 个回合的程序（取平均）` : short(entry.episode)}${entry.reused ? "（复用）" : ""}`
              : "").filter(Boolean).join("、")));
        }));
    }

    function Verification({ view, catalog, ask, act }) {
      const finished = view.status === "finished";
      const sealed = view.verification?.sealed || {};
      const failures = view.verification?.failures || {};
      const count = view.suite?.holdout_tasks ?? 0;
      const busy = Boolean(view.verifying || (finished && view.active && view.config?.auto_verify_on_finish !== false));
      const holdout = view.verification?.holdout;
      const unfinished = holdout ? (holdout.tasks || []).filter((task) => Object.values(holdout.versions || {})
        .some((version) => {
          const ep = version.episodes?.[task];
          return !SCORED.includes(ep?.status) || ep?.infra_valid === false || !scoreUsable(ep);
        })) : [];
      const run = async (kind, stage, opts = {}) => {
        const force = Boolean(opts.force);
        const allowMixed = Boolean(opts.allow_mixed_scope);
        const ok = await ask(kind === "holdout" && force
          ? { title: "强制接管并补跑留出验证？", text: "强制接管可能因上次进程中断残留的运行中留出声明，仅重跑尚未取得有效成绩的任务；已有有效成绩的任务直接复用。", confirm: "强制补跑" }
          : kind === "holdout" && unfinished.length
            ? { title: `补跑 ${unfinished.length} 个留出任务？`, text: "只重跑上次没有成绩的回合（服务故障或被中断）；已有成绩的回合直接复用。", confirm: "开始补跑" }
            : kind === "holdout"
              ? { title: `在 ${count} 个留出任务上验证？`, text: "起点版本和最终版本在每个留出任务上各运行一个回合（按这次运行的模型和回合预算）。同一版本在同样的模型和预算下，每个留出任务只运行一次，跨运行有效；模型或预算不同时重新运行。", confirm: "开始验证" }
              : allowMixed
                ? { title: `允许跨尺度在封存时期 ${stage} 上评测？`, text: "以 allow_mixed_scope=true 在封存时期上重判起点与最终版本的程序（用于混合评估尺度套件）。每个版本每个任务只评一次。", confirm: "允许跨尺度评测" }
                : { title: `在封存时期 ${stage} 上评测？`, text: "把两个版本提交过的预测程序在更晚的封存时期上重新拟合、逐时刻预报。每个版本每个任务只评一次，已评完的任务立刻写入账本；中途中断后再评只补没有结果的任务。", confirm: "开始评测" });
        if (ok) {
          const payload = { kind, ...(stage ? { stage } : {}), ...(force ? { force: true } : {}), ...(allowMixed ? { allow_mixed_scope: true } : {}) };
          act("verify", payload, "验证已开始，结果会显示在这里");
        }
      };
      const holdoutFail = failures.holdout;
      const valFail = failures.validation;
      const finalFail = failures.final_test;
      const rows = [
        { key: "holdout", label: `留出任务（${count} 个）`, body: view.verification?.holdout, field: "episodes",
          failure: holdoutFail,
          hint: "起点和最终版本在进化中没见过的任务上各跑一个回合",
          button: h("span", { style: { display: "inline-flex", gap: "6px", flexWrap: "wrap" } },
            h(Button, { variant: "primary", disabled: !finished || busy || !count, onClick: () => run("holdout") }, "运行留出验证"),
            holdoutFail ? h(Button, { disabled: !finished || busy || !count, onClick: () => run("holdout", undefined, { force: true }) }, "强制接管重试") : null) },
        { key: "validation", label: "封存时期 validation", body: sealed.validation, field: "tasks",
          failure: valFail,
          hint: "在更晚的封存时期上重判两个版本提交过的程序",
          button: h("span", { style: { display: "inline-flex", gap: "6px", flexWrap: "wrap" } },
            h(Button, { variant: "primary", disabled: !finished || busy, onClick: () => run("sealed", "validation") }, "评测 validation"),
            valFail ? h(Button, { disabled: !finished || busy, onClick: () => run("sealed", "validation", { allow_mixed_scope: true }) }, "允许跨尺度评测") : null) },
        { key: "final_test", label: "封存时期 final_test", body: sealed.final_test, field: "tasks",
          failure: finalFail,
          hint: sealed.validation ? "最后一道检验，每个版本每个任务只评一次" : "须在 validation 之后",
          button: h("span", { style: { display: "inline-flex", gap: "6px", flexWrap: "wrap" } },
            h(Button, { variant: "primary", disabled: !finished || busy || !sealed.validation || sealed.validation.complete === false,
              onClick: () => run("sealed", "final_test") }, "评测 final_test"),
            finalFail ? h(Button, { disabled: !finished || busy || !sealed.validation || sealed.validation.complete === false,
              onClick: () => run("sealed", "final_test", { allow_mixed_scope: true }) }, "允许跨尺度评测") : null) },
      ];
      const live = view.active || (view.status === "running" && !view.stale);
      return h(Card, { title: "独立验证", hint: finished ? "最终版本相对起点版本的提升，还要在进化中没见过的任务和更晚的时期上各验证一次。"
        + `区间的算法和采纳门槛相同（${view.gates?.test === "signed_rank" ? "任务太少时改用 t 区间或分层自助区间" : "任务少于 3 个时改用分层自助区间"}）；`
        + "区间描述当前任务组的表现，跨场地或季节需要新的独立数据。"
        : live ? "运行完成后可以验证。" : "运行还没有结束：要验证现在的在任版本，先点上面的「结束运行」（结束后不能再继续）；也可以继续运行，跑完再验证。",
        actions: busy ? h(Tag, { tone: "info" }, "验证进行中") : null },
      h(Table, { head: ["检验", ["起点", "num"], ["最终", "num"], ["最终 − 起点", "num"], "任务组区间与结论"] },
        rows.map((row) => {
          if (!row.body) {
            return h("tr", { key: row.key }, h("td", null, row.label), h("td", { colSpan: 3, className: "eg-faint" },
              row.hint,
              row.failure ? h("div", { className: "eg-bad", style: { marginTop: "4px" } },
                `上次失败（${row.failure.error_type || "Error"}）：${String(row.failure.message || row.failure.error || "").slice(0, 180)}`) : null),
            h("td", null, row.button));
          }
          const decision = row.body.decision;
          const means = row.body.means || {};
          const change = isNum(decision?.delta) ? decision.delta : isNum(means.seed) && isNum(means.final) ? means.final - means.seed : null;
          return h("tr", { key: row.key },
            h("td", null, row.label, h("div", { className: "eg-faint" }, when(row.body.at))),
            h("td", { className: "num" }, signed(means.seed, 3)),
            h("td", { className: "num" }, signed(means.final, 3)),
            h("td", { className: `num ${toneClass(change)}` }, h("b", null, signed(change, 3))),
            h("td", null, decision ? h(Fragment, null, `${decision.basis === "tasks_signed_rank" ? "位置" : "均值"}区间 [${signed(decision.interval[0], 3)}, ${signed(decision.interval[1], 3)}] → `,
              h("span", { className: decision.reason === "improved" ? "eg-good" : "" }, reasonText(catalog, decision.reason)))
              : h("span", { className: "eg-faint" }, Object.keys(row.body.versions || {}).length < 2 ? "只有一个版本（没有采纳过候选），没有可比较的对象" : "没有可比较的任务"),
              decision ? decisionBreakdown(decision) : null,
              row.failure ? h("div", { className: "eg-bad", style: { marginTop: "4px" } },
                `上次失败（${row.failure.error_type || "Error"}）：${String(row.failure.message || row.failure.error || "").slice(0, 180)}`) : null,
              row.key === "holdout" ? h("div", { style: { marginTop: "6px", display: "flex", gap: "6px", flexWrap: "wrap", alignItems: "center" } },
                unfinished.length ? h("span", { className: "eg-bad" }, `${unfinished.length} 个任务没有可用成绩 `)
                  : row.body.complete === false && (row.body.missing || []).length
                    ? h("span", { className: "eg-bad" }, `缺 ${row.body.missing.length} 项：${missingText(row.body.missing)} `) : null,
                h(Button, { disabled: busy || !finished, onClick: () => run("holdout") },
                  unfinished.length || row.body.complete === false ? "补跑" : "核验并补跑"),
                (unfinished.length || row.body.complete === false || row.failure)
                  ? h(Button, { disabled: busy || !finished, onClick: () => run("holdout", undefined, { force: true }) }, "强制接管补跑") : null) : null,
              row.key !== "holdout" && row.body.complete === false ? h("div", { style: { marginTop: "6px", display: "flex", gap: "6px", flexWrap: "wrap", alignItems: "center" } },
                h("span", { className: "eg-bad" }, `只评了计划的一部分，缺 ${(row.body.missing || []).length} 项：${missingText(row.body.missing)}。结论只代表评到的任务。 `),
                h(Button, { disabled: busy || !finished, onClick: () => run("sealed", row.key) }, "补评"),
                h(Button, { disabled: busy || !finished, onClick: () => run("sealed", row.key, { allow_mixed_scope: true }) }, "允许跨尺度补评")) : null));
        })),
      rows.filter((row) => row.body).map((row) => h(Details, { key: row.key, summary: `${row.label}：逐任务成绩` },
        h(VersionsTable, { body: row.body, field: row.field, catalog }))),
      h(AdoptionChecks, { view, ask, act, busy, live }));
    }

    const MISSING_REASONS = { no_program: "没有评过分的程序", awaiting_holdout: "留出验证还没有成绩", awaiting_validation: "validation 还没有结果", program_unavailable: "存档里的程序读不回或与评分时不符", holdout_conditions_differ: "留出回合的模型或预算与本次不同",
      missing_replicates: "重复回合不足", episode_record_unavailable: "找不到回合记录", mixed_episode_conditions: "回合条件不一致",
      predictions_unavailable: "预测产物不可用", unscored_episode: "回合没有有效成绩",
      infra_invalid_episode: "回合受基础设施故障/限流或工具死循环污染", prior_exposure_differs: "已封存的程序与本次计划不一致",
      prior_judge_protocol_differs: "已封存结果的裁判协议不同", mixed_judge_protocols: "回合使用了不同的裁判协议",
      pending_in_source_run: "待原运行补齐已登记的封存程序", mixed_bench_identities: "回合数据或任务版本不同",
      bench_identity_changed: "数据或任务与原回合不同", duplicate_episode: "重复引用了同一回合" };

    function decisionBreakdown(decision) {
      const groups = Object.entries(decision.groups || {}).map(([name, item]) => `${name} ${signed(item.delta, 4)}`);
      const horizons = Object.entries(decision.horizons || {}).map(([step, value]) => {
        const label = /^\d+$/.test(String(step)) ? `${step} 步` : String(step);
        return `${label} ${signed(value, 4)}`;
      });
      return groups.length || horizons.length ? h("div", { className: "eg-faint" },
        groups.length ? h("div", null, `数据组均值 ${groups.join(" · ")}`) : null,
        horizons.length ? h("div", null, `分时距增益 ${horizons.join(" · ")}`) : null) : null;
    }

    /** What a sealed verification or check could not judge, in words (``verify.sealed_plan``). */
    function missingText(missing) {
      const counts = {};
      for (const item of missing || []) counts[item.reason] = (counts[item.reason] || 0) + 1;
      return Object.entries(counts).map(([reason, count]) => `${MISSING_REASONS[reason] || reason} ${count} 项`).join("，");
    }

    /** The check of one adoption on the training tasks' sealed period, in words (null when there is none). */
    function checkText(check) {
      if (!check) return null;
      if (check.error) return `复核没有完成（${String(check.error).slice(0, 160)}）；运行再继续时、或在「独立验证」里可以补做。`;
      const decision = check.decision;
      if (!decision) return "复核时没有两个版本都有程序的训练任务，无从比较。";
      const { better, total } = tasksBetter(decision);
      return `在训练任务更晚、谁都没看过的封存时期 validation 上复核：被替换的版本 ${signed(check.means?.parent, 3)}，它 ${signed(check.means?.adopted, 3)}，`
        + `差 ${signed(decision.delta, 3)}（区间 [${signed(decision.interval[0], 3)}, ${signed(decision.interval[1], 3)}]，${CREDIBLE_TEXT[credibility(decision.interval)]}），`
        + `${total} 个任务里 ${better} 个更好。`
        + (check.complete === false ? `只评到部分训练任务（${missingText(check.missing)}）。` : "");
    }

    /** Every adoption of the run: its gain on the hidden period when it was adopted, and on the sealed period. */
    function AdoptionChecks({ view, ask, act, busy, live }) {
      const adoptions = view.adoptions || [];
      if (!adoptions.length) return null;
      // the same rule as the service (verify.unchecked): a check without an error counts, a later error does not undo it
      const checks = new Map();
      for (const item of view.adoption_checks || []) {
        if (!item.error || !checks.has(item.generation) || checks.get(item.generation).error) checks.set(item.generation, item);
      }
      const pending = adoptions.filter((item) => !checks.get(item.generation) || checks.get(item.generation).error);
      const run = async () => {
        if (await ask({ title: `复核 ${pending.length} 次采纳？`, text: "把每次采纳时比较用的程序（被采纳的候选和被它替换的版本）在训练任务的封存时期 validation 上重新拟合、逐时刻预报，"
          + "不运行智能体。每个版本每个任务在这个时期只评一次，已有的结果直接复用；final_test 留给最终验证。", confirm: "开始复核" })) {
          act("verify", { kind: "adoptions" }, "复核已开始，结果会显示在这里");
        }
      };
      return h("div", { className: "eg-subsection" },
        h("h3", null, "各次采纳的复核"),
        hint("每次采纳都是在训练任务的隐藏期上选出来的小提升，选得多了，一部分可能只是碰上了隐藏期的运气。"
          + "所以被采纳的候选和被它替换的版本提交过的程序，还要在训练任务更晚、谁都没看过的封存时期 validation 上再评一次"
          + "（每个版本每个任务只评一次，评过的直接复用）。评审智能体看不到这些结果，它们只给人判断这次进化。"),
        h(Table, { head: ["采纳", ["采纳时（隐藏期）", "num"], ["复核（validation）", "num"], "区间", ["更好的任务", "num"]] },
          adoptions.map((item) => {
            const check = checks.get(item.generation);
            const decision = check?.decision;
            const { better, total } = tasksBetter(decision);
            return h("tr", { key: item.generation },
              h("td", null, `第 ${item.generation} 代 候选 ${item.name}`, h("div", { className: "eg-faint" }, h(Mono, null, short(item.digest)))),
              h("td", { className: `num ${toneClass(item.delta)}` }, signed(item.delta, 3)),
              check && !check.error && decision
                ? h(Fragment, null,
                  h("td", { className: `num ${toneClass(decision.delta)}` }, h("b", null, signed(decision.delta, 3))),
                  h("td", null, `[${signed(decision.interval[0], 3)}, ${signed(decision.interval[1], 3)}]`),
                  h("td", { className: "num" }, `${better} / ${total}`))
                : h("td", { colSpan: 3, className: check?.error ? "eg-bad" : "eg-faint" },
                  check?.error ? `没有完成：${String(check.error).slice(0, 120)}` : check ? "没有可比较的任务" : live ? "运行会在这一代之后复核" : "还没有复核"));
          })),
        pending.length && !live ? h("div", { style: { marginTop: "8px" } },
          h(Button, { disabled: busy, onClick: run }, `复核 ${pending.length} 次采纳`)) : null);
    }

    /* ---- the evolution process: lineage graph, each generation's story ------------------------------------ */

    const CAND_TONE = { adopted: "adopted", passed: "success", proposed: "info", invalid: "danger", rejected: "danger",
      duplicate: "warning", unchanged: "warning" };
    const NOTE_KIND = { finding: "发现", lesson: "经验", dead_end: "无效方向" };

    /** The last attempt of each generation (a round cut short and run again appears twice in the record). */
    function lastAttempts(view) {
      const byGeneration = new Map();
      for (const round of view.rounds || []) byGeneration.set(round.generation, round);
      return [...byGeneration.values()].sort((a, b) => a.generation - b.generation);
    }

    /** A version's hidden-period score in one round: the mean over training tasks of its episodes' mean. */
    function versionMean(round, digest) {
      const byTask = groupScoresByTask(round?.episodes, (entry) => entry.harness === digest);
      return byTask.size ? mean([...byTask.values()].map(mean)) : null;
    }

    function tasksBetter(decision) {
      const tasks = decision?.tasks || [];
      return { better: tasks.filter((item) => isNum(item.delta) && item.delta > 0).length, total: tasks.length };
    }

    /** Where a candidate's content came from, in words. */
    function baseText(view, candidate) {
      const base = candidate.base?.digest
        ? candidate.base
        : (candidate.beam_parent && candidate.beam_parent !== candidate.parent
          ? { digest: candidate.beam_parent, label: candidate.beam_parent_label || short(candidate.beam_parent) }
          : null);
      if (!base?.digest) return "从在任版本出发";
      if (base.digest === view.seed?.digest) return `从起点版本出发（存档 ${base.label || "seed"}）`;
      for (const round of view.rounds || []) {
        const found = (round.candidates || []).find((item) => item.digest === base.digest);
        if (found) return `从本次第 ${round.generation} 代的候选 ${found.name} 出发（存档 ${base.label}）`;
        for (const st of round.relay_stages || []) {
          const rFound = (st.candidates || []).find((item) => item.digest === base.digest);
          if (rFound) return `从本次第 ${round.generation} 代接力阶段 ${st.stage} 的候选 ${rFound.label || rFound.name} 出发（存档 ${base.label}）`;
        }
      }
      return `从其他运行的候选 ${base.label || short(base.digest)} 出发（存档）`;
    }

    /** Text cut to a width in px at the graph's font size (a CJK character is about twice as wide as a Latin one). */
    function fit(text, width, size = 12) {
      let used = 0;
      let out = "";
      for (const char of String(text || "")) {
        used += /[\u2e80-\uffff]/.test(char) ? size : size * 0.6;
        if (used > width) return `${out}…`;
        out += char;
      }
      return out;
    }

    const G = { node: 164, height: 46, indent: 18, column: 212, row: 60, top: 30, left: 2 };

    /**
     * The run as a graph: a column per generation, its incumbent on top (the trunk) and its candidates below; an
     * edge from where each candidate started (the incumbent, an archived version of this run, or another run's)
     * and from an adopted candidate to the next generation's incumbent.
     */
    function Lineage({ view, catalog, onPick }) {
      const rounds = lastAttempts(view);
      if (!rounds.length) return null;
      const own = new Map(); // a candidate's digest -> its node
      rounds.forEach((round, index) => {
        (round.candidates || []).forEach((candidate) => {
          if (candidate.digest && !own.has(candidate.digest)) own.set(candidate.digest, `c${index}-${candidate.name}`);
        });
        (round.relay_stages || []).forEach((st) => (st.candidates || []).forEach((cand) => {
          if (cand.digest && !own.has(cand.digest)) own.set(cand.digest, `t${index}`);
        }));
      });
      const externals = [];
      for (const round of rounds) {
        for (const candidate of round.candidates || []) {
          const digest = candidate.base?.digest
            || (candidate.beam_parent && candidate.beam_parent !== round.incumbent ? candidate.beam_parent : null);
          const label = candidate.base?.label || candidate.beam_parent_label || (digest ? short(digest) : "");
          if (digest && !own.has(digest) && digest !== view.seed?.digest && !externals.some((item) => item.digest === digest)) {
            externals.push({ digest, label });
          }
        }
      }
      const shift = externals.length ? 1 : 0;
      const colX = (index) => G.left + (index + shift) * G.column;
      const rowY = (row) => G.top + row * G.row;
      const nodes = new Map();
      const edges = [];
      const add = (node) => nodes.set(node.id, node);
      const level = versionLevels(view);
      const origin = seedOrigin(view);
      rounds.forEach((round, index) => {
        const score = versionMean(round, round.incumbent);
        add({ id: `t${index}`, kind: "trunk", x: colX(index), y: rowY(0), tone: "neutral",
          title: round.generation === 0 ? `起点：${origin}` : `在任：${versionAlias(view, round.incumbent)}`,
          sub: isNum(score) ? [{ text: `这一代回合均分 ${signed(score, 3)}` }] : [{ text: short(round.incumbent).slice(0, 6) }],
          tip: `${round.generation === 0 ? "起点版本" : "这一代开始时的在任版本（当前在用的版本）"} ${short(round.incumbent)}`
            + (round.generation === 0 && (view.ancestry || [])[0] ? `：${day(view.ancestry[0].started_at)} 那次运行（${view.ancestry[0].run_id}）采纳的候选` : "")
            + (isNum(score) ? `\n这一代它的回合在各训练任务上的均分 ${signed(score, 3)}` : ""),
          pick: () => onPick({ generation: round.generation }) });
      });
      const end = rounds.length;
      const done = view.status === "finished";
      const changed = view.incumbent !== view.seed?.digest;
      const finalScore = level(view.incumbent);
      add({ id: `t${end}`, kind: "trunk", x: colX(end), y: rowY(0), tone: done && changed ? "success" : "neutral",
        title: `${done ? "最终" : "现在"}：${changed ? versionAlias(view, view.incumbent) : "仍是起点"}`,
        sub: [{ text: `${changed ? "换了新版本" : "没有换版本"}${isNum(finalScore) ? ` · ${signed(finalScore, 3)}` : ""}` }],
        tip: `${done ? "进化结束时" : "现在"}的在任版本 ${short(view.incumbent)}${isNum(finalScore) ? `\n成绩 ${signed(finalScore, 3)}：它作为在任版本的全部回合在各训练任务上的平均` : ""}` });
      for (let index = 0; index < end; index += 1) edges.push({ kind: "trunk", from: `t${index}`, to: `t${index + 1}` });
      externals.forEach((item, index) => add({ id: `x${index}`, kind: "external", x: G.left, y: rowY(index + 1), tone: "neutral",
        title: item.label || short(item.digest).slice(0, 6), sub: [{ text: "以前运行的候选（未采纳）" }],
        tip: `另一次运行（训练任务都在本次之内）里的候选 ${item.label}（${short(item.digest)}）：本次有候选从它出发` }));
      let rows = externals.length;
      rounds.forEach((round, index) => {
        (round.candidates || []).forEach((candidate, row) => {
          const decision = candidate.decision;
          const [status] = CAND_STATUS[candidate.status] || [candidate.status];
          const measured = decision && isNum(decision.delta);
          const { better, total } = tasksBetter(decision);
          const id = `c${index}-${candidate.name}`;
          const waiting = candidate.status === "proposed" ? (view.active && !round.finished ? "回合进行中" : "没有比较") : "没有运行";
          const side = measured ? credibility(decision.interval) : null;
          const gap = measured ? `${decision.delta >= 0 ? "高" : "低"} ${plain(Math.abs(decision.delta), 3)}` : "";
          add({ id, kind: "candidate", x: colX(index) + G.indent, y: rowY(row + 1), tone: CAND_TONE[candidate.status] || "neutral",
            title: `g${round.generation}${candidate.name} · ${status}`,
            sub: measured ? [{ text: `比在任${gap}`, tone: side === "above" ? "eg-good" : side === "below" ? "eg-bad" : undefined },
              { text: ` · ${CREDIBLE_TEXT[side]}` }] : [{ text: waiting }],
            tip: [candidate.summary, baseText(view, candidate), measured ? `比在任版本${gap}（${total} 个训练任务里 ${better} 个更好），误差范围 `
              + `[${signed(decision.interval?.[0], 3)}, ${signed(decision.interval?.[1], 3)}]：${reasonText(catalog, decision.reason)}` : ""].filter(Boolean).join("\n"),
            pick: () => onPick({ generation: round.generation, name: candidate.name }) });
          rows = Math.max(rows, row + 1);
          const base = candidate.base?.digest
            || (candidate.beam_parent && candidate.beam_parent !== round.incumbent ? candidate.beam_parent : null);
          if (!base) edges.push({ kind: "fork", from: `t${index}`, to: id });
          else if (own.has(base)) edges.push({ kind: "base", from: own.get(base), to: id });
          else if (base === view.seed?.digest) edges.push({ kind: "base", from: "t0", to: id });
          else edges.push({ kind: "external", from: `x${externals.findIndex((item) => item.digest === base)}`, to: id });
          if (round.finished && round.adopted === candidate.name) edges.push({ kind: "adopt", from: id, to: `t${index + 1}` });
        });
      });
      const path = (edge) => {
        const a = nodes.get(edge.from);
        const b = nodes.get(edge.to);
        if (!a || !b) return null;
        if (edge.kind === "fork") return `M${a.x + G.indent / 2},${a.y + G.height} V${b.y + G.height / 2} H${b.x}`;
        const [x1, y1, x2, y2] = [a.x + G.node, a.y + G.height / 2, b.x, b.y + G.height / 2];
        if (edge.kind === "trunk") return `M${x1},${y1} H${x2}`;
        const dx = Math.max(24, (x2 - x1) / 2);
        return `M${x1},${y1} C${x1 + dx},${y1} ${x2 - dx},${y2} ${x2},${y2}`;
      };
      const heads = [
        ...(shift ? [{ x: G.left, text: "以前运行里的候选" }] : []),
        ...rounds.map((round, index) => {
          const [outcome] = roundOutcome(view, round);
          return { x: colX(index), text: `第 ${round.generation} 代 · ${outcome}` };
        }),
        { x: colX(end), text: done ? "结果" : "现在" },
      ];
      const width = colX(end) + G.node + G.left;
      const height = rowY(rows) + G.height + 6;
      const order = { trunk: 0, fork: 1, external: 2, base: 3, adopt: 4 };
      // scaled down to the card's width, but not below 80% so its text stays readable (a wider graph scrolls);
      // never drawn larger than its size
      return h("svg", { width, height, viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "进化谱系图",
        style: { width: "100%", minWidth: `${Math.round(width * 0.8)}px`, maxWidth: `${width}px`, height: "auto" } },
        heads.map((item) => h("text", { key: `h${item.x}`, x: item.x + 2, y: 14, className: "head" }, item.text)),
        [...edges].sort((a, b) => order[a.kind] - order[b.kind]).map((edge, index) => {
          const d = path(edge);
          return d ? h("path", { key: `e${index}`, className: "edge", "data-kind": edge.kind, d }) : null;
        }),
        [...nodes.values()].map((node) => h("g", { key: node.id, className: "node", "data-kind": node.kind, "data-tone": node.tone,
          "data-pick": String(Boolean(node.pick)), transform: `translate(${node.x},${node.y})`, tabIndex: node.pick ? 0 : undefined,
          role: node.pick ? "button" : undefined, onClick: node.pick || undefined,
          onKeyDown: node.pick ? (event) => {
            if (event.key === "Enter" || event.key === " ") {
              event.preventDefault();
              node.pick();
            }
          } : undefined },
        h("title", null, node.tip || node.title),
        h("rect", { width: G.node, height: G.height, rx: 9 }),
        h("text", { x: 10, y: 18 }, fit(node.title, G.node - 18)),
        h("text", { x: 10, y: 36, className: "sub" }, node.sub.map((part, index) => h("tspan", { key: index,
          className: part.tone === "eg-good" ? "good" : part.tone === "eg-bad" ? "bad" : undefined }, part.text))))));
    }

    function Swatch({ tone, kind }) {
      return h("svg", { width: 22, height: 14, "aria-hidden": "true" },
        h("g", { className: "node", "data-tone": tone, "data-kind": kind }, h("rect", { x: 1, y: 1, width: 20, height: 12, rx: 3 })));
    }
    function Line({ kind }) {
      return h("svg", { width: 28, height: 10, "aria-hidden": "true" }, h("path", { className: "edge", "data-kind": kind, d: "M1,5 H27" }));
    }

    function LineageCard({ view, catalog, onPick }) {
      const rounds = lastAttempts(view);
      if (!rounds.length) return null;
      const item = (icon, text) => h("span", { key: text }, icon, text);
      const kinds = new Set();
      for (const round of rounds) {
        for (const candidate of round.candidates || []) {
          const hasBase = Boolean(
            candidate.base?.digest
            || (candidate.beam_parent && candidate.beam_parent !== round.incumbent),
          );
          kinds.add(hasBase ? "base" : "fork");
        }
      }
      return h(Card, { title: "版本从哪里来", hint: "每一列是一代。最上面一行是在任版本（当前在用的版本）：一路平着连下去，表示一直没有换。下面是这一代评审改出的候选，连线指向它是在哪个版本上改的。候选被采纳时，有一条绿线连到下一代的在任版本。点一个版本，跳到「每一代」里那一代的过程。" },
        h("div", { className: "eg-graph" }, h(Lineage, { view, catalog, onPick })),
        h("div", { className: "eg-legend eg-graph" },
          item(h(Line, { kind: "trunk" }), "在任版本延续到下一代"),
          kinds.has("fork") ? item(h(Line, { kind: "fork" }), "从在任版本改出") : null,
          kinds.has("base") ? item(h(Line, { kind: "external" }), "在以前没采纳的候选上接着改") : null,
          item(h(Line, { kind: "adopt" }), "采纳：成为下一代的在任"),
          item(h(Swatch, { tone: "adopted" }), "采纳"),
          item(h(Swatch, { tone: "danger" }), "没通过检查，没运行")),
        hint("“比在任高 0.016 · 在误差内”：候选的平均成绩比在任版本高 0.016，但这个差别比误差范围小，分不清是真的更好还是运气。"
          + "只有“可信地更好”且高得足够多的候选才会被采纳。"));
    }

    function roundOutcome(view, round) {
      if (!round.finished) return view.active ? ["进行中", "info"] : ["未完成", "warning"];
      if (round.generation === 0) return ["基线", "neutral"];
      if (round.adopted) return [`采纳 ${round.adopted}`, "success"];
      if (round.outcome === "relay_no_viable_candidate") return ["接力全败早停", "warning"];
      if (round.outcome === "no_candidates") return ["没有可运行的候选", "warning"];
      return ["保留在任", "neutral"];
    }

    /** A generation in one line: what came of it, in numbers (and why its best candidate was not adopted). */
    function roundLine(view, round, tries, catalog) {
      const parts = [];
      const compared = (round.candidates || []).filter((candidate) => isNum(candidate.decision?.delta));
      const describe = (candidate) => {
        const { better, total } = tasksBetter(candidate.decision);
        return `${signed(candidate.decision.delta, 4)}（${total} 个任务里 ${better} 个更好）`;
      };
      if (round.generation === 0) {
        const score = versionMean(round, round.incumbent);
        parts.push(`起点 ${short(round.incumbent).slice(0, 6)}`, isNum(score) ? `均分 ${signed(score, 3)}` : null);
      } else if (round.adopted) {
        const chosen = compared.find((candidate) => candidate.name === round.adopted);
        parts.push(chosen ? `比在任 ${describe(chosen)}` : null);
        const check = round.sealed_check?.error ? null : round.sealed_check?.decision;
        if (check) parts.push(`封存期复核 ${signed(check.delta, 3)}`);
      } else if (round.outcome === "relay_no_viable_candidate") {
        parts.push("接力候选均劣于在任，已跳过全量终审");
      } else if (compared.length) {
        const best = compared.reduce((top, candidate) => (candidate.decision.delta > top.decision.delta ? candidate : top));
        parts.push(`最好的候选 ${best.name} ${describe(best)}：${reasonText(catalog, best.decision.reason)}`);
      } else if ((round.candidates || []).length) {
        const counts = {};
        for (const candidate of round.candidates) counts[candidate.status] = (counts[candidate.status] || 0) + 1;
        parts.push(Object.entries(counts).map(([status, count]) => `${count} 个${(CAND_STATUS[status] || [status])[0]}`).join("、"));
      }
      const eps = round.episodes || [];
      const reusedN = eps.filter((e) => e.reused).length;
      const prunedN = eps.filter((e) => e.status === "pruned").length;
      const ranN = eps.length - reusedN - prunedN;
      const epNotes = [reusedN ? `复用在任 ${reusedN}` : null, prunedN ? `早剪 ${prunedN}` : null].filter(Boolean);
      const epText = epNotes.length ? `${ranN} 个实跑回合（${epNotes.join("、")}）` : `${eps.length} 个回合`;
      const frontierN = Array.isArray(round.frontier) ? round.frontier.length : 0;
      const artN = Array.isArray(round.model_artifacts) ? round.model_artifacts.length : 0;
      const failN = Array.isArray(round.model_train_failures) ? round.model_train_failures.length : 0;
      parts.push(
        epText,
        frontierN > 1 ? `Top-${frontierN} 精英束` : null,
        artN > 0 ? `独立模型 ${artN}` : null,
        failN > 0 ? `训练失败 ${failN}` : null,
        round.evolver ? `评审 ${duration(round.evolver.seconds)}` : null,
      );
      if (tries > 1) parts.push(`跑了 ${tries} 次（前 ${tries - 1} 次被中断，不算数）`);
      return parts.filter(Boolean).join(" · ");
    }

    function Process({ view, catalog, go, focus, liveInfo, onInspectArtifact = null }) {
      const rounds = lastAttempts(view); // a generation run again after an interruption: the attempt that counts
      const [open, setOpen] = useState(() => new Set([rounds.length - 1]));
      useEffect(() => setOpen((old) => (old.has(rounds.length - 1) ? old : new Set([...old, rounds.length - 1]))), [rounds.length]);
      useEffect(() => {
        if (!focus) return undefined;
        let index = -1;
        rounds.forEach((round, i) => {
          if (round.generation === focus.generation) index = i;
        });
        if (index < 0) return undefined;
        setOpen((old) => (old.has(index) ? old : new Set([...old, index])));
        const timer = setTimeout(() => {
          const target = (focus.name && document.getElementById(`eg-cand-${index}-${focus.name}`)) || document.getElementById(`eg-gen-${index}`);
          target?.scrollIntoView({ behavior: "smooth", block: "start" });
        }, 120);
        return () => clearTimeout(timer);
      }, [focus]);
      if (!rounds.length) return null;
      const toggle = (index, value) => setOpen((old) => {
        if (old.has(index) === value) return old;
        const next = new Set(old);
        if (value) next.add(index);
        else next.delete(index);
        return next;
      });
      const tries = (generation) => (view.rounds || []).filter((item) => item.generation === generation).length;
      return h(Card, { title: "每一代的过程", hint: "每一行是一代，点开按顺序看：评审读了什么、找到什么问题；候选从哪里出发、改了什么、为什么；宿主的检查；候选和在任版本在各训练任务上的回合；比较和决定。" },
        rounds.map((round, index) => h(GenerationStory, { key: round.generation, view, round, index, catalog, go, tries: tries(round.generation),
          open: open.has(index), onToggle: toggle, focus: focus?.generation === round.generation ? focus : null,
          liveInfo: liveInfo?.generation === round.generation ? liveInfo : null, onInspectArtifact })));
    }

    function RelayStagesStep({ view, round, index, catalog, go, back }) {
      const stages = round.relay_stages || [];
      if (!stages.length) return null;
      return h(Fragment, null,
        hint("本代启用了代内小批接力：每阶段在分层抽样的互补任务子集上并行快筛多个候选，胜出者直接成为下一阶段的出发版本，最终仅挑最好候选进入全量终审。"),
        stages.map((st) => {
          const leader = st.leader || null;
          const total = st.total_stages || stages.length;
          const tasks = st.tasks || [];
          const ranking = st.ranking || [];
          const episodes = (st.episodes || []).filter((entry) => entry.episode);
          const carriedNames = new Set((st.candidates || []).filter((c) => c.carried_leader).map((c) => c.name));
          const recordedBranch = (!st.evolver?.trajectory?.dir && Array.isArray(st.beam_evolvers))
            ? [...st.beam_evolvers].reverse().find((item) => item?.trajectory?.dir)
            : null;
          const hasStageSession = Boolean(st.evolver?.trajectory?.dir || recordedBranch);
          const stageSessionId = recordedBranch?.beam_branch != null
            ? `${view.run_id}|${round.generation}|${st.stage}|${recordedBranch.beam_branch}`
            : `${view.run_id}|${round.generation}|${st.stage}`;
          const priorStages = stages.filter((s) => Number(s.stage) < Number(st.stage));
          const priorStrictDigests = new Set(priorStages.flatMap((s) => (s.ranking || [])
            .filter((r) => r.beats_incumbent && r.digest).map((r) => r.digest)));
          const priorSteppingDigests = new Set(priorStages
            .filter((s) => s.leader?.stepping_stone && s.leader?.digest).map((s) => s.leader.digest));
          const isSteppingDigest = (dig) => Boolean(dig && priorSteppingDigests.has(dig) && !priorStrictDigests.has(dig));
          const startIsStepping = isSteppingDigest(st.starting?.digest);
          const startLabel = st.starting?.label && st.starting.label !== "incumbent"
            ? `${startIsStepping ? "上段踏脚石" : "上段胜出"} ${st.starting.label} (${short(st.starting.digest)})`
            : `在任 ${short(round.incumbent)}`;
          return h("div", { key: st.stage, className: "eg-cand", style: { marginTop: "8px" } },
            h("div", { className: "eg-cand-head" },
              h("b", null, `接力阶段 ${st.stage} / ${total}`),
              st.finished
                ? (leader?.advanced
                  ? h(Tag, { tone: leader.stepping_stone ? "info" : "success" },
                    `${leader.stepping_stone ? "踏脚石暂行晋级" : "胜出"} ${leader.label}（Δ ${signed(leader.mean_delta, 4)}，${leader.better}/${leader.paired} 更好）`)
                  : h(Tag, { tone: "neutral" }, "未超在任，保留原起点"))
                : h(Tag, { tone: "info" }, st.plan_id ? "小批快筛进行中" : "评审编写候选中"),
              st.fast_track ? h(Tag, { tone: "info" }, "快速通道") : null,
              hasStageSession ? h("span", { style: { marginLeft: "auto" } },
                h(Link, { onClick: () => go({ page: "evolver", id: stageSessionId, back }) },
                  "看本阶段评审 →")) : null),
            h("div", { className: "eg-faint", style: { marginTop: "4px" } },
              `出发版本：${startLabel}${st.evolver?.model ? ` · 评审模型：${st.evolver.model}` : ""} · 抽样任务（${tasks.length}）：${tasks.map((task) => taskName(catalog, task)).join("、") || "–"}`),
            ranking.length ? h(Table, { head: ["阶段候选", ["配对均差 Δ", "num"], ["更好 / 配对", "num"], ["候选均分", "num"], "结论"] },
              ranking.map((row) => h("tr", { key: row.name, id: `eg-cand-${index}-${row.name}` },
                h("td", null, h("b", null, row.label || row.name), " ", h(Mono, null, short(row.digest)),
                  carriedNames.has(row.name)
                    ? h(Fragment, null, " ", h(Tag, { tone: "info" },
                      isSteppingDigest(row.digest) ? "上段踏脚石对照" : "上段胜出对照"))
                    : null),
                h("td", { className: `num ${toneClass(row.mean_delta, 4)}` }, signed(row.mean_delta, 4)),
                h("td", { className: "num" }, `${row.better ?? 0} / ${row.paired ?? 0}`),
                h("td", { className: "num" }, signed(row.mean_score, 3)),
                h("td", null, leader?.advanced && leader.name === row.name
                  ? h(Tag, { tone: leader.stepping_stone ? "info" : "success" },
                    leader.stepping_stone ? "踏脚石晋级下段" : "晋级下段起点")
                  : row.beats_incumbent ? h(Tag, { tone: "info" }, "优于在任") : h(Tag, { tone: "neutral" }, "未超在任"))))) : null,
            episodes.length ? h("div", { className: "eg-cell-chips", style: { marginTop: "6px" } },
              episodes.map((entry) => h(EpisodeScoreChip, { key: entry.episode, entry, catalog, go, back, rolePrefix: false }))) : null);
        }));
    }

    function GenerationStory({ view, round, index, catalog, go, open, onToggle, focus, tries, liveInfo, onInspectArtifact = null }) {
      const [text, tone] = roundOutcome(view, round);
      const line = roundLine(view, round, tries, catalog);
      const back = { page: "evolution", id: view.run_id, focus: { generation: round.generation } };
      const hasRelay = Boolean((round.relay_stages || []).length);
      const steps = round.generation === 0 ? [
        ["起点版本在每个训练任务上运行", h(EpisodeGrid, { view, round, catalog, go, back, liveInfo })],
        ["结果", h(Outcome, { view, round })],
      ] : [
        ...(hasRelay ? [["代内小批接力：分层快筛与优胜接力", h(RelayStagesStep, { view, round, index, catalog, go, back })]] : []),
        ["评审：读证据，找问题", h(EvolverStep, { view, round, go, back, onInspectArtifact })],
        [hasRelay ? "终审候选：从接力中胜出的版本" : "候选：从哪里出发，改了什么，为什么", h(CandidatesStep, { view, round, index, catalog, focus })],
        [hasRelay ? "终审回合：胜出候选与在任版本在全部训练任务上正式配对" : "回合：候选和在任版本在每个训练任务上各跑几次", h(EpisodeGrid, { view, round, catalog, go, back, liveInfo })],
        ["比较（候选 − 在任）与结果", h(Fragment, null, h(DecisionStep, { view, round, catalog }),
          h(TemplateAttribution, { report: round.template_attribution }), h(Outcome, { view, round }))],
      ];
      return h("details", { id: `eg-gen-${index}`, className: "eg-round", open, onToggle: (event) => onToggle(index, event.currentTarget.open) },
        h("summary", null, h("span", { className: "eg-round-no" }, `第 ${round.generation} 代`), h(Tag, { tone }, text),
          h("span", { className: "eg-round-sum", title: line }, line)),
        open ? h("div", { className: "eg-round-body eg-steps" }, steps.map(([title, body], i) => h("div", { key: title, className: "eg-story" },
          h("span", { className: "eg-story-no" }, i + 1), h("h3", null, title), h("div", { className: "eg-story-body" }, body)))) : null);
    }

    function TemplateAttribution({ report }) {
      if (!report) return null;
      if (report.status === "error") return hint("本代未能完成模板与回合的配对检查。");
      const pairs = Object.entries(report.comparisons || {});
      return h(Fragment, null,
        h("div", { className: "eg-label" }, "同一批起点上的模板和回合"),
        hint(`已配对 ${report.matched_arm_tasks} / ${report.expected_arm_tasks} 个版本与任务组合。`),
        pairs.length ? h(Table, { head: ["候选", "已配对任务", "模板改动", "智能体相对各自模板的变化", "回合总分变化"] },
          pairs.map(([name, row]) => {
            const means = row.mean_on_matched_tasks || {};
            return h("tr", { key: name }, h("td", null, name), h("td", null, `${row.matched_tasks} / ${row.expected_tasks}`),
              h("td", null, signed(means.template_gain)), h("td", null, signed(means.episode_over_template_gain)),
              h("td", null, signed(means.episode_gain)));
          })) : null);
    }

    function EvolverStep({ view, round, go, back, onInspectArtifact = null }) {
      const beamList = Array.isArray(round.beam_evolvers) && round.beam_evolvers.length > 1 ? round.beam_evolvers : null;
      const defaultBranch = beamList ? Number(beamList[beamList.length - 1]?.beam_branch || beamList.length) : null;
      const [selectedBranch, setSelectedBranch] = useState(defaultBranch);
      const activeBranch = beamList
        ? (beamList.some((item) => Number(item.beam_branch) === Number(selectedBranch)) ? Number(selectedBranch) : defaultBranch)
        : null;
      const isBootstrapRound = Boolean(round.bootstrap_graduation || round.plan?.bootstrap_graduation);
      const rawBootSteps = Array.isArray(round.bootstrap_steps) && round.bootstrap_steps.length
        ? round.bootstrap_steps
        : (Array.isArray(view.bootstrap_steps)
          ? view.bootstrap_steps.filter((st) => st && st.evolver && Number(st.evolver.generation ?? 1) === Number(round.generation))
          : []);
      const bootSteps = rawBootSteps
        .filter((st) => st && st.evolver && typeof st.evolver === "object")
        .slice()
        .sort((a, b) => Number(a.step || 0) - Number(b.step || 0));
      const rawBootEvolvers = Array.isArray(round.bootstrap_evolvers) && round.bootstrap_evolvers.length
        ? round.bootstrap_evolvers
        : (Array.isArray(view.bootstrap_evolvers)
          ? view.bootstrap_evolvers.filter((ev) => ev && Number(ev.generation ?? 1) === Number(round.generation))
          : []);
      const bootEntries = bootSteps.length
        ? bootSteps.map((st, idx) => ({
          step: Number(st.step ?? st.evolver?.bootstrap_step ?? idx + 1),
          stepInfo: st,
          evolver: st.evolver,
        }))
        : rawBootEvolvers
          .filter((ev) => ev && typeof ev === "object")
          .map((ev, idx) => ({
            step: Number(ev.bootstrap_step ?? idx + 1),
            stepInfo: null,
            evolver: ev,
          }));
      const defaultBootStep = bootEntries.length
        ? ([...bootEntries].reverse().find((item) => item.evolver?.trajectory?.dir) || bootEntries[bootEntries.length - 1]).step
        : null;
      const [selectedBootStep, setSelectedBootStep] = useState(defaultBootStep);
      const roundOwnedByBootstrap = isBootstrapRound
        || Boolean(round.bootstrap_steps?.length || round.bootstrap_evolvers?.length);
      const activeBootEntry = !beamList && !round.evolver && roundOwnedByBootstrap && bootEntries.length
        ? (bootEntries.find((item) => item.step === Number(selectedBootStep))
          || bootEntries.find((item) => item.step === defaultBootStep)
          || bootEntries[bootEntries.length - 1])
        : null;
      const usingBootstrap = Boolean(activeBootEntry);
      const activeBootStage = usingBootstrap ? `bootstrap_${activeBootEntry.step}` : null;
      const evolver = beamList
        ? (beamList.find((item) => Number(item.beam_branch) === activeBranch) || round.evolver)
        : (round.evolver || activeBootEntry?.evolver || null);
      const recorded = Boolean(evolver?.trajectory?.dir);
      const { data: session, error } = useResource(recorded ? Api.evolverSession(view.run_id, round.generation, false, activeBootStage, activeBranch) : null);
      const renderPriorBootstrapChips = () => (!usingBootstrap && bootEntries.length
        ? h("div", { className: "eg-chip-row", style: { marginBottom: 8, flexWrap: "wrap", gap: "6px", alignItems: "center" } },
          h("span", { className: "eg-faint", style: { fontSize: "12px" } }, "前序模板引导："),
          bootEntries.map((item) => {
            const label = `引导第 ${item.step} 步${isNum(item.stepInfo?.best_score) ? ` (${signed(item.stepInfo.best_score, 3)})` : ""}`;
            const hasTraj = typeof go === "function" && Boolean(view?.run_id && item.evolver?.trajectory?.dir);
            return hasTraj
              ? h("button", {
                key: `boot-jump-${item.step}`,
                type: "button",
                className: "eg-chip",
                title: "查看本步模板引导评审会话",
                onClick: () => go({ page: "evolver", id: `${view.run_id}|${round.generation}|bootstrap_${item.step}`, back }),
              }, `${label} →`)
              : h("span", { key: `boot-jump-${item.step}`, className: "eg-chip" }, label);
          }))
        : null);
      const renderRoundModelArtifacts = () => h(Fragment, null,
        (round.model_artifacts || []).length ? h(Fragment, null,
          h("div", { className: "eg-label" }, "本代独立训练模型制品（点击查看详情、谱系与下游采纳状态）"),
          h(ModelArtifactBadges, {
            artifacts: round.model_artifacts,
            usageMap: artifactUsageMap(view),
            onInspect: onInspectArtifact,
          })) : null,
        (round.model_train_failures || []).length ? h(Fragment, null,
          h("div", { className: "eg-label" }, "本代失败/超时训练记录（避坑记忆，已退还配额）"),
          h(ModelTrainFailures, {
            failures: round.model_train_failures,
            artifacts: view?.model_artifacts || round.model_artifacts,
            onInspectArtifact,
          })) : null);
      if (!evolver) {
        const hasRoundArts = Boolean((round.model_artifacts || []).length);
        const hasRoundFails = Boolean((round.model_train_failures || []).length);
        const priorBoot = renderPriorBootstrapChips();
        const waitingHint = hint(view.active && !round.finished ? "评审智能体正在阅读证据、编写候选…" : "这一代没有评审记录。");
        if (!hasRoundArts && !hasRoundFails && !priorBoot) return waitingHint;
        return h(Fragment, null, priorBoot, waitingHint, renderRoundModelArtifacts());
      }
      const page = () => go({
        page: "evolver",
        id: activeBranch
          ? `${view.run_id}|${round.generation}||${activeBranch}`
          : (activeBootStage ? `${view.run_id}|${round.generation}|${activeBootStage}` : `${view.run_id}|${round.generation}`),
        back,
      });
      const trouble = sessionTrouble(evolver);
      const first = (round.earlier_evolvers || []).find((item) => item.rerun);
      const redone = first && !evolver.rerun ? hint(first.status === "error"
        ? `这一代的第一次评审会话在本机出错（不是模型服务的问题）：${first.error || "没有记下原因"}。下面是重新做的评审。`
        : `这一代的第一次评审会话被模型服务故障打断，下面是服务恢复后重新做的评审（之前那次用了 ${duration(first.seconds)}）。`) : null;
      const steps = recorded && session?.recorded !== false; // a session whose model never answered leaves no steps
      const final = String(evolver.final_text || "").trim();
      const research = round.method_research || evolver.method_research; // every relay stage's, merged by the fold
      const researched = research?.discovery?.session?.seconds; // part of the session time shown above
      const external = round.public_references;
      const bootStepInfo = activeBootEntry?.stepInfo || null;
      const bootMetaParts = usingBootstrap ? [
        `模板引导第 ${activeBootEntry.step}${bootStepInfo?.max_steps ? `/${bootStepInfo.max_steps}` : ""} 步`,
        isNum(bootStepInfo?.best_score) ? `最佳模板分 ${signed(bootStepInfo.best_score, 4)}` : null,
        isNum(bootStepInfo?.step_gain) ? `步增益 ${signed(bootStepInfo.step_gain, 4)}` : null,
        bootStepInfo?.graduated ? "已毕业晋级终审" : null,
      ].filter(Boolean) : [];
      const shownNotes = usingBootstrap && Array.isArray(bootStepInfo?.notes)
        ? bootStepInfo.notes
        : (round.notes || []);
      return h(Fragment, null,
        renderPriorBootstrapChips(),
        beamList ? h("div", { className: "eg-chip-row", style: { marginBottom: 8 } },
          beamList.map((item) => {
            const b = Number(item.beam_branch || 0);
            const active = b === activeBranch;
            return h("button", {
              key: b,
              type: "button",
              className: `eg-chip${active ? " eg-chip-active" : ""}`,
              style: active ? { fontWeight: 600, borderColor: "var(--dsw-alias-border-focus, currentColor)" } : undefined,
              onClick: () => setSelectedBranch(b),
            }, `束分支 ${b}${item.beam_parent ? ` (${short(item.beam_parent)})` : ""}`);
          })) : null,
        usingBootstrap && bootEntries.length > 1 ? h("div", { className: "eg-chip-row", style: { marginBottom: 8 } },
          bootEntries.map((item) => {
            const active = item.step === activeBootEntry.step;
            return h("button", {
              key: item.step,
              type: "button",
              className: `eg-chip${active ? " eg-chip-active" : ""}`,
              style: active ? { fontWeight: 600, borderColor: "var(--dsw-alias-border-focus, currentColor)" } : undefined,
              onClick: () => setSelectedBootStep(item.step),
            }, `引导第 ${item.step} 步${isNum(item.stepInfo?.best_score) ? ` (${signed(item.stepInfo.best_score, 3)})` : ""}`);
          })) : null,
        usingBootstrap ? hint(`本代由模板引导直接晋级（${bootMetaParts.join(" · ")}）。`) : null,
        h("div", { className: "eg-story-sub" }, [evolver.status === "finished" ? null : SESSION_STATUS[evolver.status]?.[0] || evolver.status,
          evolver.model || null, duration(evolver.seconds), evolver.tokens ? `${tokens(evolver.tokens)} token` : null, `${evolver.llm_calls ?? "–"} 次模型调用`,
          session?.turns ? `${session.turns} 步` : null, evolver.continuations ? `含 ${evolver.continuations} 段续跑` : null].filter(Boolean).join(" · "),
        steps ? h(Fragment, null, " · ", h(Link, { onClick: page }, "看评审的每一步 →")) : null),
        trouble ? h(Alert, { tone: "danger" }, h("b", null, trouble[0]), trouble[1]) : null,
        redone,
        error ? h(Alert, { tone: "warning" }, `读不到评审会话：${error.message}`) : null,
        research ? h(Fragment, null,
          h("div", { className: "eg-label" }, "方法调查"),
          hint(`${isNum(research.discovery_web_search_calls) && research.discovery && research.discovery.status !== "search_unavailable" ? `独立调查会话${isNum(researched) ? `用时 ${duration(researched)}、` : ""}网页检索 ${research.discovery_web_search_calls} 次，评审会话` : "网页检索"} ${research.web_search_calls || 0} 次，登记方法试跑 ${(research.probes || []).filter((item) => item.status === "evaluated").length} 次。`),
          (research.records || []).map((item, i) => h("div", { key: i, className: "eg-note" },
            h("span", { className: "eg-chip" }, ({ direct: "直接复用", adapt: "改造借鉴", skip: "本轮跳过" })[item.decision] || item.decision),
            " ", item.name, item.rationale ? ` · ${item.rationale}` : "")),
          external && isNum(external.selected_minus_external) ? hint(
            `开发期同口径对照 ${external.method?.id || ""}，本轮所选版本的分差 ${Number(external.selected_minus_external).toFixed(4)}。`) : null) : null,
        session?.recorded ? h(Reads, { reads: session.reads, go, back, label: "看过的材料（按第一次看的先后；悬停看是第几步）" })
          : session ? hint("没有存下这次会话的模型调用，看不到它读了什么。")
            : recorded && !error ? hint("正在读取评审会话…") : null,
        final ? h(Fragment, null, h("div", { className: "eg-label" }, "评审的判断（会话最后的回复）"),
          h(Clamp, { height: 280 }, h(Markdown, { text: final }))) : null,
        renderRoundModelArtifacts(),
        shownNotes.length ? h(Fragment, null, h("div", { className: "eg-label" }, "评审记下的笔记（以后各代的证据里会出现）"),
          shownNotes.map((note, i) => h("div", { key: i, className: "eg-note" }, h("span", { className: "eg-chip" }, NOTE_KIND[note.kind] || note.kind), " ", note.text))) : null);
    }

    const READ_GROUPS = { brief: "说明", guide: "说明", evidence: "证据", summary: "回合摘要", transcript: "回合会话记录", program: "回合的程序",
      episode: "回合", archive: "存档版本", incumbent: "在任版本", candidate: "候选", proposal: "提案", other: "其他" };
    const EVIDENCE_FILES = { "triage.md": "病灶分诊与效率归因", "overview.md": "证据总览", "archive.md": "以往候选",
      "data_atlas.md": "全域数据图谱", "experience_bank.md": "经验库", "attribution_ledger.md": "四维归因账本",
      "trial_journal.md": "试验日志", "lineage_chain.md": "演化谱系", "innovations.md": "踏脚石池",
      "crossover_brief.md": "交叉简报", "lessons.md": "内循环笔记", "contrasts.md": "回合对照",
      "prior_runs.md": "以往运行", "expert.md": "专家意见", "model_artifacts.md": "独立模型制品与避坑记忆",
      "acquired_resources.md": "动态获取的框架与权重" };
    const whereText = (where) => (where[0] ? `线程 ${where[0] + 1} 第 ${where[1]} 步` : `第 ${where[1]} 步`);

    function readText(item) {
      if (item.kind === "brief") return "任务说明 EVOLVE.md";
      if (item.kind === "guide") return "评审指南 AGENTS.md";
      if (item.kind === "evidence") {
        if (EVIDENCE_FILES[item.key]) return `${EVIDENCE_FILES[item.key]} ${item.key}`;
        if (String(item.key || "").startsWith("trainers/")) return `训练脚本 ${item.key}`;
        return item.key;
      }
      if (["summary", "transcript", "program", "episode"].includes(item.kind)) return item.key === "*" ? "全部回合" : short(item.key.replace(/^ep:/, ""));
      if (item.kind === "archive" && item.key === "README.md") return "存档说明 README.md";
      if (item.kind === "candidate") return `候选 ${item.key}`;
      if (item.kind === "proposal") return `${item.key}.md`;
      return item.key;
    }

    /** What a session looked at in its workspace, grouped by kind; a chip opens the episode or jumps to the step. */
    function Reads({ reads, go, back, onStep, label }) {
      const items = reads || [];
      const groups = new Map();
      for (const item of items) {
        const name = READ_GROUPS[item.kind] || item.kind;
        if (!groups.has(name)) groups.set(name, []);
        groups.get(name).push(item);
      }
      const chip = (item) => {
        const key = `${item.kind}:${item.key}`;
        const title = `${item.paths.join("\n")}\n${item.steps.map(whereText).join("、")}`;
        if (onStep) return h("button", { key, type: "button", className: "eg-chip", title, onClick: () => onStep(item.steps[0]) }, readText(item));
        if (go && /^ep:/.test(item.key)) {
          return h("button", { key, type: "button", className: "eg-chip", title: `${title}\n点开这个回合`, onClick: () => go({ page: "episode", id: item.key, back }) }, readText(item));
        }
        return h("span", { key, className: "eg-chip", title }, readText(item));
      };
      const transcripts = items.filter((item) => item.kind === "transcript").length;
      return h(Fragment, null,
        label ? h("div", { className: "eg-label" }, label) : null,
        items.length ? h("dl", { className: "eg-reads" }, [...groups.entries()].flatMap(([name, list]) => [
          h("dt", { key: `t${name}` }, name), h("dd", { key: `d${name}` }, list.map(chip))]))
          : hint("会话里没有读工作区文件的记录。"),
        items.length && !transcripts ? h("p", { className: "eg-hint eg-warn" }, "没有打开任何回合的会话记录（evidence/episodes/…/transcript.md）。") : null);
    }

    function CandidatesStep({ view, round, index, catalog, focus }) {
      const candidates = round.candidates || [];
      if (!candidates.length) {
        return hint(round.evolver ? "评审没有留下候选。" : "评审会话结束后出现。");
      }
      return candidates.map((candidate) => h(CandidateStory, { key: candidate.name, view, round, index, candidate, catalog,
        focused: focus?.name === candidate.name }));
    }

    function CandidateStory({ view, index, candidate, catalog, focused }) {
      const base = candidate.base?.digest
        ? candidate.base
        : (candidate.beam_parent && candidate.beam_parent !== candidate.parent
          ? { digest: candidate.beam_parent, label: candidate.beam_parent_label || short(candidate.beam_parent) }
          : null);
      const [against, setAgainst] = useState(base ? "base" : "incumbent");
      const fromBase = against === "base" && base && candidate.digest;
      const { data: baseDiff, error } = useResource(fromBase ? Api.harnessDiff(base.digest, candidate.digest) : null);
      const changes = fromBase ? baseDiff : candidate.changes || [];
      return h("div", { id: `eg-cand-${index}-${candidate.name}`, className: "eg-cand", "data-adopted": String(candidate.status === "adopted"),
        "data-focus": String(Boolean(focused)) },
      h("div", { className: "eg-cand-head" }, h("b", null, `候选 ${candidate.name}`), h(StatusTag, { map: CAND_STATUS, keyName: candidate.status }),
        candidate.beam_branch != null ? h(Tag, { tone: "info" }, `束分支 ${candidate.beam_branch}${candidate.beam_parent_label ? ` · ${candidate.beam_parent_label}` : ""}`) : null,
        candidate.relay_origin ? h(Tag, { tone: "info" }, `来自接力阶段 ${candidate.relay_origin.stage} · ${candidate.relay_origin.label}（小批 ${signed(candidate.relay_origin.mean_delta, 3)}）`) : null,
        h(Mono, { title: candidate.digest }, short(candidate.digest)), h("span", { className: "eg-faint" }, baseText(view, candidate))),
      candidate.summary ? h("div", { className: "eg-cand-summary" }, candidate.summary) : null,
      (candidate.hypothesis?.evidence_refs?.length || candidate.hypothesis?.mechanism_tags?.length)
        ? h("div", { className: "eg-chips", style: { marginTop: "6px" } },
          ...(candidate.hypothesis?.evidence_refs || []).map((ref) => h("span", { key: `ev:${ref}`, className: "eg-chip", title: "修改依据（evidence_refs）" }, `依据: ${ref}`)),
          ...(candidate.hypothesis?.mechanism_tags || []).map((tag) => h("span", { key: `mech:${tag}`, className: "eg-chip", title: "改动机制标签（mechanism_tags）" }, tag)))
        : null,
      h("div", { className: "eg-label" }, base ? h(Fragment, null, "改了什么　",
        h("span", { className: "eg-switch" }, [["base", `相对出发的版本 ${base.label || short(base.digest)}`], ["incumbent", "相对在任版本（比较的对象）"]]
          .map(([key, text]) => h("button", { key, type: "button", "aria-pressed": String(against === key), onClick: () => setAgainst(key) }, text))))
        : "改了什么（相对在任版本）"),
      error ? h(Alert, { tone: "warning" }, `读不到两个版本的差异：${error.message}`)
        : !changes ? hint("正在读取…")
          : changes.length ? h(Fragment, null,
            h("div", { className: "eg-chips" }, changes.map((item) => h("span", { key: item.path, className: "eg-chip" }, item.path, " ",
              h("span", { className: "eg-good" }, `+${item.added ?? 0}`), h("span", { className: "eg-bad" }, `${MINUS}${item.removed ?? 0}`)))),
            h(Details, { key: against, summary: `看改动（${changes.length} 个文件）` },
              changes.map((item) => h(Diff, { key: item.path, patch: item.patch || `${item.status} ${item.path}` }))))
            : hint(fromBase ? "和出发的版本相同。" : "没有改动。"),
      h("div", { className: "eg-label" }, "提案：为什么这样改（评审写的）"),
      written(candidate.proposal) ? h(Clamp, { height: 200 }, h(Markdown, { text: candidate.proposal }))
        : hint("没有写提案（只有宿主给的空模板）。"),
      h(CheckView, { candidate, catalog }));
    }

    /** A proposal with content, not only YAML frontmatter or the headings of the skeleton the host puts in proposals/. */
    const written = (text) => {
      const stripped = String(text || "").replace(
        /^\ufeff?\s*(?:```(?:ya?ml)?\s*\r?\n)?---\s*\r?\n[\s\S]*?\r?\n---\s*(?:\r?\n```[ \t]*)?(?:\r?\n|$)/i,
        "",
      );
      return stripped.split("\n").some((line) => line.trim() && !line.trim().startsWith("#"));
    };

    function fmtViolationPct(rate) {
      if (!isNum(rate)) return "–";
      const pct = rate * 100;
      return pct > 0 && pct < 0.1 ? `${pct.toFixed(2)}%` : `${pct.toFixed(1)}%`;
    }

    /** Extract violating sub-checks and diagnostic errors from an aggregated or per-task diagnostics object. */
    function diagnosticsTelemetry(diagnostics) {
      if (!diagnostics || typeof diagnostics !== "object") {
        return { hasIssue: false, maxRate: null, checks: [], errorTasks: [], passed: true };
      }
      const maxRate = isNum(diagnostics.max_violation_rate)
        ? diagnostics.max_violation_rate
        : (isNum(diagnostics.violation_rate) ? diagnostics.violation_rate : null);
      const rawByCheck = diagnostics.by_check && typeof diagnostics.by_check === "object" ? diagnostics.by_check : {};
      const checks = Object.entries(rawByCheck)
        .map(([name, item]) => {
          if (!item || typeof item !== "object") return null;
          const rate = isNum(item.violation_rate) ? item.violation_rate : null;
          const violations = isNum(item.violations) ? item.violations : null;
          const total = isNum(item.total) ? item.total : null;
          const tasks = Array.isArray(item.tasks) ? item.tasks.map(String) : [];
          return { name, rate, violations, total, tasks };
        })
        .filter((item) => item && ((isNum(item.rate) && item.rate > 0) || (isNum(item.violations) && item.violations > 0)))
        .sort((a, b) => (b.rate ?? -1) - (a.rate ?? -1) || (b.violations ?? -1) - (a.violations ?? -1) || a.name.localeCompare(b.name));
      const errorTasks = diagnostics.error_tasks && typeof diagnostics.error_tasks === "object"
        ? Object.entries(diagnostics.error_tasks).map(([tid, st]) => [String(tid), String(st || "error")])
        : [];
      const passed = diagnostics.passed !== false && !checks.length && !errorTasks.length && !(isNum(maxRate) && maxRate > 0);
      return { hasIssue: !passed, maxRate, checks, errorTasks, passed };
    }

    function formatDiagnosticCheck(item) {
      const rateTxt = isNum(item.rate) ? fmtViolationPct(item.rate) : "";
      const countTxt = isNum(item.violations) && isNum(item.total) && item.total > 0
        ? `(${item.violations}/${item.total})`
        : (isNum(item.violations) && item.violations > 0 ? `(${item.violations})` : "");
      return `${item.name}${rateTxt ? ` ${rateTxt}` : ""}${countTxt ? ` ${countTxt}` : ""}`;
    }

    function formatDiagnosticsDetail(info, catalog) {
      const parts = [];
      if (info.checks.length) {
        parts.push(info.checks.slice(0, 4).map(formatDiagnosticCheck).join("、"));
      }
      if (info.errorTasks.length) {
        parts.push(`诊断缺失/错误：${info.errorTasks.slice(0, 4).map(([tid, st]) => `${taskShort(catalog, tid)}(${st})`).join("、")}`);
      }
      if (!parts.length && isNum(info.maxRate)) {
        parts.push(`最高违例率 ${fmtViolationPct(info.maxRate)}`);
      }
      return parts.join("；");
    }

    /** Extract non-zero `ecogym_models` RPC error telemetry from a report/smoke/variant/scored object. */
    function modelToolErrorTelemetry(source) {
      if (!source || typeof source !== "object") return null;
      const errors = Array.isArray(source.model_tool_errors)
        ? source.model_tool_errors.map((e) => String(e || "").trim()).filter(Boolean)
        : [];
      const last = typeof source.last_model_tool_error === "string" ? source.last_model_tool_error.trim() : "";
      if (!errors.length && last) errors.push(last);
      const rawCount = source.model_tool_error_count;
      const count = isNum(rawCount) && rawCount > 0 ? Math.round(rawCount) : errors.length;
      if (count <= 0) return null;
      return { count, errors, last: last || errors[0] || "" };
    }

    /** The host's own check of a candidate after the session: problems, warnings, the template's local scores. */
    function CheckView({ candidate, catalog }) {
      const smoke = candidate.smoke;
      const tasks = Object.entries(smoke?.tasks || {});
      const problems = candidate.problems || [];
      const warnings = candidate.warnings || [];
      const smokeDiag = diagnosticsTelemetry(smoke?.diagnostics || candidate.diagnostics);
      const smokeMtErr = modelToolErrorTelemetry(smoke) || modelToolErrorTelemetry(candidate);
      const diagWarnText = String(smoke?.diagnostic_warning || candidate.diagnostic_warning || "").trim();
      let body;
      if (tasks.length) {
        body = h(Table, { head: ["训练任务", ["候选的模板", "num"], ["在任的模板", "num"], ["差", "num"]] },
          tasks.map(([task, item]) => {
            const change = item.status === "ok" && isNum(item.score) && isNum(item.incumbent_score) ? item.score - item.incumbent_score : null;
            const tDiag = diagnosticsTelemetry(item?.diagnostics);
            const tMtErr = modelToolErrorTelemetry(item);
            return h("tr", { key: task },
              h("td", null, h(TaskLabel, { catalog, id: task }),
                tDiag.hasIssue ? h(Fragment, null, " ", h(Tag, { tone: "warning", title: formatDiagnosticsDetail(tDiag, catalog) },
                  isNum(tDiag.maxRate) ? `违例 ${fmtViolationPct(tDiag.maxRate)}` : "诊断异常")) : null,
                tMtErr ? h(Fragment, null, " ", h(Tag, { tone: "warning", title: tMtErr.errors.join("；") },
                  `RPC 错误 ×${tMtErr.count}`)) : null),
              h("td", { className: "num" }, item.status === "ok" ? signed(item.score, 3) : h("span", { className: "eg-bad" }, item.status)),
              h("td", { className: "num" }, signed(item.incumbent_score, 3)),
              h("td", { className: `num ${toneClass(change)}` }, signed(change, 3)));
          }));
      } else if (smoke) {
        body = hint(`模板试运行：${smoke.status}，本地 ${signed(smoke.score, 3)}`
          + `${isNum(smoke.incumbent_score) ? `（在任的模板 ${signed(smoke.incumbent_score, 3)}）` : ""}，覆盖率 ${Math.round((smoke.coverage || 0) * 100)}%`);
      } else if (candidate.status !== "invalid") {
        body = hint("模板代码没有改动，不需要试运行。");
      }
      return h(Fragment, null,
        h("div", { className: "eg-label" }, "宿主的检查：能否加载、是否超限、有没有任务的专有名称；模板改了就在本地检验期上实际运行（不是隐藏期）"),
        body || null,
        smokeDiag.hasIssue || diagWarnText ? h(Alert, { tone: "warning" },
          h(Tag, { tone: "warning" },
            isNum(smokeDiag.maxRate) ? `诊断违例 ${fmtViolationPct(smokeDiag.maxRate)}` : "诊断异常"),
          " ",
          smokeDiag.hasIssue ? formatDiagnosticsDetail(smokeDiag, catalog) : null,
          diagWarnText ? h("div", { className: "eg-faint", style: { marginTop: "4px" } }, diagWarnText) : null) : null,
        smokeMtErr ? h(Alert, { tone: "warning" },
          h(Tag, { tone: "warning" }, `模型工具 RPC 错误 ×${smokeMtErr.count}`),
          " ",
          "本地检验期间 `ecogym_models` 调用失败（即使状态为 ok 也可能已被模板 try/except 静默回退）：",
          smokeMtErr.errors.slice(0, 3).join("；") || "未知错误") : null,
        problems.length ? h(Alert, { tone: "warning" }, h("b", null, "没有通过的检查："), problems.map((item, i) => h("div", { key: i }, item))) : null,
        warnings.length ? h(Alert, { tone: "warning" }, h("b", null, "提醒（不阻止运行）："), warnings.map((item, i) => h("div", { key: i }, item))) : null);
    }

    /** The incumbent's episodes from earlier rounds that a round's comparison also used (``evolution.loop``'s pool):
     * finished rounds after the incumbent was adopted, under the same expert guidance. */
    function earlierIncumbent(view, round) {
      if (round.generation === 0 || round.plan) return [];
      const adoptedAt = Math.max(-1, ...(view.adoptions || []).filter((item) => item.digest === round.incumbent).map((item) => item.generation));
      return (view.rounds || []).filter((other) => other !== round && other.finished && other.generation > adoptedAt && other.generation < round.generation)
        .flatMap((other) => (other.episodes || []).filter((entry) => entry.role === "incumbent" && entry.harness === round.incumbent
          && SCORED.includes(entry.status) && scoreUsable(entry) && (entry.guidance ?? null) === (round.guidance?.[entry.task] ?? null))
          .map((entry) => ({ ...entry, generation: other.generation })));
    }

    /** A round's episodes: a row per version, a column per training task, one chip per episode (click opens it). */
    function EpisodeGrid({ view, round, catalog, go, back, liveInfo }) {
      const tasks = view.suite?.train || [];
      const finishedEntries = round.episodes || [];
      const isLive = !finishedEntries.length && !round.finished && Boolean(liveInfo?.entries?.length);
      const entries = isLive ? liveInfo.entries : finishedEntries;
      if (!entries.length) {
        return hint(!round.finished && view.active ? "回合正在运行（见「概览」里的「正在进行」），全部结束后出现在这里。" : "这一代没有回合记录。");
      }
      const earlier = earlierIncumbent(view, round);
      const rows = [{ key: "incumbent", label: round.generation === 0 ? "起点版本" : "在任", match: (entry) => entry.role === "incumbent" }];
      for (const candidate of round.candidates || []) {
        if (entries.some((entry) => entry.role === "candidate" && entry.candidate === candidate.name)) {
          rows.push({ key: candidate.name, label: `候选 ${candidate.name}`, match: (entry) => entry.role === "candidate" && entry.candidate === candidate.name });
        }
      }
      const scores = (list) => list.filter((entry) => SCORED.includes(entry.status) && scoreUsable(entry) && isNum(entry.score)).map((entry) => entry.score);
      const bases = new Map(tasks.map((task) => [task, mean(scores([...entries, ...earlier].filter((entry) => entry.role === "incumbent" && entry.task === task)))]));
      const chip = (entry, faded) => {
        const ok = SCORED.includes(entry.status) && scoreUsable(entry) && isNum(entry.score);
        const running = entry.status === "running";
        const base = round.generation ? bases.get(entry.task) : null; // the colour: above or below the incumbent's mean
        const statusText = !SCORED.includes(entry.status)
          ? (EP_STATUS[entry.status]?.[0] || entry.status)
          : !scoreUsable(entry) ? `裁判异常(${entry.score_status})` : "–";
        return h("button", { key: entry.episode || `${entry.task}-${entry.replicate}-${entry.generation ?? ""}`, type: "button", className: "eg-score",
          "data-live": running ? "true" : undefined,
          disabled: !entry.episode || entry.fast_track, style: { background: ok && isNum(base) ? mix(entry.score - base, 0.03) : undefined, opacity: faded ? 0.5 : undefined },
          title: `${entry.fast_track ? "模板直评（快速通道）：这个版本的模板在隐藏期上评了一次，没有智能体回合"
            : entry.status === "pruned" ? "早剪跳过：第 0 重复显著落后于在任版本，跳过后续重复"
              : entry.episode || "回合没能开始"}${faded ? `：第 ${entry.generation} 代的在任回合，比较时一并计入`
            : entry.reused && entry.reused_from_generation != null ? `（复用自第 ${entry.reused_from_generation} 代）` : ""}\n`
            + `${EP_STATUS[entry.status]?.[0] || entry.status}${!scoreUsable(entry) ? ` · 裁判 ${entry.score_status}（未经复判确认）` : ""} · ${tokens(entry.tokens)} token · ${duration(entry.seconds)}`
            + `${entry.error ? `\n${String(entry.error).slice(0, 300)}` : ""}`,
          onClick: () => go({ page: "episode", id: entry.episode, back }) },
        ok ? signed(entry.score, 3) : running ? "运行中" : h("span", { className: entry.status === "pruned" ? "eg-faint" : "eg-bad" }, statusText));
      };
      const pooled = earlier.length ? Math.round((earlier.length + entries.filter((entry) => entry.role === "incumbent").length) / Math.max(1, tasks.length)) : 0;
      const fast = entries.some((entry) => entry.fast_track);
      return h(Fragment, null,
        isLive ? hint(`本代正在运行：已实时显示 ${liveInfo.scored.length} 个已完结回合的隐藏期成绩（虚线框为运行中回合），随进度自动更新。`) : null,
        fast ? hint("这一代走快速通道：候选只改了模板，每个版本的模板在每个训练任务的隐藏期上各评一次，没有跑智能体回合。下面的格子是模板的成绩，比较是确定性的。") : null,
        h(Table, { head: ["版本", ...tasks.map((task) => taskHead(catalog, task, "")), ["平均", "num", "各任务回合均值的平均（在任一行含淡色的早先回合）"]] },
          rows.map((row) => {
            const means = [];
            return h("tr", { key: row.key }, h("td", { style: { whiteSpace: "nowrap" } }, row.label),
              tasks.map((task) => {
                const own = entries.filter((entry) => row.match(entry) && entry.task === task);
                const before = row.key === "incumbent" ? earlier.filter((entry) => entry.task === task) : [];
                const values = scores([...own, ...before]);
                if (values.length) means.push(mean(values));
                return h("td", { key: task }, h("div", { className: "eg-cell-chips" }, own.map((entry) => chip(entry, false)), before.map((entry) => chip(entry, true))));
              }),
              h("td", { className: "num" }, h("b", null, means.length ? `${signed(mean(means), 3)}${means.length < tasks.length ? ` (${means.length}/${tasks.length})` : ""}` : "–")));
          })),
        hint("每个格子是一个回合的隐藏期总技能（相对朴素基线，大于 0 更好），点开看那个回合（悬停看状态、token 和用时）。"
          + (round.generation ? "底色表示比在任版本在这个任务上的均值高（绿）还是低（红）。" : "")
          + (earlier.length ? `淡色是在任版本在之前各代跑过的回合（专家意见相同），比较时和本代的一起算，每个任务约 ${pooled} 个。` : "")
          + (round.generation ? "同一个版本的几个回合之间差别很大，所以要多跑几次、在多个任务上比较。" : "")));
    }

    /** Why a comparison came out as it did, in words. */
    function verdict(decision, gates, catalog) {
      const range = `[${signed(decision.interval?.[0], 3)}, ${signed(decision.interval?.[1], 3)}]`;
      const { better, total } = tasksBetter(decision);
      const head = `平均增益 ${signed(decision.delta, 4)}，${total} 个训练任务里 ${better} 个更好。`;
      const reason = String(decision.reason || "");
      if (reason === "improved") {
        return h(Fragment, null, head, h("b", { className: "eg-good" }, " 通过全部门槛："),
          `增益超过实用门槛 ${signed(gates?.min_delta, 3)}，区间 ${range} 整个在 0 以上，没有任务可信变差。`);
      }
      if (reason === "pareto_improvement") {
        const aboveGate = isNum(decision?.delta) && isNum(gates?.min_delta) && decision.delta > gates.min_delta;
        return h(Fragment, null, head, h("b", { className: "eg-good" }, " 采纳（确定性 · 帕累托改进）："),
          aboveGate
            ? `模板成绩是确定的：增益超过实用门槛 ${signed(gates?.min_delta, 3)}，没有任务变差超过 0.0005，所以区间 ${range} 包含 0 也采纳。`
            : `模板成绩是确定的：区间 ${range} 整体大于 0 且没有任务变差超过 0.002（平台期严格帕累托改进）。`);
      }
      if (reason === "interval_crosses_zero") {
        return h(Fragment, null, head, h("b", null, " 不采纳："),
          `区间 ${range} 包含 0。按回合之间的随机差异，这个增益还可能来自运气；要分清，需要更多回合或更多训练任务。`);
      }
      if (reason === "below_practical_delta") {
        return h(Fragment, null, head, h("b", null, " 不采纳："), `增益没有超过实用门槛 ${signed(gates?.min_delta, 3)}，差别太小，不值得换版本。`);
      }
      if (reason.startsWith("task_regression:")) {
        return h(Fragment, null, head, h("b", { className: "eg-bad" }, " 不采纳："), `${reasonText(catalog, reason)}：有任务可信变差时一票否决。`);
      }
      if (reason.startsWith("missing_tasks:")) return h(Fragment, null, h("b", null, "没有比较："), `${reasonText(catalog, reason)}。`);
      return h(Fragment, null, head, " ", reasonText(catalog, reason));
    }

    function DecisionStep({ view, round, catalog }) {
      const compared = (round.candidates || []).filter((candidate) => candidate.decision);
      if (!compared.length) {
        return hint(round.finished ? "没有候选进入比较。" : view.active ? "回合全部结束后比较。" : unfinishedText(view));
      }
      const gate = view.gates?.min_delta;
      const values = [0, ...(isNum(gate) ? [gate] : [])];
      for (const { decision } of compared) {
        values.push(...[decision.delta, ...(decision.interval || [])].filter(isNum));
        for (const item of decision.tasks || []) values.push(...[item.delta, ...(item.interval || [])].filter(isNum));
      }
      let lo = Math.min(...values);
      let hi = Math.max(...values);
      const span = Math.max(hi - lo, 0.004);
      lo -= span * 0.06;
      hi += span * 0.06;
      const x = (value) => ((value - lo) / (hi - lo)) * 100;
      const { ticks, digits } = niceTicks(lo, hi);
      const track = (delta, interval, strong) => h("div", { className: "eg-track", "data-adopted": String(Boolean(strong)) },
        h("i", { className: "zero", style: { left: `${x(0)}%` } }),
        isNum(gate) ? h("i", { className: "gate", style: { left: `${x(gate)}%` } }) : null,
        isNum(interval?.[0]) && isNum(interval?.[1]) ? h("i", { className: "ci", style: { left: `${x(interval[0])}%`, width: `${Math.max(0.5, x(interval[1]) - x(interval[0]))}%` } }) : null,
        isNum(delta) ? h("i", { className: "dot", style: { left: `${x(delta)}%` } }) : null);
      const range = (interval) => `[${signed(interval?.[0], 3)}, ${signed(interval?.[1], 3)}]`;
      const first = compared[0].decision;
      const level = ((first.confidence || 0.95) * 100).toFixed(1).replace(/\.0$/, "");
      const taskLevel = ((first.task_confidence || 0.95) * 100).toFixed(0);
      const blocks = compared.map((candidate) => {
        const decision = candidate.decision;
        return h("div", { key: candidate.name, className: "eg-cand" },
          h("div", { className: "eg-cand-head" }, h("b", null, `候选 ${candidate.name}`), h(StatusTag, { map: CAND_STATUS, keyName: candidate.status })),
          h("div", { className: "eg-forest", style: { marginTop: "8px" } },
            (decision.tasks || []).flatMap((item) => [
              h("div", { key: `l${item.task}` }, h(TaskLabel, { catalog, id: item.task })),
              h("div", { key: `t${item.task}` }, track(item.delta, item.interval, false)),
              h("div", { key: `v${item.task}`, title: `候选 ${signed(item.candidate, 3)}（${item.replicates?.[0] ?? "–"} 个回合）− 在任 ${signed(item.incumbent, 3)}（${item.replicates?.[1] ?? "–"} 个回合）` },
                h("span", { className: toneClass(item.delta) }, signed(item.delta, 3)), ` ${range(item.interval)} `,
                h("span", { className: item.reason === "credible_regression" ? "eg-bad" : "eg-faint" }, reasonText(catalog, item.reason))),
            ]),
            ...(isNum(decision.delta) ? [
              h("div", { key: "lm" }, h("b", null, decision.basis === "tasks_signed_rank" ? "均值点 / 位置区间" : "平均")),
              h("div", { key: "tm" }, track(decision.delta, decision.interval, decision.adopted)),
              h("div", { key: "vm" }, h("b", { className: toneClass(decision.delta) }, signed(decision.delta, 3)), ` ${range(decision.interval)}`),
            ] : []),
            h("div", { key: "axis-l" }),
            h("div", { key: "axis", className: "eg-axis" }, ticks.map((tick) => h("span", { key: tick, style: { left: `${x(tick)}%` } }, signed(tick, digits)))),
            h("div", { key: "axis-r" })),
          decisionBreakdown(decision),
          h("div", { className: "eg-verdict" }, verdict(decision, view.gates, catalog)));
      });
      return h(Fragment, null, blocks,
        hint(`每个任务一行：候选回合的均值 − 在任回合的均值，点是增益，横条是 ${taskLevel}% 区间（悬停看两边的均值和回合数）。`
          + `汇总点是平均增益。符号秩区间对应 Hodges–Lehmann 位置，区间水平为 ${level}%${compared.length > 1 ? "（按当代候选数调整）" : ""}。同一数据组内的任务可能相关。`
          + "采纳要同时满足：平均增益超过门槛、区间下限大于 0、没有任务可信变差。"));
    }

    const unfinishedText = (view) => (view.status === "finished" ? "运行在这一代完成之前结束了，这一代不算数。" : "这一代没有完成。有冻结计划时，恢复后只补缺失的回合；数据、代码或运行环境变了时全部重跑。");

    function Outcome({ view, round }) {
      if (!round.finished) return round.generation ? null : hint(view.active ? "这一代还在进行。" : unfinishedText(view));
      if (round.generation === 0) {
        return h("p", null, `起点版本 ${short(round.incumbent)} 在各训练任务上的均分 ${signed(versionMean(round, round.incumbent), 3)}。`
          + "之后每一代在同测量条件下比较候选与在任版本。");
      }
      if (round.adopted) {
        const check = checkText(round.sealed_check);
        return h(Fragment, null, h("p", null, h("b", { className: "eg-good" }, `采纳候选 ${round.adopted}：`),
          `从下一代起，在任版本由 ${short(round.incumbent)} 换成 ${short(round.incumbent_after)}。`),
        check ? hint(check) : null);
      }
      if (round.outcome === "relay_no_viable_candidate") {
        return h("p", null, `各接力阶段候选在小批快筛中均显著劣于在任版本，已按早停策略跳过全量终审以节省算力；在任版本仍是 ${short(round.incumbent)}。`);
      }
      if (round.outcome === "no_candidates") return h("p", null, `没有可以运行的候选，在任版本仍是 ${short(round.incumbent)}。`);
      return h("p", null, `没有候选被采纳，在任版本仍是 ${short(round.incumbent)}。`
        + "比较过的候选留在存档里：以后各代的评审能看到它们的改动和结果，也可以从它们出发再改。");
    }

    /* ---- the run at a glance: what it did, in words; its score over the generations --------------------- */

    /** Where a difference stands against zero: credibly above, credibly below, or within the noise. */
    function credibility(interval) {
      const [low, high] = interval || [];
      if (isNum(low) && low > 0) return "above";
      if (isNum(high) && high < 0) return "below";
      return "noise";
    }
    const CREDIBLE_TEXT = { above: "任务组区间整体为正", below: "任务组区间整体为负", noise: "任务组区间跨零" };
    const runShort = (id) => String(id || "").replace(/^evo:/, "").slice(0, 6);
    const day = (value) => when(value).slice(0, 5);

    /** A version's short name in this run: 起点, or the candidate that became it (g2b). */
    function versionAlias(view, digest) {
      if (digest === view.seed?.digest) return "起点";
      for (const round of lastAttempts(view)) {
        const found = (round.candidates || []).find((candidate) => candidate.digest === digest);
        if (found) return `g${round.generation}${found.name}`;
        for (const st of round.relay_stages || []) {
          const rFound = (st.candidates || []).find((candidate) => candidate.digest === digest);
          if (rFound) return rFound.label || `g${round.generation}${rFound.name}`;
        }
      }
      return short(digest).slice(0, 6);
    }

    /** The starting version's own name: the earlier run's candidate it is (9eca52-g2b), or the shipped seed. */
    function seedOrigin(view) {
      const step = (view.ancestry || [])[0];
      if (step) return `${runShort(step.run_id)}-g${step.generation}${step.name}`;
      return view.seed?.name === "seed" ? "初始版本" : view.seed?.name || "";
    }

    /** digest -> score: an incumbent's mean over training tasks of its means in its last comparison (all its
     * episodes as the incumbent), else of its own episodes; an adopted candidate's own mean when it never ran as
     * the incumbent. */
    function versionLevels(view) {
      const levels = new Map();
      const adopted = new Map();
      for (const round of lastAttempts(view)) {
        const compared = (round.candidates || []).find((candidate) => (candidate.decision?.tasks || []).length);
        const pooled = compared ? mean(compared.decision.tasks.map((item) => item.incumbent).filter(isNum)) : null;
        const own = versionMean(round, round.incumbent);
        if (isNum(pooled)) levels.set(round.incumbent, pooled);
        else if (!levels.has(round.incumbent) && isNum(own)) levels.set(round.incumbent, own);
        const chosen = (round.candidates || []).find((candidate) => candidate.status === "adopted");
        const score = chosen ? mean((chosen.decision?.tasks || []).map((item) => item.candidate).filter(isNum)) : null;
        if (isNum(score)) adopted.set(chosen.digest, score);
      }
      return (digest) => (levels.has(digest) ? levels.get(digest) : adopted.get(digest));
    }

    /** The comparisons of a run (a candidate with a measured gain), with the means the gate compared. */
    function comparisons(view) {
      return lastAttempts(view).filter((round) => round.generation > 0).flatMap((round) => (round.candidates || [])
        .filter((candidate) => isNum(candidate.decision?.delta) && (candidate.decision.interval || []).every(isNum))
        .map((candidate) => {
          const tasks = candidate.decision.tasks || [];
          return { round, candidate, decision: candidate.decision, side: credibility(candidate.decision.interval),
            before: mean(tasks.map((item) => item.incumbent).filter(isNum)), after: mean(tasks.map((item) => item.candidate).filter(isNum)) };
        }));
    }

    /** "从 a 提到 b", "从 a 降到 b", or "从 a 到 b（差别在误差内）", by the interval of the change. */
    function move(from, to, interval) {
      const side = credibility(interval);
      if (side === "above") return `从 ${signed(from, 3)} 提到 ${signed(to, 3)}`;
      if (side === "below") return `从 ${signed(from, 3)} 降到 ${signed(to, 3)}`;
      return `从 ${signed(from, 3)} 到 ${signed(to, 3)}（差别在误差内）`;
    }

    const NOT_ADOPTED = [["passed", "也通过了门槛（同一代只采纳增益最大的一个）"], ["pruned", "第 1 轮重复显著落后被早剪枝"],
      ["missing", "部分任务缺少可用回合"], ["veto", "有训练任务可信地变差（一票否决）"],
      ["small", "可信地更好但高得不够多（没超过门槛）"], ["noise", "在误差内（分不清好坏）"], ["below", "可信地更差"]];

    /** The compared candidates that were not adopted, in one sentence: why, and on how many tasks they were better. */
    function notAdoptedText(rest, adoptions) {
      const kind = (item) => {
        const reason = String(item.decision.reason || "");
        if (item.candidate.status === "passed") return "passed";
        if (reason === "pruned_after_replicate_0") return "pruned";
        if (reason.startsWith("missing_tasks:")) return "missing";
        if (item.side === "below") return "below";
        if (reason.startsWith("task_regression")) return "veto";
        return item.side === "above" ? "small" : "noise";
      };
      const counts = {};
      for (const item of rest) counts[kind(item)] = (counts[kind(item)] || 0) + 1;
      const listed = NOT_ADOPTED.filter(([name]) => counts[name]);
      const many = rest.length > 1;
      const head = adoptions ? `另外 ${rest.length} 个候选没有被采纳`
        : `${new Set(rest.map((item) => item.round.generation)).size} 代共 ${rest.length} 个候选进入比较，${many ? "没有一个" : "没有"}被采纳`;
      const why = listed.length === 1 ? `，${many ? "都" : ""}${listed[0][1]}` : `：${listed.map(([name, text]) => `${counts[name]} 个${text}`).join("，")}`;
      const better = rest.map((item) => tasksBetter(item.decision));
      const [lo, hi] = [Math.min(...better.map((item) => item.better)), Math.max(...better.map((item) => item.better))];
      return `${head}${why}；${many ? "它们" : "它"}在 ${Math.max(...better.map((item) => item.total))} 个训练任务里有 ${lo === hi ? lo : `${lo}～${hi}`} 个更好。`;
    }

    /** The run in plain words: what came out and what that means; what it does, where it started and how to read a
     * score are folded away. */
    function RunSummary({ view, catalog, go }) {
      const rounds = lastAttempts(view);
      const tasks = view.suite?.train || [];
      const config = view.config || {};
      const level = versionLevels(view);
      const compared = comparisons(view);
      const adopted = compared.filter((item) => item.candidate.status === "adopted");
      const rest = compared.filter((item) => item.candidate.status !== "adopted");
      const origin = (view.ancestry || [])[0];
      const key = evoKey(view);
      const finished = view.status === "finished";
      const live = key === "running" || key === "elsewhere";
      const finalScore = level(view.incumbent);
      const done = rounds.filter((round) => round.generation > 0 && round.finished).length;
      const link = (step) => h(Link, { onClick: () => go({ page: "evolution", id: step.run_id }) }, step.run_id);

      let headline;
      if (live) headline = `正在进行：${phaseOf(view, catalog)}。`;
      else if (adopted.length) {
        headline = `进化了 ${adopted.length} 次：训练任务上的成绩从 ${signed(adopted[0].before, 3)} 提到 ${signed(adopted[adopted.length - 1].after, 3)}。`;
      } else if (compared.length) headline = "这次没有找到可信的提升，最终仍用起点版本。";
      else headline = "这次没有产出能比较的候选，最终仍用起点版本。";
      if (!finished && !live) headline = `运行${EVO_STATUS[key][0]}（完成了 ${done} / ${config.generations ?? "?"} 代）。${adopted.length ? headline : ""}`;
      if (origin && !adopted.length) headline += `起点本身是 ${day(origin.started_at)} 那次运行进化出来的版本。`;

      const what = `研究智能体按一份工作说明（Harness：指令、技能、代码模板和经验），独立去做「${view.suite?.title || view.suite?.id}」里的 `
        + `${tasks.length} 个训练任务，每个任务是一个预报问题。每一代，评审智能体读完各回合的成绩和过程，改出 ${config.candidates ?? "几"} 个新版本（候选）；`
        + `候选和当前在用的版本（在任版本）在每个训练任务上各跑 ${config.repeats ?? "几"} 次，只有比在任版本可信地更好，才换上。共 ${config.generations ?? "?"} 代。`;

      let start;
      if (origin) {
        start = [`它不是从零开始：它是 ${day(origin.started_at)} 那次运行（`, link(origin), `）第 ${origin.generation} 代采纳的候选 ${origin.name}。`];
        if (origin.suite === view.suite?.id && isNum(origin.before) && isNum(origin.after)) {
          start.push(`那次把训练任务上的成绩${move(origin.before, origin.after, origin.interval)}`);
        } else start.push("那次的训练任务和这次不同，成绩不能直接比");
        const holdout = origin.holdout;
        if (holdout && isNum(holdout.seed) && isNum(holdout.final)) {
          start.push(`；在 ${holdout.tasks} 个没参与进化的任务上${move(holdout.seed, holdout.final, holdout.interval)}`);
        }
        const sealed = origin.sealed?.final_test || origin.sealed?.validation;
        if (sealed && isNum(sealed.seed) && isNum(sealed.final)) start.push(`；在更晚、谁都没见过的时期上${move(sealed.seed, sealed.final, sealed.interval)}`);
        start.push("。这次是在这个已经改进过、验证过的版本上继续找提升。");
        if ((view.ancestry || []).length > 1) start.push(`再往前还有 ${view.ancestry.length - 1} 次运行进化过它。`);
      } else {
        start = [view.seed?.name === "seed" ? "起点是项目自带的初始版本。" : `起点是版本 ${view.seed?.name || short(view.seed?.digest)}。`];
      }

      const endWord = finished ? "最终版本" : "现在在任的版本";
      let result;
      if (!compared.length) {
        const failed = rounds.filter((round) => round.generation > 0 && round.evolver && !SCORED.includes(round.evolver.status));
        const counts = {};
        for (const round of rounds) {
          for (const candidate of round.candidates || []) {
            if (!isNum(candidate.decision?.delta)) counts[candidate.status] = (counts[candidate.status] || 0) + 1;
          }
        }
        const pruned = rounds.filter((round) => round.generation > 0 && round.outcome === "relay_no_viable_candidate").length;
        const listed = Object.entries(counts).map(([status, count]) => `${count} 个${(CAND_STATUS[status] || [status])[0]}`).join("、");
        const why = [...new Set(failed.map((round) => (SESSION_STATUS[round.evolver.status] || [round.evolver.status])[0]))].join("、");
        const details = [failed.length ? `${failed.length} 代的评审会话没有正常结束（${why}）` : "",
          pruned ? `${pruned} 代接力快筛全败早停（已跳过全量终审）` : "",
          listed ? `候选里 ${listed}` : ""].filter(Boolean).join("；");
        result = live && !done ? `第 1 代的比较还没有完成${details ? `（${details}）` : ""}。`
          : `没有候选进入比较${details ? `：${details}` : ""}。${endWord}仍是起点。`;
      } else {
        const held = (round) => {
          const decision = round.sealed_check?.error ? null : round.sealed_check?.decision;
          if (!decision) return "";
          const { better, total } = tasksBetter(decision);
          return `在训练任务更晚、谁都没看过的封存时期上复核，它比被替换的版本${decision.delta >= 0 ? "高" : "低"} ${plain(Math.abs(decision.delta), 3)}`
            + `（${CREDIBLE_TEXT[credibility(decision.interval)]}，${total} 个任务里 ${better} 个更好）。`;
        };
        const parts = adopted.map(({ round, candidate, before, after, decision }) => `第 ${round.generation} 代采纳了候选 ${candidate.name}：`
          + `训练任务上的成绩${move(before, after, decision.interval)}，提升了 ${plain(decision.delta, 3)}（这个提升的误差范围 [${signed(decision.interval[0], 3)}, ${signed(decision.interval[1], 3)}]，整段在 0 以上）。`
          + held(round));
        if (rest.length) parts.push(notAdoptedText(rest, adopted.length));
        parts.push(`${endWord}${adopted.length ? `是 ${versionAlias(view, view.incumbent)}` : "仍是起点"}。`);
        result = parts.join("");
      }

      let next = "";
      if (finished && !adopted.length && compared.length && compared.every((item) => item.side === "noise" && item.candidate.status !== "passed"
        && !String(item.decision.reason || "").startsWith("task_regression"))) {
        next = "这些候选还算不上一致的改进：它们和在任版本的差别比误差范围小，或者在一部分训练任务上更好、另一部分更差。"
          + "没过门槛的候选留在存档里，以后的评审可以在它们上面接着改；要分清更小的差别，需要更多训练任务。";
      } else if (adopted.length && finished) {
        // each independent check by its own evidence: incomplete, crossing 0, credibly worse or credibly better.
        // Until 0.4.2 any check with two means read as "the gain is not only on the training tasks", even when it
        // was incomplete or its interval crossed 0 (2026-11-18 review: two runs' holdout intervals [−0.004, +0.056])
        const holdout = view.verification?.holdout;
        const sealed = view.verification?.sealed?.final_test || view.verification?.sealed?.validation;
        const checks = [];
        const add = (body, where) => {
          if (!body || !isNum(body.means?.seed) || !isNum(body.means?.final)) return;
          if (body.complete === false || !body.decision) {
            checks.push({ side: "partial", text: `${where}只评了一部分${body.missing?.length ? `（${missingText(body.missing)}）` : ""}，`
              + `评到的部分从 ${signed(body.means.seed, 3)} 到 ${signed(body.means.final, 3)}，不下结论` });
            return;
          }
          checks.push({ side: credibility(body.decision.interval), text: `${where}${move(body.means.seed, body.means.final, body.decision.interval)}` });
        };
        add(holdout, `在 ${(holdout?.tasks || []).length} 个没参与进化的任务上`);
        add(sealed, "在更晚、谁都没见过的时期上");
        const texts = checks.map((item) => item.text).join("；");
        if (!checks.length) {
          next = "采纳是在训练任务上决定的；最终版本还要在没参与进化的任务和更晚的时期上各验证一次（见下面的「独立验证」）。";
        } else if (checks.every((item) => item.side === "above")) {
          next = `提升不只出现在训练任务上。最终版本和起点版本又各比了一次：${texts}。`;
        } else if (checks.some((item) => item.side === "below")) {
          next = `独立验证里有可信地变差的结果，训练任务上的提升在这里没有得到确认：${texts}。`;
        } else {
          next = `独立验证还不能确认训练任务上的提升：${texts}。`
            + (checks.some((item) => item.side === "partial") ? "补齐缺项后再看（见下面的「独立验证」）。" : "差别在误差内时，需要更多独立任务或更长的时期才分得清。");
        }
      }

      const read = "成绩是预报误差比朴素预报低多少：" + (isNum(finalScore) && Math.abs(finalScore) >= 0.005
        ? `比如${finished ? "最终" : "在任"}版本的 ${signed(finalScore, 3)}，大约是误差比朴素预报${finalScore > 0 ? "低" : "高"} ${Math.round(Math.abs(finalScore) * 100)}%；` : "")
        + "0 是和朴素预报一样好，负数是更差。朴素预报是照搬现在的值，或上一个周期同一时刻的值（取更准的一个）。所有成绩都在研究智能体看不到的“隐藏期”上计算。";

      return h(Card, { title: "结论" }, h("div", { className: "eg-summary" },
        h("div", { className: "eg-summary-head" }, headline),
        h("p", null, h("b", null, live ? "到目前为止　" : "结果　"), result),
        next ? h("p", null, h("b", null, "这说明什么　"), next) : null,
        h(Details, { summary: "背景：这次在做什么、从哪里开始、成绩怎么读" },
          h("p", null, h("b", null, "在做什么　"), what),
          h("p", null, h("b", null, "从哪里开始　"), ...start),
          h("p", { className: "eg-read" }, h("b", null, "怎么读成绩　"), read))));
    }

    const S = { width: 960, height: 312, left: 56, right: 192, top: 30, bottom: 52 };
    const REFERENCE_NAMES = { expert: "专家模型", recipe_seed: "recipe 种子" };

    /** Exact Wilcoxon signed-rank critical rank-sum (mirrors ecogym.evaluation.suite.signed_rank_critical). */
    function signedRankCritical(n, tail) {
      if (!Number.isInteger(n) || n < 1 || n > 24 || !isNum(tail) || tail <= 0) return -1;
      const total = (n * (n + 1)) / 2;
      const counts = new Array(total + 1).fill(0);
      counts[0] = 1;
      for (let rank = 1; rank <= n; rank += 1) {
        for (let s = total; s >= rank; s -= 1) counts[s] += counts[s - rank];
      }
      const denom = 2 ** n;
      let cum = 0;
      let crit = -1;
      for (let s = 0; s <= total; s += 1) {
        cum += counts[s];
        if (cum / denom <= tail * (1 + 1e-9)) crit = s;
        else break;
      }
      return crit;
    }

    /** Power-preserving cap on relay finalists promoted into the full-suite gate (mirrors ecogym.evolution.relay.effective_relay_finalists). */
    function effectiveRelayFinalists(requested, { tasks, test, confidence = 0.95, criticalTable = null } = {}) {
      const req = Math.max(1, Math.trunc(Number(requested) || 1));
      const n = Math.trunc(Number(tasks) || 0);
      const conf = Number(confidence);
      if (req <= 1 || test !== "signed_rank" || n < 3 || !isNum(conf) || !(conf > 0 && conf < 1)) return req;
      const critOf = (k) => {
        const mapped = criticalTable?.[String(k)];
        return Number.isInteger(mapped) ? mapped : signedRankCritical(n, (1 - conf) / k);
      };
      const cBest = critOf(1);
      if (cBest < 0) return req; // compare_suite falls back to tasks_t whenever even k=1 cannot run signed_rank
      const minCritical = Math.ceil(n / 2);
      for (let k = req; k >= 1; k -= 1) {
        if (critOf(k) >= minCritical) return k;
      }
      return 1;
    }

    /** Candidates explored per relay screening stage (mirrors ecogym.evolution.relay.effective_relay_candidates). */
    function effectiveRelayCandidates(candidates, relayCandidates, beamWidth = 1) {
      const manual = Math.max(0, Math.trunc(Number(relayCandidates) || 0));
      if (manual > 0) return Math.min(6, Math.max(1, manual));
      const bw = Math.max(1, Math.min(4, Math.trunc(Number(beamWidth) || 1)));
      const minAuto = bw > 1 ? bw + 1 : 2;
      const cap = Math.max(4, Math.min(6, minAuto));
      return Math.min(cap, Math.max(minAuto, Math.trunc(Number(candidates) || 1)));
    }

    /** Visual classification of a compared candidate: highlights promising near-misses separately from flat noise. */
    function classifyCandidate(point, minDelta = 0.005) {
      if (!point) return "noise";
      if (point.side === "above" || point.side === "below") return point.side;
      const decision = point.decision;
      if (point.provisional || point.relayOnly || !decision || decision.reason !== "interval_crosses_zero") return "noise";
      const { better, total } = tasksBetter(decision);
      const floor = isNum(minDelta) ? minDelta : 0;
      if (isNum(decision.delta) && decision.delta > floor && total > 0 && better > total / 2) return "promising";
      return "noise";
    }

    const isJudgeTimeout = (entry) => entry?.score_status === "timeout" || entry?.score_status === "fit_timeout";
    const isJudgeAnomaly = (entry) => HOST_SENSITIVE_SCORES.includes(entry?.score_status);

    /** Extract deterministic template replay stats for one arm in round.template_attribution. */
    function templateScoreOf(round, armKey) {
      const taskMap = round?.template_attribution?.arms?.[armKey]?.tasks;
      if (!taskMap || typeof taskMap !== "object") return null;
      const entries = Object.values(taskMap);
      if (!entries.length) return null;
      const okScores = [];
      let timeoutCount = 0;
      for (const row of entries) {
        const tpl = row?.template;
        if (!tpl) continue;
        if (tpl.status === "ok" && isNum(tpl.score)) okScores.push(tpl.score);
        else if (tpl.status === "timeout" || tpl.status === "fit_timeout") timeoutCount += 1;
      }
      return {
        mean: okScores.length ? mean(okScores) : null,
        okCount: okScores.length,
        timeoutCount,
        totalCount: entries.length,
      };
    }

    /** Deduplicated episode list for one round (relay stages + final round, or live entries before commit). */
    function roundEpisodeList(round, liveInfo) {
      const seen = new Set();
      const list = [];
      const push = (entry, relayStage = null) => {
        if (!entry) return;
        const ep = entry.episode;
        if (ep && seen.has(ep)) return;
        if (ep) seen.add(ep);
        const usable = SCORED.includes(entry.status) && scoreUsable(entry) && isNum(entry.score);
        const sourceKind = (entry.fast_track || entry.scored_start === true) ? "template"
          : entry.scored_start === false ? "own" : "unknown";
        list.push({
          ...entry,
          generation: round.generation,
          relay_stage: entry.relay_stage ?? relayStage,
          usable,
          judgeTimeout: isJudgeTimeout(entry),
          judgeAnomaly: isJudgeAnomaly(entry),
          sourceKind,
        });
      };
      for (const st of round.relay_stages || []) {
        for (const entry of st.episodes || []) push(entry, st.stage);
      }
      if ((round.episodes || []).length) {
        for (const entry of round.episodes) push(entry, null);
      } else if (!round.finished && liveInfo && liveInfo.generation === round.generation) {
        for (const entry of liveInfo.entries || []) push(entry, entry.relay_stage ?? null);
      }
      return list;
    }

    /** Compute best built-in reference method on the suite (or on one task when taskId is given). */
    function bestReference(view, taskId = null) {
      const tasks = taskId ? [taskId] : (view.suite?.train || []);
      let reference = null;
      const names = new Set(tasks.flatMap((task) => Object.keys(view.task_references?.[task] || {})));
      for (const name of names) {
        if (name === "naive") continue;
        const values = tasks.map((task) => view.task_references?.[task]?.[name]);
        if (values.length && values.every(isNum) && (!reference || mean(values) > reference.value)) {
          reference = { name, value: mean(values) };
        }
      }
      return reference;
    }

    function relayStagePoints(round, baseLevel) {
      const stages = round.relay_stages || [];
      if (!stages.length) return [];
      const byDigest = new Map();
      for (const st of stages) {
        const metaByName = new Map((st.candidates || []).map((c) => [c.name, c]));
        for (const row of st.ranking || []) {
          if (!isNum(row.mean_delta) || !(row.paired > 0)) continue;
          const meta = metaByName.get(row.name) || {};
          const key = row.digest || row.name;
          let rec = byDigest.get(key);
          if (!rec) {
            rec = {
              name: row.name,
              label: row.label || `g${round.generation}${row.name}`,
              digest: row.digest,
              base: meta.base || null,
              summary: row.summary || meta.summary || "",
              stage: st.stage,
              stages: new Set([st.stage]),
              advanced: Boolean(st.leader?.advanced && st.leader?.name === row.name),
              byTask: new Map(),
              byTaskCand: new Map(),
              byTaskInc: new Map(),
              fallbackDeltas: [],
              meanScores: [],
            };
            byDigest.set(key, rec);
          } else {
            rec.stages.add(st.stage);
            if (st.leader?.advanced && st.leader?.name === row.name) rec.advanced = true;
          }
          rec.fallbackDeltas.push(row.mean_delta);
          if (isNum(row.mean_score)) rec.meanScores.push(row.mean_score);
          for (const td of row.task_deltas || []) {
            if (!td?.task) continue;
            if (isNum(td.delta)) {
              if (!rec.byTask.has(td.task)) rec.byTask.set(td.task, []);
              rec.byTask.get(td.task).push(td.delta);
            }
            if (isNum(td.candidate)) {
              if (!rec.byTaskCand.has(td.task)) rec.byTaskCand.set(td.task, []);
              rec.byTaskCand.get(td.task).push(td.candidate);
            }
            if (isNum(td.incumbent)) {
              if (!rec.byTaskInc.has(td.task)) rec.byTaskInc.set(td.task, []);
              rec.byTaskInc.get(td.task).push(td.incumbent);
            }
          }
        }
      }
      return [...byDigest.values()].map((rec) => {
        const taskEntries = [...rec.byTask.entries()].map(([task, vals]) => ({
          task,
          delta: mean(vals),
          candidate: rec.byTaskCand.has(task) ? mean(rec.byTaskCand.get(task)) : null,
          incumbent: rec.byTaskInc.has(task) ? mean(rec.byTaskInc.get(task)) : null,
        }));
        const deltas = taskEntries.map((item) => item.delta);
        const delta = deltas.length ? mean(deltas) : (rec.fallbackDeltas.length ? mean(rec.fallbackDeltas) : 0);
        let interval = [delta, delta];
        if (deltas.length >= 3) {
          const variance = deltas.reduce((s, d) => s + (d - delta) ** 2, 0) / (deltas.length - 1);
          const half = 1.96 * Math.sqrt(variance / deltas.length);
          interval = [delta - half, delta + half];
        } else if (deltas.length === 2) {
          interval = [Math.min(...deltas), Math.max(...deltas)];
        }
        const side = deltas.length >= 2 && interval[0] > 0 ? "above"
          : deltas.length >= 2 && interval[1] < 0 ? "below" : "noise";
        const stageTaskSet = new Set(stages.filter((st) => (st.ranking || []).some((r) => (r.digest || r.name) === (rec.digest || rec.name))).flatMap((st) => st.tasks || []));
        const meanScore = rec.meanScores.length ? mean(rec.meanScores) : null;
        return {
          round,
          candidate: { name: rec.name, digest: rec.digest, base: rec.base, summary: rec.summary, status: round.finished ? "not_adopted" : "proposed" },
          decision: { delta, interval, reason: "relay_screening", tasks: taskEntries },
          side,
          before: baseLevel,
          after: isNum(meanScore) ? meanScore : baseLevel + delta,
          provisional: !round.finished,
          relayOnly: true,
          relayStage: rec.stage,
          relayStages: [...rec.stages].sort((a, b) => a - b),
          relayAdvanced: rec.advanced,
          live: {
            paired: deltas.length,
            totalTasks: Math.max(deltas.length, stageTaskSet.size || (stages[0]?.tasks || []).length),
            better: deltas.filter((d) => d > 0).length,
            candScored: deltas.length,
          },
        };
      });
    }

    /** Unified run-level analytics & bottleneck diagnostics for KPI strip, charts, and diagnosis callouts. */
    function evolutionAnalytics(view, catalog, liveInfo) {
      const rounds = lastAttempts(view);
      const tasks = view.suite?.train || [];
      const minDelta = isNum(view.gates?.min_delta) ? view.gates.min_delta : 0.005;
      const confidence = isNum(view.gates?.confidence) ? view.gates.confidence : 0.95;
      const isSignedRank = view.gates?.test === "signed_rank";
      const compared = comparisons(view);
      const byGenCompared = new Map();
      for (const item of compared) {
        if (!byGenCompared.has(item.round.generation)) byGenCompared.set(item.round.generation, []);
        byGenCompared.get(item.round.generation).push(item);
      }
      const activeRelayStages = relayCount(view.config, catalog);
      const requestedK = Math.max(1, Number(view.config?.candidates) || 1);
      const plannedFinalK = activeRelayStages > 1
        ? effectiveRelayFinalists(requestedK, { tasks: tasks.length, test: view.gates?.test, confidence })
        : requestedK;
      const UNCOMPARED_CANDIDATE_STATUSES = new Set([
        "rejected", "invalid", "unchanged", "duplicate", "budget_capped", "local_pruned",
      ]);
      const roundActualK = (round) => {
        const genItems = byGenCompared.get(round.generation) || [];
        if (!genItems.length) return 0;
        const planned = (round.plan?.candidates || []).length;
        const nonRejected = (round.candidates || []).filter(
          (c) => c && !UNCOMPARED_CANDIDATE_STATUSES.has(c.status),
        ).length;
        return Math.max(genItems.length, planned, nonRejected);
      };
      const maxComparedInRound = Math.max(0, ...rounds.map((r) => roundActualK(r)));
      const effectiveK = maxComparedInRound || plannedFinalK;
      const srCrit1 = isSignedRank && tasks.length >= 3 ? signedRankCritical(tasks.length, 1 - confidence) : null;
      const srTail = (1 - confidence) / effectiveK;
      const srCritical = isSignedRank && tasks.length >= 3 && srCrit1 !== null && srCrit1 >= 0
        ? signedRankCritical(tasks.length, srTail)
        : null;

      const level = versionLevels(view);
      const seedLevel = level(view.seed?.digest);
      const currentLevel = level(view.incumbent);
      const allEpisodes = [];
      const incByDigestRounds = new Map();
      const incByDigestTaskRounds = new Map();
      const hasCompletedRelay = rounds.some((r) => r.finished && (r.relay_stages || []).some((st) => (st.ranking || []).length > 0));
      const hasFinalEpisodes = rounds.some((r) => r.generation > 0 && (r.episodes || []).some((e) => SCORED.includes(e.status) && scoreUsable(e) && isNum(e.score)));
      const templateProgression = [];
      let seedTemplate = null;
      let bestTemplate = null;

      for (const round of rounds) {
        const eps = roundEpisodeList(round, liveInfo);
        allEpisodes.push(...eps);
        const genItems = byGenCompared.get(round.generation) || [];
        const ownIncMean = versionMean(round, round.incumbent);
        const roundIncMean = isNum(ownIncMean)
          ? ownIncMean
          : (genItems.length && isNum(genItems[0].before) ? genItems[0].before : null);
        if (isNum(roundIncMean) && round.incumbent) {
          if (!incByDigestRounds.has(round.incumbent)) incByDigestRounds.set(round.incumbent, []);
          incByDigestRounds.get(round.incumbent).push({ generation: round.generation, mean: roundIncMean });
        }
        if (round.incumbent) {
          const byTask = groupScoresByTask(round.episodes || [], (entry) => entry.role === "incumbent" && entry.harness === round.incumbent);
          if (byTask.size) {
            if (!incByDigestTaskRounds.has(round.incumbent)) incByDigestTaskRounds.set(round.incumbent, new Map());
            const taskHist = incByDigestTaskRounds.get(round.incumbent);
            for (const [tid, vals] of byTask.entries()) {
              if (!taskHist.has(tid)) taskHist.set(tid, []);
              taskHist.get(tid).push({ generation: round.generation, mean: mean(vals) });
            }
          }
        }
        const incTpl = templateScoreOf(round, "incumbent");
        if (incTpl && isNum(incTpl.mean) && seedTemplate === null && round.incumbent === view.seed?.digest) {
          seedTemplate = incTpl.mean;
        }
        if (round.generation > 0 && round.template_attribution?.arms) {
          let roundBestTpl = null;
          for (const [armKey, armObj] of Object.entries(round.template_attribution.arms)) {
            if (armKey === "incumbent" || !armObj) continue;
            const st = templateScoreOf(round, armKey);
            if (!st || !isNum(st.mean)) continue;
            const completeEnough = st.okCount >= Math.max(1, Math.ceil(st.totalCount * 0.75));
            if (!completeEnough) continue;
            if (!roundBestTpl || st.mean > roundBestTpl.mean) {
              roundBestTpl = { generation: round.generation, name: armKey, label: `g${round.generation}${armKey}`, ...st };
            }
          }
          if (roundBestTpl) {
            templateProgression.push({ ...roundBestTpl, incMean: incTpl?.mean ?? null });
            if (!bestTemplate || roundBestTpl.mean > bestTemplate.mean) bestTemplate = roundBestTpl;
          }
        }
      }

      const uniqueEps = allEpisodes.filter((e) => !e.reused && e.status !== "pruned");
      const usableEps = uniqueEps.filter((e) => e.usable);
      const agentEps = uniqueEps.filter((e) => !e.fast_track);
      const fastEps = uniqueEps.filter((e) => e.fast_track);
      const timeoutCount = agentEps.filter((e) => e.status === "timeout").length;
      const judgeTimeoutEps = agentEps.filter((e) => e.judgeTimeout);
      const judgeTimeoutCount = judgeTimeoutEps.length;
      const judgeTimeoutByCand = new Map();
      for (const ep of judgeTimeoutEps) {
        const who = ep.role === "candidate" ? `g${ep.generation}${ep.candidate || "?"}` : `g${ep.generation}在任`;
        judgeTimeoutByCand.set(who, (judgeTimeoutByCand.get(who) || 0) + 1);
      }
      const failCount = agentEps.filter((e) => !SCORED.includes(e.status) && e.status !== "running" && e.status !== "pruned").length;
      const templateCount = usableEps.filter((e) => e.sourceKind === "template").length;
      const ownCount = usableEps.filter((e) => e.sourceKind === "own").length;
      const knownSourceCount = templateCount + ownCount;

      // Within-task replicate spread: measures stochastic noise floor of normal episodes (excluding judge timeouts/crashes)
      const repBuckets = new Map();
      for (const ep of usableEps) {
        if (ep.fast_track || ep.judgeAnomaly) continue;
        const key = `${ep.generation}|${ep.relay_stage ?? ""}|${ep.role}|${ep.candidate ?? ""}|${ep.task}`;
        if (!repBuckets.has(key)) repBuckets.set(key, []);
        repBuckets.get(key).push(ep);
      }
      const spreads = [];
      let mixedSourcePairs = 0;
      for (const bucket of repBuckets.values()) {
        if (bucket.length < 2) continue;
        const vals = bucket.map((e) => e.score);
        spreads.push(Math.max(...vals) - Math.min(...vals));
        const kinds = new Set(bucket.map((e) => e.sourceKind).filter((k) => k !== "unknown"));
        if (kinds.size >= 2) mixedSourcePairs += 1;
      }
      const meanSpread = spreads.length ? mean(spreads) : null;
      const maxSpread = spreads.length ? Math.max(...spreads) : null;

      // Generation frontier (best compared candidate per generation)
      const frontier = [];
      for (const round of rounds) {
        if (round.generation === 0) continue;
        const genItems = (byGenCompared.get(round.generation) || []).filter((item) => {
          const reason = String(item.decision?.reason || "");
          return !reason.startsWith("missing_tasks:") && reason !== "pruned_after_replicate_0";
        });
        const pool = genItems.length ? genItems : (byGenCompared.get(round.generation) || []);
        if (!pool.length) continue;
        const best = pool.reduce((top, cur) => (cur.decision.delta > top.decision.delta ? cur : top));
        const { better, total } = tasksBetter(best.decision);
        const taskList = (best.decision.tasks || []).filter((t) => isNum(t.delta));
        const worst = taskList.length ? taskList.reduce((w, t) => (t.delta < w.delta ? t : w)) : null;
        frontier.push({
          generation: round.generation,
          label: `g${round.generation}${best.candidate.name}`,
          candidate: best.candidate.name,
          delta: best.decision.delta,
          after: best.after,
          before: best.before,
          better,
          total,
          worstTask: worst,
          reason: best.decision.reason,
          visualSide: classifyCandidate(best, minDelta),
          adopted: best.candidate.status === "adopted",
        });
      }
      const overallBest = frontier.length
        ? frontier.reduce((top, cur) => ((isNum(cur.after) ? cur.after : -Infinity) > (isNum(top.after) ? top.after : -Infinity) ? cur : top))
        : null;

      // Relay-stage frontier fallback (used when no final-gate candidate has settled yet, e.g. paused/in-progress relay run)
      const relayFrontier = [];
      for (const round of rounds) {
        if (round.generation === 0) continue;
        const ownLvl = level(round.incumbent);
        const baseLvl = isNum(ownLvl)
          ? ownLvl
          : (liveInfo && isNum(liveInfo.provisionalIncumbent) ? liveInfo.provisionalIncumbent : null);
        const fallbackBase = isNum(baseLvl) ? baseLvl : (isNum(currentLevel) ? currentLevel : (isNum(seedLevel) ? seedLevel : 0));
        const rPts = relayStagePoints(round, fallbackBase);
        if (!rPts.length) continue;
        const best = rPts.reduce((top, cur) => (cur.decision.delta > top.decision.delta ? cur : top));
        const projected = isNum(baseLvl) ? baseLvl + best.decision.delta : best.after;
        relayFrontier.push({
          generation: round.generation,
          label: `g${round.generation}${best.candidate.name}`,
          candidate: best.candidate.name,
          delta: best.decision.delta,
          after: projected,
          rawMean: best.after,
          before: fallbackBase,
          better: best.live?.better ?? 0,
          total: best.live?.paired ?? (best.live?.totalTasks || 0),
          relayStage: best.relayStage,
          relayStages: best.relayStages || [best.relayStage],
          relayAdvanced: Boolean(best.relayAdvanced),
          finished: Boolean(round.finished),
          outcome: round.outcome || null,
          relayOnly: true,
        });
      }
      const overallRelayBest = relayFrontier.length
        ? relayFrontier.reduce((top, cur) => ((isNum(cur.after) ? cur.after : -Infinity) > (isNum(top.after) ? top.after : -Infinity) ? cur : top))
        : null;

      // Live provisional frontier (matches ScoreChart livePts precedence when final-gate or non-relay episodes are running)
      let overallLiveBest = null;
      if (liveInfo && liveInfo.generation > 0 && liveInfo.candidates && liveInfo.candidates.size) {
        const liveRound = rounds.find((r) => r.generation === liveInfo.generation && !r.finished) || liveInfo.round;
        if (liveRound && !(byGenCompared.get(liveRound.generation) || []).length) {
          const ownLvl = level(liveRound.incumbent);
          const baseLvl = isNum(ownLvl)
            ? ownLvl
            : (isNum(liveInfo.provisionalIncumbent) ? liveInfo.provisionalIncumbent
              : (isNum(currentLevel) ? currentLevel : (isNum(seedLevel) ? seedLevel : 0)));
          const seenRelay = new Set(
            relayStagePoints(liveRound, baseLvl).flatMap((pt) => [pt.candidate.name, pt.candidate.digest].filter(Boolean)),
          );
          const inFinalGate = Boolean(liveRound.plan);
          const liveCands = [...liveInfo.candidates.values()].filter((item) => item && !item.candidate?.carried_leader
            && (inFinalGate || (!seenRelay.has(item.candidate?.name) && !seenRelay.has(item.candidate?.digest)))
            && (isNum(item.delta) || isNum(item.after)));
          if (liveCands.length) {
            const bestLive = liveCands.reduce((top, cur) => {
              const td = isNum(top.delta) ? top.delta : (top.after - baseLvl);
              const cd = isNum(cur.delta) ? cur.delta : (cur.after - baseLvl);
              return cd > td ? cur : top;
            });
            const delta = isNum(bestLive.delta) ? bestLive.delta : (bestLive.after - baseLvl);
            overallLiveBest = {
              generation: liveRound.generation,
              label: `g${liveRound.generation}${bestLive.candidate.name}`,
              candidate: bestLive.candidate.name,
              delta,
              after: isNum(baseLvl) ? baseLvl + delta : bestLive.after,
              before: baseLvl,
              better: bestLive.better ?? 0,
              paired: bestLive.paired ?? 0,
              total: bestLive.paired ?? (bestLive.totalTasks || 0),
              totalTasks: bestLive.totalTasks || tasks.length || 0,
              finalGate: inFinalGate,
              provisional: true,
            };
          }
        }
      }

      // Actionable bottleneck diagnostics
      const diagnostics = [];
      const nearMisses = compared.filter((item) => classifyCandidate(item, minDelta) === "promising");
      if (nearMisses.length) {
        const cliffMisses = isSignedRank && tasks.length >= 3 && srCrit1 !== null && srCrit1 >= 0
          ? nearMisses.filter((item) => {
            if (item.decision?.basis && item.decision.basis !== "tasks_signed_rank") return false;
            const roundK = roundActualK(item.round) || effectiveK;
            return signedRankCritical(tasks.length, (1 - confidence) / roundK) === 0;
          })
          : [];
        const focusPool = cliffMisses.length ? cliffMisses : nearMisses;
        const top = focusPool.reduce((a, b) => (b.decision.delta > a.decision.delta ? b : a));
        const { better, total } = tasksBetter(top.decision);
        const negTasks = (top.decision.tasks || []).filter((t) => isNum(t.delta) && t.delta <= 0).sort((a, b) => a.delta - b.delta);
        const worstDesc = negTasks.length
          ? `最差任务 ${taskName(catalog, negTasks[0].task)} ${signed(negTasks[0].delta, 3)}${negTasks.length > 1 ? `（共 ${negTasks.length} 个任务 ≤ 0）` : ""}`
          : `区间下限 ${signed(top.decision.interval[0], 3)}`;
        if (cliffMisses.length) {
          const cliffK = Math.max(...cliffMisses.map((item) => roundActualK(item.round) || effectiveK));
          const safeCap = effectiveRelayFinalists(cliffK, { tasks: tasks.length, test: view.gates?.test, confidence });
          const advice = activeRelayStages > 1
            ? (plannedFinalK < cliffK
              ? `当前虽已开启 ${activeRelayStages} 阶段接力快筛，但历史代次实际终审候选数为 ${cliffK}，导致晋级候选同场终审并触发 c = 0 悬崖；现行接力逻辑会自动把后续代次终审上限收敛至 ${plannedFinalK} 个（新建运行时建议将「每代终审候选数」设为 1–${plannedFinalK} 个，保留接力多候选探索）。`
              : `当前虽已开启 ${activeRelayStages} 阶段接力快筛，但 ${tasks.length} 个训练任务在终审 ${cliffK} 个候选时仍处于 c = 0（需全任务为正）；可增加训练任务数或保持每代终审 1 个候选。`)
            : `建议将「每代终审候选数」降为 1–${Math.max(1, safeCap)} 个，并开启「2 阶段接力快筛」保持多候选探索。`;
          diagnostics.push({
            tone: "warning",
            kind: "bonferroni_cliff",
            title: "门控过严（Bonferroni 悬崖，c = 0）",
            detail: `已有代次以 ${cliffK} 个终审候选在 ${tasks.length} 个训练任务上将符号秩门槛收紧为「${tasks.length}/${tasks.length} 全部为正」，任意 1 个任务的微弱波动就会否决采纳。`
              + `已有 ${cliffMisses.length} 个候选平均增益超过门槛（最高 g${top.round.generation}${top.candidate.name} ${signed(top.decision.delta, 3)}，${better}/${total} 任务更好，${worstDesc}）却未采纳。`
              + advice,
          });
        } else {
          diagnostics.push({
            tone: "info",
            kind: "single_task_drag",
            title: "高分候选被个别任务拖累",
            detail: `有 ${nearMisses.length} 个候选平均增益超过门槛 ${signed(minDelta, 3)} 且过半任务更好（最高 g${top.round.generation}${top.candidate.name} ${signed(top.decision.delta, 3)}，${better}/${total} 更好），`
              + `但因 ${worstDesc} 导致置信区间跨零；点上方「逐任务热图」可定位具体瓶颈隔间。`,
          });
        }
      }

      if (judgeTimeoutCount > 0) {
        const whoText = [...judgeTimeoutByCand.entries()].map(([who, cnt]) => `${who} ×${cnt}`).join("、");
        diagnostics.push({
          tone: "warning",
          kind: "judge_timeout",
          title: "隐藏期裁判评分出现超时扣分",
          detail: `共有 ${judgeTimeoutCount} 个回合在隐藏期程序评分阶段超时（${whoText}），裁判给出极低惩罚分并把纵轴大幅下拉、掩盖正常候选走势；`
            + "可切换上方「聚焦均值」或「回合轨迹 → 排除裁判超时」看清主趋势，并检查对应模板是否存在 O(T²) 逐时刻重算或慢拟合。",
        });
      }

      if (spreads.length >= 2 && isNum(meanSpread) && meanSpread >= Math.max(0.015, minDelta * 3) && (view.adoptions || []).length === 0) {
        diagnostics.push({
          tone: "warning",
          kind: "replicate_noise",
          title: "同任务重复回合波动过大",
          detail: `同版本在同一任务上的重复回合平均极差达 ${plain(meanSpread, 3)}（最大 ${plain(maxSpread, 3)}，共 ${spreads.length} 组`
            + `${mixedSourcePairs ? `，其中 ${mixedSourcePairs} 组一边用模板一边用自写代码` : ""}），`
            + `已达到采纳门槛 ${plain(minDelta, 3)} 的 ${(meanSpread / Math.max(minDelta, 1e-4)).toFixed(1)} 倍；回合随机噪声容易把真实提升拖成「区间跨零」。点「回合轨迹」可查看离散回合。`,
        });
      }

      const smallConsistent = compared.filter((item) => item.decision.reason === "below_practical_delta"
        && (item.side === "above" || (tasksBetter(item.decision).total > 0 && tasksBetter(item.decision).better >= tasksBetter(item.decision).total - 1 && item.decision.delta > 0)));
      if (smallConsistent.length && (view.adoptions || []).length === 0) {
        const bestSmall = smallConsistent.reduce((a, b) => (b.decision.delta > a.decision.delta ? b : a));
        const tmplShare = knownSourceCount >= 4 ? templateCount / knownSourceCount : null;
        diagnostics.push({
          tone: "info",
          kind: "plateau",
          title: "小幅稳定改进未过实用门槛",
          detail: `有 ${smallConsistent.length} 个候选在绝大多数任务上稳定优于在任（最高 g${bestSmall.round.generation}${bestSmall.candidate.name} ${signed(bestSmall.decision.delta, 4)}），但低于实用门槛 ${signed(minDelta, 3)}`
            + `${isNum(tmplShare) && tmplShare >= 0.8 ? `；且 ${Math.round(tmplShare * 100)}% 回合沿用起始模板，已接近当前模板结构平台期` : ""}。`,
        });
      }

      if (agentEps.length >= 4 && (timeoutCount + failCount) / agentEps.length >= 0.25) {
        diagnostics.push({
          tone: "warning",
          kind: "timeout_rate",
          title: "超时 / 故障回合比例偏高",
          detail: `${agentEps.length} 个智能体回合中有 ${timeoutCount} 个到时结束、${failCount} 个故障（合计 ${Math.round(((timeoutCount + failCount) / agentEps.length) * 100)}%），`
            + "会放大单任务噪声并拖慢收敛；建议提高单回合分钟数或降低并发。",
        });
      }

      let maxDrift = 0;
      let driftDigest = null;
      let driftSeries = null;
      for (const [dig, series] of incByDigestRounds.entries()) {
        if (series.length < 2) continue;
        const vals = series.map((item) => item.mean);
        const span = Math.max(...vals) - Math.min(...vals);
        if (span > maxDrift) {
          maxDrift = span;
          driftDigest = dig;
          driftSeries = series;
        }
      }
      let maxTaskDrift = 0;
      let taskDriftInfo = null;
      for (const [dig, taskHist] of incByDigestTaskRounds.entries()) {
        for (const [tid, series] of taskHist.entries()) {
          if (series.length < 2) continue;
          const vals = series.map((item) => item.mean);
          const span = Math.max(...vals) - Math.min(...vals);
          if (span > maxTaskDrift) {
            maxTaskDrift = span;
            taskDriftInfo = { digest: dig, task: tid, span, series };
          }
        }
      }
      if (maxDrift >= 0.02 && driftSeries) {
        diagnostics.push({
          tone: "info",
          kind: "incumbent_drift",
          title: "同一在任版本跨代实测波动明显",
          detail: `在任版本 ${versionAlias(view, driftDigest)} 在不同代的实测均分跨度达 ${plain(maxDrift, 3)}（${driftSeries.map((s) => `第${s.generation}代 ${signed(s.mean, 3)}`).join(" → ")}）；`
            + "「按代进展」图已用菱形标出各代实测基线，候选点仍按同期配对差 Δ 对齐到参考横线。点「回合轨迹」可查看逐回合分布。",
        });
      } else if (maxTaskDrift >= 0.05 && taskDriftInfo) {
        diagnostics.push({
          tone: "info",
          kind: "incumbent_drift",
          title: "同一在任版本单任务跨代漂移明显",
          detail: `在任版本 ${versionAlias(view, taskDriftInfo.digest)} 虽然全套均分看似平稳，但单任务跨代起伏剧烈（如 ${taskName(catalog, taskDriftInfo.task)}：`
            + `${taskDriftInfo.series.map((s) => `第${s.generation}代 ${signed(s.mean, 3)}`).join(" → ")}，跨度 ${plain(taskDriftInfo.span, 3)}）；`
            + "同期配对时，在任某代偶然高分就会把优秀候选在该任务上压成负差 Δ。",
        });
      }

      const seedSeries = incByDigestRounds.get(view.seed?.digest) || [];

      return {
        rounds,
        tasks,
        minDelta,
        confidence,
        isSignedRank,
        effectiveK,
        plannedFinalK,
        srCritical,
        seedLevel,
        currentLevel,
        seedSeries,
        hasCompletedRelay,
        hasFinalEpisodes,
        templateProgression,
        seedTemplate,
        bestTemplate,
        frontier,
        overallBest,
        relayFrontier,
        overallRelayBest,
        overallLiveBest,
        allEpisodes,
        episodeStats: {
          total: allEpisodes.length,
          usableCount: usableEps.length,
          agentCount: agentEps.length,
          fastCount: fastEps.length,
          timeoutCount,
          judgeTimeoutCount,
          failCount,
          templateCount,
          ownCount,
          knownSourceCount,
          replicatePairs: spreads.length,
          meanSpread,
          maxSpread,
          mixedSourcePairs,
        },
        diagnostics,
      };
    }

    /**
     * The run's score over its generations: incumbent trunk (steps up on adoption), best-candidate frontier,
     * archive-branching curves, relay-stage progression, per-round contemporary incumbent markers, and
     * candidate dots with intervals (supporting full-range or focused-mean Y zoom).
     */
    function ScoreChart({ view, catalog, onPick, liveInfo, zoom = "full", showRelay = true }) {
      const rounds = lastAttempts(view);
      const tasks = view.suite?.train || [];
      const minDelta = isNum(view.gates?.min_delta) ? view.gates.min_delta : 0;
      const isSignedRank = view.gates?.test === "signed_rank";
      const level = versionLevels(view);
      const before = [];
      for (const step of view.ancestry || []) {
        if (step.suite !== view.suite?.id || !isNum(step.before) || !isNum(step.after)) break;
        before.unshift(step);
      }
      const columns = [...before.map((step) => ({ kind: "before", step, weight: 0.8 })),
        ...rounds.map((round) => ({ kind: "round", round, weight: 1 })), { kind: "end", weight: 0.55 }];
      let carried = null;
      for (const column of columns) {
        if (column.kind === "before") continue;
        column.digest = column.kind === "end" ? view.incumbent : column.round.incumbent;
        let value = level(column.digest);
        if (!isNum(value) && liveInfo && column.kind === "round" && column.round.generation === 0 && isNum(liveInfo.provisionalIncumbent)) {
          value = liveInfo.provisionalIncumbent;
          column.liveLevel = true;
        }
        column.level = isNum(value) ? value : carried;
        if (isNum(column.level)) carried = column.level;
      }
      const placed = columns.filter((column) => column.kind !== "before" && isNum(column.level));
      if (!placed.length) return null;
      const byCandidate = new Map(comparisons(view).map((item) => [item.candidate, item]));
      for (const column of columns) {
        if (column.kind !== "round" || !isNum(column.level)) continue;
        const settled = (column.round.candidates || []).filter((candidate) => byCandidate.has(candidate)).map((candidate) => byCandidate.get(candidate));
        const relayPts = showRelay ? relayStagePoints(column.round, column.level) : [];
        if (settled.length) {
          column.points = relayPts.length ? [...relayPts, ...settled] : settled;
          const ownIncMean = versionMean(column.round, column.round.incumbent);
          const firstWithBefore = settled.find((item) => isNum(item.before));
          column.roundIncMean = isNum(ownIncMean) ? ownIncMean : (firstWithBefore ? firstWithBefore.before : null);
        } else {
          const allRelayPts = relayStagePoints(column.round, column.level);
          const seenKeys = new Set(allRelayPts.flatMap((pt) => [pt.candidate.name, pt.candidate.digest].filter(Boolean)));
          const inFinalGate = Boolean(column.round.plan);
          const livePts = (!column.round.finished && liveInfo && liveInfo.generation === column.round.generation && liveInfo.candidates.size)
            ? [...liveInfo.candidates.values()]
              .filter((item) => item && !item.candidate.carried_leader
                && (inFinalGate || (!seenKeys.has(item.candidate.name) && !seenKeys.has(item.candidate.digest)))
                && (isNum(item.delta) || isNum(item.after)))
              .map((item) => {
                const delta = isNum(item.delta) ? item.delta : (item.after - column.level);
                const interval = item.interval || [delta, delta];
                return {
                  round: column.round,
                  candidate: item.candidate,
                  decision: { delta, interval, reason: "in_progress" },
                  side: item.side,
                  before: isNum(item.before) ? item.before : column.level,
                  after: item.after,
                  provisional: true,
                  finalGate: inFinalGate,
                  live: item,
                };
              })
            : [];
          column.points = [...allRelayPts, ...livePts];
          column.roundIncMean = versionMean(column.round, column.round.incumbent);
        }
        const ptCount = (column.points || []).length;
        if (ptCount > 2) column.weight = Math.max(1, 0.55 + ptCount * 0.48);
      }
      const reference = bestReference(view);
      const coreValues = [
        ...placed.map((column) => column.level),
        ...before.map((step) => step.before),
        ...(reference ? [reference.value] : []),
      ];
      const fullValues = [...coreValues];
      for (const column of columns) {
        if (column.kind === "round" && isNum(column.level)) {
          if (minDelta > 0 && column.round.generation > 0) coreValues.push(column.level + minDelta);
          if (isNum(column.roundIncMean)) coreValues.push(column.roundIncMean);
        }
        for (const point of column.points || []) {
          const projected = column.level + point.decision.delta;
          if (isNum(projected)) {
            coreValues.push(projected);
            fullValues.push(projected);
          }
          if (isNum(point.decision.interval?.[0]) && isNum(point.decision.interval?.[1])) {
            fullValues.push(column.level + point.decision.interval[0], column.level + point.decision.interval[1]);
          }
        }
      }
      const sourceValues = zoom === "focus" ? coreValues : fullValues;
      let lo = Math.min(...sourceValues);
      let hi = Math.max(...sourceValues);
      const pad = Math.max((hi - lo) * (zoom === "focus" ? 0.18 : 0.08), zoom === "focus" ? 0.006 : 0.004);
      lo -= pad;
      hi += pad;
      const { ticks, digits } = niceTicks(lo, hi, 4);
      const plotH = S.height - S.top - S.bottom;
      const y = (value) => S.top + (1 - (value - lo) / (hi - lo)) * plotH;
      const clampY = (py) => Math.max(S.top, Math.min(S.height - S.bottom, py));
      const total = columns.reduce((sum, column) => sum + column.weight, 0);
      const width = Math.max(S.width, S.left + S.right + Math.round(total * 96)); // a long or dense run scrolls cleanly
      const plotW = width - S.left - S.right;
      let cursor = S.left;
      for (const column of columns) {
        column.x0 = cursor;
        column.x1 = cursor + (column.weight / total) * plotW;
        column.cx = (column.x0 + column.x1) / 2;
        cursor = column.x1;
      }
      const end = columns[columns.length - 1];
      const first = columns.find((column) => column.kind !== "before" && isNum(column.level));
      const posByDigest = new Map();
      for (const column of columns) { // a candidate's dot: its gain above or below the incumbent's line
        const points = column.points || [];
        const spanW = Math.max(24, column.x1 - column.x0 - 28);
        const room = Math.min(44, spanW / Math.max(1, points.length));
        column.room = room;
        points.forEach((point, i) => {
          point.x = column.cx + (points.length === 1 ? 6 : (i - (points.length - 1) / 2) * room);
          point.y = clampY(y(column.level + point.decision.delta));
          point.visualSide = classifyCandidate(point, minDelta);
          const dig = point.candidate?.digest;
          if (dig && (!posByDigest.has(dig) || !point.relayOnly)) {
            posByDigest.set(dig, {
              x: point.x, y: point.y, generation: column.round.generation,
              label: `g${column.round.generation}${point.candidate.name}`,
            });
          }
        });
      }
      const parts = [];
      ticks.forEach((tick) => parts.push(h("line", { key: `g${tick}`, className: "grid", x1: S.left, x2: end.x1, y1: y(tick), y2: y(tick) }),
        h("text", { key: `t${tick}`, x: S.left - 8, y: y(tick) + 4, textAnchor: "end" }, signed(tick, digits))));
      parts.push(h("text", { key: "axis", x: 4, y: 13 }, zoom === "focus" ? "成绩（训练任务平均 · 聚焦均值）" : "成绩（训练任务平均）"));
      const textW = (text, size = 11) => [...String(text || "")].reduce(
        (w, ch) => w + (/[\u2e80-\uffff]/.test(ch) ? size : size * 0.6), 0,
      );
      const relayStageSpan = (stages, fallback) => {
        const arr = Array.isArray(stages) && stages.length ? stages : (fallback != null ? [fallback] : []);
        if (!arr.length) return "1";
        return arr.length >= 2 && arr[0] !== arr[arr.length - 1] ? `${arr[0]}–${arr[arr.length - 1]}` : String(arr[0]);
      };
      const fixedLabels = [];
      if (lo < 0 && hi > 0) {
        parts.push(h("line", { key: "zero", className: "zero", x1: S.left, x2: end.x1, y1: y(0), y2: y(0) }),
          h("text", { key: "zero-t", x: S.left + 4, y: y(0) - 4 }, "0 = 朴素预报"));
        fixedLabels.push({ x0: S.left + 4, x1: S.left + 4 + textW("0 = 朴素预报", 11), y: y(0) - 4 });
      }
      const labels = [];
      if (reference && reference.value >= lo && reference.value <= hi) {
        parts.push(h("line", { key: "ref", className: "ref", x1: S.left, x2: end.x1, y1: y(reference.value), y2: y(reference.value) },
          h("title", null, `宿主内置方法 ${reference.name}${reference.name === "expert" ? "（2026-10 研究中人工设计的专家模型）" : ""}在同一批起点上的成绩（各训练任务平均），只作对照`)));
        labels.push({ key: "ref", y: y(reference.value), text: `${REFERENCE_NAMES[reference.name] || reference.name} ${signed(reference.value, 3)}`, className: "ref-t" });
      }
      // what came before this run: the earlier runs' starting scores, rising to this run's start
      before.forEach((step, index) => {
        const column = columns[index];
        const next = index + 1 < before.length ? { x: columns[index + 1].cx, y: y(before[index + 1].before) } : { x: first.x0, y: y(first.level) };
        parts.push(h("path", { key: `b${index}`, className: "before", d: `M${column.cx},${y(step.before)} L${next.x},${next.y}` },
          h("title", null, `${day(step.started_at)} 那次运行（${step.run_id}）第 ${step.generation} 代采纳候选 ${step.name}：训练任务上的成绩 ${signed(step.before, 3)} → ${signed(step.after, 3)}`)),
        h("circle", { key: `bc${index}`, className: "before-dot", cx: column.cx, cy: y(step.before), r: 4 }),
        h("text", { key: `bt${index}`, x: column.cx, y: y(step.before) + 17, textAnchor: "middle" }, signed(step.before, 3)),
        h("text", { key: `bl${index}`, x: (column.cx + next.x) / 2 - 8, y: (y(step.before) + next.y) / 2 + 4, textAnchor: "end", className: "note" },
          `采纳 g${step.generation}${step.name}`));
      });
      // practical adoption threshold band (incumbent + min_delta) for candidate generations
      if (minDelta > 0) {
        let lastGateY = null;
        columns.forEach((column, index) => {
          if (column.kind !== "round" || column.round.generation === 0 || !isNum(column.level)) return;
          const gateVal = column.level + minDelta;
          if (gateVal < lo || gateVal > hi) return;
          const gy = y(gateVal);
          lastGateY = { y: gy, val: gateVal };
          parts.push(h("line", { key: `gb${index}`, className: "gate-band", x1: column.x0, x2: column.x1, y1: gy, y2: gy },
            h("title", null, `第 ${column.round.generation} 代实用门槛：在任 ${signed(column.level, 3)} + ${plain(minDelta, 3)} = ${signed(gateVal, 3)}`)));
        });
        if (lastGateY && zoom === "focus") {
          labels.push({ key: "gate", y: lastGateY.y, text: `门槛 ${signed(lastGateY.val, 3)}`, className: "note" });
        }
      }
      // best-candidate frontier polyline across generations (shows real improvement even when incumbent stays flat)
      const frontierPts = [];
      const gen0Col = columns.find((col) => col.kind === "round" && col.round.generation === 0 && isNum(col.level));
      if (gen0Col) frontierPts.push({ x: gen0Col.cx, y: y(gen0Col.level), label: `起点 ${signed(gen0Col.level, 3)}` });
      else if (first) frontierPts.push({ x: first.x0, y: y(first.level), label: `起点 ${signed(first.level, 3)}` });
      columns.forEach((column) => {
        if (column.kind !== "round" || column.round.generation === 0 || !(column.points || []).length) return;
        const settled = column.points.filter((pt) => !pt.relayOnly);
        const pool = settled.length ? settled : column.points;
        const valid = pool.filter((pt) => !String(pt.decision?.reason || "").startsWith("missing_tasks:") && pt.decision?.reason !== "pruned_after_replicate_0");
        const pickFrom = valid.length ? valid : pool;
        if (!pickFrom.length) return;
        const best = pickFrom.reduce((top, cur) => (cur.decision.delta > top.decision.delta ? cur : top));
        frontierPts.push({
          x: best.x,
          y: best.y,
          label: `g${column.round.generation}${best.candidate.name} ${signed(column.level + best.decision.delta, 3)} (${signed(best.decision.delta, 3)})`,
        });
      });
      if (frontierPts.length >= 2) {
        const dPath = frontierPts.map((pt, idx) => `${idx ? "L" : "M"}${pt.x.toFixed(1)},${pt.y.toFixed(1)}`).join(" ");
        parts.push(h("path", { key: "frontier", className: "frontier", d: dPath },
          h("title", null, `各代最佳候选前沿轨迹：\n${frontierPts.map((pt) => pt.label).join(" → ")}`)));
      }
      // archive-branching arcs (when a later candidate built on an un-adopted earlier candidate in archive/)
      columns.forEach((column, index) => {
        if (column.kind !== "round" || column.round.generation === 0) return;
        (column.points || []).forEach((point) => {
          if (point.relayOnly) return;
          const baseDig = point.candidate?.base?.digest;
          if (!baseDig || baseDig === column.digest) return;
          const src = posByDigest.get(baseDig);
          if (!src || src.generation >= column.round.generation) return;
          const midX = (src.x + point.x) / 2;
          const ctrlY = Math.min(src.y, point.y) - 22;
          parts.push(h("path", {
            key: `bl${index}-${point.candidate.name}`,
            className: "base-link",
            d: `M${src.x.toFixed(1)},${src.y.toFixed(1)} Q${midX.toFixed(1)},${Math.max(S.top, ctrlY).toFixed(1)} ${point.x.toFixed(1)},${point.y.toFixed(1)}`,
          }, h("title", null, `跨代分支：g${column.round.generation}${point.candidate.name} 从第 ${src.generation} 代候选 ${src.label} 接着改进`)));
        });
      });
      // the incumbent: one flat segment per generation; an adoption steps up to the next segment
      let previous = null;
      columns.forEach((column, index) => {
        if (column.kind === "before" || !isNum(column.level)) return;
        const alias = versionAlias(view, column.digest);
        const changed = !previous || previous.digest !== column.digest;
        parts.push(h("line", { key: `s${index}`, className: "trunk", "data-live": column.liveLevel ? "true" : undefined,
          x1: column.x0, x2: column.x1, y1: y(column.level), y2: y(column.level),
          onClick: column.kind === "round" ? () => onPick({ generation: column.round.generation }) : undefined },
        h("title", null, `${column.kind === "end" ? (view.status === "finished" ? "最终版本" : "现在在任的版本") : `第 ${column.round.generation} 代的在任版本`}：`
          + `${alias === "起点" ? `起点（${seedOrigin(view)}）` : alias} ${short(column.digest)}\n参考基线 ${signed(column.level, 3)}`
          + `${isNum(column.roundIncMean) && Math.abs(column.roundIncMean - column.level) >= 0.0005 ? `\n本代实测均分 ${signed(column.roundIncMean, 3)}` : ""}`
          + `${column.liveLevel ? `（进行中暂估，已完成 ${liveInfo.incTasksDone}/${liveInfo.totalTasks} 个任务）` : ""}`)));
        // contemporary incumbent marker when this round's measured incumbent drifted from the shared reference trunk
        if (column.kind === "round" && isNum(column.roundIncMean) && Math.abs(column.roundIncMean - column.level) >= 0.002
            && column.roundIncMean >= lo && column.roundIncMean <= hi) {
          const rx = column.x0 + 10;
          const ry = y(column.roundIncMean);
          parts.push(h("polygon", {
            key: `ir${index}`,
            className: "inc-round",
            points: `${rx},${ry - 4.5} ${rx + 4.5},${ry} ${rx},${ry + 4.5} ${rx - 4.5},${ry}`,
          }, h("title", null, `第 ${column.round.generation} 代在任版本本代实测均分 ${signed(column.roundIncMean, 3)}（相对参考横线 ${signed(column.level, 3)} 差 ${signed(column.roundIncMean - column.level, 3)}；候选点按同期配对差 Δ 对齐到横线）`)));
        }
        if (changed && column.kind === "round") {
          const slText = column.round.generation ? alias : `${alias} ${signed(column.level, 3)}${column.liveLevel ? "（暂估）" : ""}`;
          parts.push(h("text", { key: `sl${index}`, x: column.x0 + 4, y: y(column.level) - 7, className: "strong" }, slText));
          fixedLabels.push({ x0: column.x0 + 4, x1: column.x0 + 4 + textW(slText, 11), y: y(column.level) - 7 });
        }
        if (previous && previous.digest !== column.digest) {
          const chosen = (previous.points || []).find((point) => !point.relayOnly && point.candidate.digest === column.digest);
          if (chosen) {
            parts.push(h("path", { key: `a${index}`, className: "adopt", d: `M${chosen.x},${chosen.y} L${column.x0},${y(column.level)}` },
              h("title", null, `采纳 g${previous.round.generation}${chosen.candidate.name}：从下一代起由它做在任版本`)));
          }
        }
        previous = column;
      });
      labels.push({ key: "end", y: clampY(y(end.level)), className: "strong",
        text: `${view.status === "finished" ? "最终" : "现在"}：${end.digest === view.seed?.digest ? "仍是起点" : versionAlias(view, end.digest)} ${signed(end.level, 3)}` });
      if (frontierPts.length >= 2) {
        const lastF = frontierPts[frontierPts.length - 1];
        if (Math.abs(lastF.y - clampY(y(end.level))) >= 8) {
          labels.push({ key: "frontier", y: lastF.y, className: "ref-t", text: `前沿 ${lastF.label.split(" ").slice(0, 2).join(" ")}` });
        }
      }
      // candidates: a dot at incumbent + gain, the interval of the gain around the incumbent's line
      const clipTopY = S.top + 8;
      const clipBotY = S.height - S.bottom - 1;
      const clipMarks = [];
      const allDots = [];
      for (const column of columns) {
        if (column.kind !== "round" || !isNum(column.level)) continue;
        for (const point of column.points || []) {
          const rawTop = y(column.level + point.decision.interval[1]);
          const rawBottom = y(column.level + point.decision.interval[0]);
          if (rawTop < S.top - 1) clipMarks.push({ x: point.x, y: clipTopY });
          if (rawBottom > S.height - S.bottom + 1) clipMarks.push({ x: point.x, y: clipBotY });
          const r = point.candidate.status === "adopted" ? 6 : point.provisional ? 5.5 : point.relayOnly ? 5 : 4.5;
          allDots.push({ x: point.x, y: point.y, r });
        }
      }
      const placedLabels = [];
      columns.forEach((column, index) => {
        let prevRelayLeader = null;
        const relayByName = new Map();
        const relayByDigest = new Map();
        const jtoByCand = new Map();
        for (const ep of column.round?.episodes || []) {
          if (ep.role === "candidate" && isJudgeTimeout(ep)) {
            jtoByCand.set(ep.candidate, (jtoByCand.get(ep.candidate) || 0) + 1);
          }
        }
        (column.points || []).forEach((point) => {
          if (point.relayOnly) {
            relayByName.set(point.candidate.name, point);
            if (point.candidate.digest) relayByDigest.set(point.candidate.digest, point);
          }
        });
        (column.points || []).forEach((point, ptIdx) => {
          const { candidate, decision, side, visualSide, before: was, after: now, provisional, relayOnly, live } = point;
          const rawTop = y(column.level + decision.interval[1]);
          const rawBottom = y(column.level + decision.interval[0]);
          const top = clampY(rawTop);
          const bottom = clampY(rawBottom);
          const topClipped = rawTop < S.top - 1;
          const bottomClipped = rawBottom > S.height - S.bottom + 1;
          const name = `g${column.round.generation}${candidate.name}`;
          const missingVeto = !provisional && !relayOnly && String(decision.reason || "").startsWith("missing_tasks:");
          const projected = column.level + decision.delta;
          const { better, total: taskTotal } = tasksBetter(decision);
          const labelText = provisional
            ? `${name} ${point.relayStage ? "快筛" : point.finalGate ? "终审暂估" : "暂估"} ${signed(projected, 3)}`
            : relayOnly ? candidate.name
              : missingVeto ? `${name}（缺项）` : name;
          const showDeltaSub = !provisional && !relayOnly && !missingVeto && (column.room || 0) >= 32;
          const deltaSubText = showDeltaSub
            ? `${signed(decision.delta, 3)}${(column.room || 0) >= 42 && taskTotal > 0 ? `·${better}/${taskTotal}` : ""}`
            : "";
          if (provisional || relayOnly) {
            const explicitSrc = candidate.base?.digest ? relayByDigest.get(candidate.base.digest) : null;
            const chain = explicitSrc && (!point.relayStage || explicitSrc.relayStage < point.relayStage)
              ? explicitSrc
              : (prevRelayLeader && (!point.relayStage || point.relayStage > prevRelayLeader.relayStage) ? prevRelayLeader : null);
            const fromX = chain ? chain.x : column.x0;
            const fromY = chain ? chain.y : y(column.level);
            parts.push(h("path", { key: `ll${index}-${relayOnly ? "r-" : ""}${candidate.name}-${ptIdx}`,
              className: provisional ? "live-link" : "relay-link", "data-side": side,
              d: `M${fromX},${fromY} L${point.x},${point.y}` }));
          } else if (candidate.relay_origin) {
            const origPt = relayByName.get(candidate.relay_origin.name) || relayByDigest.get(candidate.digest);
            if (origPt) {
              parts.push(h("path", { key: `rl${index}-${candidate.name}`, className: "relay-link",
                d: `M${origPt.x},${origPt.y} L${point.x},${point.y}` },
              h("title", null, `${name} 接力晋级自阶段 ${candidate.relay_origin.stage} 的 ${candidate.relay_origin.label}`)));
            }
          }
          if (point.relayAdvanced) prevRelayLeader = point;
          const basisLabel = decision.basis === "tasks_signed_rank"
            ? "符号秩位置区间" : decision.basis === "tasks_t" ? "任务 t 区间" : "误差区间";
          const minY = topClipped ? clipTopY + 13 : S.top + 9;
          const maxBottomY = bottomClipped ? clipBotY - 13 : S.height - S.bottom - 5;
          const maxMainY = showDeltaSub ? maxBottomY - 10 : Math.min(S.height - S.bottom - 4, maxBottomY);
          const clampLbl = (v) => Math.max(minY, Math.min(maxMainY, v));
          const halfW = Math.max(
            17,
            Math.max(textW(labelText, 11), showDeltaSub ? textW(deltaSubText, 10) : 0) / 2 + 2,
          );
          const aboveTop = top - (showDeltaSub ? 15 : 6);
          const belowBot = bottom + 12;
          const aboveDot = point.y - (showDeltaSub ? 19 : 11);
          const belowDot = point.y + 16;
          const canAboveTop = !topClipped && aboveTop >= minY && Math.abs(top - y(column.level)) >= 14;
          const canBelowBot = !bottomClipped && belowBot <= maxMainY;
          const candidatesY = canAboveTop
            ? [clampLbl(aboveTop), clampLbl(canBelowBot ? belowBot : aboveDot), clampLbl(aboveDot), clampLbl(belowDot), clampLbl(belowBot)]
            : canBelowBot
              ? [clampLbl(belowBot), clampLbl(!topClipped ? aboveTop : aboveDot), clampLbl(aboveDot), clampLbl(belowDot), clampLbl(aboveTop)]
              : [clampLbl(aboveDot), clampLbl(belowDot), clampLbl(belowBot), clampLbl(aboveTop)];
          for (let step = 1; step <= 10; step += 1) {
            candidatesY.push(clampLbl(candidatesY[0] + step * 13), clampLbl(candidatesY[0] - step * 13));
          }
          const hitsClip = (cy) => {
            const subCy = showDeltaSub ? cy + 10 : null;
            const clipClearX = Math.max(28, halfW + 7);
            return clipMarks.some((cm) => Math.abs(cm.x - point.x) < clipClearX
              && (Math.abs(cm.y - cy) < 13 || (subCy !== null && Math.abs(cm.y - subCy) < 13)));
          };
          const hitsPlaced = (cy) => {
            const subCy = showDeltaSub ? cy + 10 : null;
            return placedLabels.some((p) => Math.abs(p.x - point.x) < Math.max(34, halfW + p.halfW)
              && (Math.abs(p.y - cy) < 12 || (subCy !== null && Math.abs(p.y - subCy) < 12)));
          };
          const hitsSoft = (cy) => {
            const subCy = showDeltaSub ? cy + 10 : null;
            const boxTop = cy - 9;
            const boxBot = (subCy !== null ? subCy : cy) + 2;
            const lx0 = point.x - halfW;
            const lx1 = point.x + halfW;
            if (allDots.some((d) => Math.abs(d.x - point.x) < halfW + d.r + 1.5
              && boxBot > d.y - d.r - 1 && boxTop < d.y + d.r + 1)) {
              return true;
            }
            return fixedLabels.some((f) => lx0 < f.x1 + 2 && f.x0 - 2 < lx1
              && (Math.abs(f.y - cy) < 12 || (subCy !== null && Math.abs(f.y - subCy) < 12)));
          };
          const hitsHard = (cy) => hitsClip(cy) || hitsPlaced(cy);
          const scanYs = [];
          for (let sy = minY; sy <= maxMainY; sy += 4) scanYs.push(sy);
          if (scanYs.length && scanYs[scanYs.length - 1] < maxMainY) scanYs.push(maxMainY);
          scanYs.sort((a, b) => Math.abs(a - candidatesY[0]) - Math.abs(b - candidatesY[0]));
          let mainY = candidatesY.find((cy) => !hitsHard(cy) && !hitsSoft(cy));
          if (mainY === undefined) mainY = scanYs.find((sy) => !hitsHard(sy) && !hitsSoft(sy));
          if (mainY === undefined) mainY = candidatesY.find((cy) => !hitsHard(cy));
          if (mainY === undefined) mainY = scanYs.find((sy) => !hitsHard(sy));
          if (mainY === undefined) mainY = candidatesY.find((cy) => !hitsClip(cy));
          if (mainY === undefined) mainY = scanYs.find((sy) => !hitsClip(sy)) ?? candidatesY[0];
          const subY = showDeltaSub ? Math.min(maxBottomY, mainY + 10) : null;
          placedLabels.push({ x: point.x, y: mainY, halfW });
          if (subY !== null) placedLabels.push({ x: point.x, y: subY, halfW });
          const tplInfo = !provisional && !relayOnly ? templateScoreOf(column.round, candidate.name) : null;
          const incTpl = !provisional && !relayOnly ? templateScoreOf(column.round, "incumbent") : null;
          const jtoCount = !provisional && !relayOnly ? (jtoByCand.get(candidate.name) || 0) : 0;
          const keyId = `c${index}-${relayOnly ? "r-" : ""}${candidate.name}-${ptIdx}`;
          const dotRadius = candidate.status === "adopted" ? 6 : provisional ? 5.5 : relayOnly ? 3.5 : 4.5;
          parts.push(h("g", { key: keyId, className: "cand", "data-side": visualSide,
            "data-adopted": String(candidate.status === "adopted"),
            "data-live": (provisional || missingVeto) ? "true" : undefined,
            "data-relay": relayOnly ? "true" : undefined,
            onClick: () => onPick({ generation: column.round.generation, name: candidate.name }) },
          h("title", null, provisional
            ? `${name} · ${relayOnly ? `接力阶段 ${relayStageSpan(point.relayStages, point.relayStage)} 快筛` : "进行中（暂估）"}\n暂估成绩 ${signed(now, 3)}，在任对照 ${signed(was, 3)}`
              + `\n暂估差 ${signed(decision.delta, 4)}（已配对 ${live.paired}/${live.totalTasks} 个任务，其中 ${live.better} 个更好；已完成 ${live.candScored} 个候选回合）`
              + `${candidate.summary ? `\n${candidate.summary}` : ""}`
            : relayOnly
              ? `${name} · 接力阶段 ${relayStageSpan(point.relayStages, point.relayStage)} 快筛${point.relayAdvanced ? "（本阶段胜出）" : ""}\n快筛均分 ${signed(now, 3)}，配对差 ${signed(decision.delta, 4)}（${live.better}/${live.paired} 更好）`
                + `${candidate.summary ? `\n${candidate.summary}` : ""}`
              : `${name} · ${(CAND_STATUS[candidate.status] || [candidate.status])[0]}\n本代实测成绩 ${signed(now, 3)}，本代在任 ${signed(was, 3)}`
                + `\n配对差 Δ ${signed(decision.delta, 4)}（${taskTotal} 个任务中 ${better} 个更好）`
                + `${tplInfo && isNum(tplInfo.mean) ? `\n确定性模板直评 ${signed(tplInfo.mean, 3)}${incTpl && isNum(incTpl.mean) ? `（在任模板 ${signed(incTpl.mean, 3)}）` : ""}${tplInfo.timeoutCount ? ` · 含 ${tplInfo.timeoutCount} 任务模板超时` : ""}` : ""}`
                + `${jtoCount ? `\n⚠ 含 ${jtoCount} 个隐藏期裁判评分超时回合` : ""}`
                + `\n${basisLabel} [${signed(decision.interval[0], 3)}, ${signed(decision.interval[1], 3)}]：${CREDIBLE_TEXT[side]}`
                + `${isSignedRank && decision.basis === "tasks_signed_rank" ? "（非对称正常：圆点为均值，竖线为 Hodges–Lehmann 位置区间）" : ""}`
                + `\n${reasonText(catalog, decision.reason)}${candidate.summary ? `\n${candidate.summary}` : ""}`),
          h("line", { x1: point.x, x2: point.x, y1: top, y2: bottom }),
          !topClipped ? h("line", { className: "cap", x1: point.x - 4, x2: point.x + 4, y1: top, y2: top })
            : h("text", { className: "clip-mark", x: point.x, y: clipTopY, textAnchor: "middle" }, "▲"),
          !bottomClipped ? h("line", { className: "cap", x1: point.x - 4, x2: point.x + 4, y1: bottom, y2: bottom })
            : h("text", { className: "clip-mark", x: point.x, y: clipBotY, textAnchor: "middle" }, "▼"),
          relayOnly
            ? h("rect", { x: point.x - dotRadius, y: point.y - dotRadius, width: dotRadius * 2, height: dotRadius * 2,
              transform: `rotate(45 ${point.x} ${point.y})`, style: { fill: "var(--dsw-alias-bg-base)", strokeWidth: 1.8 } })
            : h("circle", { cx: point.x, cy: point.y, r: dotRadius }),
          h("text", { x: point.x, y: mainY, textAnchor: "middle" }, labelText),
          showDeltaSub ? h("text", { className: "delta", x: point.x, y: subY, textAnchor: "middle" }, deltaSubText) : null));
        });
      });
      // the right margin: the final score, frontier and reference, kept apart
      labels.sort((a, b) => a.y - b.y);
      for (let i = 1; i < labels.length; i += 1) labels[i].y = Math.max(labels[i].y, labels[i - 1].y + 16);
      labels.forEach((label) => parts.push(h("text", { key: `m${label.key}`, x: end.x1 + 8, y: label.y + 4, className: label.className }, label.text)));
      columns.forEach((column, index) => {
        const head = column.kind === "before" ? `此前 ${day(column.step.started_at)}` : column.kind === "end" ? "结果" : `第 ${column.round.generation} 代`;
        const sub = column.kind === "before" ? `运行 ${runShort(column.step.run_id)}` : column.kind === "end" ? "" : roundOutcome(view, column.round)[0];
        parts.push(h("text", { key: `x${index}`, x: column.cx, y: S.height - S.bottom + 20, textAnchor: "middle", className: "strong" }, head));
        if (sub) {
          parts.push(h("text", { key: `xs${index}`, x: column.cx, y: S.height - S.bottom + 36, textAnchor: "middle" },
            h("title", null, sub), fit(sub, column.x1 - column.x0 - 6, 11.5)));
        }
        if (index && column.kind !== columns[index - 1].kind && columns[index - 1].kind === "before") {
          parts.push(h("line", { key: `sep${index}`, className: "sep", x1: column.x0, x2: column.x0, y1: S.top - 10, y2: S.height - S.bottom + 4 }));
        }
      });
      return h("svg", { viewBox: `0 0 ${width} ${S.height}`, role: "img", "aria-label": "各代成绩的变化",
        style: { minWidth: `${Math.round(width * 0.8)}px` } }, parts);
    }

    /** Per-task delta heatmap across generations & candidates: exposes which exact tasks improved or blocked adoption. */
    function TaskEvolutionMatrix({ view, catalog, onPick, liveInfo }) {
      const rounds = lastAttempts(view);
      const tasks = view.suite?.train || [];
      const minDelta = isNum(view.gates?.min_delta) ? view.gates.min_delta : 0.005;
      const g0 = rounds.find((r) => r.generation === 0);
      const g0ByTask = groupScoresByTask(g0 ? roundEpisodeList(g0, liveInfo) : [], (entry) => entry.role === "incumbent");
      const cols = [];
      let incTplScore = null;
      for (const item of comparisons(view)) {
        const byTask = new Map((item.decision.tasks || []).map((t) => [t.task, t]));
        const jtoTasks = new Set(
          (item.round.episodes || [])
            .filter((ep) => ep.role === "candidate" && ep.candidate === item.candidate.name && isJudgeTimeout(ep))
            .map((ep) => ep.task),
        );
        const tplInfo = templateScoreOf(item.round, item.candidate.name);
        if (incTplScore === null) {
          const it = templateScoreOf(item.round, "incumbent");
          if (it && isNum(it.mean)) incTplScore = it.mean;
        }
        cols.push({
          key: `g${item.round.generation}-${item.candidate.name}`,
          generation: item.round.generation,
          name: item.candidate.name,
          label: `g${item.round.generation}${item.candidate.name}`,
          status: item.candidate.status,
          decision: item.decision,
          visualSide: classifyCandidate(item, minDelta),
          byTask,
          jtoTasks,
          tplInfo,
          provisional: false,
        });
      }
      const hasAnyTemplateAttr = cols.some((col) => col.tplInfo && (isNum(col.tplInfo.mean) || col.tplInfo.timeoutCount > 0));
      // Include completed relay-only rounds (e.g. relay_no_viable_candidate) or live provisional candidates
      for (const round of rounds) {
        if (round.generation === 0) continue;
        const hasSettled = cols.some((c) => c.generation === round.generation);
        if (hasSettled) continue;
        const relayCols = [];
        const seenKeys = new Map();
        for (const pt of relayStagePoints(round, 0)) {
          const byTask = new Map((pt.decision.tasks || []).map((t) => [t.task, t]));
          const idx = relayCols.length;
          relayCols.push({
            key: `r${round.generation}-${pt.candidate.name}`,
            generation: round.generation,
            name: pt.candidate.name,
            digest: pt.candidate.digest || null,
            label: `g${round.generation}${pt.candidate.name}`,
            status: "relay",
            decision: pt.decision,
            visualSide: pt.side,
            byTask,
            provisional: true,
          });
          if (pt.candidate.name) seenKeys.set(pt.candidate.name, idx);
          if (pt.candidate.digest) seenKeys.set(pt.candidate.digest, idx);
        }
        const inFinalGate = Boolean(round.plan);
        const liveCols = [];
        const seenLiveKeys = new Set();
        if (!round.finished && liveInfo && liveInfo.generation === round.generation) {
          for (const item of liveInfo.candidates.values()) {
            if (!item || !item.candidate || item.candidate.carried_leader) continue;
            const cName = item.candidate.name;
            const cDigest = item.candidate.digest;
            if ((cName && seenLiveKeys.has(cName)) || (cDigest && seenLiveKeys.has(cDigest))) continue;
            const matchIdx = (cName && seenKeys.has(cName))
              ? seenKeys.get(cName)
              : ((cDigest && seenKeys.has(cDigest)) ? seenKeys.get(cDigest) : -1);
            const byTask = new Map((item.taskPoints || []).map((t) => [t.task, t]));
            const liveCol = {
              key: `live-${round.generation}-${cName}`,
              generation: round.generation,
              name: cName,
              digest: cDigest || null,
              label: `g${round.generation}${cName}`,
              status: "live",
              decision: { delta: item.delta, interval: item.interval, reason: "in_progress", tasks: item.taskPoints || [] },
              visualSide: item.side,
              byTask,
              provisional: true,
            };
            if (cName) seenLiveKeys.add(cName);
            if (cDigest) seenLiveKeys.add(cDigest);
            if (matchIdx >= 0) {
              if (inFinalGate) relayCols[matchIdx] = liveCol;
            } else {
              liveCols.push(liveCol);
            }
          }
        }
        cols.push(...relayCols, ...liveCols);
      }
      if (!tasks.length || !cols.length) {
        return hint("第 1 代候选比较开始后，这里会按训练任务展开每个候选的逐任务增减（Δ），帮助定位哪一个任务拉高或挡下了采纳。");
      }
      const shortOutcome = (col) => {
        if (col.status === "adopted") return h(Tag, { tone: "success" }, "采纳");
        if (col.status === "passed") return h(Tag, { tone: "success" }, "通过");
        if (col.status === "relay") return h(Tag, { tone: "info" }, "快筛");
        if (col.status === "live") return h(Tag, { tone: "info" }, "暂估");
        const reason = String(col.decision?.reason || "");
        if (reason === "interval_crosses_zero") return h(Tag, { tone: col.visualSide === "promising" ? "warning" : "neutral" }, "跨零");
        if (reason === "below_practical_delta") return h(Tag, { tone: "neutral" }, "低门槛");
        if (reason.startsWith("task_regression:")) return h(Tag, { tone: "danger" }, "否决");
        if (reason.startsWith("missing_tasks:")) return h(Tag, { tone: "warning" }, "缺项");
        if (reason === "pruned_after_replicate_0") return h(Tag, { tone: "neutral" }, "早剪");
        return h(Tag, { tone: "neutral" }, "未采纳");
      };
      return h(Fragment, null,
        h(Table, {
          head: [
            "训练任务",
            ...(g0ByTask.size ? [["起点基线", "num", "第 0 代起点版本在该任务上的均值"]] : []),
            ...cols.map((col) => [
              h("button", {
                type: "button",
                className: "eg-where",
                onClick: () => onPick({ generation: col.generation, name: col.name }),
                title: `点开查看 ${col.label} 的改动、回合与评审过程`,
              }, col.label),
              "num",
            ]),
          ],
        },
        tasks.map((task) => {
          const baseVals = g0ByTask.get(task) || [];
          const baseScore = baseVals.length ? mean(baseVals) : null;
          return h("tr", { key: task },
            h("td", { style: { whiteSpace: "nowrap" } }, h(TaskLabel, { catalog, id: task })),
            g0ByTask.size ? h("td", { className: "num eg-faint" }, isNum(baseScore) ? signed(baseScore, 3) : "–") : null,
            cols.map((col) => {
              const item = col.byTask.get(task);
              const d = item?.delta;
              const isBlocker = col.visualSide === "promising" && isNum(d) && d <= 0;
              const hasJto = Boolean(col.jtoTasks && col.jtoTasks.has(task));
              return h("td", {
                key: col.key,
                className: `num${isBlocker ? " eg-heat-block" : ""}`,
                style: { background: isNum(d) ? mix(d, 0.03) : undefined },
                title: item
                  ? `${col.label} · ${taskShort(catalog, task)}\n候选 ${signed(item.candidate, 4)} vs 在任 ${signed(item.incumbent, 4)}（Δ ${signed(d, 4)}）`
                    + `${item.replicates ? `\n回合数：候选 ${item.replicates[0]} / 在任 ${item.replicates[1]}` : ""}`
                    + `${item.interval ? `\n单任务区间 [${signed(item.interval[0], 3)}, ${signed(item.interval[1], 3)}]` : ""}`
                    + `${hasJto ? "\n⚠ 该任务含裁判评分超时回合（timeout 扣分）" : ""}`
                    + `${isBlocker ? "\n⚠ 拖累区间跨零的负增益任务" : ""}`
                  : `${col.label} 未在此任务上配对`,
              }, isNum(d)
                ? h("span", { className: toneClass(d, 3) }, signed(d, 3), hasJto ? " ⏱" : "", isBlocker ? " !" : "")
                : h("span", { className: "eg-faint" }, "–"));
            }));
        }),
        h("tr", { key: "sum-delta", style: { fontWeight: 600 } },
          h("td", null, "平均增益 Δ"),
          g0ByTask.size ? h("td", { className: "num eg-faint" }, "0.000") : null,
          cols.map((col) => h("td", { key: col.key, className: `num ${toneClass(col.decision?.delta, 3)}` }, signed(col.decision?.delta, 3)))),
        h("tr", { key: "sum-win" },
          h("td", { className: "eg-faint" }, "更好任务"),
          g0ByTask.size ? h("td", { className: "num eg-faint" }, "–") : null,
          cols.map((col) => {
            const { better, total } = tasksBetter(col.decision);
            return h("td", { key: col.key, className: "num" }, total ? `${better}/${total}` : "–");
          })),
        h("tr", { key: "sum-ci" },
          h("td", { className: "eg-faint" }, "区间下限"),
          g0ByTask.size ? h("td", { className: "num eg-faint" }, "–") : null,
          cols.map((col) => {
            const lo = col.decision?.interval?.[0];
            return h("td", { key: col.key, className: `num ${toneClass(lo, 3)}` }, isNum(lo) ? signed(lo, 3) : "–");
          })),
        hasAnyTemplateAttr ? h("tr", { key: "sum-tpl" },
          h("td", { className: "eg-faint" }, "模板直评"),
          g0ByTask.size ? h("td", { className: "num eg-faint" }, isNum(incTplScore) ? signed(incTplScore, 3) : "–") : null,
          cols.map((col) => {
            const tp = col.tplInfo;
            if (!tp) return h("td", { key: col.key, className: "num eg-faint" }, "–");
            const txt = isNum(tp.mean)
              ? `${signed(tp.mean, 3)}${tp.timeoutCount ? ` (⏱${tp.timeoutCount})` : ""}`
              : tp.timeoutCount ? `超时(${tp.timeoutCount})` : "–";
            return h("td", {
              key: col.key,
              className: `num ${tp.timeoutCount ? "eg-bad" : isNum(tp.mean) && isNum(incTplScore) ? toneClass(tp.mean - incTplScore, 3) : ""}`,
              title: `确定性起始模板在隐藏期直评均分：${tp.okCount}/${tp.totalCount} 任务正常${tp.timeoutCount ? `，${tp.timeoutCount} 任务超时` : ""}`,
            }, txt);
          })) : null,
        h("tr", { key: "sum-verdict" },
          h("td", { className: "eg-faint" }, "结论"),
          g0ByTask.size ? h("td", { className: "num eg-faint" }, "基线") : null,
          cols.map((col) => h("td", { key: col.key, className: "num" }, shortOutcome(col))))),
        hint("每格为候选相对同期在任版本在该任务上的配对差 Δ（绿升红降）。橙框带「!」标出高分候选被挡下时的负增益瓶颈任务，「⏱」表示该任务含裁判评分超时；点列标题可跳转查看该候选。"));
    }

    /** Episode-level scatter & progression chart across generations (and filterable to a single task). */
    function EpisodeTrajectoryChart({ view, catalog, go, liveInfo, taskFilter = "", showRelay = false, excludeJudgeTimeout = false }) {
      const rounds = lastAttempts(view);
      const minDelta = isNum(view.gates?.min_delta) ? view.gates.min_delta : 0.005;
      const back = { page: "evolution", id: view.run_id };
      const byGenCandSide = new Map();
      for (const item of comparisons(view)) {
        byGenCandSide.set(`${item.round.generation}:${item.candidate.name}`, classifyCandidate(item, minDelta));
      }
      const genCols = [];
      let skippedCount = 0;
      let jtoShownCount = 0;
      for (const round of rounds) {
        const raw = roundEpisodeList(round, liveInfo).filter((ep) => !taskFilter || ep.task === taskFilter);
        const usableAll = raw.filter((ep) => ep.usable);
        const hasFinal = usableAll.some((ep) => ep.relay_stage == null);
        const usable = (!showRelay && hasFinal && round.generation > 0)
          ? usableAll.filter((ep) => ep.relay_stage == null)
          : usableAll;
        skippedCount += raw.filter((ep) => !ep.usable && ep.status !== "running" && ep.status !== "pruned").length;
        if (!usable.length) continue;
        // Group episodes into arms: incumbent first, then relay arms, then final candidates
        const armMap = new Map();
        for (const ep of usable) {
          if (ep.judgeTimeout) jtoShownCount += 1;
          const isInc = ep.role === "incumbent";
          const isRelay = ep.relay_stage != null;
          const armKey = isInc ? "0:incumbent" : `${isRelay ? `1:r${ep.relay_stage}:` : "2:"}${ep.candidate || "cand"}`;
          const rawCand = String(ep.candidate || "候选");
          const armLabel = isInc ? "在任"
            : isRelay ? (rawCand.endsWith("_lead") ? `r${ep.relay_stage}复` : rawCand)
              : rawCand;
          const armFullLabel = isInc ? "在任" : `${isRelay ? `接力阶段 ${ep.relay_stage} · ` : "候选 "}${rawCand}`;
          if (!armMap.has(armKey)) {
            armMap.set(armKey, { key: armKey, label: armLabel, fullLabel: armFullLabel, isInc, isRelay, candidate: ep.candidate, episodes: [] });
          }
          armMap.get(armKey).episodes.push(ep);
        }
        const arms = [...armMap.values()].sort((a, b) => a.key.localeCompare(b.key)).map((arm) => {
          arm.episodes.sort((a, b) => (timeOf(a.started_at) ?? 0) - (timeOf(b.started_at) ?? 0)
            || String(a.task).localeCompare(String(b.task)) || (a.replicate ?? 0) - (b.replicate ?? 0));
          const scores = arm.episodes.map((e) => e.score);
          const cleanScores = arm.episodes.filter((e) => !e.judgeTimeout).map((e) => e.score);
          const scaleScores = excludeJudgeTimeout && cleanScores.length ? cleanScores : scores;
          return {
            ...arm,
            mean: mean(scores),
            min: Math.min(...scores),
            max: Math.max(...scores),
            scaleMin: Math.min(...scaleScores),
            scaleMax: Math.max(...scaleScores),
            hasJudgeTimeout: arm.episodes.some((e) => e.judgeTimeout),
          };
        });
        genCols.push({ round, generation: round.generation, arms, weight: Math.max(1, 0.55 + arms.length * 0.48) });
      }
      const allEps = genCols.flatMap((col) => col.arms.flatMap((arm) => arm.episodes));
      if (!allEps.length) {
        return hint(taskFilter ? `任务 ${taskShort(catalog, taskFilter)} 还没有已评分回合。` : "还没有已评分回合。");
      }
      const scaleEps = excludeJudgeTimeout ? allEps.filter((e) => !e.judgeTimeout) : allEps;
      const scaleScores = (scaleEps.length ? scaleEps : allEps).map((e) => e.score);
      const reference = bestReference(view, taskFilter || null);
      const yVals = [...scaleScores, ...(reference ? [reference.value] : [])];
      let lo = Math.min(...yVals);
      let hi = Math.max(...yVals);
      const pad = Math.max((hi - lo) * 0.12, 0.008);
      lo -= pad;
      hi += pad;
      const { ticks, digits } = niceTicks(lo, hi, 4);
      const plotH = S.height - S.top - S.bottom;
      const y = (value) => S.top + (1 - (value - lo) / (hi - lo)) * plotH;
      const clampY = (py) => Math.max(S.top, Math.min(S.height - S.bottom, py));
      const totalWeight = genCols.reduce((s, col) => s + col.weight, 0);
      const width = Math.max(S.width, S.left + S.right + Math.round(totalWeight * 108));
      const plotW = width - S.left - S.right;
      let cursor = S.left;
      for (const col of genCols) {
        col.x0 = cursor;
        col.x1 = cursor + (col.weight / totalWeight) * plotW;
        col.cx = (col.x0 + col.x1) / 2;
        cursor = col.x1;
        const armCount = Math.max(1, col.arms.length);
        const armSpan = (col.x1 - col.x0 - 20) / armCount;
        col.arms.forEach((arm, idx) => {
          arm.cx = col.x0 + 10 + (idx + 0.5) * armSpan;
          arm.span = armSpan;
        });
      }
      const parts = [];
      ticks.forEach((tick) => parts.push(
        h("line", { key: `g${tick}`, className: "grid", x1: S.left, x2: width - S.right, y1: y(tick), y2: y(tick) }),
        h("text", { key: `t${tick}`, x: S.left - 8, y: y(tick) + 4, textAnchor: "end" }, signed(tick, digits)),
      ));
      parts.push(h("text", { key: "axis", x: 4, y: 13 },
        taskFilter
          ? `单回合隐藏期成绩 · ${taskName(catalog, taskFilter)}`
          : excludeJudgeTimeout ? "单回合隐藏期成绩（纵轴排除裁判超时）" : "单回合隐藏期成绩（按代与版本展开）"));
      if (lo < 0 && hi > 0) {
        parts.push(
          h("line", { key: "zero", className: "zero", x1: S.left, x2: width - S.right, y1: y(0), y2: y(0) }),
          h("text", { key: "zero-t", x: S.left + 4, y: y(0) - 4 }, "0 = 朴素预报"),
        );
      }
      const marginLabels = [];
      if (reference && reference.value >= lo && reference.value <= hi) {
        parts.push(h("line", { key: "ref", className: "ref", x1: S.left, x2: width - S.right, y1: y(reference.value), y2: y(reference.value) }));
        marginLabels.push({ key: "ref-t", y: y(reference.value), cls: "ref-t",
          text: `${REFERENCE_NAMES[reference.name] || reference.name} ${signed(reference.value, 3)}` });
      }
      // Generation separators + labels
      genCols.forEach((col, idx) => {
        if (idx > 0) {
          parts.push(h("line", { key: `sep${idx}`, className: "sep", x1: col.x0, x2: col.x0, y1: S.top, y2: S.height - S.bottom }));
        }
        parts.push(h("text", { key: `x${idx}`, x: col.cx, y: S.height - S.bottom + 20, textAnchor: "middle", className: "strong" },
          `第 ${col.generation} 代`));
        const epTotal = col.arms.reduce((s, a) => s + a.episodes.length, 0);
        parts.push(h("text", { key: `xs${idx}`, x: col.cx, y: S.height - S.bottom + 36, textAnchor: "middle" }, `${epTotal} 回合`));
      });
      // Trend lines across generations: incumbent mean & best candidate mean
      const incTrend = [];
      const bestCandTrend = [];
      genCols.forEach((col) => {
        const incArm = col.arms.find((a) => a.isInc);
        if (incArm && isNum(incArm.mean)) incTrend.push({ x: incArm.cx, y: clampY(y(incArm.mean)), gen: col.generation, val: incArm.mean });
        const candArms = col.arms.filter((a) => !a.isInc && !a.isRelay);
        const pool = candArms.length ? candArms : col.arms.filter((a) => !a.isInc);
        if (pool.length) {
          const best = pool.reduce((a, b) => (b.mean > a.mean ? b : a));
          bestCandTrend.push({ x: best.cx, y: clampY(y(best.mean)), gen: col.generation, label: best.label, val: best.mean });
        } else if (incArm && col.generation === 0 && isNum(incArm.mean)) {
          bestCandTrend.push({ x: incArm.cx, y: clampY(y(incArm.mean)), gen: 0, label: "起点", val: incArm.mean });
        }
      });
      if (incTrend.length >= 2) {
        parts.push(h("path", { key: "ep-inc-line", className: "ep-inc-line",
          d: incTrend.map((p, i) => `${i ? "L" : "M"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ") },
        h("title", null, `在任回合均值轨迹：${incTrend.map((p) => `第${p.gen}代 ${signed(p.val, 3)}`).join(" → ")}`)));
      }
      if (bestCandTrend.length >= 2) {
        parts.push(h("path", { key: "ep-best-line", className: "ep-best-line",
          d: bestCandTrend.map((p, i) => `${i ? "L" : "M"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ") },
        h("title", null, `每代最佳候选回合均值：${bestCandTrend.map((p) => `第${p.gen}代(${p.label}) ${signed(p.val, 3)}`).join(" → ")}`)));
      }
      // Plot arms & individual episodes
      genCols.forEach((col, gIdx) => {
        const adoptedName = col.round.adopted;
        const placedArmLabels = [];
        col.arms.forEach((arm, aIdx) => {
          const isAdopted = Boolean(!arm.isInc && !arm.isRelay && adoptedName && arm.candidate === adoptedName);
          const candSide = !arm.isInc && !arm.isRelay ? byGenCandSide.get(`${col.generation}:${arm.candidate}`) : null;
          const color = arm.isInc ? "var(--dsw-alias-label-primary)"
            : (isAdopted || candSide === "above") ? "var(--dsw-alias-state-success-primary)"
              : candSide === "promising" ? "var(--dsw-alias-state-warn-primary)"
                : (candSide === "below" || arm.hasJudgeTimeout) ? "var(--dsw-alias-state-error-primary)"
                  : arm.isRelay ? "var(--dsw-alias-label-tertiary)"
                    : "var(--dsw-alias-state-business-primary)";
          if (arm.episodes.length >= 2) {
            parts.push(h("line", { key: `st${gIdx}-${aIdx}`, className: "ep-stem",
              x1: arm.cx, x2: arm.cx, y1: clampY(y(arm.scaleMax)), y2: clampY(y(arm.scaleMin)) }));
          }
          // Arm mean tick
          parts.push(h("line", { key: `mn${gIdx}-${aIdx}`, className: "ep-mean",
            x1: arm.cx - 8, x2: arm.cx + 8, y1: clampY(y(arm.mean)), y2: clampY(y(arm.mean)), style: { stroke: color } },
          h("title", null, `第 ${col.generation} 代 ${arm.fullLabel}：${arm.episodes.length} 个回合，均值 ${signed(arm.mean, 4)}（范围 ${signed(arm.min, 3)} ~ ${signed(arm.max, 3)}）`
            + `${arm.hasJudgeTimeout ? "\n⚠ 含隐藏期裁判评分超时回合" : ""}`)));
          // Arm micro-label at top of stem (staggered if adjacent labels would collide)
          let lblY = Math.max(S.top + 9, clampY(y(arm.scaleMax)) - 7);
          for (let step = 0; step < 3; step += 1) {
            if (!placedArmLabels.some((p) => Math.abs(p.x - arm.cx) < 38 && Math.abs(p.y - lblY) < 12)) break;
            lblY = Math.min(S.height - S.bottom - 4, lblY + 12);
          }
          placedArmLabels.push({ x: arm.cx, y: lblY });
          parts.push(h("text", { key: `al${gIdx}-${aIdx}`, x: arm.cx, y: lblY,
            textAnchor: "middle", style: { fontSize: "10px", fill: color } },
          h("title", null, arm.fullLabel), arm.label));
          // Individual episode points (jittered deterministically in order)
          const jitterW = Math.min(18, Math.max(4, arm.span * 0.48));
          arm.episodes.forEach((ep, eIdx) => {
            const frac = arm.episodes.length === 1 ? 0 : (eIdx / (arm.episodes.length - 1)) - 0.5;
            const px = arm.cx + frac * jitterW;
            const rawPy = y(ep.score);
            const py = clampY(rawPy);
            const clipped = rawPy > S.height - S.bottom + 1 || rawPy < S.top - 1;
            const isTmpl = ep.sourceKind === "template";
            const isAgentTimeout = ep.status === "timeout";
            const isJto = ep.judgeTimeout;
            const clickable = Boolean(ep.episode && !ep.fast_track);
            const sourceText = ep.fast_track ? "快速通道模板直评" : ep.sourceKind === "template" ? "按起始模板评分"
              : ep.sourceKind === "own" ? "按智能体自写程序评分" : "评分程序来源未记";
            const dotColor = isJto ? "var(--dsw-alias-state-error-primary)" : color;
            const tip = `${ep.episode || "模板直评"} · 第 ${col.generation} 代 ${arm.fullLabel}\n任务：${taskShort(catalog, ep.task)}（重复 #${(ep.replicate ?? 0) + 1}）`
              + `\n隐藏期成绩 ${signed(ep.score, 4)}${isNum(ep.best_local) ? ` · 本地最好 ${signed(ep.best_local, 4)}` : ""}`
              + `${isJto ? `\n⚠ 裁判评分超时 (${ep.score_status}${ep.score_rejudged ? " · 复判确认" : ""})` : ""}`
              + `\n${sourceText} · ${(EP_STATUS[ep.status] || [ep.status])[0]}${isNum(ep.seconds) ? ` · ${duration(ep.seconds)}` : ""}${ep.tokens ? ` · ${tokens(ep.tokens)} token` : ""}`
              + `${clickable ? "\n点击打开该回合详情" : ""}`;
            if (clipped && excludeJudgeTimeout) {
              parts.push(h("text", {
                key: `ep${gIdx}-${aIdx}-${ep.episode || eIdx}`,
                className: "ep-dot clip-mark",
                x: px, y: rawPy > S.height - S.bottom ? S.height - S.bottom - 1 : S.top + 8,
                textAnchor: "middle",
                style: { fill: "var(--dsw-alias-state-error-primary)" },
                onClick: clickable ? () => go({ page: "episode", id: ep.episode, back }) : undefined,
              }, h("title", null, tip), rawPy > S.height - S.bottom ? "▼" : "▲"));
              return;
            }
            const common = {
              key: `ep${gIdx}-${aIdx}-${ep.episode || eIdx}`,
              className: "ep-dot",
              onClick: clickable ? () => go({ page: "episode", id: ep.episode, back }) : undefined,
              style: {
                fill: isTmpl ? "var(--dsw-alias-bg-base)" : dotColor,
                stroke: dotColor,
                strokeWidth: (isAgentTimeout || isJto) ? 2.0 : 1.4,
                strokeDasharray: (isAgentTimeout || isJto) ? "2 1.5" : undefined,
                opacity: isJto ? 0.95 : isTmpl ? 0.9 : 0.78,
              },
            };
            parts.push(isTmpl
              ? h("rect", { ...common, x: px - 3.3, y: py - 3.3, width: 6.6, height: 6.6, rx: 1 }, h("title", null, tip))
              : h("circle", { ...common, cx: px, cy: py, r: 3.6 }, h("title", null, tip)));
          });
        });
      });
      const lastInc = incTrend[incTrend.length - 1];
      const lastBest = bestCandTrend[bestCandTrend.length - 1];
      if (lastInc) marginLabels.push({ key: "mi", y: lastInc.y, cls: "strong", text: `在任均值 ${signed(lastInc.val, 3)}` });
      if (lastBest && lastBest.gen > 0) marginLabels.push({ key: "mb", y: lastBest.y, cls: "ref-t", text: `最佳候选 ${signed(lastBest.val, 3)}` });
      marginLabels.sort((a, b) => a.y - b.y);
      for (let i = 1; i < marginLabels.length; i += 1) marginLabels[i].y = Math.max(marginLabels[i].y, marginLabels[i - 1].y + 16);
      marginLabels.forEach((lbl) => parts.push(h("text", { key: lbl.key, x: width - S.right + 8, y: lbl.y + 4, className: lbl.cls }, lbl.text)));

      return h(Fragment, null,
        h("div", { className: "eg-chart" }, h("svg", {
          viewBox: `0 0 ${width} ${S.height}`, role: "img", "aria-label": "各代单回合隐藏期成绩分布",
          style: { minWidth: `${Math.round(width * 0.8)}px` },
        }, parts)),
        h("div", { className: "eg-legend eg-chart" },
          h("span", null, "● 实心圆：智能体自写程序（或旧版未记）"),
          h("span", null, "□ 空心方：按起始模板评分 / 模板直评"),
          h("span", null, "虚线边：到时结束 / 裁判超时回合（红框）"),
          h("span", null, "粗横杠：该版本本代均值；点击任意点打开回合详情"),
          jtoShownCount ? h("span", { className: "eg-bad" }, `含 ${jtoShownCount} 个裁判评分超时回合`) : null,
          skippedCount ? h("span", { className: "eg-warn" }, `另有 ${skippedCount} 个故障/无效回合未计入`) : null));
    }

    function LiveIntraGenPanel({ view, catalog, go, liveInfo }) {
      if (!liveInfo) return null;
      const relayStages = liveInfo.round?.relay_stages || [];
      if (!liveInfo.scored.length && !relayStages.length) {
        return h("div", { className: "eg-live-scores" },
          h("div", { className: "eg-live-row" },
            h(Tag, { tone: "info" }, `第 ${liveInfo.generation} 代 · 正在准备`),
            h("span", null, phaseOf(view, catalog)),
            liveInfo.generation === 1 ? h("span", { className: "eg-faint" },
              "（第 0 代仅测定起点基线不改版本；本代候选回合完结后，圆点与实时曲线会立即显示在上方图中）") : null));
      }
      const candList = [...liveInfo.candidates.values()];
      return h("div", { className: "eg-live-scores" },
        relayStages.length ? h("div", { style: { marginBottom: liveInfo.scored.length ? "10px" : 0 } },
          h("div", { className: "eg-label", style: { marginTop: 0 } },
            `第 ${liveInfo.generation} 代内接力阶段进展（共 ${Math.max(relayCount(view.config, catalog), relayStages.length)} 段）`),
          h("div", { className: "eg-cell-chips", style: { marginTop: "6px" } },
            relayStages.map((st) => {
              const lead = st.leader;
              const openStage = st.evolver?.trajectory?.dir ? () => go({
                page: "evolver",
                id: `${view.run_id}|${liveInfo.generation}|${st.stage}`,
                back: { page: "evolution", id: view.run_id, focus: { generation: liveInfo.generation } },
              }) : null;
              return h(openStage ? "button" : "span", {
                key: st.stage, type: openStage ? "button" : undefined, className: "eg-chip",
                onClick: openStage || undefined,
                title: openStage ? `点开查看第 ${liveInfo.generation} 代接力阶段 ${st.stage} 评审会话` : undefined,
              }, `阶段 ${st.stage}：`,
              st.finished
                ? (lead?.advanced
                  ? h("b", { className: lead.stepping_stone ? undefined : "eg-good" },
                    `${lead.stepping_stone ? "踏脚石 " : ""}${lead.label} ${signed(lead.mean_delta, 3)} (${lead.better}/${lead.paired})`)
                  : h("span", { className: "eg-faint" }, "保留原起点"))
                : h("span", { className: "eg-faint" }, st.plan_id ? "小批快筛中…" : "评审中…"));
            }))) : null,
        liveInfo.scored.length ? h(Fragment, null,
          h("div", { className: "eg-label", style: { marginTop: 0 } },
            `第 ${liveInfo.generation} 代内实时变化（已完结 ${liveInfo.scored.length} 个回合，随进度自动更新）`),
          candList.length ? candList.map((item) => h("div", { key: item.candidate.name, style: { marginTop: "6px" } },
            h("div", { className: "eg-live-row" },
              h(Tag, { tone: item.side === "above" ? "success" : item.side === "below" ? "danger" : "info" }, `候选 ${item.candidate.name} · 暂估`),
              h("span", null, "均值 ", h("b", { className: toneClass(item.after, 3) }, signed(item.after, 3)),
                isNum(item.before) ? `（在任 ${signed(item.before, 3)}）` : ""),
              isNum(item.delta) ? h("span", null, "配对差 ", h("b", { className: toneClass(item.delta, 3) }, signed(item.delta, 4)),
                `（${item.paired}/${item.totalTasks} 任务中 ${item.better} 个更好）`) : null),
            h("div", { className: "eg-cell-chips", style: { marginTop: "6px" } },
              item.taskPoints.map((tp) => h("span", {
                key: tp.task, className: "eg-chip",
                style: { background: isNum(tp.delta) ? mix(tp.delta, 0.03) : undefined },
                title: `${taskShort(catalog, tp.task)}：候选 ${signed(tp.candidate, 4)}`
                  + `${isNum(tp.incumbent) ? ` vs 在任 ${signed(tp.incumbent, 4)}（差 ${signed(tp.delta, 4)}${tp.fromPrior ? "，在任暂用上一代基线" : ""}）` : ""}`,
              }, `${taskName(catalog, tp.task)} ${signed(tp.candidate, 3)}`,
              isNum(tp.delta) ? h("span", { className: toneClass(tp.delta, 3) }, ` (${signed(tp.delta, 3)})`) : null)))))
            : h("div", { className: "eg-live-row" },
              h(Tag, { tone: "info" }, `第 ${liveInfo.generation} 代${relayStages.length ? "接力" : "基线"} · 暂估`),
              h("span", null, isNum(liveInfo.provisionalIncumbent)
                ? `已完成 ${liveInfo.incTasksDone}/${liveInfo.totalTasks} 个任务，暂估均分 ` : `已完结 ${liveInfo.scored.length} 个回合`,
              isNum(liveInfo.provisionalIncumbent)
                ? h("b", { className: toneClass(liveInfo.provisionalIncumbent, 3) }, signed(liveInfo.provisionalIncumbent, 3)) : null))) : null);
    }

    function ScoreCard({ view, catalog, onPick, go, liveInfo }) {
      const [tab, setTab] = useState("generations");
      const [zoom, setZoom] = useState("full");
      const [showRelay, setShowRelay] = useState(false);
      const [epShowRelay, setEpShowRelay] = useState(false);
      const [epHideJto, setEpHideJto] = useState(false);
      const [taskFilter, setTaskFilter] = useState("");
      const analytics = useMemo(() => evolutionAnalytics(view, catalog, liveInfo), [view, catalog, liveInfo]);
      const level = versionLevels(view);
      const hasSettled = analytics.rounds.some((round) => isNum(level(round.incumbent)));
      const hasLive = Boolean(liveInfo);
      if (!hasSettled && !hasLive) return null; // nothing scored yet
      const icon = (body) => h("svg", { width: 28, height: 14, "aria-hidden": "true" }, body);
      const ep = analytics.episodeStats;
      const adoptionsCount = (view.adoptions || []).length;
      const bestFrontier = analytics.overallBest;
      const lastFrontier = analytics.frontier[analytics.frontier.length - 1];
      const liveCandidate = !bestFrontier ? analytics.overallLiveBest : null;
      const bestLive = liveCandidate && (liveCandidate.finalGate || !analytics.overallRelayBest) ? liveCandidate : null;
      const bestRelay = !bestFrontier && !bestLive ? analytics.overallRelayBest : null;
      const lastRelay = !bestFrontier && !bestLive ? analytics.relayFrontier[analytics.relayFrontier.length - 1] : null;
      const shownFrontier = bestFrontier || bestLive || bestRelay;
      const relayStageText = bestRelay
        ? (Array.isArray(bestRelay.relayStages) && bestRelay.relayStages.length >= 2
          && bestRelay.relayStages[0] !== bestRelay.relayStages[bestRelay.relayStages.length - 1]
          ? `${bestRelay.relayStages[0]}–${bestRelay.relayStages[bestRelay.relayStages.length - 1]}`
          : String(bestRelay.relayStage))
        : "";
      const tmplRatio = ep.knownSourceCount > 0 ? Math.round((ep.templateCount / ep.knownSourceCount) * 100) : null;
      const ownRatio = ep.knownSourceCount > 0 ? Math.round((ep.ownCount / ep.knownSourceCount) * 100) : null;
      const seedSeriesText = !adoptionsCount && analytics.seedSeries.length >= 2
        ? `尚未换版本（各代实测 ${analytics.seedSeries.map((s) => signed(s.mean, 3)).join(" → ")}）`
        : adoptionsCount ? `已采纳 ${adoptionsCount} 次` : "尚未换版本（保留起点）";
      const tplProgressText = analytics.bestTemplate && isNum(analytics.bestTemplate.mean)
        && (!isNum(analytics.seedTemplate) || analytics.bestTemplate.mean - analytics.seedTemplate >= 0.005)
        ? ` · 模板直评 ${isNum(analytics.seedTemplate) ? `${signed(analytics.seedTemplate, 3)} → ` : ""}${analytics.bestTemplate.label} ${signed(analytics.bestTemplate.mean, 3)}`
        : "";
      const srHint = analytics.isSignedRank && analytics.srCritical !== null && analytics.srCritical >= 0
        ? `竖线是各任务增益的符号秩位置区间（当前每代 ${analytics.effectiveK} 个候选，${analytics.srCritical === 0 ? `须 ${analytics.tasks.length}/${analytics.tasks.length} 任务全为正，竖线即最差～最好任务范围` : `允许负增益名次和 ≤ ${analytics.srCritical}`}）`
        : "竖线是候选与在任之差的置信区间";
      const tabs = [["generations", "按代进展"], ["tasks", "逐任务热图"], ["episodes", "回合轨迹"]];
      return h(Card, {
        title: "成绩怎样变化",
        hint: `黑横线是在任版本成绩，蓝虚线连起各代最佳候选前沿（即使未采纳也能看到探索进展）；${srHint}。切换右侧视图可看逐任务瓶颈与单回合轨迹。`,
        actions: h("span", { className: "eg-switch", role: "tablist", "aria-label": "成绩视图切换" },
          tabs.map(([id, label]) => h("button", {
            key: id, type: "button", role: "tab", "aria-pressed": String(tab === id),
            onClick: () => setTab(id),
          }, label))),
      },
      h("div", { className: "eg-kpi-strip" },
        h("div", { className: "eg-kpi" },
          h("div", { className: "eg-kpi-label" }, "在任版本轨迹"),
          h("div", { className: "eg-kpi-val" }, `${signed(analytics.seedLevel, 3)} → ${signed(analytics.currentLevel, 3)}`),
          h("div", { className: "eg-kpi-sub" }, seedSeriesText)),
        h("div", { className: "eg-kpi" },
          h("div", { className: "eg-kpi-label" }, "最佳候选前沿"),
          h("div", { className: `eg-kpi-val ${shownFrontier ? toneClass(shownFrontier.delta, 3) : ""}` },
            shownFrontier
              ? `${shownFrontier.label} ${signed(shownFrontier.after, 3)} (${signed(shownFrontier.delta, 3)})`
              : "暂无比较"),
          h("div", { className: "eg-kpi-sub" }, bestFrontier
            ? `${bestFrontier.better}/${bestFrontier.total} 任务更好${lastFrontier && lastFrontier.label !== bestFrontier.label ? ` · 最新代最佳 ${lastFrontier.label} (${signed(lastFrontier.delta, 3)})` : ""}${tplProgressText}`
            : bestLive
              ? `${bestLive.finalGate ? "全量终审" : "本代"}暂估${bestLive.delta > 0 ? "领先" : "最高"}${bestLive.paired > 0 ? ` · ${bestLive.better}/${bestLive.paired} 任务更好` : ""}（进行中${bestLive.totalTasks > 0 ? ` ${bestLive.paired}/${bestLive.totalTasks}` : ""}）`
              : bestRelay
                ? `接力阶段 ${relayStageText} ${bestRelay.delta > 0 ? "快筛暂领先" : "快筛最高"} · ${bestRelay.better}/${bestRelay.total} 任务更好${lastRelay && lastRelay.label !== bestRelay.label ? ` · 最新代 ${lastRelay.label} (${signed(lastRelay.delta, 3)})` : ""}${bestRelay.finished ? "（未进全量终审）" : "（待全量终审）"}`
                : "完成第 1 代比较后显示")),
        h("div", { className: "eg-kpi" },
          h("div", { className: "eg-kpi-label" }, "有效回合与来源"),
          h("div", { className: "eg-kpi-val" }, `${ep.usableCount} / ${ep.total} 回合`),
          h("div", { className: "eg-kpi-sub" }, [
            tmplRatio !== null ? `模板 ${tmplRatio}% · 自写 ${ownRatio}%` : ep.fastCount ? `含 ${ep.fastCount} 次模板直评` : null,
            ep.judgeTimeoutCount ? `裁判超时 ${ep.judgeTimeoutCount}` : null,
            ep.timeoutCount ? `回合到时 ${ep.timeoutCount}` : null,
            ep.failCount ? `故障 ${ep.failCount}` : null,
          ].filter(Boolean).join(" · ") || "全部正常完成")),
        h("div", { className: "eg-kpi" },
          h("div", { className: "eg-kpi-label" }, "同任务重复离散度"),
          h("div", { className: `eg-kpi-val ${isNum(ep.meanSpread) && ep.meanSpread >= Math.max(0.015, analytics.minDelta * 3) ? "eg-warn" : ""}` },
            isNum(ep.meanSpread) ? `±${plain(ep.meanSpread, 3)}` : ep.fastCount && !ep.agentCount ? "确定性 0.000" : "–"),
          h("div", { className: "eg-kpi-sub" }, isNum(ep.meanSpread)
            ? `${ep.replicatePairs} 组重复 · 最大极差 ${plain(ep.maxSpread, 3)}（门槛 ${plain(analytics.minDelta, 3)}）`
            : "每任务 ≥ 2 次重复时统计"))),
      tab === "generations" ? h(Fragment, null,
        h("div", { className: "eg-chart-controls" },
          h("span", { className: "eg-switch" }, [
            ["full", "纵轴：含完整区间"],
            ["focus", "纵轴：聚焦均值（防极端误差棒压缩）"],
          ].map(([mode, text]) => h("button", {
            key: mode, type: "button", "aria-pressed": String(zoom === mode), onClick: () => setZoom(mode),
          }, text))),
          analytics.hasCompletedRelay ? h("span", { className: "eg-switch" }, [
            [false, "仅终审候选"],
            [true, "含代内接力阶段"],
          ].map(([flag, text]) => h("button", {
            key: String(flag), type: "button", "aria-pressed": String(showRelay === flag), onClick: () => setShowRelay(flag),
          }, text))) : null),
        h("div", { className: "eg-chart" }, h(ScoreChart, { view, catalog, onPick, liveInfo, zoom, showRelay })),
        h("div", { className: "eg-legend eg-chart" },
          h("span", null, icon(h("line", { className: "trunk", x1: 1, x2: 27, y1: 7, y2: 7 })), "在任版本参考线"),
          h("span", null, icon(h("line", { className: "frontier", x1: 1, x2: 27, y1: 11, y2: 3 })), "各代最佳候选前沿"),
          h("span", null, icon(h("g", { className: "cand", "data-side": "above" }, h("line", { x1: 14, x2: 14, y1: 1, y2: 13 }), h("circle", { cx: 14, cy: 7, r: 4 }))),
            "区间整段在横线上方（可信更好）"),
          h("span", null, icon(h("g", { className: "cand", "data-side": "promising" }, h("line", { x1: 14, x2: 14, y1: 1, y2: 13 }), h("circle", { cx: 14, cy: 7, r: 4 }))),
            "均分超门槛且过半任务更好，但区间跨零"),
          h("span", null, icon(h("g", { className: "cand", "data-side": "noise" }, h("line", { x1: 14, x2: 14, y1: 1, y2: 13 }), h("circle", { cx: 14, cy: 7, r: 4 }))),
            "在误差内 / 未超门槛"),
          h("span", null, icon(h("g", { className: "cand", "data-side": "below" }, h("line", { x1: 14, x2: 14, y1: 1, y2: 13 }), h("circle", { cx: 14, cy: 7, r: 4 }))),
            "整段在下方（可信更差）"),
          h("span", null, icon(h("line", { className: "adopt", x1: 1, x2: 27, y1: 12, y2: 2 })), "采纳"),
          h("span", null, icon(h("line", { className: "gate-band", x1: 1, x2: 27, y1: 7, y2: 7 })), `实用门槛 +${plain(analytics.minDelta, 3)}`),
          hasLive ? h("span", null, icon(h("line", { className: "live-link", x1: 1, x2: 27, y1: 12, y2: 2 })), "当前代进行中（暂估）") : null,
          (view.ancestry || []).length ? h("span", null, icon(h("line", { className: "before", x1: 1, x2: 27, y1: 12, y2: 2 })), "此前的运行") : null,
          h("span", null, icon(h("line", { className: "ref", x1: 1, x2: 27, y1: 7, y2: 7 })), "对照：宿主内置方法")))
        : tab === "tasks" ? h(TaskEvolutionMatrix, { view, catalog, onPick, liveInfo })
          : h(Fragment, null,
            h("div", { className: "eg-chart-controls" },
              h("label", { style: { display: "inline-flex", alignItems: "center", gap: "8px", fontSize: "12.5px" } },
                h("span", { className: "eg-faint" }, "筛选任务"),
                h("select", { className: "eg-input", style: { width: "auto", padding: "4px 10px" },
                  value: taskFilter, onChange: (event) => setTaskFilter(event.target.value) },
                h("option", { value: "" }, `全部 ${analytics.tasks.length} 个训练任务`),
                analytics.tasks.map((task) => h("option", { key: task, value: task }, taskShort(catalog, task))))),
              analytics.hasCompletedRelay && analytics.hasFinalEpisodes ? h("span", { className: "eg-switch" }, [
                [false, "仅终审回合"],
                [true, "含代内接力"],
              ].map(([flag, text]) => h("button", {
                key: String(flag), type: "button", "aria-pressed": String(epShowRelay === flag), onClick: () => setEpShowRelay(flag),
              }, text))) : null,
              ep.judgeTimeoutCount > 0 ? h("span", { className: "eg-switch" }, [
                [false, "纵轴：含全部回合"],
                [true, "纵轴：排除裁判超时"],
              ].map(([flag, text]) => h("button", {
                key: String(flag), type: "button", "aria-pressed": String(epHideJto === flag), onClick: () => setEpHideJto(flag),
              }, text))) : null),
            h(EpisodeTrajectoryChart, { view, catalog, go, liveInfo, taskFilter, showRelay: epShowRelay, excludeJudgeTimeout: epHideJto })),
      analytics.diagnostics.length ? h("div", { className: "eg-diag" },
        analytics.diagnostics.map((item) => h(Alert, { key: item.kind, tone: item.tone },
          h("b", null, `${item.title}：`), item.detail))) : null,
      h(LiveIntraGenPanel, { view, catalog, go, liveInfo }));
    }

    function HarnessCard({ view }) {
      const [open, setOpen] = useState(false);
      const [tab, setTab] = useState("diff");
      const changed = view.incumbent && view.incumbent !== view.seed?.digest;
      const { data: harness, error } = useResource(open ? Api.harness(view.incumbent) : null);
      const { data: diff } = useResource(open && changed ? Api.harnessDiff(view.seed.digest, view.incumbent) : null);
      const tabs = [["diff", "与起点的差异"], ["instructions", "指令"], ["lessons", "经验"], ["agent", "DSH 设置"], ["files", "文件"]];
      const texts = harness?.texts || {};
      let body = null;
      if (error) body = h(Alert, { tone: "warning" }, `读不到这个版本：${error.message}`);
      else if (!harness) body = hint("正在读取…");
      else if (tab === "diff") body = !changed ? hint("在任版本就是起点版本。") : !diff ? hint("正在读取…")
        : diff.length ? diff.map((item) => h(Diff, { key: item.path, patch: item.patch || `${item.status} ${item.path}` })) : hint("没有差异。");
      else if (tab === "instructions") body = h(Markdown, { text: texts["instructions.md"] || "（没有 instructions.md）" });
      else if (tab === "lessons") body = h(Markdown, { text: texts["memory/lessons.md"] || "（还没有经验记录）" });
      else if (tab === "agent") body = h("pre", { className: "eg-pre" }, texts["harness.toml"] || JSON.stringify(harness.agent || {}, null, 2));
      else body = h("div", { className: "eg-chips" }, (harness.files || []).map((file) => h("span", { key: file, className: "eg-chip eg-mono" }, file)));
      return h(Card, { title: "在任 Harness", hint: `${versionAlias(view, view.incumbent)} ${short(view.incumbent)}：智能体的指令、技能、代码库模板、经验和 DSH 设置。`,
        actions: h(Button, { onClick: () => setOpen(!open) }, open ? "收起" : "查看内容") },
      open ? h(Fragment, null,
        h("div", { className: "eg-tabs", style: { margin: "0 0 10px" } }, tabs.map(([id, label]) => h("button", {
          key: id, className: "eg-tab", "aria-current": tab === id ? "page" : undefined, onClick: () => setTab(id) }, label))),
        body) : null);
    }

    const DEFAULT_MIN_STAGE_MINUTES = 20;

    function minStageMinutes(catalog) {
      const val = Number(catalog?.min_stage_minutes);
      return Number.isFinite(val) && val > 0 ? val : DEFAULT_MIN_STAGE_MINUTES;
    }

    /** Relay stages a generation runs (ecogym.evolution.relay.effective_relay_stages): each needs minStageMinutes (default 20). */
    function relayCount(config, minStageOrWanted, minStageOverride) {
      if (config && typeof config === "object") {
        const stageMin = typeof minStageOrWanted === "object"
          ? minStageMinutes(minStageOrWanted)
          : (Number.isFinite(Number(minStageOrWanted)) && Number(minStageOrWanted) > 0
            ? Number(minStageOrWanted)
            : DEFAULT_MIN_STAGE_MINUTES);
        const wanted = Math.max(1, Number(config.relay_stages) || 1);
        return Math.max(1, Math.min(wanted, Math.floor((Number(config.evolver_minutes) || 0) / stageMin)));
      }
      const evolverMinutes = Number(config) || 0;
      const wanted = Math.max(1, Number(minStageOrWanted) || 1);
      const stageMin = Number.isFinite(Number(minStageOverride)) && Number(minStageOverride) > 0
        ? Number(minStageOverride)
        : DEFAULT_MIN_STAGE_MINUTES;
      return Math.max(1, Math.min(wanted, Math.floor(evolverMinutes / stageMin)));
    }

    /** Dual-mode model-tool defaults, status tags, and fallback catalog when catalog.model_tools is absent. */
    const MODEL_TOOL_DEFAULTS = {
      model_tools_enabled: false,
      model_acquire_enabled: true,
      model_pretrained_enabled: false,
      model_training_enabled: true,
      enabled_models: [],
      model_device: "auto",
      model_train_seconds: 300,
      model_max_trains_per_gen: 4,
    };
    const MODEL_TOOL_STATUS = {
      ready: ["就绪", "success"],
      uncached: ["未缓存", "info"],
      missing_dep: ["缺依赖", "warning"],
      gated: ["需令牌", "warning"],
      cuda_only: ["仅 CUDA", "danger"],
      unsupported: ["暂不支持", "neutral"],
      unknown: ["未知", "neutral"],
      error: ["异常", "danger"],
      timeout: ["超时", "warning"],
    };
    const FALLBACK_MODEL_TOOL_GROUPS = [
      {
        id: "tsfm",
        label: "开源时序基座 (TSFM)",
        category: "pretrained",
        models: [
          { id: "chronos3_cov", name: "Chronos-3 (协变量)", category: "pretrained", group: "tsfm", status: "missing_dep", description: "支持严格因果协变量的零样本时序基座模型。" },
          { id: "chronos3_univar", name: "Chronos-3 (单变量)", category: "pretrained", group: "tsfm", status: "missing_dep", description: "零样本单变量 Chronos-3 时序基座模型。" },
          { id: "chronos2_cov", name: "Chronos-2 (协变量)", category: "pretrained", group: "tsfm", status: "missing_dep", description: "支持协变量与原生 NaN 的零样本 Chronos-2 基座。" },
          { id: "chronos2_univar", name: "Chronos-2 (单变量)", category: "pretrained", group: "tsfm", status: "missing_dep", description: "零样本单变量 Chronos-2 时序基座模型。" },
          { id: "timesfm25", name: "TimesFM-2.5 (200M)", category: "pretrained", group: "tsfm", status: "missing_dep", description: "Google TimesFM-2.5 200M 开源零样本时序基座。" },
          { id: "tirex2", name: "TiRex-2 (xLSTM)", category: "pretrained", group: "tsfm", status: "cuda_only", cuda_only: true, description: "基于 xLSTM 的零样本时序基座（仅 CUDA）。" },
        ],
      },
      {
        id: "tabfm",
        label: "开源表格基座 (TabFM / ICL)",
        category: "pretrained",
        models: [
          { id: "tabicl_v2", name: "TabICLv2", category: "pretrained", group: "tabfm", status: "missing_dep", description: "开源表格上下文学习回归基座，原生支持 NaN。" },
          { id: "tabpfn_v2", name: "TabPFNv2", category: "pretrained", group: "tabfm", status: "missing_dep", gated: false, description: "开源 Apache-2.0 表格先验回归基座（ModelVersion.V2，免 HF_TOKEN），原生支持 NaN。" },
          { id: "tabpfn_25", name: "TabPFN-2.5", category: "pretrained", group: "tabfm", status: "gated", gated: true, description: "预训练表格先验回归基座（需 HuggingFace 令牌）。" },
        ],
      },
      {
        id: "tabular_trainer",
        label: "表格训练器 (GBDT & 深度表格)",
        category: "trainer",
        models: [
          { id: "lightgbm", name: "LightGBM", category: "trainer", group: "tabular_trainer", status: "missing_dep", description: "梯度提升决策树表格因果现训 / 独立训练器。" },
          { id: "xgboost", name: "XGBoost", category: "trainer", group: "tabular_trainer", status: "missing_dep", description: "直方图梯度提升树（原生 UBJ 无 pickle 保存）。" },
          { id: "catboost", name: "CatBoost", category: "trainer", group: "tabular_trainer", status: "missing_dep", description: "对称树梯度提升器（原生 CBM 无 pickle 保存）。" },
          { id: "tabm", name: "TabM (BatchEnsemble)", category: "trainer", group: "tabular_trainer", status: "missing_dep", description: "周期嵌入 BatchEnsemble 深度表格回归网络。" },
          { id: "realmlp", name: "RealMLP", category: "trainer", group: "tabular_trainer", status: "missing_dep", description: "强调优深度表格 MLP 训练器（pytabkit）。" },
          { id: "builtin_ridge_mlp", name: "Built-in Ridge / MLP (NumPy)", category: "trainer", group: "tabular_trainer", status: "ready", builtin: true, description: "零重依赖确定性 NumPy 轻量训练器。" },
        ],
      },
      {
        id: "sequence_trainer",
        label: "深度时序与科学计算训练器 (DeepTS & SciML)",
        category: "trainer",
        models: [
          { id: "patchtst_revin", name: "PatchTST-RevIN", category: "trainer", group: "sequence_trainer", status: "missing_dep", description: "通道独立分块 Transformer + RevIN 序列训练器。" },
          { id: "dlinear_revin", name: "DLinear-RevIN", category: "trainer", group: "sequence_trainer", status: "missing_dep", description: "趋势/季节分解线性序列训练器 + RevIN。" },
          { id: "itransformer_revin", name: "iTransformer-RevIN", category: "trainer", group: "sequence_trainer", status: "missing_dep", description: "跨变量注意力序列 Transformer 训练器。" },
          { id: "timexer_revin", name: "TimeXer-RevIN", category: "trainer", group: "sequence_trainer", status: "missing_dep", description: "内生分块与外生交叉注意力序列训练器。" },
          { id: "mirnn_masked", name: "MiRNN (Masked Recurrent)", category: "trainer", group: "sequence_trainer", status: "missing_dep", description: "缺失掩码感知门控循环神经序列模型。" },
          { id: "nsm_ude_pulse", name: "NSM-UDE (Continuous Neural ODE)", category: "trainer", group: "sequence_trainer", status: "missing_dep", description: "连续时间神经微分方程状态转移模型。" },
          { id: "chronos_lora", name: "Chronos-LoRA", category: "trainer", group: "sequence_trainer", status: "unsupported", supported: false, reason: "实验性训练器，当前版本尚未实现", description: "Chronos 序列基座的低秩微调适配器训练器（实验性，暂不支持）。" },
        ],
      },
    ];

    function normalizeIdList(raw) {
      const parts = Array.isArray(raw) ? raw : String(raw || "").split(/[\s,;，]+/);
      return [...new Set(parts.map((part) => String(part || "").trim()).filter(Boolean))];
    }

    function hardwareBadgeText(hw) {
      if (!hw || typeof hw !== "object") return "🖥 未探测到硬件算力";
      const label = hw.label || hw.cuda_device_name || "";
      if (hw.effective_device === "cuda" || (!hw.effective_device && hw.cuda_available)) return `⚡ ${label || "NVIDIA CUDA"}`;
      if (hw.effective_device === "mps" || (!hw.effective_device && hw.mps_available)) return `🍎 ${label || "Apple MPS"}`;
      return `🖥 ${label || `CPU (${hw.cpu_count || 1} cores)`}`;
    }

    function modelToolsSummary(config) {
      if (!config?.model_tools_enabled) return "纯 Harness 模式（不训练/不调用外部模型）";
      const acquireOn = config.model_acquire_enabled !== false;
      const pretrainedOn = config.model_pretrained_enabled === true;
      const trainingOn = config.model_training_enabled !== false;
      const modes = [
        trainingOn
          ? (pretrainedOn
            ? "Mode B 自主模型工具"
            : (acquireOn
              ? "Mode B 自主模型工具（不预下载任何模型，自主设计训练或按需安装框架/下载权重）"
              : "Mode B 自主模型工具（仅自研训练，关闭按需安装与下载）"))
          : null,
        acquireOn && (!trainingOn || pretrainedOn) ? "允许按需安装框架与下载权重" : null,
        pretrainedOn ? "可选消融：启用预置外部基座封装" : null,
      ].filter(Boolean);
      const chosen = normalizeIdList(config.enabled_models);
      const poolText = chosen.length
        ? chosen.join("、")
        : (pretrainedOn ? "后端全部已就绪模型工具" : "通用算子底座（不预下载任何模型）");
      const device = config.model_device || "auto";
      const trainSec = isNum(Number(config.model_train_seconds)) ? Number(config.model_train_seconds) : 300;
      const maxTrains = isNum(Number(config.model_max_trains_per_gen)) ? Number(config.model_max_trains_per_gen) : 4;
      return `模型工具与独立训练模式（${modes.join(" + ") || "未选子模式"}）· 工具池：${poolText} · 设备 ${device}，单次训练 ≤ ${trainSec}s，每代 ≤ ${maxTrains} 次`;
    }

    function artifactDigestOf(item) {
      return String(item?.digest || item?.artifact_digest || "").trim();
    }

    function metricNum(raw) {
      if (isNum(raw)) return raw;
      if (raw && typeof raw === "object") {
        if (isNum(raw.score)) return raw.score;
        if (isNum(raw.mean)) return raw.mean;
      }
      return null;
    }

    const ARTIFACT_PRE_METRIC_KEYS = ["calibration_pre", "calibration_pre_mean", "pre_mean"];
    const ARTIFACT_UQ_METRIC_KEYS = ["calibration_uq", "calibration_uq_mean", "uq_mean", "mean"];
    const ARTIFACT_PRIMARY_METRIC_KEYS = new Set([...ARTIFACT_PRE_METRIC_KEYS, ...ARTIFACT_UQ_METRIC_KEYS]);

    function firstMetricNum(sources, keys) {
      for (const src of sources) {
        if (!src || typeof src !== "object") continue;
        for (const key of keys) {
          const val = metricNum(src[key]);
          if (val !== null) return val;
        }
      }
      return null;
    }

    function artifactMetricsOf(item) {
      const m = (item?.metrics && typeof item.metrics === "object") ? item.metrics : {};
      const pre = firstMetricNum([m, item], ARTIFACT_PRE_METRIC_KEYS);
      const uq = firstMetricNum([m, item], ARTIFACT_UQ_METRIC_KEYS);
      return { pre, uq, raw: m };
    }

    const HEX_TOKEN_RE = /\b[0-9a-fA-F]{8,64}\b/g;

    /** Cross-reference trained artifacts against downstream candidates, relay stages, adoptions, and current incumbent. */
    function artifactUsageMap(view) {
      const out = new Map();
      const rawArts = Array.isArray(view?.model_artifacts) ? view.model_artifacts : [];
      const known = [];
      const seenKnown = new Set();
      for (const item of rawArts) {
        const d = artifactDigestOf(item).toLowerCase();
        if (d && !seenKnown.has(d)) {
          seenKnown.add(d);
          known.push(d);
        }
      }
      if (!known.length) return out;

      const matchRefs = (refs) => {
        const matched = new Set();
        for (const raw of (refs || [])) {
          const ref = String(raw || "").trim().toLowerCase();
          if (ref.length < 8) continue;
          for (const full of known) {
            if (full === ref || full.startsWith(ref)) matched.add(full);
          }
        }
        return matched;
      };

      const candidateRefs = (cand) => {
        if (Array.isArray(cand?.artifact_digests)) return matchRefs(cand.artifact_digests);
        // Legacy fallback when artifact_digests is absent: inspect ONLY added (+) lines in template/ diffs
        const addedTokens = [];
        for (const ch of (cand?.changes || [])) {
          if (!ch || typeof ch !== "object") continue;
          if (!String(ch.path || "").startsWith("template/")) continue;
          const lines = String(ch.patch || "").split("\n");
          for (const line of lines) {
            if (line.startsWith("+") && !line.startsWith("+++")) {
              const hits = line.slice(1).match(HEX_TOKEN_RE);
              if (hits) addedTokens.push(...hits);
            }
          }
        }
        return matchRefs(addedTokens);
      };

      const adoptedDigests = new Set(
        (view?.adoptions || []).map((a) => String(a?.digest || "")).filter(Boolean),
      );
      const incDigest = String(view?.incumbent || "");
      let incActive = null;
      if (incDigest) {
        const roundsRev = [...(view?.rounds || [])].reverse();
        for (const r of roundsRev) {
          for (const c of (r?.candidates || [])) {
            if (String(c?.digest || "") === incDigest && Array.isArray(c?.artifact_digests)) {
              incActive = matchRefs(c.artifact_digests);
              break;
            }
          }
          if (incActive !== null) break;
        }
      }

      const perArt = new Map(known.map((d) => [d, []]));
      for (const round of (view?.rounds || [])) {
        if (!round || typeof round !== "object") continue;
        const gen = Number(round.generation || 0);
        const seenCands = new Set();
        for (const cand of (round.candidates || [])) {
          if (!cand || typeof cand !== "object") continue;
          const cname = String(cand.name || "");
          const cDig = String(cand.digest || "");
          const label = cname ? `g${gen}${cname}` : `g${gen}`;
          const dec = cand.decision && typeof cand.decision === "object" ? cand.decision : null;
          const delta = isNum(dec?.delta) ? Number(dec.delta) : null;
          const cStatus = String(cand.status || "");
          const isAdopted = cStatus === "adopted" || (Boolean(cDig) && adoptedDigests.has(cDig));
          const isEvaluated = isAdopted || Boolean(dec) || cStatus === "passed" || cStatus === "not_adopted";
          if (!isEvaluated) continue;
          const refs = candidateRefs(cand);
          if (cDig) seenCands.add(cDig);
          for (const d of refs) {
            perArt.get(d).push({
              label,
              generation: gen,
              status: isAdopted ? "adopted" : (cStatus || "not_adopted"),
              adopted: isAdopted,
              delta,
            });
          }
        }
        for (const stage of (round.relay_stages || [])) {
          if (!stage || typeof stage !== "object" || !stage.finished) continue;
          const rankings = new Map();
          for (const rk of (stage.ranking || [])) {
            if (rk && typeof rk === "object" && rk.name) rankings.set(String(rk.name), rk);
          }
          for (const cand of (stage.candidates || [])) {
            if (!cand || typeof cand !== "object" || cand.carried_leader) continue;
            const cname = String(cand.name || "");
            if (!rankings.has(cname)) continue;
            const cDig = String(cand.digest || "");
            if (cDig && seenCands.has(cDig)) continue;
            const refs = candidateRefs(cand);
            if (!refs.size) continue;
            if (cDig) seenCands.add(cDig);
            const rk = rankings.get(cname);
            const rDelta = isNum(rk?.mean_delta) ? Number(rk.mean_delta) : (isNum(rk?.delta) ? Number(rk.delta) : null);
            const label = String(cand.label || `g${gen}r${stage.stage ?? ""}${cname}`);
            for (const d of refs) {
              perArt.get(d).push({
                label,
                generation: gen,
                status: "relay_screened",
                adopted: false,
                delta: rDelta,
              });
            }
          }
        }
      }

      for (const d of known) {
        const entries = perArt.get(d) || [];
        const inIncumbent = incActive !== null ? incActive.has(d) : null;
        const deltas = entries.map((e) => e.delta).filter((v) => isNum(v));
        const bestDelta = deltas.length ? Math.max(...deltas) : null;
        let status = "unused";
        if (entries.some((e) => e.adopted) || inIncumbent === true) status = "adopted";
        else if (entries.length) status = "tested_rejected";
        out.set(d, { status, in_incumbent: inIncumbent, best_delta: bestDelta, candidates: entries });
      }
      return out;
    }

    function artifactUsageBadge(usage) {
      if (!usage) return null;
      if (usage.in_incumbent === true) return ["在任使用中", "success"];
      if (usage.status === "adopted") return usage.in_incumbent === false ? ["已采纳·在任已移除", "info"] : ["已采纳", "success"];
      if (usage.status === "tested_rejected") return ["已测未采纳", "warning"];
      return ["未使用", "neutral"];
    }

    function lookupArtifactByDigest(artifacts, ref) {
      const clean = String(ref || "").trim().toLowerCase();
      if (!clean || !Array.isArray(artifacts)) return null;
      return artifacts.find((a) => {
        const d = artifactDigestOf(a).toLowerCase();
        return d && (d === clean || d.startsWith(clean));
      }) || null;
    }

    function formatCompactConfig(cfg, limit = 4) {
      if (!cfg || typeof cfg !== "object") return "";
      const entries = Object.entries(cfg)
        .filter(([, v]) => v !== null && v !== undefined && (typeof v !== "object"))
        .slice(0, limit)
        .map(([k, v]) => `${k}=${v}`);
      return entries.join(", ");
    }

    function ModelArtifactBadges({ artifacts, usageMap = null, onInspect }) {
      const list = Array.isArray(artifacts) ? artifacts : [];
      if (!list.length) return null;
      return h("div", { className: "eg-chips", style: { marginTop: "6px" } }, list.map((item, idx) => {
        const digest = artifactDigestOf(item);
        const digKey = digest.toLowerCase();
        const name = item?.name || item?.alias || short(digest) || `artifact-${idx + 1}`;
        const trainer = item?.trainer || "";
        const { pre, uq } = artifactMetricsOf(item);
        const scoreBits = [
          pre !== null ? `pre ${signed(pre, 3)}` : null,
          uq !== null ? `uq ${signed(uq, 3)}` : null,
        ].filter(Boolean).join(" / ");
        const genLabel = isNum(item?.created_by_gen) ? `G${item.created_by_gen}` : isNum(item?.generation) ? `G${item.generation}` : "";
        const usage = usageMap instanceof Map && digKey ? usageMap.get(digKey) : null;
        const usageTag = artifactUsageBadge(usage);
        const parentDig = String(item?.parent_artifact_digest || "").trim();
        const hasScript = Boolean(item?.has_trainer_source || item?.trainer_source_file);
        const optNote = String(item?.optimization_note || "").trim();
        const titleBits = [`点击查看独立模型制品详情（${digest || name}）`];
        if (parentDig) titleBits.push(`父制品：${short(parentDig)}`);
        if (optNote) titleBits.push(`优化说明：${optNote}`);
        return h("button", {
          key: digest || `${name}-${idx}`,
          type: "button",
          className: "eg-artifact-chip",
          "data-artifact-digest": digest,
          title: titleBits.join("\n"),
          onClick: onInspect ? () => onInspect(item) : undefined,
        },
        h("b", null, name),
        trainer ? h(Tag, { tone: "info" }, trainer) : null,
        genLabel ? h("span", { className: "eg-faint" }, genLabel) : null,
        usageTag ? h(Tag, { tone: usageTag[1] }, usageTag[0]) : null,
        usage && isNum(usage.best_delta) ? h("span", { className: toneClass(usage.best_delta, 4) }, `Δ ${signed(usage.best_delta, 4)}`) : null,
        scoreBits ? h("span", { className: toneClass(uq ?? pre, 3) }, scoreBits) : null,
        parentDig ? h("span", { className: "eg-faint", title: `衍生自父制品 ${parentDig}` }, `↳ ${parentDig.slice(0, 8)}`) : null,
        hasScript ? h(Tag, { tone: "neutral" }, "脚本") : null,
        digest ? h(Mono, null, short(digest)) : null);
      }));
    }

    function ModelTrainFailures({ failures, artifacts = null, onInspectArtifact = null }) {
      const list = Array.isArray(failures) ? failures : [];
      if (!list.length) return null;
      return h(Table, {
        head: ["代", "名称", "训练器", "状态", "谱系 / 改动", ["耗时", "num"], "失败/超时原因"],
        style: { marginTop: "6px" },
      }, list.map((item, idx) => {
        const gen = isNum(item?.generation) ? `G${item.generation}` : "–";
        const name = item?.name || `attempt-${idx + 1}`;
        const trainer = item?.trainer || "–";
        const timedOut = Boolean(item?.timed_out);
        const parentDig = String(item?.parent_artifact_digest || "").trim();
        const parentObj = parentDig ? lookupArtifactByDigest(artifacts, parentDig) : null;
        const optNote = String(item?.optimization_note || "").trim();
        const cfgStr = formatCompactConfig(item?.config, 4);
        const detailText = [optNote, cfgStr].filter(Boolean).join(" · ");
        const sec = isNum(item?.seconds) ? `${plain(item.seconds, 1)}s` : "–";
        const err = String(item?.error || "unknown error").trim();
        return h("tr", { key: `${gen}-${name}-${idx}`, "data-train-failure": name },
          h("td", null, gen),
          h("td", null, h("b", null, name)),
          h("td", null, h(Mono, null, trainer)),
          h("td", null, timedOut ? h(Tag, { tone: "warning" }, "⏱ 超时") : h(Tag, { tone: "danger" }, "失败")),
          h("td", { style: { overflowWrap: "anywhere" } },
            parentDig ? h("div", null, "父：",
              onInspectArtifact
                ? h(Link, {
                  onClick: () => onInspectArtifact(parentObj || { artifact_digest: parentDig, digest: parentDig, name: short(parentDig) }),
                }, parentObj ? `${parentObj.name || short(parentDig)} (${parentDig.slice(0, 8)})` : short(parentDig))
                : h(Mono, null, parentDig.slice(0, 12))) : null,
            detailText ? h("div", { className: "eg-faint", title: detailText }, oneLine(detailText, 90)) : (!parentDig ? "–" : null)),
          h("td", { className: "num" }, sec),
          h("td", { title: err, style: { overflowWrap: "anywhere", maxWidth: "360px" } },
            h("span", { className: timedOut ? "eg-warn" : "eg-bad" }, oneLine(err, 140))));
      }));
    }

    function ArtifactDetailModal({ target, view = null, onInspect = null, onClose }) {
      const digest = artifactDigestOf(target);
      const { data: fetched, error } = useResource(digest ? Api.modelArtifactDetail(digest) : null);
      if (!target) return null;
      const mergedMetrics = {};
      for (const src of [fetched?.metrics, target?.metrics]) {
        if (src && typeof src === "object") {
          for (const [k, v] of Object.entries(src)) {
            if (v !== null && v !== undefined) mergedMetrics[k] = v;
          }
        }
      }
      const detail = (fetched && typeof fetched === "object")
        ? { ...target, ...fetched, metrics: mergedMetrics }
        : { ...target, metrics: mergedMetrics };
      const { pre, uq, raw: rawMetrics } = artifactMetricsOf(detail);
      const maxStage = detail.max_stage || "–";
      const tasks = Array.isArray(detail.train_tasks) ? detail.train_tasks : [];
      const extraMetrics = Object.entries(rawMetrics || {}).filter(([k]) => !ARTIFACT_PRIMARY_METRIC_KEYS.has(k));
      const createdGen = isNum(detail.created_by_gen) ? detail.created_by_gen : isNum(detail.generation) ? detail.generation : null;
      const usageMap = view ? artifactUsageMap(view) : null;
      const usage = usageMap && digest ? usageMap.get(digest.toLowerCase()) : null;
      const usageTag = artifactUsageBadge(usage);
      const parentDig = String(detail.parent_artifact_digest || "").trim();
      const parentObj = parentDig && view ? lookupArtifactByDigest(view.model_artifacts, parentDig) : null;
      const optNote = String(detail.optimization_note || "").trim();
      const extraFilesList = Array.isArray(detail.extra_files)
        ? detail.extra_files
        : (detail.extra_files && typeof detail.extra_files === "object" ? Object.keys(detail.extra_files) : []);
      const acquiredModels = Array.isArray(detail.acquired_models) ? detail.acquired_models : [];
      const acquiredPackages = Array.isArray(detail.acquired_packages) ? detail.acquired_packages : [];
      const hasTrainerSrc = Boolean(
        detail.trainer_source_file || detail.has_trainer_source || detail.trainer_source_sha256 || detail.trainer_source,
      );
      const kvPairs = [
        ["名称", detail.name || detail.alias || "–"],
        ["制品摘要", h(Mono, null, digest || "–")],
        ["训练器 / 类型", `${detail.trainer || "–"}${detail.kind ? ` · ${detail.kind}` : ""}`],
        ...(usageTag ? [[
          "下游采纳与消融",
          h(Fragment, null,
            h(Tag, { tone: usageTag[1] }, usageTag[0]),
            isNum(usage.best_delta) ? h("span", { className: toneClass(usage.best_delta, 4), style: { marginLeft: "6px" } }, `最佳配对 Δ ${signed(usage.best_delta, 4)}`) : null,
            (usage.candidates || []).length ? h("div", { className: "eg-faint", style: { marginTop: "4px" } },
              "引用候选：",
              usage.candidates.map((c) => `${c.label} (${c.status}${isNum(c.delta) ? `, Δ ${signed(c.delta, 4)}` : ""})`).join("、"))
              : h("div", { className: "eg-faint", style: { marginTop: "4px" } },
                usage.in_incumbent === true ? "继承自在任版本（本轮暂无新增候选引用）" : "尚无候选模板引用")),
        ]] : []),
        ...(parentDig ? [[
          "父制品谱系",
          onInspect
            ? h(Fragment, null,
              h(Link, {
                onClick: () => onInspect(parentObj || { artifact_digest: parentDig, digest: parentDig, name: short(parentDig) }),
              }, parentObj?.name || short(parentDig)),
              " ",
              h(Mono, null, short(parentDig)))
            : h(Fragment, null,
              h(Mono, null, parentDig),
              parentObj?.name ? ` (${parentObj.name})` : ""),
        ]] : []),
        ...(optNote ? [["优化说明", optNote]] : []),
        ["训练阶段上限 (max_stage)", h(Fragment, null,
          h(Mono, null, maxStage),
          maxStage === "calibration_fit_prefix" ? h(Fragment, null, " ", h(Tag, { tone: "success" }, "双折零泄漏前缀")) : null)],
        ["训练任务 (train_tasks)", tasks.length ? tasks.join("、") : "–"],
        ["权重文件", detail.weights_file ? h(Mono, null, detail.weights_file) : "–"],
        ...(extraFilesList.length ? [["附加文件", extraFilesList.map((ef, i) => h(Fragment, { key: ef }, i ? "、" : "", h(Mono, null, ef)))]] : []),
        ...(acquiredPackages.length ? [["动态安装框架", acquiredPackages.map((pkg, i) => h(Fragment, { key: pkg }, i ? "、" : "", h(Mono, null, pkg)))]] : []),
        ...(acquiredModels.length ? [["动态下载权重", acquiredModels.map((m, i) => h(Fragment, { key: m?.repo_id || i }, i ? "、" : "", h(Mono, null, m?.repo_id || String(m))))]] : []),
        ["权重 SHA-256", detail.weights_sha256 ? h(Mono, null, detail.weights_sha256) : "–"],
        ...(hasTrainerSrc ? [[
          "训练脚本存档",
          h(Fragment, null,
            h(Mono, null, detail.trainer_source_file || "trainer_source.py"),
            " ",
            h(Tag, { tone: "info" }, "只读存档 · 推理绝不执行"),
            detail.trainer_source_sha256 ? h("div", { className: "eg-faint", style: { marginTop: "2px" } }, "SHA-256: ", h(Mono, null, short(detail.trainer_source_sha256))) : null),
        ]] : []),
        ["代码摘要", detail.code_digest ? h(Mono, null, detail.code_digest) : "–"],
        ["样本外校准指标", h(Fragment, null,
          h("span", null, "calibration_pre: ", h("b", { className: toneClass(pre, 3) }, pre !== null ? signed(pre, 4) : "–")),
          " · ",
          h("span", null, "calibration_uq: ", h("b", { className: toneClass(uq, 3) }, uq !== null ? signed(uq, 4) : "–")),
          extraMetrics.length ? h("div", { className: "eg-faint", style: { marginTop: "4px" } },
            extraMetrics.map(([k, v]) => `${k}: ${isNum(v) ? plain(v, 4) : JSON.stringify(v)}`).join(" · ")) : null)],
        ["创建来源", [detail.created_by_run || null, createdGen !== null ? `第 ${createdGen} 代` : null, detail.created_at ? when(detail.created_at, true) : null].filter(Boolean).join(" · ") || "–"],
      ];
      const content = h(Fragment, null,
        error ? h(Alert, { tone: "warning" }, `无法拉取完整制品清单（${error.message}），以下显示账本摘要：`) : null,
        detail.trainer_source_error ? h(Alert, { tone: "danger" }, `只读训练脚本校验失败：${detail.trainer_source_error}`) : null,
        h(KV, { pairs: kvPairs }),
        detail.trainer_source ? h(Details, {
          key: `trainer-src-${digest}`,
          summary: `查看只读训练脚本 ${detail.trainer_source_file || "trainer_source.py"}${detail.trainer_source_truncated ? "（已截断）" : ""}`,
        }, h("pre", { className: "eg-pre" }, detail.trainer_source)) : null,
        detail.tensor_schema && Object.keys(detail.tensor_schema).length ? h(Fragment, null,
          h("div", { className: "eg-label" }, "张量模式 (tensor_schema)"),
          h("pre", { className: "eg-pre" }, JSON.stringify(detail.tensor_schema, null, 2))) : null,
        detail.feature_schema && Object.keys(detail.feature_schema).length ? h(Fragment, null,
          h("div", { className: "eg-label" }, "特征模式 (feature_schema)"),
          h("pre", { className: "eg-pre" }, JSON.stringify(detail.feature_schema, null, 2))) : null,
        detail.config && Object.keys(detail.config).length ? h(Fragment, null,
          h("div", { className: "eg-label" }, "训练配置 (config)"),
          h("pre", { className: "eg-pre" }, JSON.stringify(detail.config, null, 2))) : null);
      if (typeof P.Modal === "function") {
        return h(P.Modal, {
          open: true,
          onClose,
          title: `独立模型制品：${detail.name || short(digest)}`,
          closeLabel: "关闭",
          footer: h(Button, { variant: "primary", onClick: onClose }, "关闭"),
        }, content);
      }
      return h("div", { className: "eg-modal-backdrop", role: "dialog", "aria-modal": "true", onClick: (e) => { if (e.target === e.currentTarget) onClose(); } },
        h("div", { className: "eg-modal" },
          h("div", { className: "eg-modal-head" },
            h("h2", null, `独立模型制品：${detail.name || short(digest)}`),
            h(Button, { onClick: onClose }, "关闭")),
          content));
    }

    function ModelToolsPanel({ catalog, values, setValues, probed: externalProbed = null, onProbed = null }) {
      const [localProbed, setLocalProbed] = useState(null);
      const [refreshing, setRefreshing] = useState(false);
      const [refreshErr, setRefreshErr] = useState("");
      const [checks, setChecks] = useState({});

      const probed = externalProbed ?? localProbed;
      const mt = probed || catalog?.model_tools || null;
      const enabled = values.model_tools_enabled === true || values.model_tools_enabled === "true";
      const acquireOn = values.model_acquire_enabled === true || values.model_acquire_enabled === "true";
      const pretrainedOn = values.model_pretrained_enabled === true || values.model_pretrained_enabled === "true";
      const trainingOn = values.model_training_enabled === true || values.model_training_enabled === "true";
      const selectedList = normalizeIdList(values.enabled_models);
      const selectedSet = new Set(selectedList);
      const groups = (Array.isArray(mt?.groups) && mt.groups.length) ? mt.groups : FALLBACK_MODEL_TOOL_GROUPS;
      const modelCategory = new Map();
      const modelInfo = new Map();
      for (const g of groups) {
        for (const m of (g.models || [])) {
          modelCategory.set(m.id, g.category);
          modelInfo.set(m.id, m);
        }
      }
      const isSupported = (id) => {
        const info = modelInfo.get(id);
        return !(info && (info.supported === false || info.status === "unsupported"));
      };
      const isCategoryOn = (id) => {
        const cat = modelCategory.get(id);
        if (cat === "pretrained") return pretrainedOn;
        if (cat === "trainer") return trainingOn;
        return true;
      };
      const acqRes = mt?.acquired_resources || null;
      const acqPkgs = Array.isArray(acqRes?.packages) ? acqRes.packages : [];
      const acqModels = Array.isArray(acqRes?.models) ? acqRes.models : [];
      const allReadyModels = Array.isArray(mt?.ready_models)
        ? mt.ready_models
        : groups.flatMap((g) => (g.models || []).filter((m) => m.status === "ready").map((m) => m.id));
      const readyModels = allReadyModels.filter((id) => isCategoryOn(id) && isSupported(id));
      const selectedUnknown = selectedList.filter((id) => !modelInfo.has(id));
      const selectedUnsupported = selectedList.filter((id) => modelInfo.has(id) && !isSupported(id));
      const selectedActive = selectedList.filter((id) => modelInfo.has(id) && isCategoryOn(id) && isSupported(id));
      const selectedActiveCount = selectedActive.length;
      const onlyBuiltinSelected = selectedUnsupported.length === 0
        && selectedUnknown.length === 0
        && selectedActive.length > 0
        && selectedActive.every((id) => Boolean(modelInfo.get(id)?.builtin));
      const builtinIds = groups.flatMap((g) => (g.models || [])
        .filter((m) => Boolean(m.builtin) && isSupported(m.id))
        .map((m) => m.id));

      const refreshCapabilities = async () => {
        if (refreshing) return;
        setRefreshing(true);
        setRefreshErr("");
        try {
          const fresh = await api(Api.modelTools);
          if (typeof onProbed === "function") onProbed(fresh);
          else setLocalProbed(fresh);
          setChecks({});
        } catch (failure) {
          setRefreshErr(`探测失败：${failure.message}`);
        } finally {
          setRefreshing(false);
        }
      };

      const checkOne = async (modelId) => {
        setChecks((old) => ({ ...old, [modelId]: { pending: true } }));
        try {
          const out = await api(Api.modelToolCheck, {
            body: { model_id: modelId, device: values.model_device || "auto" },
          });
          setChecks((old) => ({ ...old, [modelId]: out }));
        } catch (failure) {
          setChecks((old) => ({ ...old, [modelId]: { ok: false, status: "error", error: failure.message } }));
        }
      };

      const toggleModel = (modelId, on) => {
        setValues((old) => {
          const next = new Set(normalizeIdList(old.enabled_models));
          if (on) next.add(modelId);
          else next.delete(modelId);
          return { ...old, enabled_models: [...next] };
        });
      };

      const applyPreset = (pre, train, acq = true) => {
        setValues((old) => ({
          ...old,
          model_acquire_enabled: acq,
          model_pretrained_enabled: pre,
          model_training_enabled: train,
        }));
      };

      const applyBuiltinOnly = () => {
        setValues((old) => ({
          ...old,
          model_acquire_enabled: false,
          model_pretrained_enabled: false,
          model_training_enabled: true,
          enabled_models: builtinIds.length ? builtinIds : ["builtin_ridge_mlp"],
        }));
      };

      const presets = [
        { key: "autonomous", label: "Mode B 自主模型工具（默认：不预下载，按需自研/获取）", pre: false, train: true, acq: true },
        { key: "train_only_offline", label: "仅纯自研训练（禁按需下载）", pre: false, train: true, acq: false },
        { key: "both", label: "自主模型工具 + 预置外部基座封装（消融）", pre: true, train: true, acq: true },
        { key: "pretrained_only", label: "仅预置外部基座封装（消融）", pre: true, train: false, acq: false },
      ];

      return h(Card, {
        title: "4. 预测模型工具与独立训练模式",
        hint: "独立于上方「LLM 智能体模型」：Mode B 自主模型工具（不预下载任何模型，由智能体在调研后自主决定设计训练新结构，或按需安装开源框架/下载权重）；预置外部基座封装仅作可选消融开关。",
      },
      h("label", { className: "eg-toggle-row" },
        h("span", { className: "eg-toggle-left" },
          h("span", { className: "eg-toggle-switch", "data-on": String(enabled) },
            h("input", {
              type: "checkbox",
              role: "switch",
              name: "model_tools_enabled",
              checked: enabled,
              onChange: (event) => setValues((old) => ({ ...old, model_tools_enabled: event.target.checked })),
            }),
            h("span", { className: "eg-toggle-knob" })),
          "启用预测模型工具与独立训练（默认关闭）"),
        h(Tag, { tone: enabled ? "info" : "neutral" },
          enabled
            ? (pretrainedOn
              ? "Mode B · 含预置基座消融"
              : (acquireOn ? "Mode B · 自主模型工具（不预下载，按需自研/获取）" : "Mode B · 仅纯自研训练"))
            : "Mode A · 纯 Harness")),
      h("p", { className: "eg-hint", style: { marginBottom: enabled ? "8px" : 0 } },
        "默认关闭，沿用现有不训练的纯 Harness 轻量 CPU 进化方案；开启后默认进入 Mode B 自主模型工具（不预下载任何模型，由智能体在调研后自主决定设计训练新结构，或按需安装开源框架/下载权重），且不耽误普通 Harness 进化。"),
      enabled ? h(Fragment, null,
        h("div", { className: "eg-mt-bar" },
          h("div", { className: "eg-mt-bar-info" },
            h("b", null, hardwareBadgeText(mt?.hardware)),
            mt?.model_runtime_ready
              ? h(Tag, { tone: "success" }, "model-python 已就绪")
              : h(Tag, { tone: "warning" }, "model-python 未就绪"),
            mt?.hardware?.torch_version
              ? h("span", { className: "eg-faint" }, `PyTorch ${mt.hardware.torch_version}`)
              : (mt?.model_runtime_ready ? h("span", { className: "eg-faint" }, "未安装 PyTorch（仅 CPU / GBDT）") : null),
            isNum(mt?.artifact_count) && mt.artifact_count > 0
              ? h("span", { className: "eg-faint" }, `已有 ${mt.artifact_count} 个独立模型制品`)
              : null,
            (acqPkgs.length > 0 || acqModels.length > 0)
              ? h("span", { className: "eg-faint" }, `已动态获取 ${acqPkgs.length} 包 / ${acqModels.length} 权重`)
              : null),
          h(Button, {
            variant: "outline",
            disabled: refreshing,
            onClick: refreshCapabilities,
          }, refreshing ? "正在探测…" : "刷新探测")),
        refreshErr ? h(Alert, { tone: "warning" }, refreshErr) : null,
        !mt ? h(Alert, { tone: "info" }, "当前目录未携带模型工具能力探测结果，可点击「刷新探测」查询后端算力与依赖。")
          : !mt.model_runtime_ready ? (onlyBuiltinSelected
            ? h(Alert, { tone: "info" },
              h("b", null, "零依赖内置训练器模式就绪："),
              "后端尚未安装独立 model-python，但当前仅启用内置训练器（",
              h(Mono, null, selectedActive.join(", ")),
              "），可直接以 CPU 模式通过启动前检查。如需开源基座或外部训练器，请运行 ",
              h(Mono, null, mt.recommended_setup || "ecogym setup --with-models"), "。")
            : h(Alert, { tone: "warning" },
              h("div", null,
                h("b", null, "后端尚未安装独立 model-python 运行时："),
                "请先在本机运行 ", h(Mono, null, mt.recommended_setup || "ecogym setup --with-models"),
                "（支持 ", h(Mono, null, "--profile core|gbdt|tsfm|tabfm|all"), "），或通过 ",
                h(Mono, null, "ecogym dsh remote"), " 切换至远程 GPU 后端（如 Colab L4）。",
                "当前留空或包含外部模型时，启动前检查将拒绝运行；若仅做零依赖 CPU 试跑，可仅启用内置训练器 ",
                h(Mono, null, "builtin_ridge_mlp"), "。"),
              h("div", { className: "eg-actions", style: { marginTop: "8px" } },
                h("button", {
                  type: "button",
                  className: "eg-mt-mini-btn",
                  "data-use-builtin-only": "1",
                  onClick: applyBuiltinOnly,
                }, "仅用内置训练器试跑（builtin_ridge_mlp）")))) : null,
        h("div", { className: "eg-field", style: { marginTop: "12px" } },
          h("span", null, "能力组合预设与子开关"),
          h("div", { className: "eg-actions" }, presets.map((p) => h(Button, {
            key: p.key,
            variant: pretrainedOn === p.pre && trainingOn === p.train && acquireOn === p.acq ? "primary" : "outline",
            onClick: () => applyPreset(p.pre, p.train, p.acq),
          }, p.label))),
          h("div", { className: "eg-checks", style: { marginTop: "8px" } },
            h("label", { className: "eg-check" },
              h("input", {
                type: "checkbox",
                name: "model_training_enabled",
                checked: trainingOn,
                onChange: (event) => setValues((old) => ({ ...old, model_training_enabled: event.target.checked })),
              }),
              "Mode B 自主模型工具（不预下载任何模型，由智能体在调研后自主决定设计训练新结构，或按需安装开源框架/下载权重）"),
            h("label", { className: "eg-check" },
              h("input", {
                type: "checkbox",
                name: "model_acquire_enabled",
                checked: acquireOn,
                onChange: (event) => setValues((old) => ({ ...old, model_acquire_enabled: event.target.checked })),
              }),
              "允许按需安装框架与下载权重（model_acquire_enabled，默认开启；仅在宿主执行，沙箱全程离线只读）"),
            h("label", { className: "eg-check" },
              h("input", {
                type: "checkbox",
                name: "model_pretrained_enabled",
                checked: pretrainedOn,
                onChange: (event) => setValues((old) => ({ ...old, model_pretrained_enabled: event.target.checked })),
              }),
              "可选消融：启用预置外部基座封装（model_pretrained_enabled，默认关闭）"))),
        !pretrainedOn && !trainingOn ? h(Alert, { tone: "danger" },
          "已开启预测模型工具模式，请至少勾选「Mode B 自主模型工具」或「可选消融：启用预置外部基座封装」之一。") : null,
        selectedUnsupported.length > 0 ? h(Alert, { tone: "danger" },
          `当前白名单包含当前版本暂不支持的实验性模型（${selectedUnsupported.join("、")}），请取消勾选后再启动。`) : null,
        selectedUnknown.length > 0 ? h(Alert, { tone: "danger" },
          `当前白名单包含未知模型 ID（${selectedUnknown.join("、")}），请点击「清空勾选」重置后再启动。`) : null,
        (pretrainedOn || trainingOn) && selectedList.length > 0 && selectedUnsupported.length === 0 && selectedUnknown.length === 0 && selectedActiveCount === 0 ? h(Alert, { tone: "warning" },
          "当前白名单勾选的模型均属于已关闭的子能力类别，实际生效的模型工具将为空；请取消勾选、点击「清空」或重新开启对应子开关。") : null,
        h(Alert, { tone: "info" },
          h("b", null, "不耽误普通 Harness 进化："),
          "开源模型调用与独立训练只是候选工具进化分支之一，与纯 Harness 候选在同一配对统计门控下公平竞争；GPU 推理/训练与裁判 CPU 槽解耦，不会阻塞纯 CPU 回合。"),
        h("div", { className: "eg-actions", style: { marginTop: "12px", justifyContent: "space-between" } },
          h("span", { className: "eg-hint", style: { margin: 0 } },
            selectedList.length
              ? `已白名单勾选 ${selectedList.length} 项模型工具`
              : (mt && !mt.model_runtime_ready
                ? "未单独勾选（未安装 model-python 时留空将被启动前检查拒绝；可先安装或点右侧仅选内置训练器）"
                : "未单独勾选（留空 = 自动开放后端所有已开启类别的可用模型工具）")),
          h("div", { className: "eg-actions" },
            h("button", {
              type: "button",
              className: "eg-mt-mini-btn",
              disabled: readyModels.length === 0,
              onClick: () => setValues((old) => ({ ...old, enabled_models: readyModels })),
            }, `勾选已就绪（${readyModels.length}）`),
            selectedList.length ? h("button", {
              type: "button",
              className: "eg-mt-mini-btn",
              onClick: () => setValues((old) => ({ ...old, enabled_models: [] })),
            }, mt && !mt.model_runtime_ready ? "清空勾选" : "清空（自动全部就绪）") : null)),
        h("div", { className: "eg-mt-groups" }, groups.map((group) => {
          const groupOff = (group.category === "pretrained" && !pretrainedOn)
            || (group.category === "trainer" && !trainingOn);
          return h("div", { key: group.id, className: "eg-mt-group" },
            h("div", { className: "eg-mt-group-head" },
              h("span", null, group.label),
              h(Tag, { tone: groupOff ? "neutral" : "info" },
                group.category === "pretrained" ? "可选消融 · 外部预训练基座" : "自主设计 / 因果现训与独立训练")),
            h("div", { className: "eg-mt-grid" }, (group.models || []).map((item) => {
              const isChecked = selectedSet.has(item.id);
              const isUnsupported = item.supported === false || item.status === "unsupported";
              const chk = checks[item.id];
              const effectiveStatus = isUnsupported
                ? "unsupported"
                : (chk && !chk.pending ? (chk.ok ? "ready" : (chk.status || "error")) : (item.status || "missing_dep"));
              const [statusLabel, statusTone] = MODEL_TOOL_STATUS[effectiveStatus] || [effectiveStatus, "neutral"];
              return h("div", {
                key: item.id,
                className: "eg-mt-item",
                "data-checked": String(isChecked),
                "data-dim": String(groupOff || isUnsupported),
              },
              h("div", { className: "eg-mt-item-top" },
                h("label", { className: "eg-mt-item-check" },
                  h("input", {
                    type: "checkbox",
                    name: `model_tool_${item.id}`,
                    "data-model-id": item.id,
                    checked: isChecked,
                    disabled: (groupOff || isUnsupported) && !isChecked,
                    onChange: (event) => toggleModel(item.id, event.target.checked),
                  }),
                  h("span", null, item.name)),
                h(Tag, { tone: statusTone, title: item.reason || "" }, statusLabel)),
              item.description ? h("div", { className: "eg-mt-item-desc" }, item.description) : null,
              isUnsupported && item.reason
                ? h("div", { className: "eg-faint", style: { fontSize: "11.5px", marginTop: "2px" } }, item.reason)
                : null,
              h("div", { className: "eg-mt-item-foot" },
                h("span", null, h(Mono, null, item.id), (!isUnsupported && effectiveStatus !== "cuda_only" && item.device) ? ` · ${item.device}` : ""),
                h("button", {
                  type: "button",
                  className: "eg-mt-mini-btn",
                  "data-check-model": item.id,
                  disabled: Boolean(chk?.pending) || isUnsupported,
                  title: isUnsupported ? (item.reason || "当前版本暂不支持") : "",
                  onClick: () => checkOne(item.id),
                }, isUnsupported ? "暂不支持" : (chk?.pending ? "检测中…" : "检测"))),
              chk && !chk.pending ? h("div", {
                className: chk.ok ? "eg-good" : "eg-bad",
                style: { fontSize: "11.5px", marginTop: "2px", overflowWrap: "anywhere" },
              }, chk.ok
                ? `可用 · ${chk.device || values.model_device || "auto"}${isNum(chk.elapsed_ms) ? ` · ${chk.elapsed_ms}ms` : ""}${chk.cached ? "（缓存）" : ""}`
                : (chk.error || `检测未通过（${chk.status || "error"}）`)) : null);
            })));
        })),
        h("div", { className: "eg-field", style: { marginTop: "10px" } },
          h("span", null, "宿主已动态获取资源（AcquiredResourceRegistry）"),
          (acqPkgs.length > 0 || acqModels.length > 0)
            ? h("div", { className: "eg-chip-row", style: { flexWrap: "wrap", gap: "6px", marginTop: "4px" } },
              acqPkgs.map((p) => h(Tag, {
                key: `pkg-${p.name || p.spec}`,
                tone: "info",
                title: p.reason || p.spec || "",
              }, `PyPI: ${p.name || p.spec}${p.version ? `==${p.version}` : ""}`)),
              acqModels.map((m, idx) => h(Tag, {
                key: `mod-${m.repo_id}@${m.requested_revision || m.revision || ""}-${idx}`,
                tone: "success",
                title: m.reason || m.local_path || "",
              }, `HF: ${m.repo_id}${m.revision ? `@${String(m.revision).slice(0, 12)}` : ""}${isNum(m.size_mb) ? ` (${Number(m.size_mb).toFixed(1)} MB)` : ""}`)))
            : h("small", null, "当前尚未动态安装额外 PyPI 框架或下载 HuggingFace 权重（零预下载，运行中按需获取后自动登记于此）。")),
        h(Details, { summary: "训练护栏与设备设置（设备选择、单次训练时限、每代最大训练次数）" },
          h("div", { className: "eg-form", style: { marginTop: "10px" } },
            h("label", { className: "eg-field" }, h("span", null, "算力设备 (model_device)"),
              h("select", {
                className: "eg-input",
                name: "model_device",
                value: values.model_device || "auto",
                onChange: (event) => setValues((old) => ({ ...old, model_device: event.target.value })),
              },
              h("option", { value: "auto" }, "auto（自动：CUDA → MPS → CPU）"),
              h("option", { value: "cuda" }, "cuda（NVIDIA GPU）"),
              h("option", { value: "mps" }, "mps（Apple Silicon MPS）"),
              h("option", { value: "cpu" }, "cpu（仅 CPU）")),
              h("small", null, "控制宿主 ModelBroker 推理与训练的目标设备。")),
            h("label", { className: "eg-field" }, h("span", null, "单次独立训练时限（秒）"),
              h("input", {
                className: "eg-input",
                type: "number",
                name: "model_train_seconds",
                min: 10,
                step: 30,
                value: values.model_train_seconds ?? 300,
                onChange: (event) => setValues((old) => ({ ...old, model_train_seconds: event.target.value })),
              }),
              h("small", null, "单次独立模型训练墙钟上限（默认 300 秒）。")),
            h("label", { className: "eg-field" }, h("span", null, "每代最大独立训练次数"),
              h("input", {
                className: "eg-input",
                type: "number",
                name: "model_max_trains_per_gen",
                min: 0,
                max: 20,
                step: 1,
                value: values.model_max_trains_per_gen ?? 4,
                onChange: (event) => setValues((old) => ({ ...old, model_max_trains_per_gen: event.target.value })),
              }),
              h("small", null, "限制每代发起独立训练的次数，防止挤占普通 Harness 进化预算（默认 4 次）。"))))) : null);
    }

    /** The run's settings; advice for its agents is written on the 专家 page (one form for every run). */
    function ConfigCard({ view, catalog, go }) {
      const config = view.config || {};
      const minStage = minStageMinutes(catalog);
      const stages = relayCount(config, minStage);
      const trainTasks = (view.suite?.train || []).length;
      const finalCap = stages > 1
        ? effectiveRelayFinalists(config.candidates, {
          tasks: trainTasks,
          test: view.gates?.test,
          confidence: isNum(view.gates?.confidence) ? view.gates.confidence : 0.95,
        })
        : Number(config.candidates || 1);
      const relayText = stages > 1
        ? `${stages} 阶段接力（每阶段 ${config.relay_candidates || `自动 ${effectiveRelayCandidates(config.candidates, 0, config.beam_width)}`} 候选 × ${config.relay_batch || "自动分层"} 任务） → 终审${finalCap < Number(config.candidates || 1) ? `上限 ${finalCap}（配置 ${config.candidates}）` : ` ${finalCap} `}候选`
        : Number(config.relay_stages || 1) > 1
          ? `设了 ${config.relay_stages} 阶段，但每代评审 ${config.evolver_minutes} 分钟不够每阶段 ${minStage} 分钟，0.6.0 起按单段全量运行`
          : "关闭（单段全量）";
      const fastText = config.template_fast_track ? "纯模板候选一律走快速通道"
        : config.auto_fast_track ? "智能体 ≥85% 保留模板，或 ≥65% 保留且强模板 ≥0.25、智能体相对模板净增 ≤+0.001 时，纯模板候选自动走快速通道（连续 3 代未采纳回切 1 代智能体探针；最后一代仍跑智能体）" : "常规双层回合";
      return h(Card, { title: "运行配置", actions: h(Button, { onClick: () => go({ tab: "expert", page: null }) }, "写专家建议") },
        h(KV, { pairs: [
          ["代数 × 每代候选", `${config.generations} × ${config.candidates}`],
          ["每个版本每个任务的回合", String(config.repeats ?? "–")],
          ["回合预算", `${config.minutes} 分钟，${Number(config.tokens || 0).toLocaleString()} 计费 token`],
          ["内循环模型", config.model || "由 Harness 决定"],
          ["评审智能体", `${config.evolver_model}${(config.evolver_models || []).length ? `（轮换：${config.evolver_models.join("、")}）` : ""}，${config.evolver_minutes} 分钟，${Number(config.evolver_tokens || 0).toLocaleString()} 计费 token`],
          ["预测模型工具", modelToolsSummary(config)],
          ["方法调查", ({ autonomous: "由评审智能体自主调查", supplied: "提供已登记的外部方法" })[config.method_research] || "沿用内部证据与存档"],
          ["提交选择", ({ "walk_forward/1": "双折因果前滚检验", "best_local/1": "保留最高分合格提交", "rolling_blocks/1": "要求多窗口一致" })[config.local_selection] || "使用最后一次合格提交"],
          ["并发 / 重试", `${config.concurrency} / ${config.retries}`],
          ["LLM 超时（秒）", (() => {
            const to = config.timeouts || {};
            return `首字节 ${to.upstream_timeout ?? 180} / 流静音 ${to.stream_timeout ?? 180} / 非流 ${to.call_timeout ?? 300} / 流上限 ${to.stream_call_timeout ?? 1200} / 收尾宽限 ${to.wrap_up_grace ?? 180} / 卡顿补偿 ${to.stall_compensation_seconds ?? 900}`;
          })()],
          ["程序评分时限（秒）", (() => {
            const lm = config.limits || {};
            return `fit ${lm.fit_seconds ?? 600} / forecast ${lm.forecast_seconds ?? 60} / 总计 ${lm.total_seconds ?? 1800}`;
          })()],
          ["模型服务故障时", `${!isNum(config.outage_minutes) ? "–" : config.outage_minutes > 0 ? `最多等 ${config.outage_minutes} 分钟` : "不等"}`
            + `${config.auto_resume ? "；停下后后端自动继续" : ""}`],
          ["采纳后自动复核", config.check_adoptions ? "每次采纳后在训练任务的封存时期 validation 上复核" : "不复核（可以在「概览」的独立验证里补做）"],
          ["快速通道 / 早停剪枝", `${fastText}；${config.early_prune ? "第 0 重复后劣势剪枝" : "跑满全部重复"}`],
          ...(isNum(config.bootstrap_max_steps) ? [["冷启动模板引导", config.bootstrap_max_steps > 0
            ? `最多 ${config.bootstrap_max_steps} 步纯模板影子引导（达标后经正式 Wilcoxon 门禁对照）`
            : "关闭"]] : []),
          ["Top-K 束进化 / 在任复用", (() => {
            const beamW = Number(config.beam_width || 1);
            const elites = Array.isArray(view.frontier) && view.frontier.length > 1
              ? `（当前活跃：${view.frontier.map((f) => `${f.label || short(f.digest)}${isNum(f.score) ? ` ${signed(f.score, 3)}` : ""}`).join("、")}）`
              : "";
            return `${beamW > 1 ? `Top-${beamW} 固定宽度精英束${elites}` : "单主干（K=1）"}；${config.reuse_incumbent ? "4 代内复用已核验在任回合" : "每代重跑在任对照"}`;
          })()],
          ["运行独立性", config.use_prior_runs
            ? "跨运行参考以往候选、存档与评审笔记"
            : "完全独立（不读取以往运行记录与存档）"],
          ["代内小批接力", relayText],
          ["采纳门槛", gateText(view.gates)],
          ["训练任务", (view.suite?.train || []).map((task) => taskShort(catalog, task)).join("、")],
          ["任务组", h(Mono, null, config.suite || "")],
          ["ecogym", view.ecogym || "–"],
        ] }),
        h("p", { className: "eg-hint", style: { marginBottom: 0 } }, "专家建议写进账本后，之后开始的回合会在 data/expert.md 里读到，下一代的评审智能体也会看到。"));
    }

    /* ---- new evolution -------------------------------------------------------------------------------------- */

    const SAVED = "ecogym.new-evolution";

    /** The critical count of a signed-rank suite for k candidates a round (−1: the test cannot pass); null otherwise. */
    function rankCritical(suite, k) {
      const req = Math.max(1, Math.trunc(Number(k) || 1));
      const value = suite?.signed_rank_critical?.[String(req)];
      if (Number.isInteger(value)) return value;
      const n = suite?.train?.length || 0;
      if (suite?.gates?.test !== "signed_rank" || n < 3) return null;
      const conf = isNum(suite?.gates?.confidence) ? suite.gates.confidence : 0.95;
      return signedRankCritical(n, (1 - conf) / req);
    }

    /** A signed-rank suite's gate in words for k candidates a round; "" for a t-interval suite or one that cannot pass. */
    function rankRule(suite, k) {
      const c = rankCritical(suite, k);
      if (c === null || c < 0) return "";
      const n = suite.train.length;
      return c === 0 ? `${n} 个训练任务全部更好`
        : `${n} 个训练任务全部更好，或者变差的只是变化最小的一两个（把各任务的变化按大小从小到大排名，变差任务的名次加起来不超过 ${c}）`;
    }

    /** What a suite's design means for the adoption gate, with k candidates a round and r episodes per version and task. */
    function designText(suite, k, r) {
      const rule = rankRule(suite, k);
      const repeats = Number(r) || suite.repeats || 2;
      const head = `按每个版本每个训练任务 ${suite.repeats ?? 2} 个回合设计。`;
      if (rule) {
        return `${head}采纳看各训练任务是否一致地变好（符号秩检验）：${k || 1} 个候选时，${rule}，平均增益也超过门槛，才算可信。`
          + "它只看各任务是变好还是变差、变化大小排第几，所以一个任务上特别大的增益不会单独决定结果；反过来，一个任务的变差比别处的增益还明显时就通不过。"
          + (repeats >= 2 ? `每个版本每个任务有 ${repeats} 个回合，所以还要没有任务可信地变差超过 ${plain(suite.gates?.task_cap ?? 0.03, 2)}（单任务否决）。`
            : "每个版本每个任务只有 1 个回合时，单任务否决不起作用。");
      }
      const c1 = suite?.gates?.test === "signed_rank" && (suite.train?.length || 0) >= 3
        ? (rankCritical(suite, 1) ?? signedRankCritical(suite.train.length, 1 - (suite.gates?.confidence ?? 0.95)))
        : null;
      if (c1 !== null && c1 >= 0 && rankCritical(suite, k) !== null) {
        return `${head}${k || 1} 个候选时，这个任务组的训练任务太少，符号秩检验通不过；请减少每代的候选数。`;
      }
      if (suite.train.length < 3) return `${head}训练任务少于 3 个时，区间只反映任务内的随机差异，算不上真正的检验。`;
      return `${head}${c1 !== null && c1 < 0 ? "训练任务数不足以运行符号秩检验，自动回退为" : "采纳看"}各训练任务增益的 t 区间：区间下限大于 0、平均增益也超过门槛，才算可信。在一个已经不错的版本附近，`
        + "各任务增益的差别主要来自任务本身，所以训练任务越多，越小的增益也能确认；同一任务多跑几次帮助不大。";
    }
    const DOMAIN_LABELS = {
      greenhouse: "温室气候",
      microcosm: "微宇宙藻类群落",
      aquatics: "水体生态",
      hydrology: "水库水文",
      bioreactor: "污水生物反应器",
    };
    const domainLabel = (key) => DOMAIN_LABELS[key] || key;
    const SUITE_DISPLAY = {
      "ecology.control.cross_domain@2": "双域综合 · 温室 + 微宇宙（@2 物理孔隔离）",
      "ecology.world_model.4domain@2": "4 域综合 · 跨生态世界模型（@2 物理孔隔离）",
      "ecology.world_model.5domain@2": "5 域旗舰综合 · 跨生态世界模型（@2 物理孔隔离）",
      "greenhouse.control.climate@1": "温室气候 · 可控世界模型",
      "microcosm.control.world_model@2": "微宇宙藻类群落 · 可控世界模型（@2 物理孔隔离）",
      "aquatics.usgs.hourly@1": "USGS 河流水质 · 小时级",
      "aquatics.neon.daily@1": "NEON 湖泊生态 · 日级+GEFS",
      "hydrology.resopsus.control@1": "ResOpsUS 水库调度 · 可控世界模型",
      "ecology.control.cross_domain@1": "双域综合 · 温室 + 微宇宙（旧版 @1）",
      "ecology.world_model.4domain@1": "4 域综合 · 跨生态世界模型（旧版 @1）",
      "ecology.world_model.5domain@1": "5 域旗舰综合 · 跨生态世界模型（旧版 @1）",
      "microcosm.control.world_model@1": "微宇宙藻类群落 · 可控世界模型（旧版 @1）",
      "greenhouse.control.compact@1": "温室气候 · 可控世界模型 · 精简变体",
      "greenhouse.wide.climate@2": "温室气候 · 旧版纯历史 v1 · 符号秩",
      "microcosm.community@1": "微宇宙藻类群落 · 旧版纯历史 v1",
      "ecology.cross_domain@1": "双域综合 · 旧版纯历史 v1",
      "ecology.all@1": "全量双域 · 旧版纯历史 v1",
      "greenhouse.climate@1": "温室气候 · 旧版纯历史 v1 · 早期小集",
      "greenhouse.wide.climate@1": "温室气候 · 旧版纯历史 v1 · 早期 t 区间",
    };
    const SUITE_ORDER = [
      "ecology.control.cross_domain@2",
      "ecology.world_model.4domain@2",
      "ecology.world_model.5domain@2",
      "greenhouse.control.climate@1",
      "microcosm.control.world_model@2",
      "aquatics.usgs.hourly@1",
      "aquatics.neon.daily@1",
      "hydrology.resopsus.control@1",
      "ecology.control.cross_domain@1",
      "ecology.world_model.4domain@1",
      "ecology.world_model.5domain@1",
      "microcosm.control.world_model@1",
      "greenhouse.control.compact@1",
      "greenhouse.wide.climate@2",
      "microcosm.community@1",
      "ecology.cross_domain@1",
      "ecology.all@1",
      "greenhouse.climate@1",
      "greenhouse.wide.climate@1",
    ];
    const isCompactSuite = (suite) => /(?:^|\.)compact(?:@|$)/i.test(String(suite?.id || ""));
    const isLegacyOrVariantSuite = (suite) => {
      if (!suite) return false;
      if (suite.is_legacy === true || suite.known_future === false) return true;
      return isCompactSuite(suite);
    };
    const isMultiDomainSuite = (suite) => {
      if (typeof suite?.is_multi_domain === "boolean") return suite.is_multi_domain;
      if (Array.isArray(suite?.domains)) return suite.domains.length > 1;
      return false;
    };
    const suiteDisplayName = (suite) => (suite ? (SUITE_DISPLAY[suite.id] || suite.title || suite.id) : "");
    function suiteOptionLabel(suite) {
      const name = suiteDisplayName(suite);
      const trainN = (suite?.train || []).length;
      const holdN = suite?.holdout_tasks ?? 0;
      const readyText = suite?.data_ready === true ? "· 已就绪" : suite?.data_ready === false ? "· 需拉取数据" : "";
      return `${name}（${trainN} 训 / ${holdN} 留）${readyText}`;
    }
    function groupSuites(suites) {
      const sortItems = (items) => [...items].sort((a, b) => {
        const ra = a?.data_ready === true ? 0 : 1;
        const rb = b?.data_ready === true ? 0 : 1;
        if (ra !== rb) return ra - rb;
        const oa = SUITE_ORDER.indexOf(a?.id);
        const ob = SUITE_ORDER.indexOf(b?.id);
        const ka = oa === -1 ? 999 : oa;
        const kb = ob === -1 ? 999 : ob;
        if (ka !== kb) return ka - kb;
        return String(a?.id || "").localeCompare(String(b?.id || ""));
      });
      const multi = [];
      const single = [];
      const legacy = [];
      for (const item of (suites || [])) {
        if (isLegacyOrVariantSuite(item)) legacy.push(item);
        else if (isMultiDomainSuite(item)) multi.push(item);
        else single.push(item);
      }
      return { multi: sortItems(multi), single: sortItems(single), legacy: sortItems(legacy) };
    }
    function pickDefaultSuite(suites) {
      const list = Array.isArray(suites) ? suites : [];
      if (!list.length) return null;
      const crossV2 = list.find((item) => item.id === "ecology.control.cross_domain@2" && item.data_ready === true);
      if (crossV2) return crossV2;
      const crossV1 = list.find((item) => item.id === "ecology.control.cross_domain@1" && item.data_ready === true && item.is_legacy !== true);
      if (crossV1) return crossV1;
      const { multi, single } = groupSuites(list);
      const readyModern = [...multi, ...single].find((item) => item.data_ready === true && item.known_future === true)
        || list.find((item) => item.data_ready === true && item.known_future === true && item.is_legacy !== true)
        || list.find((item) => item.data_ready === true && item.known_future === true);
      if (readyModern) return readyModern;
      return list.find((item) => item.recommended) || list[0];
    }
    function fetchHintsForDatasets(missing) {
      const list = Array.isArray(missing) ? missing : [];
      if (!list.length) return [];
      const cmds = [];
      const add = (text) => { if (text && !cmds.includes(text)) cmds.push(text); };
      const hasUsgs = list.some((id) => String(id).includes("usgs"));
      const hasNeon = list.some((id) => String(id).includes("neon"));
      if (hasUsgs && hasNeon) {
        add("python -m ecogym.domains.aquatics.fetch --dataset all --include-gefs");
      } else if (hasUsgs) {
        add("python -m ecogym.domains.aquatics.fetch --dataset usgs");
      } else if (hasNeon) {
        add("python -m ecogym.domains.aquatics.fetch --dataset neon --include-gefs");
      }
      if (list.some((id) => String(id).includes("resopsus"))) {
        add("python -m ecogym.domains.hydrology.fetch");
      }
      if (list.some((id) => String(id).includes("jena"))) {
        add("python -m ecogym.domains.bioreactor.fetch");
      }
      if (list.some((id) => String(id).startsWith("agc_"))) {
        add("将 AGC 温室数据解压至 $ECOGYM_DATA_ROOT/greenhouse/（默认 ~/.ecogym/data/greenhouse/）");
      }
      if (!cmds.length) {
        add("请将缺失数据集放置到 $ECOGYM_DATA_ROOT（默认 ~/.ecogym/data）对应目录");
      }
      return cmds;
    }
    function cleanTargetLabel(raw) {
      return String(raw || "")
        .replace(/\s*[（(]仅\s*[^）)]+[）)]/g, "")
        .replace(/\s*[（(]百万立方米[）)]/g, "")
        .replace(/\s*log1p\([^)]*\)/gi, "")
        .trim();
    }
    function summarizeTargets(suite, catalog) {
      let raw = Array.isArray(suite?.target_labels) && suite.target_labels.length ? suite.target_labels : [];
      if (!raw.length) {
        const seen = new Set();
        const collected = [];
        for (const ref of (suite?.train || [])) {
          const task = taskInfo(catalog, ref);
          for (const tg of (task?.targets || [])) {
            const lbl = tg.label || tg.name;
            if (lbl && !seen.has(lbl)) { seen.add(lbl); collected.push(lbl); }
          }
        }
        raw = collected;
      }
      if (!raw.length) return "";
      const cleaned = [...new Set(raw.map(cleanTargetLabel).filter(Boolean))];
      if (cleaned.length <= 6) return cleaned.join("、");
      const species = cleaned.filter((lbl) => lbl.includes("对数密度"));
      if (species.length >= 3) {
        const out = [];
        let inserted = false;
        for (const lbl of cleaned) {
          if (lbl.includes("对数密度")) {
            if (!inserted) {
              out.push(`${species.length} 种微藻群落对数密度`);
              inserted = true;
            }
          } else {
            out.push(lbl);
          }
        }
        return out.join("、");
      }
      return cleaned.join("、");
    }
    function parseStepSeconds(step) {
      const m = String(step || "").trim().match(/^(\d+)\s*([a-zA-Z]+)$/);
      if (!m) return null;
      const count = Number(m[1]);
      if (!Number.isFinite(count) || count <= 0) return null;
      const u = m[2].toLowerCase();
      const mult =
        (u === "s" || u === "sec" || u === "secs" || u === "second" || u === "seconds") ? 1
        : (u === "m" || u === "min" || u === "mins" || u === "minute" || u === "minutes") ? 60
        : (u === "h" || u === "hr" || u === "hrs" || u === "hour" || u === "hours") ? 3600
        : (u === "d" || u === "day" || u === "days") ? 86400
        : (u === "w" || u === "wk" || u === "wks" || u === "week" || u === "weeks") ? 604800
        : null;
      return mult === null ? null : count * mult;
    }
    function formatStepHorizonUnit(step) {
      const secs = parseStepSeconds(step);
      if (secs === 86400) return " 天";
      if (secs === 3600) return "h";
      if (secs === 60) return "min";
      if (secs === 1) return "s";
      if (secs === 604800) return " 周";
      return " 步";
    }
    function formatStepsHorizons(suite, catalog) {
      const byStep = new Map();
      for (const ref of (suite?.train || [])) {
        const task = taskInfo(catalog, ref);
        if (!task?.step) continue;
        if (!byStep.has(task.step)) byStep.set(task.step, new Set());
        for (const hz of (task.horizons || [])) byStep.get(task.step).add(hz);
      }
      if (byStep.size > 0) {
        const keys = [...byStep.keys()].sort((a, b) => {
          const sa = parseStepSeconds(a);
          const sb = parseStepSeconds(b);
          const ka = sa === null ? Number.POSITIVE_INFINITY : sa;
          const kb = sb === null ? Number.POSITIVE_INFINITY : sb;
          return (ka - kb) || a.localeCompare(b);
        });
        return keys.map((step) => {
          const hzs = [...byStep.get(step)].sort((a, b) => a - b);
          const unit = formatStepHorizonUnit(step);
          return hzs.length ? `${step}（${hzs.join(" / ")}${unit}）` : step;
        }).join(" + ");
      }
      const steps = Array.isArray(suite?.steps) ? suite.steps : [];
      const horizons = Array.isArray(suite?.horizons) ? suite.horizons : [];
      if (steps.length === 1 && horizons.length) {
        const step = steps[0];
        const unit = formatStepHorizonUnit(step);
        return `${step}（${horizons.join(" / ")}${unit}）`;
      }
      const parts = [];
      if (steps.length) parts.push(steps.join(" / "));
      if (horizons.length) parts.push(`时距 ${horizons.join(" / ")} 步`);
      return parts.join(" · ");
    }
    function SuiteFetchHint({ missing, trainMissing, holdoutMissing }) {
      const list = Array.isArray(missing) ? missing : [];
      if (!list.length) return null;
      const cmds = fetchHintsForDatasets(list);
      const onlyHoldout = Array.isArray(trainMissing) && trainMissing.length === 0
        && Array.isArray(holdoutMissing) && holdoutMissing.length > 0;
      const heading = onlyHoldout ? "需先拉取留出 / LODO 验证数据：" : "需先拉取数据：";
      return h("div", { className: "eg-suite-fetch" },
        h("div", null, h("b", null, heading), list.join("、")),
        cmds.length ? h("div", { className: "eg-suite-fetch-cmds" },
          cmds.map((cmd) => h("div", { key: cmd }, h("code", null, cmd)))) : null);
    }
    function formatSuiteDomains(suite) {
      const domainNames = Array.isArray(suite?.domains) && suite.domains.length
        ? suite.domains.map(domainLabel).join("、")
        : "";
      if (!domainNames) return "";
      const lodoNames = Array.isArray(suite?.lodo_domains) && suite.lodo_domains.length
        ? suite.lodo_domains.map(domainLabel).join("、")
        : "";
      return lodoNames ? `${domainNames}（留出含 LODO 零样本未见域：${lodoNames}）` : domainNames;
    }
    function SuiteSummaryBox({ suite, catalog, style }) {
      if (!suite) return null;
      const trainN = (suite.train || []).length;
      const holdN = suite.holdout_tasks ?? 0;
      const domainSummary = formatSuiteDomains(suite);
      const stepHorizonText = formatStepsHorizons(suite, catalog);
      const targetText = summarizeTargets(suite, catalog);
      const facts = [];
      if (domainSummary) facts.push(["覆盖领域", domainSummary]);
      facts.push(["任务规模", `训练 ${trainN} 个 / 留出 ${holdN} 个（留出只在最后验证时运行）`]);
      if (stepHorizonText) facts.push(["步长与时距", stepHorizonText]);
      if (targetText) facts.push(["预测目标", targetText]);
      return h("div", { className: "eg-suite-box", style },
        h("div", { className: "eg-suite-head" },
          h("span", { className: "eg-suite-name" }, suiteDisplayName(suite)),
          suite.known_future === true ? h(Tag, { tone: "info" }, "可控世界模型（含未来控制/预报）")
            : suite.known_future === false ? h(Tag, { tone: "neutral" }, "旧版纯历史观测（v1）") : null,
          isCompactSuite(suite) ? h(Tag, { tone: "neutral" }, "精简变体") : null,
          suite.has_probes === true ? h(Tag, { tone: "neutral" }, "含物理探针") : null,
          suite.data_ready === true ? h(Tag, { tone: "success" }, "数据已就绪，可直接启动")
            : suite.data_ready === false ? h(Tag, { tone: "warning" }, "需先拉取数据") : null,
          h("span", { className: "eg-faint" }, h(Mono, null, suite.id))),
        h("dl", { className: "eg-suite-facts" },
          facts.flatMap(([k, v]) => [h("dt", { key: `k-${k}` }, k), h("dd", { key: `v-${k}` }, v)])),
        suite.data_ready === false ? h(SuiteFetchHint, {
          missing: suite.missing_datasets,
          trainMissing: suite.train_missing_datasets,
          holdoutMissing: suite.holdout_missing_datasets,
        }) : null);
    }
    function NewEvolution({ go, catalog, catalogError }) {
      if (!catalog) return h(CatalogPending, { error: catalogError, text: "正在读取任务组…" });
      return h(NewEvolutionForm, { go, catalog });
    }

    function NewEvolutionForm({ go, catalog }) {
      const SAVED_SCHEMA = 6;
      const suites = catalog?.suites || [];
      const defaults = { ...MODEL_TOOL_DEFAULTS, ...(catalog?.evolve_defaults || {}) };
      const routes = useModelRoutes(catalog);
      const recommended = pickDefaultSuite(suites);
      const buildInitialValues = (rawSaved = null) => {
        let saved = rawSaved;
        if (saved === null) {
          try {
            saved = JSON.parse(localStorage.getItem(SAVED) || "{}") || {};
          } catch {
            saved = {};
          }
        }
        if (Number(saved._schema || 0) !== SAVED_SCHEMA) {
          saved = {};
        }
        const chosen = suites.find((item) => item.id === saved.suite) || recommended;
        const fieldKeys = [...new Set([...Object.keys(defaults), "evolver_models"])];
        const start = { suite: chosen?.id || "", label: "",
          ...Object.fromEntries(fieldKeys.map((key) => {
            const raw = saved[key] ?? defaults[key] ?? "";
            if (key === "enabled_models") return [key, normalizeIdList(raw)];
            return [key, Array.isArray(raw) ? raw.join(", ") : raw];
          })) };
        if (start.method_research === "supplied" && !catalog?.method_registry_available) {
          start.method_research = defaults.method_research;
        }
        // the episodes per task the suite is designed for, unless the saved form was for this suite
        if (chosen?.repeats && !(saved.suite === chosen.id && saved.repeats)) start.repeats = chosen.repeats;
        return { ...start, model: modelRef(start.model), evolver_model: modelRef(start.evolver_model) };
      };
      const [values, setValues] = useState(() => buildInitialValues());
      const [busy, setBusy] = useState(false);
      const [problem, setProblem] = useState("");
      const [probedModelTools, setProbedModelTools] = useState(null);
      const [showLegacySuites, setShowLegacySuites] = useState(false);
      const resetDefaults = () => {
        try { localStorage.removeItem(SAVED); } catch {}
        setShowLegacySuites(false);
        setValues((old) => buildInitialValues({
          _schema: SAVED_SCHEMA, model: old.model, evolver_model: old.evolver_model, evolver_models: old.evolver_models,
        }));
        toast("已恢复推荐默认配置（保留模型选择）");
      };
      const minStage = minStageMinutes(catalog);
      const set = (key) => (event) => {
        const value = event.target.value;
        setValues((old) => {
          const next = { ...old, [key]: value };
          const picked = key === "suite" ? suites.find((item) => item.id === value) : null;
          if (picked?.repeats) next.repeats = picked.repeats; // another suite: its own design
          // each relay stage's evolver needs minStage minutes (relay.MIN_STAGE_MINUTES, default 20): give it the time it asks for
          const stages = key === "relay_stages" ? Number(value) || 1 : 1;
          if (stages > 1 && (Number(old.evolver_minutes) || 0) < minStage * stages) next.evolver_minutes = String(minStage * stages);
          return next;
        });
      };
      const suite = suites.find((item) => item.id === values.suite);
      const runnable = routes.filter((item) => item.runnable).length;
      const fallback = catalog?.models?.dsh_default;
      const modelsHint = `可选 DSH 设置里的全部提供方（${catalog?.models?.settings || "~/.dsh/profiles/web/cordis.patch.yml"}），共 ${runnable} 个可用。`
        + "模型调用经 ecogym 的本机网关转发：真实密钥留在本机，沙箱里只有一次性令牌，每次调用都记入轨迹。"
        + (fallback ? ` DSH 自己的默认模型是 ${fallback.provider}/${fallback.model}。` : "");
      const n = suite?.train?.length || 0;
      const g = Math.max(0, Math.trunc(Number(values.generations) || 0));
      const k = Math.max(0, Math.trunc(Number(values.candidates) || 0));
      const r = Math.max(0, Math.trunc(Number(values.repeats) || 0));
      const c = Math.max(1, Math.trunc(Number(values.concurrency) || 1));
      const m = Number(values.minutes) || 0;
      const em = Number(values.evolver_minutes) || 0;
      const slowModel = /sage|reasoner|\bpro\b|r1|o1|o3|opus|thinking/i.test(String(values.model || ""));
      const budgetWarn = m > 0 && m < 15
        ? `当前每回合仅 ${m} 分钟，容易频繁「到时结束」并丢失未提交进展，建议设为 ≥ 20–30 分钟。`
        : slowModel && m > 0 && m < 25
          ? `当前研究模型（${values.model}）单步推理较慢，${m} 分钟通常只够 10–20 步，建议每回合 ≥ 30 分钟、每代评审 ≥ 45 分钟。`
          : em > 0 && em < 30
            ? `当前每代评审仅 ${em} 分钟，复杂代次或慢模型易在检查候选前超时，建议 ≥ 45 分钟。`
            : "";
      const concurrencyWarn = c > 16
        ? `当前同时运行 ${c} 个回合（> 16），过高并发易触发模型服务商 RPM 限流（HTTP 429）与本机排队积压，建议控制在 4–16 以内。`
        : "";
      const rsWanted = Math.max(1, Number(values.relay_stages) || 1);
      const rs = relayCount(values, minStage);
      const conf = suite?.gates?.confidence ?? 0.95;
      const isSignedRank = suite?.gates?.test === "signed_rank" && n >= 3;
      const srCrit1 = isSignedRank ? (rankCritical(suite, 1) ?? signedRankCritical(n, 1 - conf)) : null;
      const srActive = isSignedRank && srCrit1 !== null && srCrit1 >= 0;
      const finalK = k > 0 && rs > 1
        ? effectiveRelayFinalists(k, {
          tasks: n,
          test: suite?.gates?.test,
          confidence: conf,
          criticalTable: suite?.signed_rank_critical,
        })
        : k;
      const srCritRaw = srActive && k >= 1
        ? (rankCritical(suite, k) ?? signedRankCritical(n, (1 - conf) / k))
        : null;
      const srCrit = srActive && finalK >= 1
        ? (rankCritical(suite, finalK) ?? signedRankCritical(n, (1 - conf) / finalK))
        : null;
      const beamW = Math.max(1, Math.min(4, Math.trunc(Number(values.beam_width) || 1)));
      const rcManual = Math.max(0, Math.trunc(Number(values.relay_candidates) || 0));
      const rbManual = Math.max(0, Math.trunc(Number(values.relay_batch) || 0));
      const rc = rs > 1 ? effectiveRelayCandidates(k, rcManual, beamW) : 0;
      const rb = rs > 1
        ? (rbManual > 0
          ? Math.min(n, Math.max(1, rbManual))
          : (n ? Math.max(1, Math.ceil(n / rs)) : 0))
        : 0;
      const candGateWarn = srCritRaw !== null && srCritRaw < 0
        ? {
          tone: "danger",
          quickFix: true,
          text: `当前每代终审候选数为 ${k}，超过 ${n} 个训练任务的符号秩检验上限，任何候选都无法通过采纳门槛${rs > 1 ? "（启动前校验按此配置值检查）" : ""}；请将「每代终审候选数」调小。`,
        }
        : srActive && rs > 1 && finalK < k && srCrit !== null && srCrit > 0
          ? {
            tone: "info",
            quickFix: false,
            text: `已开启 ${rs} 阶段接力进化：每阶段仍探索 ${rc} 个候选，但进入全量终审时后端会自动把候选数从 ${k} 上限收敛为 ${finalK} 个（${n} 个任务符号秩 c = ${srCrit}），避免 Bonferroni 悬崖。`,
          }
          : srCrit === 0
            ? {
              tone: "warning",
              quickFix: k > 1,
              text: k > 1
                ? `当前每代终审候选数为 ${k}，Bonferroni 校正会把 ${n} 个训练任务的符号秩门槛收紧为「${n}/${n} 全部更好」（c = 0），单个任务的随机波动就会挡下高分候选。建议终审候选设为 1–2 个，并用「2 阶段接力进化」探索更多候选（不增加 Bonferroni 惩罚）。`
                : `当前任务组仅有 ${n} 个训练任务，即使每代 1 个终审候选，符号秩门槛仍要求「${n}/${n} 全部更好」（c = 0），单个任务的随机波动就会挡下高分候选。`,
            }
            : null;
      const reuseInc = values.reuse_incumbent === true || values.reuse_incumbent === "true";
      const finalArms = reuseInc ? finalK : (finalK + 1);
      const relayEpsPerGen = rs > 1 ? rs * rb * rc : 0;
      const episodes = n * r + g * (n * r * finalArms + relayEpsPerGen);
      const branchSlotCap = rs > 1 ? rc : k;
      const stage1Branches = beamW > 1 && branchSlotCap >= 2 ? Math.min(beamW, branchSlotCap) : 1;
      const stage2Budget = rs > 1 && beamW > 1 && rc >= 2 ? Math.max(1, rc - 1) : branchSlotCap;
      const stage2Branches = beamW > 1 && stage2Budget >= 2 ? Math.min(beamW, stage2Budget) : 1;
      const evolverSessions = g > 0
        ? (rs > 1
          ? (1 + (rs - 1) * stage2Branches) + Math.max(0, g - 1) * (stage1Branches + (rs - 1) * stage2Branches)
          : (stage1Branches > 1 ? 1 + Math.max(0, g - 1) * stage1Branches : g))
        : 0;
      const relayHoursPerGen = rs > 1 ? (rs * Math.ceil((rb * rc) / c) * m) / 60 : 0;
      const hours = (Math.ceil((n * r) / c) * m + g * ((Number(values.evolver_minutes) || 0) + Math.ceil((n * r * finalArms) / c) * m)) / 60 + g * relayHoursPerGen;
      const budget = episodes * (Number(values.tokens) || 0) + g * (Number(values.evolver_tokens) || 0);
      const field = (key, label, attrs = {}, note = "") => h("label", { className: "eg-field", key },
        h("span", null, label), h("input", { className: "eg-input", value: values[key] ?? "", onChange: set(key), ...attrs }),
        note ? h("small", null, note) : null);
      const trainNotReady = suite?.train_data_ready === false
        || (suite?.train_data_ready === undefined && suite?.data_ready === false);
      const suiteMissing = Array.isArray(suite?.missing_datasets) ? suite.missing_datasets : [];
      const trainMissing = Array.isArray(suite?.train_missing_datasets) && suite.train_missing_datasets.length
        ? suite.train_missing_datasets
        : suiteMissing;
      const holdoutMissing = Array.isArray(suite?.holdout_missing_datasets) ? suite.holdout_missing_datasets : [];
      const holdoutNotReady = !trainNotReady && (suite?.holdout_data_ready === false || holdoutMissing.length > 0);
      const suiteFetchCmds = trainNotReady ? fetchHintsForDatasets(trainMissing.length ? trainMissing : suiteMissing) : [];
      const holdoutFetchCmds = holdoutNotReady ? fetchHintsForDatasets(holdoutMissing) : [];
      const submit = async (event) => {
        event?.preventDefault?.();
        if (busy) return;
        setProblem("");
        if (!values.suite) return setProblem("请选择任务组");
        if (trainNotReady) {
          const missList = trainMissing.length ? trainMissing : suiteMissing;
          const missText = missList.length ? `（缺失：${missList.join("、")}）` : "";
          const cmdText = suiteFetchCmds.length ? ` 请先运行：${suiteFetchCmds.join(" ; ")}` : "";
          return setProblem(`当前任务组本地训练数据尚未就绪${missText}。${cmdText}`);
        }
        const mtEnabled = values.model_tools_enabled === true || values.model_tools_enabled === "true";
        const mtPretrained = values.model_pretrained_enabled === true || values.model_pretrained_enabled === "true";
        const mtTraining = values.model_training_enabled === true || values.model_training_enabled === "true";
        if (mtEnabled && !mtPretrained && !mtTraining) {
          return setProblem("已开启预测模型工具模式，请至少启用「Mode B 自主模型工具」或「可选消融：启用预置外部基座封装」之一");
        }
        const body = { suite: values.suite, label: values.label.trim() };
        for (const key of new Set([...Object.keys(defaults), "evolver_models"])) {
          if (key === "enabled_models") {
            body[key] = normalizeIdList(values[key]);
            continue;
          }
          if (typeof defaults[key] === "boolean") {
            body[key] = values[key] === true || values[key] === "true";
            continue;
          }
          if (key === "evolver_models" || Array.isArray(defaults[key])) {
            const items = [...new Set(
              (Array.isArray(values[key]) ? values[key] : String(values[key] ?? "").split(/[,，]/))
                .map((part) => String(part).trim()).filter(Boolean)
            )];
            if (items.length) body[key] = items;
            continue;
          }
          const value = String(values[key] ?? "").trim();
          if (value !== "") body[key] = typeof defaults[key] === "number" ? Number(value) : value;
        }
        if (mtEnabled) {
          if (body.enabled_models.length > 0) {
            const liveMt = probedModelTools || catalog?.model_tools || null;
            const mtGroups = (Array.isArray(liveMt?.groups) && liveMt.groups.length)
              ? liveMt.groups
              : FALLBACK_MODEL_TOOL_GROUPS;
            const catById = new Map();
            const infoById = new Map();
            for (const g of mtGroups) {
              for (const m of (g.models || [])) {
                catById.set(m.id, g.category);
                infoById.set(m.id, m);
              }
            }
            const unknownSelected = body.enabled_models.filter((id) => !infoById.has(id));
            if (unknownSelected.length > 0) {
              return setProblem(`已勾选包含未知模型 ID：${unknownSelected.join("、")}，请点击「清空勾选」后再启动`);
            }
            const unsupportedSelected = body.enabled_models.filter((id) => {
              const info = infoById.get(id);
              return info && (info.supported === false || info.status === "unsupported");
            });
            if (unsupportedSelected.length > 0) {
              return setProblem(`已勾选包含当前版本暂不支持的模型：${unsupportedSelected.join("、")}，请取消勾选后再启动`);
            }
            const hasActive = body.enabled_models.some((id) => {
              const info = infoById.get(id);
              if (info && (info.supported === false || info.status === "unsupported")) return false;
              const cat = catById.get(id);
              if (cat === "pretrained") return mtPretrained;
              if (cat === "trainer") return mtTraining;
              return true;
            });
            if (!hasActive) {
              return setProblem("已勾选的模型均属于当前关闭的类别，请调整模型勾选或重新开启对应类别开关");
            }
          }
          if (!Number.isFinite(body.model_train_seconds) || body.model_train_seconds <= 0) {
            return setProblem("单次独立训练时限必须是大于 0 的数字");
          }
          if (!Number.isInteger(body.model_max_trains_per_gen) || body.model_max_trains_per_gen < 0) {
            return setProblem("每代最大独立训练次数必须是非负整数");
          }
        } else {
          body.model_acquire_enabled = false;
        }
        const savedDraft = {
          ...body,
          ...(mtEnabled
            ? {}
            : { model_acquire_enabled: values.model_acquire_enabled === true || values.model_acquire_enabled === "true" }),
          label: undefined,
          _schema: SAVED_SCHEMA,
        };
        try { localStorage.setItem(SAVED, JSON.stringify(savedDraft)); } catch {}
        setBusy(true);
        try {
          const started = await api(Api.evolutions, { body });
          toast(`已开始进化 ${started.run_id}`);
          go({ page: "evolution", id: started.run_id });
        } catch (failure) {
          setProblem(failure.message);
          setBusy(false);
        }
      };
      const checked = (key) => values[key] === true || values[key] === "true";
      const check = (key, label) => h("label", { className: "eg-check", key },
        h("input", { type: "checkbox", checked: checked(key), onChange: (event) => setValues((old) => ({ ...old, [key]: event.target.checked })) }), label);
      const estimate = `最多 ${episodes} 个回合（每代固定 ≤ ${n * r * finalArms + relayEpsPerGen} 回合${reuseInc ? "，已复用在任" : ""}${beamW > 1 ? `，Top-${beamW} 束宽` : ""}${rs > 1 ? `，含 ${rs} 阶段接力 ${relayEpsPerGen} 回合${finalK < k ? `、终审上限 ${finalK} 候选` : ""}` : ""}）和 ${evolverSessions} 次评审轮次，约 ${hours.toFixed(1)} 小时，计费 token 上限约 ${(budget / 1e6).toFixed(0)}M。`;
      const harnessHint = String(values.harness || "").trim() === "latest"
        ? "⚠ 当前填为 latest（将继承以往运行的最新采纳版本，非独立实验）；常规独立实验建议保持默认 seed"
        : "seed（默认：每次独立从最原始自带版本开始进化）；如需续跑也可填 latest 或以往采纳版本的摘要前缀";
      const { multi: multiSuites, single: singleSuites, legacy: legacySuites } = groupSuites(suites);
      const showLegacyGroup = legacySuites.length > 0 && (showLegacySuites || isLegacyOrVariantSuite(suite));
      return h("form", { onSubmit: submit },
        h("button", { type: "button", className: "eg-back", onClick: () => go({ page: null }) }, "← 全部进化运行"),
        h(PageHead, { title: "新建 Harness 进化", text: "第 0 代先让起点 Harness 在每个训练任务上跑一遍，作为基线。之后每一代，评审智能体读完成绩和过程，改出几个候选；候选和在任版本在每个训练任务上同时跑，只有可信地更好才换上。运行在后台进行，关闭页面不影响。" },
          h(Button, { type: "button", onClick: resetDefaults }, "恢复推荐默认")),
        h(Card, { title: "1. 进化什么", hint: suite ? "按单领域或跨领域综合选择任务组，已就绪的数据集排在前面。" : "没有可用的任务组。" },
          h("div", { className: "eg-form" },
            h("div", { style: { gridColumn: "span 2", display: "flex", flexDirection: "column", gap: "6px", minWidth: 0 } },
              h("label", { className: "eg-field" }, h("span", null, "任务组"),
                h("select", { className: "eg-input", name: "suite", value: values.suite, onChange: set("suite") },
                  multiSuites.length ? h("optgroup", { label: "综合总任务组（多领域联合进化）" },
                    multiSuites.map((item) => h("option", { key: item.id, value: item.id }, suiteOptionLabel(item)))) : null,
                  singleSuites.length ? h("optgroup", { label: "单领域任务组（一域一组）" },
                    singleSuites.map((item) => h("option", { key: item.id, value: item.id }, suiteOptionLabel(item)))) : null,
                  showLegacyGroup ? h("optgroup", { label: "历史旧版（v1 / @1）与精简变体（对照用）" },
                    legacySuites.map((item) => h("option", { key: item.id, value: item.id }, suiteOptionLabel(item)))) : null)),
              legacySuites.length ? h("label", { className: "eg-check", style: { fontSize: "12px", color: "var(--dsw-alias-label-secondary)" } },
                h("input", {
                  type: "checkbox",
                  name: "show_legacy_suites",
                  checked: showLegacySuites,
                  onChange: (event) => setShowLegacySuites(event.target.checked),
                }),
                `显示历史旧版（v1 纯历史 / @1）与精简变体（+${legacySuites.length}）`) : null),
            field("harness", "起点 Harness", { autoComplete: "off" }, harnessHint),
            suite ? h(SuiteSummaryBox, { suite, catalog, style: { gridColumn: "1 / -1" } }) : null,
            h("label", { className: "eg-field", style: { gridColumn: "1 / -1" } }, h("span", null, "标签（可选）"),
              h("input", { className: "eg-input", maxLength: 200, value: values.label, onChange: set("label"), placeholder: "说明这次运行，例如：双域综合，10 代 × 2 个候选，低负载" }))),
          suite ? h(Details, { summary: "这个任务组怎样决定采纳" }, hint(designText(suite, srCritRaw !== null && srCritRaw < 0 ? k : finalK, r)),
            suite.notes ? h("p", { className: "eg-hint", style: { whiteSpace: "pre-wrap" } }, suite.notes) : null) : null,
          suite && n > 0 ? h(Details, { summary: `包含的训练任务明细（${n} 个）` },
            h("p", { className: "eg-hint", style: { marginTop: "6px" } }, suite.train.map((task) => taskShort(catalog, task)).join("、"))) : null),
        h(Card, { title: "2. 进化多久、多快" },
          h("div", { className: "eg-form" },
            field("generations", "代数", { type: "number", min: 1, max: 30, step: 1 }, "代数越多，找到改进的机会越多"),
            field("candidates", "每代终审候选数", { type: "number", min: 1, max: 6, step: 1 }, "进入全量门控的候选数；多个候选时门槛按 Bonferroni 加严"),
            field("minutes", "每个回合的分钟数", { type: "number", min: 1, step: 5 }, "按机器醒着的工作时间计；上限而非死等，上游卡顿/排队会自动顺延补偿"),
            field("evolver_minutes", "每代评审分钟数", { type: "number", min: 1, step: 5 }, "读证据、批量试模板与生成候选的预算（快模型可提前结束）"),
            h("label", { className: "eg-field" }, h("span", null, "Top-K 束进化宽度（K）"),
              h("select", { className: "eg-input", value: String(values.beam_width ?? 1), onChange: set("beam_width") },
                h("option", { value: "1" }, "关闭（K = 1，单主干）"),
                h("option", { value: "2" }, "Top-2 精英束（推荐：每代保留最好 2 个各自独立进化）"),
                h("option", { value: "3" }, "Top-3 精英束（3 路并行谱系）"),
                h("option", { value: "4" }, "Top-4 精英束（上限 4 路）")),
              h("small", null, "每代从「旧精英 ∪ 新候选」中只保留最好的 Top-K 个互异版本，并把固定候选数分配给这 K 个父代独立进化，绝不无限膨胀。")),
            h("label", { className: "eg-field" }, h("span", null, "代内小批接力进化"),
              h("select", { className: "eg-input", value: String(values.relay_stages ?? 1), onChange: set("relay_stages") },
                h("option", { value: "1" }, "关闭（单段全量）"),
                h("option", { value: "2" }, "2 阶段接力（互补子集快筛 → 优胜接力 → 全量终审）"),
                h("option", { value: "3" }, "3 阶段接力（更密迭代：3 轮小批接力 → 全量终审）")),
              h("small", null, rsWanted > rs
                ? `每阶段的评审至少要 ${minStage} 分钟：每代评审 ${Number(values.evolver_minutes) || 0} 分钟时按 ${rs > 1 ? `${rs} 阶段` : "单段全量"}运行（请调大每代评审分钟数）`
                : "在单代内部并行多候选快筛并基于优胜版本接力迭代，最后仅选最优者进入全量门控，不增加 Bonferroni 惩罚；评审时间按阶段均分")),
            rs > 1 ? field("relay_candidates", "每接力阶段候选数（0 = 自动）", { type: "number", min: 0, max: 6, step: 1 },
              rcManual > 0 && beamW > 1 && rc < beamW + 1
                ? `当前为 ${rc} 个并行候选（⚠ Top-${beamW} 束进化在阶段 2+ 须预留 1 槽携带上段优胜者，将缩减束宽；建议设 0 自动或 ≥ ${beamW + 1}）`
                : `当前自动为 ${rc} 个并行候选`) : null,
            rs > 1 ? field("relay_batch", "每接力阶段抽样任务数（0 = 自动）", { type: "number", min: 0, max: Math.max(1, n), step: 1 },
              `当前自动分层均分为每阶段 ${rb} 个任务`) : null),
          candGateWarn ? h(Alert, { tone: candGateWarn.tone },
            h("div", null, candGateWarn.text),
            candGateWarn.quickFix ? h("div", { className: "eg-actions", style: { marginTop: "8px" } },
              h(Button, {
                variant: "outline",
                onClick: () => setValues((old) => {
                  const stages = Math.max(2, Number(old.relay_stages) || 2);
                  const keepExplore = Math.max(
                    Number(old.relay_candidates) || 0,
                    effectiveRelayCandidates(old.candidates || 2, 0, old.beam_width),
                  );
                  return {
                    ...old,
                    candidates: "1",
                    relay_stages: String(stages),
                    relay_candidates: String(keepExplore),
                    evolver_minutes: String(Math.max(Number(old.evolver_minutes) || 0, minStage * stages)),
                  };
                }),
              }, "改用推荐：终审 1 候选 + 2 阶段接力")) : null) : null,
          h("div", { className: "eg-field", style: { marginTop: "14px" } }, h("span", null, "高效模式一键预设"),
            h("div", { className: "eg-actions" },
              h(Button, {
                variant: beamW === 2 && reuseInc && rs === 1 && k === 2 ? "primary" : "outline",
                onClick: () => {
                  setValues((old) => ({
                    ...old,
                    candidates: "2",
                    beam_width: "2",
                    relay_stages: "1",
                    early_prune: true,
                    reuse_incumbent: true,
                    auto_fast_track: true,
                  }));
                  toast("已设为高效 Top-2 束进化：每代固定 2 候选分属 2 精英父代 + 复用在任 + 首轮早停剪枝", "success");
                },
              }, "高效 Top-2 束进化（固定回合预算，不膨胀）")),
            h("small", null, "相比 2 阶段接力（每代 84–116 回合），该模式每代严格封顶于 2×任务×重复（8 任务×2 重复 = 32 回合），搭配早停剪枝与自动快速通道大幅提速。")),
          h("div", { className: "eg-field", style: { marginTop: "14px" } }, h("span", null, "时间预算预设（回合 / 评审）"),
            h("div", { className: "eg-actions" }, TIME_PRESETS.map(([epMin, evMin, name, note]) => h(Button, {
              key: `${epMin}-${evMin}`,
              variant: m === epMin && em === evMin ? "primary" : "outline",
              onClick: () => setValues((old) => {
                const stages = Math.max(1, Number(old.relay_stages) || 1);
                return { ...old, minutes: String(epMin), evolver_minutes: String(Math.max(evMin, stages > 1 ? minStage * stages : evMin)) };
              }),
            }, `${name}${note ? ` · ${note}` : ""}`))),
            h("small", null, "时间预算是上限不是强制等待：快模型做完会提前结束；慢推理模型（如 Sage）建议选 30–45 分钟以上，减少「到时结束」。")),
          budgetWarn ? h(Alert, { tone: "warning" }, budgetWarn) : null,
          h("div", { className: "eg-field", style: { marginTop: "14px" } }, h("span", null, "电脑负载：同时运行几个回合"),
            h("div", { className: "eg-actions" }, LOADS.map(([count, name, note]) => h(Button, { key: count, variant: c === count ? "primary" : "outline",
              onClick: () => setValues((old) => ({ ...old, concurrency: String(count) })) }, `${name}（${count} 个）${note ? ` · ${note}` : ""}`))),
            h("small", null, "每个回合都在本机运行智能体的实验和程序评分。同时运行越多，结束得越快、电脑也越热；模型调用在提供方，不占本机。")),
          concurrencyWarn ? h(Alert, { tone: "warning" }, concurrencyWarn) : null,
          h("p", { className: "eg-hint", style: { marginBottom: 0 } }, estimate)),
        h(Card, { title: "3. 用哪个模型", hint: modelsHint },
          h("div", { className: "eg-form", style: { gridTemplateColumns: "repeat(auto-fill, minmax(320px, 1fr))" } },
            h(ModelSelect, { label: "研究智能体（解任务）", value: values.model, onChange: set("model"), routes,
              empty: `由 Harness 决定（起点版本用 ${catalog?.harness_model || "DeepSeek"}）`,
              note: "固定后，每个回合都用这个模型；不固定时由各版本 Harness 的 [agent] 决定（支持 <提供方>/<模型> 或 DeepSeek 模型 id）。" }),
            h(ModelSelect, { label: "评审智能体（改 Harness）", value: values.evolver_model, onChange: set("evolver_model"), routes,
              note: "每一代读证据、写候选的评审会话用这个模型。" }),
            h("label", { className: "eg-field", style: { gridColumn: "1 / -1" } },
              h("span", null, "评审模型轮换列表（可选）"),
              h("input", {
                className: "eg-input",
                name: "evolver_models",
                autoComplete: "off",
                value: values.evolver_models ?? "",
                onChange: set("evolver_models"),
                placeholder: "例如：deepseek-reasoner, anthropic/claude-sonnet（逗号分隔，留空不轮换）",
              }),
              h("small", null, "留空则每代都用上面的主评审模型；填写额外模型后，与主评审模型组成轮换环，按代次/接力阶段交替出题（支持 <提供方>/<模型> 或 DeepSeek 模型 id）。"))),
          (() => {
            const pair = pickAsymmetricModels(routes);
            if (!pair) return null;
            const active = modelRef(values.model) === pair.fast && modelRef(values.evolver_model) === pair.strong;
            return h("div", { className: "eg-actions", style: { marginTop: "10px", alignItems: "center", flexWrap: "wrap" } },
              h(Button, {
                variant: active ? "primary" : "outline",
                onClick: () => {
                  setValues((old) => ({ ...old, model: pair.fast, evolver_model: pair.strong }));
                  toast(`已设为非对称搭配：解题 ${pair.fast} + 评审 ${pair.strong}`, "success");
                },
              }, `非对称推荐：快模型解题 (${pair.fastLabel}) + 强推理评审 (${pair.strongLabel})`),
              h("small", { className: "eg-faint" }, "HarnessOpt-Bench 范式：内循环用高吞吐快模型多轮试错，外循环用强推理模型做跨任务病灶归纳与 Harness 改写。"));
          })(),
          h("div", { style: { marginTop: "12px" } },
            h(ModelBenchmarkBox, { routes, onApply: (picked) => setValues((old) => ({ ...old, model: picked, evolver_model: picked })) })),
          catalog?.models?.error ? h(Alert, { tone: "warning" }, `读取 DSH 的模型设置失败：${catalog.models.error}`) : null),
        h(ModelToolsPanel, {
          catalog,
          values,
          setValues,
          probed: probedModelTools,
          onProbed: setProbedModelTools,
        }),
        h(Card, null, h(Details, { summary: "高级设置：Token 预算、并发、服务故障时怎么办、复核" },
          h("div", { className: "eg-form", style: { marginTop: "10px" } },
            field("repeats", "每个版本每个任务的回合数", { type: "number", min: 1, max: 5, step: 1 }, "多跑几次能看清回合间的随机差异"),
            field("tokens", "每个回合的计费 token", { type: "number", min: 10000, step: 10000 }, "命中缓存的输入 token 按 1/10 计"),
            field("concurrency", "同时运行的回合", { type: "number", min: 1, max: 32, step: 1 }, c > 16 ? "⚠ 超过 16 并发易触发服务商 RPM 限流（429）与排队积压" : "推荐 4–16，上限 32"),
            field("evolver_tokens", "每代评审计费 token", { type: "number", min: 10000, step: 10000 }),
            defaults.method_research ? h("label", { className: "eg-field" }, h("span", null, "方法调查"),
              h("select", { className: "eg-input", value: values.method_research, onChange: set("method_research") },
                h("option", { value: "autonomous" }, "由评审智能体自主调查"),
                h("option", { value: "internal" }, "沿用内部证据与存档"),
                catalog?.method_registry_available ? h("option", { value: "supplied" }, "提供已登记的外部方法") : null),
              h("span", { className: "eg-hint" }, "根据适用性和实测结果决定是否借鉴外部方法。")) : null,
            defaults.local_selection ? h("label", { className: "eg-field" }, h("span", null, "提交选择"),
              h("select", { className: "eg-input", value: values.local_selection, onChange: set("local_selection") },
                h("option", { value: "walk_forward/1" }, "双折因果前滚检验（推荐）"),
                h("option", { value: "best_local/1" }, "保留最高分合格提交（单窗旧版，易过拟合）"),
                h("option", { value: "rolling_blocks/1" }, "要求多窗口一致"),
                h("option", { value: "single_window/1" }, "使用最后一次合格提交")),
              values.local_selection && values.local_selection !== "walk_forward/1"
                ? h("small", { className: "eg-hint", style: { color: "var(--warn, #b45309)" } },
                    "提示：非双折前滚策略缺少早期拟合折校验，强模板下容易过拟合本地短窗，建议改用「双折因果前滚检验」。")
                : null) : null,
            field("outage_minutes", "模型服务故障时最多等几分钟", { type: "number", min: 0, step: 10 }, "测试请求也没有回复时不开始新回合、每分钟试一次；等满还没恢复，运行停下；0 = 不等")),
          h("div", { className: "eg-checks" },
            check("auto_resume", "自动继续：服务恢复后，或后端（DSH）重启后，后端自己接着运行"),
            check("check_adoptions", "每次采纳后，在训练任务更晚的封存时期上复核一次（只重评程序，评审看不到结果）"),
            check("template_fast_track", "快速通道：当候选仅改动 template/ 时，直接在隐藏期确定性比较模板，免跑昂贵的智能体回合"),
            check("auto_fast_track", "自动快速通道：最近智能体代 ≥85% 保留起始模板，或 ≥65% 保留且强模板 ≥0.25、智能体净增 ≤+0.001，且本代候选只改模板时直接比较模板（连续 3 代未采纳回切 1 代智能体探针；最后一代仍跑智能体）"),
            check("early_prune", "第 0 重复后早停剪枝：每任务多重复时，若候选在首轮过半任务上显著劣于在任版本则跳过后续重复"),
            check("reuse_incumbent", "复用近期在任回合：4 代内且测量环境/专家提示不变时，直接复用已核验的在任版本回合，免除每代重复跑在任基线"),
            check("use_prior_runs", "跨运行参考历史经验：把以往同任务运行的候选、存档与评审笔记放进证据（默认关闭，保持每次进化完全独立）")))),
        h(Card, null, h(Details, { summary: "超时与容错参数：LLM 流式/首字节超时、收尾宽限与程序 fit/forecast 时限（单位：秒，启动时可调）" },
          h("div", { className: "eg-form", style: { marginTop: "10px" } },
            field("stream_timeout", "流式输出静音超时（秒）", { type: "number", min: 10, step: 30 }, "HTTP 200 开始流式输出后，相邻分片最长允许静默时间（防深度思考断流，默认 180）"),
            field("upstream_timeout", "模型首字节 TTFB 超时（秒）", { type: "number", min: 10, step: 30 }, "建连后等待上游返回响应头与首字节的最长时间（高并发建议 ≥ 180）"),
            field("call_timeout", "单次非流式调用超时（秒）", { type: "number", min: 30, step: 60 }, "非流式调用或首字节前的总耗时上限（默认 300）"),
            field("stream_call_timeout", "单次流式调用总上限（秒）", { type: "number", min: 60, step: 120 }, "单次活跃流式回复允许的最长总耗时（默认 1200）"),
            field("connect_timeout", "TCP/TLS 连接超时（秒）", { type: "number", min: 5, step: 5 }, "建连与 TLS 握手超时（默认 30）"),
            field("wrap_up_grace", "到时收尾宽限（秒）", { type: "number", min: 0, step: 30 }, "超过预算后允许正在生成的回复与最终提交完成收尾的宽限（默认 180）"),
            field("stall_compensation_seconds", "卡顿/排队顺延补偿上限（秒）", { type: "number", min: 0, step: 120 }, "上游故障或排队占用时间可自动顺延返还的上限，0 = 不补偿（默认 900）"),
            field("fit_seconds", "预测程序 fit 超时（秒）", { type: "number", min: 10, step: 60 }, "单次裁判拟合 fit(history) 允许的最长时间（高并发建议 ≥ 600）"),
            field("forecast_seconds", "单次 forecast 超时（秒）", { type: "number", min: 5, step: 10 }, "单个预测起点调用 forecast 的最长耗时（默认 60）"),
            field("total_seconds", "单任务评分总时限（秒）", { type: "number", min: 30, step: 120 }, "单任务 fit 加全部 forecast 评测的总时限（默认 1800）")))),
        trainNotReady ? h(Alert, { tone: "warning" },
          h("div", null,
            h("b", null, "当前任务组本地训练数据尚未就绪，暂不可启动："),
            (trainMissing.length ? trainMissing : suiteMissing).length
              ? (trainMissing.length ? trainMissing : suiteMissing).join("、")
              : "请先准备对应数据集"),
          suiteFetchCmds.length ? h("div", { className: "eg-suite-fetch-cmds", style: { marginTop: "6px" } },
            suiteFetchCmds.map((cmd) => h("div", { key: cmd }, h("code", { className: "eg-mono" }, cmd)))) : null) : null,
        holdoutNotReady ? h(Alert, { tone: "warning" },
          h("div", null,
            h("b", null, "提示：留出 / LODO 验证数据尚未就绪（不阻塞当前启动训练进化，后续留出验证前请拉取）："),
            holdoutMissing.length ? holdoutMissing.join("、") : "请补充留出验证数据集"),
          holdoutFetchCmds.length ? h("div", { className: "eg-suite-fetch-cmds", style: { marginTop: "6px" } },
            holdoutFetchCmds.map((cmd) => h("div", { key: cmd }, h("code", { className: "eg-mono" }, cmd)))) : null) : null,
        problem ? h(Alert, { tone: "danger" }, problem) : null,
        h("div", { className: "eg-actions", style: { marginTop: "16px" } },
          h(Button, {
            variant: "primary",
            disabled: busy || trainNotReady,
            title: trainNotReady ? "请先拉取缺失训练数据集后再启动进化" : undefined,
            onClick: () => submit(),
          }, busy ? "正在启动…" : trainNotReady ? "需先拉取数据" : "开始进化"),
          h(Button, { onClick: () => go({ page: null }) }, "取消"),
          h("span", { className: "eg-hint" }, `${estimate}${checked("auto_resume") ? "停下后会自动继续。" : ""}`)));
    }

    const TIME_PRESETS = [
      [20, 35, "快速（20 / 35 分）", "快模型"],
      [30, 45, "标准（30 / 45 分）", "常规"],
      [45, 60, "深度（45 / 60 分）", "推荐"],
      [60, 90, "超长（60 / 90 分）", "慢推理 / 高并发"],
      [90, 120, "极长（90 / 120 分）", "重度探索"],
    ];
    const LOADS = [[2, "低", "适合笔记本、长时间运行"], [3, "中", ""], [6, "高", "最快、最热"]];

    /* ---- episodes ------------------------------------------------------------------------------------------ */

    const EPISODE_PAGE = 100;
    function EpisodeList({ go, catalog }) {
      const [limit, setLimit] = useState(EPISODE_PAGE);
      const [statusFilter, setStatusFilter] = useState("");
      const { data, error } = useResource(Api.episodesPage(limit, 0, statusFilter), { interval: 8000 });
      const items = data || [];
      const hasMore = items.length >= limit;
      return h(Fragment, null,
        h(PageHead, {
          title: "回合",
          text: "一个回合是 DSH 智能体在隔离工作区里独立解一个任务的完整过程：读数据、查资料、写代码、做实验、提交预测程序，再由宿主在隐藏时期上逐时刻打分。完整轨迹都会保存。",
          actions: h("div", { className: "eg-actions" },
            [["", "全部"], ["running", "运行中"], ["finished", "已完成"], ["timeout", "到时结束"], ["infra_failed", "服务故障"]].map(([val, label]) =>
              h(Button, { key: val || "all", variant: statusFilter === val ? "primary" : "outline",
                onClick: () => { setStatusFilter(val); setLimit(EPISODE_PAGE); } }, label))),
        }),
        error ? h(Alert, { tone: "danger" }, `读取失败：${error.message}`) : null,
        data && !items.length ? h(Empty, { title: "还没有回合", text: "进化运行和验证会产生回合，也可以用 ecogym episode run 单独运行。" }) : null,
        items.length ? h(Card, null,
          h(Table, { head: ["任务", "来源", "状态", ["隐藏期总分", "num"], ["本地最好", "num"], "模型", ["Token", "num"], "开始"] },
            items.map((item) => h("tr", { key: item.episode, className: "eg-click", onClick: () => go({ page: "episode", id: item.episode }) },
              h("td", null, h(TaskLabel, { catalog, id: item.task_id })),
              h("td", null, item.context?.role ? `${roleText(item.context)}${item.context.generation !== undefined ? ` · 第 ${item.context.generation} 代` : ""}` : "单独运行"),
              h("td", null, h(StatusTag, { map: EP_STATUS, keyName: epKey(item) })),
              h("td", { className: `num ${toneClass(item.score, 4)}` }, signed(item.score)),
              h("td", { className: "num" }, signed(item.best_local)),
              h("td", null, item.model || "–"),
              h("td", { className: "num" }, tokens(item.tokens)),
              h("td", null, when(item.started_at))))),
          hasMore ? h("div", { className: "eg-actions", style: { marginTop: "12px", justifyContent: "center" } },
            h(Button, { onClick: () => setLimit((n) => n + EPISODE_PAGE) }, `加载更多（当前已显示 ${items.length} 条）`)) : null) : null);
    }

    function CellMatrix({ task, cells }) {
      const byKey = new Map((cells || []).map((row) => [row.cell, row]));
      const targets = task ? task.targets : [...new Set((cells || []).map((row) => row.cell.split("@")[0]))].map((name) => ({ name }));
      const horizons = task ? task.horizons : [...new Set((cells || []).map((row) => Number(row.cell.split("@")[1])))].sort((a, b) => a - b);
      return h("div", { className: "eg-matrix", style: { gridTemplateColumns: `minmax(120px,max-content) repeat(${horizons.length}, minmax(110px,1fr))` } },
        h("div", { className: "eg-mh" }),
        horizons.map((hz) => h("div", { key: `h${hz}`, className: "eg-mh" }, horizonText(task, hz))),
        targets.flatMap((target) => [
          h("div", { key: `t${target.name}`, className: "eg-mh", style: { alignSelf: "center" } }, target.label || target.name,
            h("div", { className: "eg-faint" }, `${target.name}${target.unit ? ` · ${UNITS[target.unit] || target.unit}` : ""}`)),
          ...horizons.map((hz) => {
            const row = byKey.get(`${target.name}@${hz}`);
            if (!row) return h("div", { key: `${target.name}${hz}`, className: "eg-mc eg-faint" }, "–");
            return h("div", { key: `${target.name}${hz}`, className: "eg-mc", style: { background: mix(row.skill, 0.45) },
              title: `${row.n} 个预测 · MAE ${plain(row.mae)} · 偏差 ${signed(row.bias, 3)}` },
            h("b", { className: toneClass(row.skill) }, signed(row.skill, 3)),
            h("span", { className: "eg-faint" }, `RMSE ${plain(row.rmse)} · 基线 ${plain(row.baseline_rmse)}`));
          }),
        ]));
    }

    function EpisodePage({ id, go, catalog, back }) {
      const [running, setRunning] = useState(true);
      const { data: record, error } = useResource(Api.episode(id), { interval: running ? 5000 : 0 });
      useEffect(() => {
        if (record) setRunning(record.status === "running" && !record.orphaned);
      }, [record]);
      useTick(running && Boolean(record));
      if (error && !record) return h(Alert, { tone: "danger" }, `无法读取回合 ${id}：${error.message}`);
      if (!record) return hint("正在读取回合…");
      const task = taskInfo(catalog, record.task_id);
      const scored = record.scored;
      const finished = record.finished || {};
      const context = record.context || {};
      const best = Math.max(...(record.submissions || []).filter((item) => item.accepted).map((item) => item.local?.score).filter(isNum));
      const start = timeOf(record.started_at);
      const timeline = [...(record.evaluations || []).map((item) => ["检验", item]), ...(record.submissions || []).map((item) => ["提交", item])]
        .sort((a, b) => (timeOf(a[1].at) || 0) - (timeOf(b[1].at) || 0));
      const activity = finished.activity || {};
      const refs = scored?.references ? Object.entries(scored.references).filter(([name]) => name !== "naive").map(([name, value]) => `${name} ${signed(value, 3)}`).join("，") : "";
      const scoredMtErr = modelToolErrorTelemetry(scored);
      const scoredDiag = diagnosticsTelemetry(scored?.diagnostics);
      const startMtErr = modelToolErrorTelemetry(record.start?.local);
      return h(Fragment, null,
        h("button", { className: "eg-back", onClick: () => go(back || { page: null }) },
          back?.focus ? `← 返回运行的第 ${back.focus.generation} 代` : "← 返回"),
        h("div", { className: "eg-head" }, h("div", { className: "eg-head-main" },
          h("div", { className: "eg-title-line" }, h("h1", null, record.label || record.episode),
            h(StatusTag, { map: EP_STATUS, keyName: epKey(record) }),
            finished.rescue_triggered ? h(Tag, { tone: "warning" }, "触发预算救援") : null,
            finished.hook_fired ? h(Tag, { tone: "neutral" }, "触发审计钩子") : null,
            scoredMtErr ? h(Tag, { tone: "warning" }, `RPC 错误 ×${scoredMtErr.count}`) : null,
            scoredDiag.hasIssue ? h(Tag, { tone: "warning" },
              isNum(scoredDiag.maxRate) ? `诊断违例 ${fmtViolationPct(scoredDiag.maxRate)}` : "诊断异常") : null),
          h("div", { className: "eg-meta" },
            h("span", null, h("b", null, "任务"), taskShort(catalog, record.task_id)),
            h("span", null, h("b", null, "Harness"), h(Mono, null, short(record.harness?.digest)), ` ${record.harness?.name || ""}`),
            h("span", null, h("b", null, "模型"), record.model || "–"),
            h("span", null, h("b", null, "开始"), when(record.started_at, true)),
            context.evolution ? h("span", null, h("b", null, "来自"),
              h(Link, { onClick: () => go({ tab: "evolutions", page: "evolution", id: context.evolution }) }, context.evolution), ` ${roleText(context)}`) : null)),
        h("div", { className: "eg-actions" }, h(Button, { onClick: () => copy(record.episode) }, "复制 ID"))),
        record.status === "infra_failed" && finished.stalled ? h(Alert, { tone: "danger" }, h("b", null, "模型服务故障拖住了智能体："),
          `失败的模型调用让智能体有 ${stalledFor(finished)}没法工作（本回合共 ${isNum(record.minutes) ? `${record.minutes * 60} 秒` : "几分钟"}；`
          + "包括调用一直失败、会话提前结束后剩下的时间），超过一半，所以记为服务故障：成绩照常给出，但不计为 Harness 的成绩；"
          + `进化运行还有重试次数时会重跑这个回合。${finished.upstream_error ? `最后一次失败：${finished.upstream_error}` : ""}`)
          : record.status === "infra_failed" ? h(Alert, { tone: "danger" }, h("b", null, "模型服务没有回复："),
            finished.upstream_error || "没有一次模型调用得到回复（服务故障，不计为 Harness 的成绩）")
          : record.status === "error" ? h(Alert, { tone: "danger" }, h("b", null, "回合在本机出错（不是模型服务的问题）："),
            finished.error || "没有计分") : null,
        scored && HOST_SENSITIVE_SCORES.includes(scored.status)
          ? h(Alert, { tone: "warning" }, h("b", null, `裁判状态异常（${scored.status}）：`),
            scored.rejudged
              ? `首次裁判 ${scored.rejudged.status}，复判后确认仍未正常完成，该成绩计为程序本身表现。`
              : "未经复判确认（可能由本机高负载导致超时或中止），不计入版本比较与均分。")
          : null,
        scored?.errors?.length ? h(Alert, { tone: "warning" }, h("b", null, "程序在隐藏期上的错误："), scored.errors.slice(0, 3).join("；")) : null,
        scoredMtErr ? h(Alert, { tone: "warning" },
          h("b", null, `隐藏期模型工具 RPC 错误（${scoredMtErr.count} 次）：`),
          "运行期间 `ecogym_models` 调用失败（即使状态为 ok 也可能已被 try/except 静默回退）：",
          scoredMtErr.errors.slice(0, 3).join("；") || "未知错误") : null,
        scoredDiag.hasIssue ? h(Alert, { tone: "warning" },
          h("b", null, `隐藏期诊断违例${isNum(scoredDiag.maxRate) ? `（最高 ${fmtViolationPct(scoredDiag.maxRate)}）` : ""}：`),
          formatDiagnosticsDetail(scoredDiag, catalog)) : null,
        !scoredMtErr && startMtErr ? h(Alert, { tone: "warning" },
          h("b", null, `起始模板模型工具 RPC 错误（${startMtErr.count} 次）：`),
          startMtErr.errors.slice(0, 3).join("；") || "未知错误") : null,
        h("div", { className: "eg-stats" },
          h(Stat, { label: "隐藏期总分", value: scored ? h("span", { className: toneClass(scored.score, 4) }, signed(scored.score)) : "–",
            sub: scored ? `95% 区间 [${signed(scored.interval?.[0])}, ${signed(scored.interval?.[1])}] · ${scored.origins} 个起点` : "运行结束后计算" }),
          h(Stat, { label: "最好的本地成绩", value: Number.isFinite(best) ? signed(best) : "–", sub: isNum(record.start?.local?.score)
            ? `已接受的提交；起始程序 ${signed(record.start.local.score)}` : "本地检验期，已接受的提交" }),
          h(Stat, { label: "提交 / 检验", value: `${(record.submissions || []).length} / ${(record.evaluations || []).length}`, sub: scored?.auto ? "没有被接受的提交：按当时的程序评分"
            : scored?.auto_workspace_ratchet ? `超时工作区自动保底：评分用截止时工作区快照（第 ${scored.n} 次检验）`
            : scored?.auto_ratchet ? `自动保底提升：评分用第 ${scored.n} 次本地检验`
            : scored?.start ? "评分用起始程序：没有提交通过替换条件" : scored?.n ? `评分用第 ${scored.n} 次提交` : "" }),
          h(Stat, { label: "笔记 / 问题", value: `${(record.notes || []).length} / ${(record.questions || []).length}` }),
          h(Stat, { label: "Token", value: tokens(finished.tokens), sub: finished.llm_calls ? `${finished.llm_calls} 次模型调用` : "" }),
          h(Stat, { label: "用时", value: duration(finished.seconds), sub: finished.status
            ? `状态 ${finished.status}${finished.asleep_seconds >= 60 ? `；其中休眠 ${duration(finished.asleep_seconds)}，不计入时限` : ""}${finished.extended_seconds >= 10 ? `；上游卡顿补偿 ${duration(finished.extended_seconds)}` : ""}` : "进行中" })),
        scored ? h(Card, { title: "隐藏期逐格技能", hint: `宿主用隐藏时期之前的全部数据拟合提交的程序，再逐个时间步送入新观测、在每个计分起点要求预报；技能相对朴素基线，大于 0 更好。同一批起点上的参考：${refs || "–"}` },
          h(CellMatrix, { task, cells: scored.cells })) : null,
        timeline.length ? h(Card, { title: "时间线", hint: "智能体在本地检验期上的检验和提交（隐藏期成绩只在结束后计算）。" },
          h(Table, { head: [["分钟", "num"], "动作", ["本地总分", "num"], "状态", "说明"] }, timeline.map(([action, item], index) => {
            const localMtErr = modelToolErrorTelemetry(item.local);
            const localDiag = diagnosticsTelemetry(item.local?.diagnostics || item.diagnostics);
            return h("tr", { key: index },
              h("td", { className: "num" }, start !== null && timeOf(item.at) !== null ? ((timeOf(item.at) - start) / 60000).toFixed(1) : "–"),
              h("td", null, action, action === "提交" ? h(Fragment, null, " ", !item.accepted ? h(Tag, { tone: "danger" }, "未接受")
                : item.replaces_start === false ? h(Tag, { tone: "neutral" }, "已接受，不替换模板") : h(Tag, { tone: "success" }, "已接受")) : null,
                item.local_selection?.reused_local ? h(Fragment, null, " ", h(Tag, { tone: "neutral" }, "复用缓存")) : null),
              h("td", { className: `num ${toneClass(item.local?.score, 4)}` }, signed(item.local?.score),
                isNum(item.local_selection?.pre_delta) ? h("div", { className: "eg-faint" }, `早折 ${signed(item.local_selection.pre_delta)}`) : null),
              h("td", null, item.local?.status || "",
                localMtErr ? h(Fragment, null, " ", h(Tag, { tone: "warning", title: localMtErr.errors.join("；") }, `RPC 错误 ×${localMtErr.count}`)) : null,
                localDiag.hasIssue ? h(Fragment, null, " ", h(Tag, { tone: "warning", title: formatDiagnosticsDetail(localDiag, catalog) },
                  isNum(localDiag.maxRate) ? `违例 ${fmtViolationPct(localDiag.maxRate)}` : "诊断异常")) : null),
              h("td", null, item.note || "",
                localMtErr ? h("div", { className: "eg-warn" }, `RPC 错误：${localMtErr.errors.slice(0, 2).join("；")}`) : null,
                localDiag.hasIssue ? h("div", { className: "eg-warn" }, `诊断分项：${formatDiagnosticsDetail(localDiag, catalog)}`) : null));
          }))) : null,
        (record.notes || []).length ? h(Card, { title: "智能体的笔记", hint: "回合中记下的发现；导出训练数据时进入经验库。" },
          record.notes.map((note, index) => h("div", { key: index, className: "eg-note" }, h("span", { className: "eg-chip" }, note.kind), " ", note.text,
            (note.sources || []).length ? h("div", { className: "eg-faint" }, `来源：${note.sources.join("；")}`) : null))) : null,
        (record.questions || []).length ? h(Card, { title: "给专家的问题" }, record.questions.map((item) => h("div", { key: item.id, className: "eg-note" }, item.question))) : null,
        finished.final_text ? h(Card, { title: "智能体的最终回复" }, h(Markdown, { text: finished.final_text })) : null,
        Object.keys(activity.tool_calls || {}).length ? h(Card, { title: "工具使用" },
          h("div", { className: "eg-chips" }, Object.entries(activity.tool_calls).map(([name, count]) => h("span", { key: name, className: "eg-chip" }, `${name.replace(/^mcp__ecogym__/, "ecogym.")} ${count}`))),
          (activity.web_queries || []).length ? hint(`网页搜索：${activity.web_queries.slice(0, 20).join("；")}`) : null,
          hint(`子智能体 ${activity.subagents || 0} 个 · 轨迹 `, h(Mono, null, finished.trajectory?.dir || "–"))) : null,
        h(TranscriptCard, { record }));
    }

    /* ---- sessions: an agent's steps; the evolver's page ------------------------------------------------------ */

    const TOOL_NAMES = { read: "读文件", bash: "命令行", edit: "编辑", multi_edit: "编辑", write: "写文件", grep: "搜索", glob: "找文件",
      ls: "列目录", skill: "技能", todo_write: "待办", job_output: "后台输出", job_kill: "停后台任务", task: "子智能体",
      web_search: "网页搜索", web_fetch: "读网页" };
    const ECOGYM_TOOLS = { check_candidate: "检查候选", screen_templates: "批量试模板", reset_candidate: "重置候选", task_info: "剩余预算", note: "记笔记",
      ask_expert: "问专家", evaluate_local: "本地检验", submit: "提交",
      list_model_tools: "查看模型工具", probe_pretrained_model: "试测预训练模型", train_standalone_model: "训练独立模型",
      install_model_package: "按需安装框架", download_model_weights: "按需下载权重" };
    const ECOGYM_PREFIX = "mcp__ecogym__";
    const WRITE_TOOLS = ["edit", "multi_edit", "write"];

    function toolName(name) {
      const text = String(name || "");
      if (text.startsWith(ECOGYM_PREFIX)) {
        const tool = text.slice(ECOGYM_PREFIX.length);
        return { group: "ecogym", tool, label: ECOGYM_TOOLS[tool] || tool };
      }
      return { group: WRITE_TOOLS.includes(text) ? "write" : "dsh", tool: text, label: TOOL_NAMES[text] || text || "工具" };
    }

    const workspace = (text) => String(text || "").split("/workspace/work/").join("");

    /** What a call works on, for its one-line summary. */
    function callTarget(call, tool) {
      if (!call.name.startsWith(ECOGYM_PREFIX)) return workspace(call.target);
      let args = null;
      try {
        args = JSON.parse(call.target || "{}");
      } catch {
        return call.target;
      }
      if (tool === "reset_candidate") return `候选 ${args.name} ← ${args.base === "incumbent" ? "在任版本" : `存档 ${args.base}`}`;
      if (tool === "screen_templates") return `${(args.variants || []).length} 个变体：${(args.variants || []).join("、")}`;
      if (tool === "note") return `[${NOTE_KIND[args.kind] || args.kind}] ${args.text || ""}`;
      if (tool === "ask_expert") return args.question || "";
      if (tool === "probe_pretrained_model") return `${args.model_id || ""}${args.scope ? ` (${args.scope})` : ""}`;
      if (tool === "train_standalone_model") {
        const parentTag = args.parent_artifact_digest ? ` ← ${String(args.parent_artifact_digest).slice(0, 8)}` : "";
        return `${args.name || ""}${args.trainer_or_script ? ` · ${args.trainer_or_script}` : ""}${parentTag}`;
      }
      if (tool === "install_model_package") return (args.packages || []).join(", ");
      if (tool === "download_model_weights") return `${args.repo_id || ""}${args.revision ? `@${args.revision}` : ""}`;
      if (args.name) return `候选 ${args.name}`;
      return Object.keys(args).length ? call.target : "";
    }

    /** One line on what an ecogym tool answered. */
    function resultBrief(tool, data) {
      if (!data || typeof data !== "object") return "";
      if (tool === "check_candidate") {
        const smoke = data.smoke || {};
        const local = isNum(smoke.score) ? ` · 模板本地 ${signed(smoke.score, 3)}${isNum(smoke.incumbent_score) ? `（在任 ${signed(smoke.incumbent_score, 3)}）` : ""}` : "";
        const warned = (data.warnings || []).length ? ` · ${data.warnings.length} 条提醒` : "";
        const diagInfo = diagnosticsTelemetry(smoke.diagnostics || data.diagnostics);
        const diagTag = diagInfo.hasIssue ? ` · 诊断违例 ${fmtViolationPct(diagInfo.maxRate)}` : "";
        const mtErr = modelToolErrorTelemetry(smoke) || modelToolErrorTelemetry(data);
        const mtTag = mtErr ? ` · RPC错误×${mtErr.count}` : "";
        return `${data.ok ? "通过" : `没通过：${(CAND_STATUS[data.status] || [data.status])[0]}`}${local}${warned}${diagTag}${mtTag}`;
      }
      if (tool === "reset_candidate") return data.reset ? "已重置" : "";
      if (tool === "screen_templates") {
        const rows = data.variants || [];
        const best = rows.find((item) => isNum(item.gain));
        const diagCount = rows.filter((item) => diagnosticsTelemetry(item?.diagnostics).hasIssue || Boolean(item?.diagnostic_warning)).length;
        const mtCount = rows.filter((item) => Boolean(modelToolErrorTelemetry(item))).length;
        const extra = [diagCount ? `诊断违例 ${diagCount} 个` : "", mtCount ? `RPC错误 ${mtCount} 个` : ""].filter(Boolean).join("、");
        const base = best ? `最好的 ${best.name}：本地平均 ${signed(best.gain, 4)}，${best.better} 个任务更好、${best.worse} 个更差`
          : `${rows.length} 个变体都没有正常完成`;
        return extra ? `${base} · ${extra}` : base;
      }
      if (tool === "task_info") return isNum(data.minutes_left) ? `剩 ${data.minutes_left} 分钟` : "";
      if (tool === "evaluate_local") return `本地 ${signed(data.score, 3)} · ${data.status}`;
      if (tool === "submit") return `${data.accepted ? "已接受" : "未接受"} · 本地 ${signed(data.score, 3)}`;
      if (tool === "note" || tool === "ask_expert") return data.recorded ? "已记下" : "";
      if (tool === "list_model_tools") {
        const preList = data.pretrained_models || data.pretrained || [];
        return `${preList.length} 基座 · ${(data.trainers || []).length} 训练器`;
      }
      if (tool === "probe_pretrained_model") return isNum(data.gain) ? `增益 ${signed(data.gain, 4)}` : "";
      if (tool === "train_standalone_model") return data.artifact_digest ? `制品 ${short(data.artifact_digest)}` : "";
      if (tool === "install_model_package") {
        if (data.ok === false) return "安装失败";
        return Array.isArray(data.packages) ? `已装 ${data.packages.length} 个包` : "";
      }
      if (tool === "download_model_weights") {
        if (data.ok === false) return "下载失败";
        if (data.repo_id) return `${data.cached ? "复用缓存" : "已下载"}${isNum(data.files_count) ? ` · ${data.files_count} 文件` : ""}`;
      }
      return "";
    }

    function oneLine(text, limit = 160) {
      const line = String(text || "").replace(/\s+/g, " ").trim();
      return line.length > limit ? `${line.slice(0, limit)}…` : line;
    }

    function CallView({ call, result }) {
      const { group, tool, label } = toolName(call.name);
      const brief = group === "ecogym" ? resultBrief(tool, result?.data) : "";
      const failed = group === "ecogym" && result && !result.data && result.text.trim();
      return h(Details, { className: "eg-details eg-call", summary: h(Fragment, null,
        h("span", { className: "eg-kind", "data-tool": group === "dsh" ? undefined : group }, group === "ecogym" ? `ecogym · ${label}` : label),
        h("code", { title: workspace(call.target) }, callTarget(call, tool)),
        brief ? h("small", null, brief) : failed ? h("small", { className: "eg-bad" }, "出错") : !result ? h("small", null, "没有结果") : null) },
      h("div", { className: "eg-call-result" }, "调用的参数"), h("pre", { className: "eg-pre" }, workspace(call.text) || "（没有参数）"),
      result ? h(Fragment, null, h("div", { className: "eg-call-result" }, `结果（${result.text.length.toLocaleString()} 字）`),
        h("pre", { className: "eg-pre" }, workspace(result.text) || "（空）")) : null);
    }

    function Turn({ id, turn, items, results, flash }) {
      return h("div", { id, className: "eg-turn", "data-flash": String(Boolean(flash)) },
        h("div", { className: "eg-turn-no" }, turn === null ? "" : `第 ${turn} 步`),
        h("div", { className: "eg-turn-body" }, items.map((item, index) => {
          if (item.kind === "system") return h("div", { key: index, className: "eg-ctx" }, `系统提示，${item.chars.toLocaleString()} 字（不显示）`);
          if (item.kind === "context") return h("div", { key: index, className: "eg-ctx" }, `DSH 注入的上下文，${item.chars.toLocaleString()} 字：${item.text}`);
          if (item.kind === "prompt") {
            return h("div", { key: index, className: "eg-prompt" }, h("div", { className: "eg-faint" }, "宿主（或上级智能体）的消息"),
              h(Clamp, { height: 150 }, h("pre", null, workspace(item.text))));
          }
          if (item.kind === "reasoning") {
            return h(Details, { key: index, className: "eg-details eg-think", summary: h(Fragment, null, h("b", null, "思考"), h("em", null, oneLine(item.text))) },
              h("pre", { className: "eg-pre" }, item.text));
          }
          if (item.kind === "reply") return h("div", { key: index, style: { marginTop: "4px" } }, h(Markdown, { text: workspace(item.text) }));
          if (item.kind === "call") return h(CallView, { key: index, call: item, result: results.get(item.id) });
          return null;
        })));
    }

    /** A recorded session (``episodes.transcripts``) step by step; ``flash`` marks the step jumped to. */
    function SessionSteps({ threads, flash }) {
      if (!(threads || []).length) return hint("没有存下这个会话的模型调用记录。");
      return threads.map((thread, index) => {
        const results = new Map();
        const blocks = [];
        for (const item of thread.steps || []) {
          if (item.kind === "result") {
            results.set(item.id, item);
            continue;
          }
          const turn = item.step ?? null;
          const last = blocks[blocks.length - 1];
          if (last && last.turn === turn) last.items.push(item);
          else blocks.push({ turn, items: [item] });
        }
        const turns = blocks.filter((block) => block.turn !== null).length;
        return h("div", { key: index },
          h("div", { className: "eg-thread-head" }, threads.length > 1 ? `线程 ${index + 1}：${thread.label}` : thread.label,
            h("span", null, `${thread.calls} 次模型调用 · ${turns} 步`)),
          blocks.map((block, i) => h(Turn, { key: i, id: block.turn === null ? undefined : `eg-turn-${index}-${block.turn}`, turn: block.turn,
            items: block.items, results, flash: block.turn !== null && flash === `${index}-${block.turn}` })));
      });
    }

    function smokeLine(smoke, catalog) {
      const tasks = Object.entries(smoke?.tasks || {});
      if (!tasks.length) {
        return ` · 模板本地 ${signed(smoke?.score, 3)}${isNum(smoke?.incumbent_score) ? `（在任 ${signed(smoke.incumbent_score, 3)}）` : ""}`;
      }
      return ` · 模板本地：${tasks.map(([task, item]) => `${taskShort(catalog, task)} ${item.status === "ok" ? signed(item.score, 3) : item.status}`
        + `${isNum(item.incumbent_score) ? `（在任 ${signed(item.incumbent_score, 3)}）` : ""}`).join("、")}`;
    }

    function ToolAction({ item, catalog }) {
      const args = item.arguments || {};
      const result = item.result || {};
      const head = h("span", { className: "eg-kind", "data-tool": "ecogym" }, toolName(ECOGYM_PREFIX + item.tool).label);
      if (result.error) return h(Fragment, null, head, h("span", { className: "eg-bad" }, `出错：${result.error}`));
      if (item.tool === "check_candidate") {
        const diagInfo = diagnosticsTelemetry(result.smoke?.diagnostics || result.diagnostics);
        const mtErr = modelToolErrorTelemetry(result.smoke) || modelToolErrorTelemetry(result);
        const diagWarn = String(result.smoke?.diagnostic_warning || result.diagnostic_warning || "").trim();
        return h(Fragment, null, head, `候选 ${args.name ?? result.name}：`,
          h("b", { className: result.ok ? "eg-good" : "eg-bad" }, result.ok ? "通过" : `没有通过（${(CAND_STATUS[result.status] || [result.status])[0]}）`),
          result.smoke ? smokeLine(result.smoke, catalog) : " · 模板没有改动，不试运行",
          diagInfo.hasIssue ? h(Fragment, null, " ", h(Tag, { tone: "warning" },
            isNum(diagInfo.maxRate) ? `诊断违例 ${fmtViolationPct(diagInfo.maxRate)}` : "诊断异常")) : null,
          mtErr ? h(Fragment, null, " ", h(Tag, { tone: "warning" }, `RPC 错误 ×${mtErr.count}`)) : null,
          diagInfo.hasIssue ? h("div", { className: "eg-warn" }, `诊断分项：${formatDiagnosticsDetail(diagInfo, catalog)}`) : null,
          !diagInfo.hasIssue && diagWarn ? h("div", { className: "eg-warn" }, `诊断预警：${diagWarn}`) : null,
          mtErr ? h("div", { className: "eg-warn" }, `模型工具 RPC 错误（${mtErr.count} 次）：${mtErr.errors.slice(0, 2).join("；")}`) : null,
          (result.problems || []).length ? h("div", { className: "eg-bad" }, result.problems.join("；")) : null,
          (result.warnings || []).length ? h("div", { className: "eg-warn" }, `提醒：${result.warnings.join("；")}`) : null,
          (result.changes || []).length ? h("div", { className: "eg-faint" }, `相对在任版本改了：${result.changes.map((change) => `${change.path} +${change.added ?? 0}/${MINUS}${change.removed ?? 0}`).join("，")}`) : null);
      }
      if (item.tool === "reset_candidate") {
        return h(Fragment, null, head, `候选 ${args.name} 重置为${args.base === "incumbent" ? "在任版本" : `存档里的 ${args.base}`}`,
          result.summary ? h("div", { className: "eg-faint" }, `它的摘要：${result.summary}`) : null);
      }
      if (item.tool === "screen_templates") {
        const rows = result.variants || [];
        const diagRows = rows.map((row) => ({
          name: row.name,
          info: diagnosticsTelemetry(row?.diagnostics),
          warn: String(row?.diagnostic_warning || "").trim(),
        })).filter((entry) => entry.info.hasIssue || entry.warn);
        const mtRows = rows.map((row) => ({
          name: row.name,
          mtErr: modelToolErrorTelemetry(row),
        })).filter((entry) => Boolean(entry.mtErr));
        return h(Fragment, null, head, `在本地检验期上试了 ${rows.length} 个模板变体（在任版本的模板平均 ${signed(result.incumbent_mean, 3)}`
          + `${isNum(result.seconds) ? `，用时 ${duration(result.seconds)}` : ""}）：`,
          diagRows.length ? h(Fragment, null, " ", h(Tag, { tone: "warning" }, `诊断违例 ${diagRows.length} 个变体`)) : null,
          mtRows.length ? h(Fragment, null, " ", h(Tag, { tone: "warning" }, `RPC 错误 ${mtRows.length} 个变体`)) : null,
          h("div", { className: "eg-faint" }, rows.map((row) => (row.status === "ok"
            ? `${row.name} ${signed(row.gain, 4)}（${row.better} 个任务更好、${row.worse} 个更差）`
            : `${row.name} ${{ missing: "找不到", invalid: "不能用", failed: "没有正常完成", skipped: "没时间试" }[row.status] || row.status}`
              + `${row.problem && row.status !== "skipped" ? `：${row.problem}` : ""}`)).join("；")),
          diagRows.length ? h("div", { className: "eg-warn" }, `诊断分项：${diagRows.map((entry) => `${entry.name} [${entry.info.hasIssue ? formatDiagnosticsDetail(entry.info, catalog) : entry.warn}]`).join("；")}`) : null,
          mtRows.length ? h("div", { className: "eg-warn" }, `模型工具 RPC 错误：${mtRows.map((entry) => `${entry.name} ×${entry.mtErr.count}${entry.mtErr.errors.length ? `（${entry.mtErr.errors[0]}）` : ""}`).join("；")}`) : null);
      }
      if (item.tool === "task_info") {
        const states = Object.entries(result.candidates || {}).map(([name, state]) => `${name} ${typeof state === "string" ? "未检查" : state.ok ? "通过" : "没通过"}`);
        return h(Fragment, null, head, `剩 ${result.minutes_left ?? "–"} 分钟，已用 ${tokens(result.tokens_used)} token`, states.length ? `；候选 ${states.join("、")}` : "");
      }
      if (item.tool === "note") return h(Fragment, null, head, h("span", { className: "eg-chip" }, NOTE_KIND[args.kind] || args.kind), " ", args.text);
      if (item.tool === "ask_expert") return h(Fragment, null, head, args.question);
      if (item.tool === "train_standalone_model") {
        const digest = result.artifact_digest || result.digest;
        return h(Fragment, null, head, `独立模型 ${args.name || result.name || ""}`,
          args.trainer_or_script ? `（${args.trainer_or_script}）` : "",
          args.parent_artifact_digest ? h(Fragment, null, " ← ", h(Mono, null, String(args.parent_artifact_digest).slice(0, 8))) : null,
          digest ? h(Fragment, null, " → ", h(Mono, null, short(digest))) : null,
          args.optimization_note ? h("div", { className: "eg-faint" }, `优化说明：${args.optimization_note}`) : null);
      }
      if (item.tool === "install_model_package") {
        const pkgs = Array.isArray(args.packages) ? args.packages : (Array.isArray(result.packages) ? result.packages : []);
        return h(Fragment, null, head, pkgs.length ? pkgs.join("、") : "–",
          args.reason ? h("div", { className: "eg-faint" }, `原因：${args.reason}`) : null);
      }
      if (item.tool === "download_model_weights") {
        const repo = args.repo_id || result.repo_id || "–";
        return h(Fragment, null, head, h(Mono, null, repo),
          result.cached ? h(Fragment, null, " ", h(Tag, { tone: "info" }, "复用缓存")) : null,
          args.reason ? h("div", { className: "eg-faint" }, `原因：${args.reason}`) : null);
      }
      return h(Fragment, null, head, h(Mono, null, JSON.stringify(args)));
    }

    function WriteAction({ item }) {
      return h(Fragment, null,
        h("span", { className: "eg-kind", "data-tool": "write" }, item.certain ? toolName(item.tool).label : "命令行（推断）"),
        item.paths.map((path, index) => h(Fragment, { key: path }, index ? "、" : "", h(Mono, null, path))),
        item.count > 1 ? h("span", { className: "eg-faint" }, ` ×${item.count}`) : null,
        item.description ? h("span", { className: "eg-faint" }, ` · ${item.description}`) : null);
    }

    function Actions({ items, onStep, catalog }) {
      if (!(items || []).length) return hint("没有记录到宿主工具的调用或候选文件的改动。");
      return h("div", null, items.map((item, index) => h("div", { key: index, className: "eg-act" },
        h("button", { type: "button", className: "eg-where", onClick: () => onStep(item.where) }, whereText(item.where)),
        h("div", { className: "eg-act-main" }, item.kind === "tool" ? h(ToolAction, { item, catalog }) : h(WriteAction, { item })))));
    }

    const SESSION_STATUS = EP_STATUS; // episodes and evolver sessions share their statuses, "error" included
    /** How long failed model calls or upstream queueing kept a session from working. */
    const stalledFor = (item) => {
      const lost = isNum(item.lost_seconds) ? Math.max(Number(item.stalled_seconds) || 0, item.lost_seconds)
        : isNum(item.stalled_seconds) ? item.stalled_seconds : null;
      return lost !== null ? `${Math.round(lost)} 秒` : "大半时间";
    };

    /** Why an evolver session did not end normally, as [title, text]; null when it did. */
    function sessionTrouble(session) {
      const then = session.rerun ? "这一代不算数，等模型服务能回复后重新评审。" : "这一代不算数：运行停下，继续时这一代重跑。";
      if (session.status === "error") return ["评审会话出错：", session.error || ""];
      if (session.status !== "infra_failed") return null;
      if (!session.stalled) return ["评审会话没有得到模型回复：", `${session.upstream_error || "服务故障"}。${then}`];
      return ["模型服务故障让评审会话没法工作：", `${stalledFor(session)}都在等失败的模型调用，也没有留下能比较的候选。${then}`
        + `${session.upstream_error ? `最后一次失败：${session.upstream_error}` : ""}`];
    }

    function EvolverPage({ id, go, catalog, back }) {
      const [run = "", generation = "", stage = "", branch = ""] = String(id || "").split("|");
      const { data, error } = useResource(Api.evolverSession(run, generation, true, stage || null, branch || null));
      const [flash, setFlash] = useState(null);
      useEffect(() => {
        if (!flash) return undefined;
        const timer = setTimeout(() => setFlash(null), 1800);
        return () => clearTimeout(timer);
      }, [flash]);
      const jump = useCallback((where) => {
        document.getElementById(`eg-turn-${where[0]}-${where[1]}`)?.scrollIntoView({ behavior: "smooth", block: "center" });
        setFlash(`${where[0]}-${where[1]}`);
      }, []);
      const resolvedGen = isNum(data?.generation)
        ? Number(data.generation)
        : (/^\d+$/.test(String(generation).trim()) ? Number(generation) : null);
      const toRun = back || (resolvedGen !== null
        ? { page: "evolution", id: run, focus: { generation: resolvedGen } }
        : { page: "evolution", id: run });
      const returningLabel = resolvedGen !== null
        ? `← 返回运行的第 ${resolvedGen} 代`
        : (data?.bootstrap || /^(?:boot|bootstrap|b\d)/i.test(String(generation).trim())
          ? "← 返回运行（模板引导）"
          : "← 返回运行");
      const returning = h("button", { className: "eg-back", onClick: () => go(toRun) }, returningLabel);
      if (error && !data) return h(Fragment, null, returning, h(Alert, { tone: "danger" }, `读不到评审会话：${error.message}`));
      if (!data) return h(Fragment, null, returning, hint("正在读取评审会话…"));
      const session = data.session || {};
      const trouble = sessionTrouble(session);
      const calls = session.activity?.tool_calls || {};
      const used = Object.values(calls).reduce((sum, count) => sum + count, 0);
      const stageTrim = String(stage || "").trim();
      const parsedStageNum = /^\d+$/.test(stageTrim) ? Number(stageTrim) : null;
      const bootTokenMatch = stageTrim.match(/^(?:(?:bootstrap|boot)[_-]?|b[_-]?)(\d+)$/i);
      const parsedBootStageNum = parsedStageNum ?? (bootTokenMatch ? Number(bootTokenMatch[1]) : null);
      const bootStepNum = data.bootstrap
        ? (isNum(data.bootstrap_step) ? Number(data.bootstrap_step) : parsedBootStageNum)
        : null;
      const bootSteps = data.bootstrap && Array.isArray(data.bootstrap_steps) && data.bootstrap_steps.length > 1
        ? data.bootstrap_steps : null;
      const stageLabel = data.bootstrap
        ? ` · 模板引导${bootStepNum ? `第 ${bootStepNum} 步` : ""}`
        : (stage ? ` · 接力阶段 ${stage}${data.total_stages ? `/${data.total_stages}` : ""}` : "");
      const branchNum = branch ? Number(branch) : data.beam_branch;
      const branchLabel = branchNum ? ` · 束分支 ${branchNum}` : "";
      const beamBranches = Array.isArray(data.beam_branches) && data.beam_branches.length > 1 ? data.beam_branches : null;
      const navGen = resolvedGen !== null ? resolvedGen : 1;
      return h(Fragment, null, returning,
        h("div", { className: "eg-head" }, h("div", { className: "eg-head-main" },
          h("div", { className: "eg-title-line" }, h("h1", null, `第 ${data.generation} 代${stageLabel}${branchLabel}的评审会话`), h(StatusTag, { map: SESSION_STATUS, keyName: session.status })),
          bootSteps ? h("div", { className: "eg-chip-row", style: { marginTop: 6, marginBottom: 6 } },
            bootSteps.map((item) => {
              const stepIdx = Number(item.step || 0);
              const active = stepIdx === Number(bootStepNum || 0);
              return h("button", {
                key: stepIdx,
                type: "button",
                className: `eg-chip${active ? " eg-chip-active" : ""}`,
                style: active ? { fontWeight: 600, borderColor: "var(--dsw-alias-border-focus, currentColor)" } : undefined,
                onClick: () => go({ page: "evolver", id: `${run}|${navGen}|bootstrap_${stepIdx}`, back }),
              }, `引导第 ${stepIdx} 步${isNum(item.best_score) ? ` (${signed(item.best_score, 3)})` : ""}`);
            })) : null,
          beamBranches ? h("div", { className: "eg-chip-row", style: { marginTop: 6, marginBottom: 6 } },
            beamBranches.map((item) => {
              const b = Number(item.branch || 0);
              const active = b === Number(branchNum || 0);
              return h("button", {
                key: b,
                type: "button",
                className: `eg-chip${active ? " eg-chip-active" : ""}`,
                style: active ? { fontWeight: 600, borderColor: "var(--dsw-alias-border-focus, currentColor)" } : undefined,
                onClick: () => go({ page: "evolver", id: `${run}|${resolvedGen ?? generation}|${stage}|${b}`, back }),
              }, `束分支 ${b}${item.parent ? ` (${short(item.parent)})` : ""}`);
            })) : null,
          h("p", null, "评审智能体在自己的工作区里读证据、在候选目录里改 Harness，用宿主的工具检查。下面依次是它看过的材料、关键动作、产出的候选、最后的总结和完整的每一步。"),
          h("div", { className: "eg-meta" },
            h("span", null, h("b", null, "运行"), h(Link, { onClick: () => go(toRun) }, data.run_id)),
            data.bootstrap ? h("span", null, h("b", null, "模板引导"), `第 ${bootStepNum || 1} 步`)
              : (stage ? h("span", null, h("b", null, "接力阶段"), `第 ${stage}${data.total_stages ? ` / ${data.total_stages}` : ""} 段`) : null),
            session.model ? h("span", null, h("b", null, "模型"), session.model) : null,
            h("span", null, h("b", null, "这一代的在任"), h(Mono, null, short(data.incumbent))),
            h("span", null, h("b", null, "开始"), when(data.started_at, true))))),
        trouble ? h(Alert, { tone: "danger" }, h("b", null, trouble[0]), trouble[1]) : null,
        h("div", { className: "eg-stats" },
          h(Stat, { label: "用时", value: duration(session.seconds) }),
          h(Stat, { label: "Token", value: tokens(session.tokens), sub: session.metered_tokens ? `计费 ${tokens(session.metered_tokens)}` : "" }),
          h(Stat, { label: "步数", value: String(data.turns ?? "–"), sub: `${session.llm_calls ?? "–"} 次模型调用${session.failed_calls ? `，失败 ${session.failed_calls} 次` : ""}`
            + `${session.continuations ? `；含 ${session.continuations} 段续跑` : ""}` }),
          h(Stat, { label: "工具调用", value: `${used} 次`, sub: Object.entries(calls).map(([name, count]) => `${toolName(name).label} ${count}`).join("、") })),
        h(Card, { title: "看过的材料", hint: "按第一次看的先后排列；点一项跳到那一步。来自读文件的调用和命令行里出现的路径（命令行部分是推断）。" },
          h(Reads, { reads: data.reads, onStep: jump })),
        h(Card, { title: "关键动作", hint: "调用宿主工具（检查、重置候选、记笔记、看剩余预算）和改动候选或提案文件的步骤。命令行改了哪些文件是从命令里推断的。" },
          h(Actions, { items: data.timeline, onStep: jump, catalog })),
        h(Card, { title: "产出的候选", hint: "会话结束后宿主再检查一遍；回合、比较和结果在运行页这一代的过程里。",
          actions: h(Button, { onClick: () => go(toRun) }, "看这一代的比较和结果") },
        (data.candidates || []).length ? data.candidates.map((candidate) => {
          const originText = candidate.base?.label
            ? ` · 从存档 ${candidate.base.label} 出发`
            : (candidate.beam_parent && candidate.beam_parent !== data.incumbent
              ? ` · 从束起点 ${candidate.beam_parent_label || short(candidate.beam_parent)} 出发`
              : " · 从在任版本出发");
          const evRefs = candidate.hypothesis?.evidence_refs || [];
          return h("div", { key: candidate.name, className: "eg-note" },
            h("b", null, `候选 ${candidate.name}`), " ", h(StatusTag, { map: CAND_STATUS, keyName: candidate.status }),
            candidate.beam_branch != null ? h(Fragment, null, " ", h(Tag, { tone: "info" }, `束分支 ${candidate.beam_branch}`)) : null,
            " ", h(Mono, null, short(candidate.digest)),
            h("span", { className: "eg-faint" }, originText),
            evRefs.length ? h("div", { className: "eg-faint" }, `修改依据：${evRefs.join("、")}`) : null,
            candidate.summary ? h("div", null, candidate.summary) : null);
        }) : hint("没有候选。")),
        data.final_text ? h(Card, { title: "评审的总结（会话最后的回复）" }, h(Markdown, { text: data.final_text })) : null,
        (data.notes || []).length ? h(Card, { title: "记下的笔记", hint: "以后各代的评审在证据里会读到。" },
          data.notes.map((note, index) => h("div", { key: index, className: "eg-note" }, h("span", { className: "eg-chip" }, NOTE_KIND[note.kind] || note.kind), " ", note.text))) : null,
        h(Card, { title: "每一步", hint: "每一步的思考、工具调用和结果；点开一行看完整的参数和结果（过长处保留首尾）。系统提示和 DSH 注入的上下文只列出名字，工作区写作 /workspace。" },
          h(SessionSteps, { threads: data.threads, flash })));
    }

    /** An episode's sessions step by step, read when asked for (the log can be long). */
    function TranscriptCard({ record }) {
      const [shown, setShown] = useState(false);
      const running = epKey(record) === "running";
      const { data, error } = useResource(shown ? Api.episodeTranscript(record.episode) : null);
      let body = null;
      if (shown) {
        body = error ? h(Alert, { tone: "warning" }, `读不到会话记录：${error.message}`) : !data ? hint("正在读取会话记录…")
          : h(SessionSteps, { threads: data.threads });
      }
      return h(Card, { title: "会话记录", hint: running ? "回合结束后可以看到智能体每一步的思考、工具调用和结果。"
        : "智能体每一步的思考、调用的工具和得到的结果。系统提示和 DSH 注入的上下文只列出名字，工作区写作 /workspace。",
      actions: h(Button, { disabled: running, onClick: () => setShown(!shown) }, shown ? "收起" : "显示每一步") }, body);
    }

    /* ---- experts ------------------------------------------------------------------------------------------- */

    function ExpertPage({ go, catalog }) {
      const { data, error, reload } = useResource(Api.expert, { interval: 15000 });
      const [answers, setAnswers] = useState({});
      const [note, setNote] = useState({ scope: "*", text: "", by: "" });
      const editNote = (key, event) => {
        const value = event.target.value;
        setNote((old) => ({ ...old, [key]: value }));
      };
      const questions = data?.questions || [];
      const open = questions.filter((item) => !item.answers.length);
      const answered = questions.filter((item) => item.answers.length);
      const send = async (path, body, done) => {
        try {
          await api(path, { body });
          toast("已保存");
          done();
          reload();
        } catch (failure) {
          toast(`保存失败：${failure.message}`, "danger");
        }
      };
      const source = (item) => item.task_id ? `回合 ${item.run_id} · ${taskShort(catalog, item.task_id)}` : `进化运行 ${item.run_id} 的评审智能体`;
      const scopes = ["*", ...(catalog?.datasets || []), ...(catalog?.tasks || []).map((task) => task.id)];
      return h(Fragment, null,
        h(PageHead, { title: "专家参与", text: "智能体遇到需要领域判断的问题会留言，然后继续工作，不等待回答。专家的回答和主动给出的提示写入账本；之后匹配任务的回合会在 data/expert.md 里读到，评审智能体在证据里也能看到。" }),
        error ? h(Alert, { tone: "danger" }, `读取失败：${error.message}`) : null,
        h(Card, { title: `待回答（${open.length}）` }, open.length ? open.map((item) => h("div", { key: item.id, className: "eg-note" },
          h("div", { className: "eg-faint" }, `${when(item.at)} · ${source(item)}`),
          h("div", { className: "eg-q" }, item.question), item.context ? h("div", { className: "eg-hint" }, item.context) : null,
          h("textarea", { className: "eg-input", rows: 3, style: { marginTop: "8px" }, value: answers[item.id] || "", placeholder: "写下回答",
            onChange: (event) => {
              const value = event.target.value;
              setAnswers((old) => ({ ...old, [item.id]: value }));
            } }),
          h("div", { className: "eg-actions", style: { marginTop: "8px" } }, h(Button, { variant: "primary", disabled: !(answers[item.id] || "").trim(),
            onClick: () => send(Api.expertAnswer, { question: item.id, text: answers[item.id].trim() }, () => setAnswers((old) => ({ ...old, [item.id]: "" }))) }, "提交回答"),
          item.task_id ? h(Button, { onClick: () => go({ tab: "episodes", page: "episode", id: item.run_id }) }, "查看回合") : null))) : hint("现在没有待回答的问题。")),
        h(Card, { title: "主动提示", hint: "不必等问题：给某个数据集或任务写下领域知识，之后的回合都会读到。" },
          h("div", { className: "eg-form" },
            h("label", { className: "eg-field" }, h("span", null, "适用范围"), h("select", { className: "eg-input", value: note.scope, onChange: (event) => editNote("scope", event) },
              scopes.map((scope) => h("option", { key: scope, value: scope }, scope === "*" ? "全部任务" : scope)))),
            h("label", { className: "eg-field" }, h("span", null, "署名（可选）"), h("input", { className: "eg-input", maxLength: 200, value: note.by, onChange: (event) => editNote("by", event) }))),
          h("label", { className: "eg-field", style: { marginTop: "12px" } }, h("span", null, "提示"),
            h("textarea", { className: "eg-input", rows: 3, value: note.text, placeholder: "例如：夜间通风关闭时，CO₂ 主要由补光下的光合吸收决定", onChange: (event) => editNote("text", event) })),
          h("div", { className: "eg-actions", style: { marginTop: "10px" } }, h(Button, { variant: "primary", disabled: !note.text.trim(),
            onClick: () => send(Api.expertNote, { scope: note.scope, text: note.text.trim(), by: note.by.trim() }, () => setNote((old) => ({ ...old, text: "" }))) }, "保存提示")),
          (data?.notes || []).length ? h("div", { style: { marginTop: "12px" } }, data.notes.slice().reverse().map((item, index) => h("div", { key: index, className: "eg-note" },
            h("span", { className: "eg-chip" }, item.scope === "*" ? "全部任务" : item.scope), " ", item.text, h("span", { className: "eg-faint" }, ` · ${when(item.at)}${item.by ? ` · ${item.by}` : ""}`)))) : null),
        answered.length ? h(Card, { title: `已回答（${answered.length}）` }, answered.map((item) => h("div", { key: item.id, className: "eg-note" },
          h("div", { className: "eg-q" }, item.question),
          item.answers.map((answer, index) => h("div", { key: index }, `答：${answer.text}`, h("span", { className: "eg-faint" }, ` · ${when(answer.at)}${answer.by ? ` · ${answer.by}` : ""}`))),
          h("div", { className: "eg-faint" }, source(item))))) : null);
    }

    /* ---- training data --------------------------------------------------------------------------------------- */

    function ExportPreview({ id }) {
      const { data, error } = useResource(Api.exportDetail(id));
      if (error) return h(Alert, { tone: "warning" }, error.message);
      if (!data) return hint("正在读取…");
      const sft = data.sft_preview;
      const pair = data.preference_preview;
      return h(Fragment, null,
        sft ? h("div", { className: "eg-panel", style: { marginTop: "10px" } }, h("h3", null, `第一条 SFT 样本：${sft.messages} 条消息，${sft.tools} 个工具`),
          h("div", { className: "eg-hint" }, `${sft.meta?.kind === "evolver" ? "评审会话" : "回合"} ${sft.meta?.session || ""} · ${sft.meta?.task || ""} · 隐藏期 ${signed(sft.meta?.score)}`),
          sft.head.map((message, index) => h("div", { key: index, className: "eg-note" },
            h("span", { className: "eg-chip" }, message.role), message.tool_calls?.length ? h("span", { className: "eg-faint" }, ` 调用 ${message.tool_calls.join("、")}`) : null,
            message.reasoning_chars ? h("span", { className: "eg-faint" }, ` · 推理 ${message.reasoning_chars} 字`) : null,
            message.text ? h("div", { className: "eg-mono", style: { whiteSpace: "pre-wrap", marginTop: "4px" } }, message.text + (message.chars > message.text.length ? " …" : "")) : null))) : null,
        pair ? h("div", { className: "eg-panel", style: { marginTop: "10px" } }, h("h3", null, "第一个偏好对"),
          h("div", { className: "eg-hint" }, `任务 ${pair.meta?.task} · 胜方 ${pair.meta?.chosen?.session} (${signed(pair.meta?.chosen?.score)}) · 负方 ${pair.meta?.rejected?.session} (${signed(pair.meta?.rejected?.score)}) · 差 ${signed(pair.meta?.delta)}`)) : null);
    }

    function DataPage() {
      const [fast, setFast] = useState(false);
      const { data, error, reload } = useResource(Api.exports, { interval: fast ? 3000 : 20000 });
      const [options, setOptions] = useState({ min_score: "0", evolver: true, include_failed: false, margin: "0.02", cross_prompt: false });
      const [posting, setPosting] = useState(false);
      const [preview, setPreview] = useState(null);
      const items = data || [];
      useEffect(() => setFast(items.some((item) => item.running)), [items]);
      const option = (key, read) => (event) => {
        const value = read(event.target);
        setOptions((old) => ({ ...old, [key]: value }));
      };
      const start = async () => {
        const rawMin = options.min_score.trim();
        const minScore = rawMin === "" ? null : Number(rawMin);
        if (minScore !== null && !Number.isFinite(minScore)) {
          toast("导出失败：SFT 最低分必须是有效数字或留空", "danger");
          return;
        }
        const rawMargin = options.margin.trim();
        const margin = rawMargin === "" ? 0.02 : Number(rawMargin);
        if (!Number.isFinite(margin) || margin < 0) {
          toast("导出失败：偏好对最小分差必须是非负数字", "danger");
          return;
        }
        setPosting(true);
        try {
          const body = { evolver: options.evolver, include_failed: options.include_failed, margin,
            cross_prompt: options.cross_prompt, min_score: minScore };
          const started = await api(Api.exports, { body });
          toast(`正在导出到 ${started.path}`);
          reload();
        } catch (failure) {
          toast(`导出失败：${failure.message}`, "danger");
        } finally {
          setPosting(false);
        }
      };
      const COUNT = [["sft", "SFT 线程"], ["preferences", "偏好对"], ["episodes", "回合"], ["notes", "笔记"], ["sessions", "会话"]];
      return h(Fragment, null,
        h(PageHead, { title: "训练数据", text: "每个回合和评审会话的完整模型调用都保存在轨迹里。导出时按对话线程重建成多轮 SFT 样本（含推理和工具调用），同一任务上隐藏期成绩可信地拉开差距的两个回合组成偏好对；笔记汇成经验库。" }),
        h(Card, { title: "导出", hint: "写到账本旁的 exports/ 目录：sft.jsonl、preferences.jsonl、episodes.jsonl、notes.jsonl 和 manifest.json。工作区路径会替换成 /workspace，凭据不会进入数据。" },
          h("div", { className: "eg-form" },
            h("label", { className: "eg-field" }, h("span", null, "SFT 的隐藏期总分须高于"), h("input", { className: "eg-input", value: options.min_score, onChange: option("min_score", (input) => input.value) }), h("small", null, "0 = 朴素基线；留空则不按分数过滤。只收有被接受提交的回合")),
            h("label", { className: "eg-field" }, h("span", null, "偏好对的最小分差"), h("input", { className: "eg-input", value: options.margin, onChange: option("margin", (input) => input.value) })),
            h("label", { className: "eg-check" }, h("input", { type: "checkbox", checked: options.evolver, onChange: option("evolver", (input) => input.checked) }), "包括评审智能体的会话"),
            h("label", { className: "eg-check" }, h("input", { type: "checkbox", checked: options.include_failed, onChange: option("include_failed", (input) => input.checked) }), "也导出不合格的会话（meta 里有标记）"),
            h("label", { className: "eg-check" }, h("input", { type: "checkbox", checked: options.cross_prompt, onChange: option("cross_prompt", (input) => input.checked) }), "也导出提示不同的偏好对（不同 Harness，附 rejected_prompt）")),
          h("div", { className: "eg-actions", style: { marginTop: "12px" } }, h(Button, { variant: "primary", disabled: posting || items.some((item) => item.running), onClick: start }, posting ? "正在开始…" : "导出训练数据"))),
        error ? h(Alert, { tone: "danger" }, `读取失败：${error.message}`) : null,
        items.map((item) => h(Card, { key: item.id, title: item.running ? `正在导出 ${item.id}…` : `导出 ${item.id}`,
          hint: item.created_at ? `${when(item.created_at, true)} · ecogym ${item.ecogym || ""}` : item.error || "",
          actions: item.running || item.error ? null : h(Fragment, null, h(Button, { onClick: () => copy(item.path) }, "复制路径"),
            h(Button, { onClick: () => setPreview(preview === item.id ? null : item.id) }, preview === item.id ? "收起预览" : "预览样本")) },
        item.error ? h(Alert, { tone: "danger" }, item.error) : null,
        item.counts ? h("div", { className: "eg-stats" }, COUNT.map(([key, label]) => h(Stat, { key, label, value: String(item.counts[key] ?? 0) }))) : null,
        item.files ? h("div", { className: "eg-chips" }, Object.entries(item.files).map(([name, size]) => h("span", { key: name, className: "eg-chip eg-mono" }, `${name} ${bytes(size)}`))) : null,
        item.skipped && Object.keys(item.skipped).length ? hint(`跳过：${Object.entries(item.skipped).map(([reason, count]) => `${reason} ${count}`).join("；")}`) : null,
        item.path ? hint(h(Mono, null, item.path)) : null,
        preview === item.id ? h(ExportPreview, { id: item.id }) : null)));
    }

    /* ---- tasks --------------------------------------------------------------------------------------------- */

    /** A suite's adoption gate in words (the suite's ``gates``; also shown with a run's settings). */
    function gateText(gates) {
      if (!gates) return "–";
      const interval = gates.test === "signed_rank" ? "各任务增益的符号秩区间（Wilcoxon 符号秩检验的 Hodges–Lehmann 区间）" : "各任务增益的 t 区间";
      return `平均增益大于 ${gates.min_delta}；区间下限大于 0（3 个及以上训练任务时是${interval}，置信度 ${Math.round((gates.confidence || 0) * 100)}%，多个候选时按 Bonferroni 调整）；没有任务的损失超过 ${gates.task_cap} 且它自己的区间整体低于 0（两个版本在这个任务上都至少有 2 个回合时才判断）。`;
    }

    function SuiteCard({ suite, catalog }) {
      const domainSummary = formatSuiteDomains(suite);
      const stepHorizon = formatStepsHorizons(suite, catalog);
      const targets = summarizeTargets(suite, catalog);
      const pairs = [];
      if (domainSummary) pairs.push(["覆盖领域", domainSummary]);
      if (stepHorizon) pairs.push(["步长与时距", stepHorizon]);
      if (targets) pairs.push(["预测目标", targets]);
      pairs.push(["任务规模", `训练 ${suite.train.length} 个 / 留出 ${suite.holdout_tasks} 个`]);
      pairs.push(["采纳门槛", gateText(suite.gates)]);
      const actions = h(Fragment, null,
        suite.known_future === true ? h(Tag, { tone: "info" }, "可控世界模型")
          : suite.known_future === false ? h(Tag, { tone: "neutral" }, "旧版纯历史 v1") : null,
        isCompactSuite(suite) ? h(Tag, { tone: "neutral" }, "精简变体") : null,
        suite.has_probes === true ? h(Tag, { tone: "neutral" }, "物理探针") : null,
        suite.data_ready === true ? h(Tag, { tone: "success" }, "已就绪")
          : suite.data_ready === false ? h(Tag, { tone: "warning" }, "需拉取数据") : null);
      return h(Card, { key: suite.id, title: suiteDisplayName(suite), hint: suite.id, actions },
        h(KV, { pairs }),
        suite.data_ready === false ? h("div", { style: { marginTop: "8px" } }, h(SuiteFetchHint, {
          missing: suite.missing_datasets,
          trainMissing: suite.train_missing_datasets,
          holdoutMissing: suite.holdout_missing_datasets,
        })) : null,
        h(Details, { summary: `训练任务明细（${suite.train.length} 个）${suite.notes ? "与详细说明" : ""}` },
          h("p", { className: "eg-hint", style: { marginTop: "6px" } }, suite.train.map((task) => taskShort(catalog, task)).join("、")),
          suite.notes ? h("p", { className: "eg-hint", style: { whiteSpace: "pre-wrap" } }, suite.notes) : null));
    }

    function TasksPage({ catalog, catalogError }) {
      if (!catalog) return h(CatalogPending, { error: catalogError });
      const { multi, single, legacy } = groupSuites(catalog.suites || []);
      const tasks = catalog.tasks || [];
      return h(Fragment, null,
        h(PageHead, { title: "任务", text: "任务组按「多领域综合」与「单领域」组织，每个任务组分为训练任务（进化时使用）和留出任务（仅在最终验证时运行）。已就绪的数据集排在前面；新领域接入方法见 docs/new-domain.md。" }),
        multi.length ? h(Fragment, null,
          h("h2", { className: "eg-section-title" }, `综合总任务组（多领域联合进化 · ${multi.length} 个）`),
          multi.map((suite) => h(SuiteCard, { key: suite.id, suite, catalog }))) : null,
        single.length ? h(Fragment, null,
          h("h2", { className: "eg-section-title" }, `单领域任务组（一域一组 · ${single.length} 个）`),
          single.map((suite) => h(SuiteCard, { key: suite.id, suite, catalog }))) : null,
        legacy.length ? h("div", { style: { marginTop: "18px" } },
          h(Details, { summary: `历史旧版（v1 / @1）与精简变体（对照用 · ${legacy.length} 个）` },
            legacy.map((suite) => h(SuiteCard, { key: suite.id, suite, catalog })))) : null,
        tasks.length ? h(Fragment, null,
          h("h2", { className: "eg-section-title" }, `底层任务卡明细（${tasks.length} 个）`),
          tasks.map((task) => h(Card, {
            key: task.id,
            title: task.title,
            hint: task.id,
            actions: h(Fragment, null,
              task.known_future === true ? h(Tag, { tone: "info" }, "可控世界模型")
                : task.known_future === false ? h(Tag, { tone: "neutral" }, "旧版纯历史 v1") : null,
              task.data_ready === true ? h(Tag, { tone: "success" }, "已就绪")
                : task.data_ready === false ? h(Tag, { tone: "warning" }, "需拉取数据") : null),
          },
          h(KV, { pairs: [
            ["数据集", `${task.dataset}（步长 ${task.step}）`],
            ["预测目标", task.targets.map((target) => `${target.label || target.name}（${UNITS[target.unit] || target.unit || "–"}）`).join("、")],
            ["时距", task.horizons.map((hz) => horizonText(task, hz)).join("、")],
            ["默认 episode", (task.episodes || []).join("、") || "–"],
          ] })))) : null,
        h("p", { className: "eg-hint", style: { marginTop: "16px" } }, `ecogym ${catalog.version} · 账本 `, h(Mono, null, catalog.ledger)));
    }

    /* ---- about: what the project does and how the parts fit ---------------------------------------------------- */

    const STAGE_INFO = {
      calibration_fit: ["拟合期", "visible", "智能体可见，用来拟合它的程序"],
      calibration_uq: ["本地检验期", "local", "智能体可见：evaluate_local 和 submit 在这里打分，智能体用它在回合里挑版本"],
      model_selection: ["隐藏期", "hidden", "只有宿主能看到：被评分的程序用它之前的全部行拟合，再逐时刻预报；比较 Harness 版本只用这个成绩"],
      validation: ["封存 validation", "sealed", "进化中谁都没看过：独立验证和各次采纳的复核用它，每个版本每个任务只评一次"],
      final_test: ["封存 final_test", "sealed", "最后一道检验，在 validation 之后，每个版本每个任务只评一次"],
    };
    const EPISODE_FACTS = [
      ["工作区", "TASK.md（目标、评分、接口、时限、预算），AGENTS.md（Harness 的说明和经验），data/（可见数据、列说明、领域背景、专家意见），submission/（Harness 的起始代码）"],
      ["起始程序", "智能体开始前，宿主先在本地检验期上运行 submission/ 里原有的程序（模板）；默认按双折因果前滚检验（walk_forward/1）：近期检验窗高至少 0.02、更早拟合折不退化、双折均值高至少 0.015 且单时距退化不超 0.05 时才替换模板，否则评分用模板"],
      ["工具", "task_info（剩余时间、预算、现在评分用哪个程序）、evaluate_local（本地检验）、submit（提交，告诉你是否替换了起始程序）、note（记下发现和教训）、ask_expert（给专家留言，不等回答）"],
      ["沙箱", "只能读写自己的回合目录，只能连本机的模型网关和工具服务"],
      ["模型网关", "真实密钥留在本机；按成本计 token，到预算或截止时间就拒绝调用；每次请求和回复都记进轨迹"],
      ["续跑", "智能体在剩余时间超过四分之一时就结束的，宿主开一段新会话请它继续（最多 3 段）；一段续跑既没有检验也没有提交就停"],
      ["结束后", "裁判在隐藏期上评分；模型调用、工具调用、工作区和 DSH 会话存进轨迹，之后可以导出为训练数据"],
    ];
    const TERMS = [
      ["Harness", "智能体带进每个任务的全部内容：说明、技能、起始代码库、经验和 DSH 设置。进化的就是它。"],
      ["回合", "一个智能体按一版 Harness 独立解一个任务的一次运行。"],
      ["在任 / 候选", "当前被采纳的版本 / 评审新写的、等待比较的版本。"],
      ["代", "一次评审，加上候选和在任版本在每个训练任务上的回合，再加一次比较。第 0 代只跑起点版本。"],
      ["训练任务 / 留出任务", "进化中比较版本用的任务 / 评审看不到、只在最终验证时运行的任务。"],
      ["技能", "每格 = (RMSE基线 − RMSE) / max(RMSE, RMSE基线)；总分是逐格加权平均，0 等于朴素基线。"],
      ["隐藏期 / 封存时期", "隐藏期：智能体看不到、宿主用来比较版本的一段时间。封存时期：更晚的一段，智能体和评审都看不到，只用来验证（最终验证和各次采纳的复核），每个版本每个任务只评一次。"],
      ["采纳门槛", "候选比在任版本平均高得足够多（默认 0.005），各训练任务增益的区间整段在 0 以上，而且没有任务可信地变差太多，才换上；各任务组的完整规则在「任务」页。"],
      ["账本", "只追加的事件记录；运行中断后从它恢复，面板上的每个数字都从它算出。"],
      ["SFT 线程 / 偏好对", "从回合轨迹导出的多轮训练样本 / 同一任务上成绩可信地不同的两个回合。"],
    ];

    function Timeline({ task }) {
      const { data, error } = useResource(task ? Api.stages(task) : null);
      if (error) return h(Alert, { tone: "warning" }, `读不到时间分段：${error.message}`);
      if (!data) return hint("正在读取…");
      const total = data.days || 1;
      const info = (item) => STAGE_INFO[item.stage] || [item.stage, "visible", ""];
      return h(Fragment, null,
        h("div", { className: "eg-timeline", role: "img", "aria-label": "时间分段" }, data.stages.map((item) => {
          const [label, kind] = info(item);
          return h("div", { key: item.stage, className: "eg-seg", "data-kind": kind, title: `${label}：${item.start} → ${item.end}`,
            style: { left: `${(item.from_days / total) * 100}%`, width: `${(item.days / total) * 100}%` } }, label);
        })),
        h(Table, { head: ["时期", "时间", ["天数", "num"], "谁能看到、做什么用"], style: { marginTop: "8px" } }, data.stages.map((item) => {
          const [label, kind, who] = info(item);
          return h("tr", { key: item.stage },
            h("td", { style: { whiteSpace: "nowrap" } }, h("span", { className: "eg-swatch", "data-kind": kind }), label),
            h("td", { style: { whiteSpace: "nowrap" } }, h(Mono, null, `${item.start.replace("T", " ").slice(0, 16)} → ${item.end.replace("T", " ").slice(0, 16)}`)),
            h("td", { className: "num" }, plain(item.days, 1)), h("td", null, who));
        })),
        hint("相邻两段之间留出一小段间隔（embargo），预报时距不会跨进下一段。智能体的数据文件到隐藏期开始前为止；裁判评隐藏期时用它之前的全部行拟合，再逐个时间步送入新观测。"));
    }

    function AboutPage({ catalog, catalogError }) {
      const tasks = [...new Set((catalog?.suites || []).flatMap((suite) => suite.train))];
      const [task, setTask] = useState(null);
      if (!catalog) return h(CatalogPending, { error: catalogError });
      const shown = task || tasks[0];
      return h(Fragment, null,
        h(PageHead, { title: "介绍", text: "ecogym 让大模型研究智能体在生态预测任务上自己做研究：看数据、查资料、写预测程序、检验和提交。它带进任务的工作方式（Harness）由评审智能体根据成绩和完整轨迹不断改进，只有在多任务比较中可信地变好才被采纳。过程中积累可复用的知识（技能、代码库、经验、专家意见）和完整的轨迹，轨迹可以导出为训练数据。DSH 本身不改，打分全部由宿主上的确定性代码完成，不交给大模型。" }),
        h(Card, { title: "整体流程", hint: "第 1–4 步每一代重复一次（第 0 代只让起点版本跑第 1、2 步，作为基线）；最后一代结束后做第 5 步。" },
          h("div", { className: "eg-flow" }, FLOW.map(([title, , text], index) => h("div", { key: title, className: "eg-step" },
            h("b", null, h("i", null, index + 1), title), h("p", null, text))))),
        h(Card, { title: "术语" }, h(KV, { pairs: TERMS })),
        h(Card, { title: "数据怎么切、谁能看到", hint: "任务卡给定数据集、预测目标和时距。每个任务的数据按时间切成五段，智能体只拿到隐藏期之前的部分；下面是一个训练任务的实际分段。",
          actions: tasks.length > 1 ? h("select", { className: "eg-input", style: { width: "auto" }, value: shown, onChange: (event) => setTask(event.target.value) },
            tasks.map((id) => h("option", { key: id, value: id }, taskShort(catalog, id)))) : null },
          shown ? h(Timeline, { task: shown }) : hint("还没有任务组。")),
        h(Card, { title: "一个回合里有什么" }, h(KV, { pairs: EPISODE_FACTS })),
        h("p", { className: "eg-hint", style: { marginTop: "16px" } }, "关闭页面不影响运行；重启后端时，进化停在最后一个完成的代，之后可以继续（勾选了自动继续的运行会自己继续）。"
          + "面板、DSH 插件、ecogym 服务和账本怎么配合，见 docs/architecture.md；服务的全部接口可以从 GET /api/routes 读到。"));
    }

    /* ---- panel ----------------------------------------------------------------------------------------------- */

    // Top-bar pages, with what each is for (its tooltip). A page inside a tab (a run, an episode, the new-evolution
    // form) is nav.page with nav.id.
    const TABS = [
      ["evolutions", "进化", "进化运行；一次运行分四部分看：概览、每一代、版本与成绩、设置"],
      ["episodes", "回合", "全部回合：逐格技能、本地检验与提交、笔记、会话记录"],
      ["expert", "专家", "回答智能体提给专家的问题，或主动写下领域提示；之后的回合和评审都会读到"],
      ["data", "训练数据", "把回合和评审会话导出为多轮 SFT 线程和偏好对"],
      ["tasks", "任务", "任务组的训练与留出任务、采纳门槛，各任务的数据集、目标和时距"],
      ["about", "介绍", "这个项目在做什么：流程、术语、数据怎么切"],
    ];
    let remembered = { tab: "evolutions", page: null, id: null };

    /** Keeps a page's error inside the panel (DSH would otherwise replace the whole main column). */
    class Boundary extends React.Component {
      constructor(props) {
        super(props);
        this.state = { error: null };
      }

      static getDerivedStateFromError(error) {
        return { error };
      }

      componentDidUpdate(previous) {
        if (previous.page !== this.props.page && this.state.error) this.setState({ error: null });
      }

      render() {
        if (!this.state.error) return this.props.children;
        return h(Alert, { tone: "danger" }, h("b", null, "这个页面出错了："), String(this.state.error?.message || this.state.error),
          h("div", { style: { marginTop: "8px" } }, h(Button, { onClick: () => this.setState({ error: null }) }, "重试")));
      }
    }

    function EcogymPanel() {
      const [nav, setNav] = useState(remembered);
      const [restarting, setRestarting] = useState(false);
      const [backendEpoch, setBackendEpoch] = useState(0);
      const status = useResource(Api.status, { interval: 4000 });
      const ready = status.data?.state === "ready";
      const backendIdentity = ready
        ? `${status.data?.mode || "local"}|${status.data?.pid ?? ""}|${status.data?.remote_url || ""}|${status.data?.ready_at || ""}`
        : "";
      const { catalog, error: catalogError } = useCatalog(ready, `${backendEpoch}|${backendIdentity}`);
      const expert = useResource(Api.expert, { interval: 30000, enabled: ready });
      const openQuestions = (expert.data?.questions || []).filter((item) => !item.answers.length).length;
      const scroller = useRef(null);
      const go = useCallback((next) => {
        setNav((old) => {
          // back: where the page's back button leads (a run page opened at one generation: focus)
          const value = { tab: next.tab || old.tab, page: next.page ?? null, id: next.id ?? null, back: next.back ?? null, focus: next.focus ?? null };
          remembered = value;
          return value;
        });
        if (scroller.current) scroller.current.scrollTop = 0;
      }, []);
      const restart = async () => {
        if (restarting) return;
        setRestarting(true);
        try {
          await api(Api.restart, { body: {} });
          invalidateBackendCaches();
          setBackendEpoch((value) => value + 1);
          toast("正在重新启动后端");
          status.reload();
        } catch (failure) {
          toast(`重启失败：${failure.message}`, "danger");
        } finally {
          setRestarting(false);
        }
      };
      let page;
      if (!ready) page = h(BackendCard, { status: status.data, error: status.data ? null : status.error, onRestart: restart });
      else if (nav.page === "new") page = h(NewEvolution, { go, catalog, catalogError });
      else if (nav.page === "evolution") page = h(EvolutionPage, { key: nav.id, id: nav.id, go, catalog, focus: nav.focus });
      else if (nav.page === "evolver") page = h(EvolverPage, { key: nav.id, id: nav.id, go, catalog, back: nav.back });
      else if (nav.page === "episode") page = h(EpisodePage, { key: nav.id, id: nav.id, go, catalog, back: nav.back });
      else if (nav.tab === "episodes") page = h(EpisodeList, { go, catalog });
      else if (nav.tab === "expert") page = h(ExpertPage, { go, catalog });
      else if (nav.tab === "data") page = h(DataPage, null);
      else if (nav.tab === "tasks") page = h(TasksPage, { catalog, catalogError });
      else if (nav.tab === "about") page = h(AboutPage, { catalog, catalogError });
      else page = h(EvolutionList, { go });
      const state = status.data?.state;
      const [pillText, pillDot] = ready ? ["后端运行中", "done"] : state === "starting" ? ["后端启动中", "ongoing"]
        : state === "exited" ? ["后端重启中", "warning"] : status.error ? ["插件未连接", "error"] : ["后端未运行", "error"];
      const statusTip = status.data?.mode === "remote" && status.data?.remote_url
        ? `远程后端 ${status.data.remote_url}`
        : (status.data?.pid ? `pid ${status.data.pid}` : "");
      return h("div", { className: "eg" },
        h("header", { className: "eg-bar" },
          h("span", { className: "eg-brand" }, h(Leaf, { size: 18 }), "生态进化"),
          h("nav", { className: "eg-tabs", "aria-label": "生态进化" }, TABS.map(([id, label, tip]) => h("button", {
            key: id, type: "button", className: "eg-tab", title: tip, "aria-current": nav.tab === id && !nav.page ? "page" : undefined,
            onClick: () => go({ tab: id, page: null }),
          }, label, id === "expert" && openQuestions ? h("span", { className: "eg-count" }, openQuestions) : null))),
          h("span", { className: "eg-spacer" }),
          h("span", { className: "eg-pill", title: statusTip }, h(Dot, { state: pillDot }), pillText),
          ready ? h(Button, {
            onClick: restart,
            disabled: restarting,
            title: "重新加载 dsh-plugin.json 配置并重启 ecogym 后端（切换本地/远程或更新数据/环境后使用）",
          }, restarting ? "正在重启后端…" : "重新启动后端") : null,
          ready && nav.page !== "new" ? h(Button, { variant: "primary", onClick: () => go({ tab: "evolutions", page: "new" }) }, "新建进化") : null),
        h("main", { className: "eg-scroll", ref: scroller }, h("div", { className: "eg-page" },
          h(Boundary, { key: backendEpoch, page: `${nav.tab}/${nav.page}/${nav.id}` }, page))),
        h(Toasts, null));
    }

    function PanelIcon({ size = 16 }) {
      return h(Leaf, { size });
    }

    const inject = ["slots"];
    /** A failed registration costs this panel, never DSH's boot or the slot owner that declared it. */
    function guarded(ctx, slot, register) {
      try {
        ctx.slots.inject(slot, () => {
          try {
            return register();
          } catch (error) {
            console.error(`[ecogym] could not register in ${slot}`, error);
            return () => {};
          }
        });
      } catch (error) {
        console.error(`[ecogym] could not wait for ${slot}`, error);
      }
    }
    function apply(ctx) {
      host = ctx;
      guarded(ctx, "sidebar.panellist", () => ctx.slots.register({
        name: "sidebar.panellist", id: PANEL, order: 10, label: "生态进化",
      }, PanelIcon));
      guarded(ctx, "main", () => ctx.slots.register({ name: "main", key: PANEL }, EcogymPanel));
    }

    exports.apply = apply;
    exports.inject = inject;
    return module.exports;
  },
});
