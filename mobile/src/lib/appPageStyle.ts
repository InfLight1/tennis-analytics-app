// The live site leaves its theme off for older app builds. Opt this build in
// after the page has initialized, without changing session or navigation logic.
const css = `
@media screen {
  html[data-app] body { padding-bottom:24px; }
  html[data-app] .overview .band--home { margin-top:env(safe-area-inset-top); }
  html[data-app] .band--home .hello { padding-top:28px; }
  html[data-app] #signedIn { padding-top:calc(env(safe-area-inset-top) + 18px); }
  html[data-app] .band--report { padding-top:22px; }
  html[data-app] .topbar,html[data-app] .tabbar,html[data-app] #sitefoot { display:none!important; }
  :root[data-app][data-theme="dark"] {
    --page:#071b15;--tile:#102c23;--tile-2:#18392e;--line:#27483d;--line-2:#507467;
    --ink:#f9f5eb;--ink-2:#c5d7ce;--ink-3:#a5beb0;--ball:#d9ed83;--ball-ink:#032d20;
    --night:#003326;--night-2:#00583c;--ball-soft:#254834;
  }
  html[data-theme="dark"] body :is(.tile,.panel,#fixTile,.panel-sec){border-color:var(--line)}
  html[data-theme="dark"] .review #player .strip {background:#163e30;border-color:#355747}
  html[data-theme="dark"] .review #player .strip .tag,
  html[data-theme="dark"] .review .strip .cue strong,
  html[data-theme="dark"] body .tile .board-num,
  html[data-theme="dark"] body .fixes .minus {color:#d9ed83}
  html[data-theme="dark"] .overview #fixTile .why,
  html[data-theme="dark"] body .fixes .ln,
  html[data-theme="dark"] .review .strip .cue,
  html[data-theme="dark"] .review .strip .what p {color:var(--ink-2)}
  html[data-theme="dark"] .review #player .kpis>.kpi:only-child {background:#163e30}
  html[data-theme="dark"] .overview #fixTile .acts .link {background:#d9ed83;color:#032d20}
  html[data-theme="dark"] .overview #fixTile .dial,
  html[data-theme="dark"] .review #player .strip .dial {
    background:radial-gradient(closest-side,#102c23 88%,transparent 89%),conic-gradient(#d9ed83 var(--share),#355747 0)
  }
  html[data-theme="dark"] :is(.overview #fixTile,.review #player .strip) .dial :is(small,.board-num){color:var(--ink)}
}
`;

export const appPageStyle = `
document.addEventListener('DOMContentLoaded',function(){
  const sheet = document.getElementById('web-theme');
  if (!sheet || new URLSearchParams(location.search).has('mark')) return;
  sheet.disabled = false;
  const style = document.createElement('style');
  style.textContent = ${JSON.stringify(css)};
  document.head.append(style);

  const root = document.querySelector('#player, #fixTile');
  if (!root) return;
  document.body.classList.add(root.id === 'player' ? 'review' : 'overview');
  // A match can be loaded after first paint, or replaced by switching players.
  function refresh(){
    const strip = root.querySelector('.strip');
    const tip = root.querySelector('#fixes li:first-child .fold dd');
    const detail = strip && strip.querySelector('.what p');
    if (tip && detail && !strip.querySelector('.cue')) {
      const cue = document.createElement('div');
      cue.className = 'cue';
      const title = document.createElement('strong');
      title.textContent = tip.previousElementSibling.textContent;
      cue.append(title, tip.textContent.split(/(?<=[.!?])\\s/)[0]);
      strip.append(cue);
      detail.hidden = true;
    }
    const number = root.querySelector('.count .board-num,.score .board-num');
    if (!number) return;
    const dial = number.parentElement;
    const total = Number(dial.querySelector('small')?.textContent.match(/of (\\d+)/)?.[1]);
    const value = Number(number.firstChild.textContent);
    if (!total || !Number.isFinite(value) || value < 0 || value > total) return;
    dial.classList.add('dial');
    dial.style.setProperty('--share',100 * value / total + '%');
  }
  new MutationObserver(refresh).observe(root,{childList:true,subtree:true});
  refresh();
});
`;
