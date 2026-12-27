import {audit, compareSplits, csv, fields, labels, matrix, orderBy, predict, scoreCases} from './core.mjs';

const $ = id => document.getElementById(id);
const pct = n => n == null ? '—' : (n*100).toFixed(1)+'%';
const pageSize = 8;
let model, source, ranked, selected, subset, stats, size, page = 0;
let study;
const explanations = {
  confidence: 'Review the least confident predictions first. The model sees measurements only.',
  margin: 'Prioritize close calls between the two most likely fault types.',
  entropy: 'Prioritize scores spread across several possible fault types.'
};

function chart() {
  const narrow = $('plot').clientWidth < 485;
  const W = narrow ? 410 : 700, H = 264, l = 38, r = W - 12, bottom = H-23;
  const X = i => l+(r-l)*i/ranked.length;
  const Y = n => bottom-(bottom-22)*n/stats.errors;
  const current = X(size), top = Y(stats.caught);
  const path = stats.prefix.map((v,i) => `${i?'L':'M'}${X(i).toFixed(2)} ${Y(v).toFixed(2)}`).join('');
  const ticks = [0,.25,.5,.75,1].map(f=>Math.round(f*stats.errors));
  const band = Math.max(l+46, Math.min(r-46,current));
  const tagY = top < 65 ? top+35 : top-23;
  $('plot').setAttribute('viewBox', `0 0 ${W} ${H}`);
  $('plot').setAttribute('aria-label', `${stats.caught} of ${stats.errors} errors in the first ${size} cases. A random sample would contain ${stats.expected.toFixed(1)} on average. Each bottom tick marks a wrong label.`);
  $('plot').innerHTML = `<defs><linearGradient id="fill" x2="0" y2="1"><stop stop-color="#dbf68a" stop-opacity=".23"/><stop offset="1" stop-color="#dbf68a" stop-opacity=".02"/></linearGradient>
    <clipPath id="clip"><rect x="0" width="${current}" height="${H}"/></clipPath></defs>
    ${ticks.map(n=>`<path stroke="#425d53" stroke-width=".9" d="M${l} ${Y(n)}H${r}"/><text x="${l-10}" y="${Y(n)+4}" text-anchor="end" fill="#c0d1c6" font-family="monospace" font-size="${narrow?14:12}">${n}</text>`).join('')}
    <path d="${path} V${bottom} H${l} Z" fill="url(#fill)" clip-path="url(#clip)"/>
    <path d="M${l} ${bottom}L${r} 22" stroke="#c3d4c9" stroke-width="1.5" stroke-dasharray="5 6"/>
    <path d="${path}" stroke="#84ab99" stroke-width="2.6" fill="none"/>
    <path d="${path}" stroke="#e9ff8a" stroke-width="3" fill="none" clip-path="url(#clip)"/>
    ${ranked.map((c,i)=> c.wrong ? `<path d="M${X(i+1)} ${bottom+8}v9" stroke="${i<size?'#e9ff8a':'#ff9870'}" stroke-width="${narrow?1:1.5}"/>` : '').join('')}
    <path d="M${current} 14V${H-2}" stroke="#f7f7ef" stroke-dasharray="3 4"/>
    <circle cx="${current}" cy="${top}" r="6" stroke="#102e27" stroke-width="3" fill="#e9ff8a"/>
    <rect x="${band-45}" y="${tagY-14}" width="90" height="24" rx="4" fill="#e9ff8a"/>
    <text x="${band}" y="${tagY+3}" text-anchor="middle" font-family="monospace" font-size="13" font-weight="bold" fill="#112e28">${stats.caught} ${stats.caught===1?'error':'errors'}</text>`;
  $('plot').onclick = e => {
    const p = new DOMPoint(e.clientX,e.clientY).matrixTransform($('plot').getScreenCTM().inverse());
    $('budget').value = Math.round((p.x-l)*ranked.length/(r-l));
    refresh();
  };
}

function refresh() {
  size = Number($('budget').value);
  ranked = orderBy(source, $('strategy').value);
  stats = audit(ranked,size);
  $('n').textContent = size;
  $('total').textContent = 'of '+ranked.length;
  $('budget').setAttribute('aria-valuetext', `${size} of ${ranked.length} cases`);
  $('policy').textContent = explanations[$('strategy').value];
  const values = [
    ['Errors in queue', `${stats.caught} / ${stats.errors}`, pct(stats.capture)+' of mistakes'],
    ['Random selection', stats.expected.toFixed(1), 'expected errors'],
    ['Missed errors', stats.missed, `${stats.remaining} outside queue`],
    ['Accuracy outside queue', pct(stats.accuracy), stats.remaining ? `${stats.remaining-stats.missed} / ${stats.remaining} correct` : 'No cases left']
  ];
  $('summary').innerHTML = values.map(([k,n,m])=>`<div class="stat"><b>${k}</b><strong>${n}</strong><small>${m}</small></div>`).join('');
  chart();
  filter();
  if ($('study').open && study) showStudy();
}

function showStudy() {
  const cards = [['margin','Smallest gap'],['entropy','Highest entropy']].map(([key,title])=>{
    const {deltas,more,same,fewer} = compareSplits(study,size,key);
    const grid = deltas.map((n,i)=>{
      const label = 'Split '+study.splits[i].seed+', '+Math.abs(n)+(n<0?' fewer':n>0?' more':' difference');
      return `<span class="${n>0?'gain':n<0?'loss':''}" title="${label}" aria-label="${label}">${n>0?'+':''}${n}</span>`;
    }).join('');
    return `<div><h3>${title}</h3><p><strong>More in ${more} splits</strong> · Tied in ${same} · Fewer in ${fewer}</p>
      <div class="splits">${grid}</div></div>`;
  });
  $('comparison').innerHTML=`<b>Errors in ${size} review slots compared with lowest confidence</b>
    <p>Each square shows the difference in errors queued for one split, in order from seed 199 to 218. A positive value means more mistakes reached the inspector.</p>
    <div class="pair">${cards.join('')}</div>`;
}

async function openStudy() {
  if (!$('study').open) return;
  try {
    const data = study ?? await load('sensitivity');
    if (data.training_seed!==model.seed || data.test!==source.length || data.splits.length!==20 ||
        !data.splits.every((s,i)=>s.seed===199+i)) throw new Error('Unexpected split data.');
    study=data;
    showStudy();
  } catch {
    study=null;
    $('comparison').textContent='The split comparison is unavailable. Close and reopen this panel to retry.';
  }
}

function filter() {
  const mode = $('filter').value;
  subset = ranked.filter((c,i)=>({
    all:true, review:i<size, caught:i<size&&c.wrong, missed:i>=size&&c.wrong,
    fixed:c.baseline!==c.y&&!c.wrong, lost:c.baseline===c.y&&c.wrong
  })[mode]);
  page = 0;
  list();
}

function list(focusCase = null) {
  const shown = subset.slice(page*pageSize, (page+1)*pageSize);
  $('resultcount').textContent = subset.length+' cases';
  $('page').textContent = subset.length ? `${page+1} / ${Math.ceil(subset.length/pageSize)}` : '0 / 0';
  $('prev').disabled = !page;
  $('next').disabled = (page+1)*pageSize >= subset.length;
  if (!shown.length) {
    $('items').innerHTML = '<p class="empty">No matching cases. Adjust the budget or select another view.</p>';
    $('detail').innerHTML = '<h3>No case selected</h3><p>Choose a nonempty group to inspect its predictions.</p>';
    return;
  }
  $('items').innerHTML = '<div class="cols"><span>Rank</span><span>Predicted</span><span>Score</span><span>Actual</span></div>' +
    shown.map(c=>`<button class="case" data-key="${c.i}"><span class="rank">${ranked.indexOf(c)+1}</span><span>${labels[c.predicted]}</span><span class="prob">${pct(c.confidence)}</span><span class="${c.wrong?'wrong':''}">${labels[c.y]}</span></button>`).join('');
  $('items').querySelectorAll('button').forEach((button,i)=>button.onclick=()=>{
    inspect(shown[i]);
    if (matchMedia('(max-width:760px)').matches) $('detail').scrollIntoView({block:'nearest'});
  });
  inspect(focusCase ?? shown[0]);
}

function bars(p) {
  return '<div class="bars">'+p.map((value,i)=>({value,i})).sort((a,b)=>b.value-a.value)
    .map(({value,i})=>`<div class="bar"><span>${labels[i]}</span><i style="--value:${value*100}%"></i><b>${pct(value)}</b></div>`).join('')+'</div>';
}

function inspect(c) {
  selected = c;
  $('items').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(Number(b.dataset.key)===c.i)));
  const measurements = [['Pixel area',c.x[4]],['Plate thickness',c.x[13]],['Steel type',c.x[11]?'A300':'A400'],['Orientation index',c.x[24]]];
  $('detail').innerHTML=`<div class="rowhead"><h3>Source row ${c.id}</h3><span class="tag ${c.wrong?'miss':''}">${c.wrong?'Wrong label':'Correct'}</span></div>
    <p>${ranked.indexOf(c)<size?'In the queue':'Outside the queue'} · Actual label <strong>${labels[c.y]}</strong></p>${bars(c.p)}
    <p>Linear baseline chose <strong>${labels[c.baseline]}</strong> at ${pct(c.linear[c.baseline])}.</p>
    <div class="raw">${measurements.map(([label,val])=>`<div>${label}<strong>${val}</strong></div>`).join('')}</div>
    <button id="jump">Try these measurements ↗</button>`;
  $('jump').onclick=()=>{ loadCase(); location.hash='model'; };
}

function renderMatrix() {
  const mode=$('region').value;
  const rows=mode==='all'?ranked:mode==='left'?ranked.slice(size):ranked.slice(0,size);
  const table=matrix(rows);
  $('mapnote').textContent=`${rows.length} cases · ${rows.filter(c=>c.wrong).length} errors · ${size} review slots · ${ $('strategy').selectedOptions[0].textContent }`;
  if (!rows.length) {
    $('matrix').textContent='No cases in this group.';
    $('mapdetail').textContent='Change the review budget or the group.';
    return;
  }
  let peak=-1, pair;
  $('matrix').innerHTML=`<table class="matrix" aria-label="Rows are actual classes. Columns are predicted classes."><thead><tr><th>Actual ↓</th>${labels.map(n=>`<th scope="col">${n}</th>`).join('')}</tr></thead>
    <tbody>${table.map((line,i)=>`<tr><th scope="row">${labels[i]}</th>${line.map((n,j)=>{
      if (n && n*(i===j?0:1)>peak) { peak=i===j?0:n; pair=[i,j]; }
      const cls=i===j?'good':n>=10?'big':'';
      return `<td>${n?`<button class="cell ${cls}" data-i="${i}" data-j="${j}" aria-label="${labels[i]} predicted as ${labels[j]}, ${n} cases">${n}</button>`:'<span class="zero">0</span>'}</td>`;
    }).join('')}</tr>`).join('')}</tbody></table>`;
  function choose(i,j) {
    const matches=rows.filter(c=>c.y===i&&c.predicted===j);
    const n=table[i].reduce((a,b)=>a+b,0);
    $('matrix').querySelectorAll('.cell').forEach(b=>b.setAttribute('aria-pressed', String(Number(b.dataset.i)===i&&Number(b.dataset.j)===j)));
    $('mapdetail').innerHTML=`<h3>${labels[i]} → ${labels[j]}</h3><p>Of ${n} actual ${labels[i].toLowerCase()} cases in this view, the model labeled <strong>${matches.length}</strong> as ${labels[j].toLowerCase()}. Choose a rank to see the model scores.</p>
      <div class="pick">${matches.map(c=>`<button>#${ranked.indexOf(c)+1}</button>`).join('')}</div>`;
    $('mapdetail').querySelectorAll('button').forEach((b,k)=>b.onclick=()=>{
      $('filter').value='all'; subset=ranked;
      page=Math.floor(ranked.indexOf(matches[k])/pageSize);
      list(matches[k]);
      location.hash='queue';
      requestAnimationFrame(()=>{ $('detail').scrollIntoView({block:'center'}); $('items').querySelector('[aria-pressed=true]').focus({preventScroll:true}); });
    });
  }
  $('matrix').querySelectorAll('.cell').forEach(b=>b.onclick=()=>choose(Number(b.dataset.i),Number(b.dataset.j)));
  choose(...pair);
}

function loadCase() {
  $('input').value=(selected??source[0]).x.join(', ');
  run();
}

function run() {
  try {
    const parts=$('input').value.trim().split(/\s*,\s*|\s+/);
    if (parts.some(v=>!/^[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/.test(v)))
      throw new Error('Use 27 numbers separated by commas or spaces. Leave no field blank.');
    const p=predict(model,parts.map(Number));
    $('prediction').innerHTML=`<h3>${labels[p.indexOf(Math.max(...p))]} · ${pct(Math.max(...p))}</h3>`+bars(p);
  } catch(err) { $('prediction').textContent=err.message; }
}

function route() {
  const id=['model','errors'].includes(location.hash.slice(1))?location.hash.slice(1):'queue';
  for (const a of document.querySelectorAll('nav a')) {
    const current=a.hash==='#'+id;
    if (current) a.setAttribute('aria-current','page'); else a.removeAttribute('aria-current');
    $(a.hash.slice(1)).hidden=!current;
  }
  if (id==='errors') renderMatrix();
  if (id==='queue') chart();
  window.scrollTo(0,0);
}

async function load(name) {
  const res=await fetch(name+'.json');
  if (!res.ok) throw new Error('Could not load '+name+'.');
  return res.json();
}
async function boot() {
  const [params,cases]=await Promise.all([load('model'),load('cases')]);
  model=params;
  source=scoreCases(model,cases);
  const metrics=model.metrics;
  $('overall').textContent=`${source.filter(c=>c.wrong).length} of ${source.length}`;
  $('budget').max=source.length;
  $('budget').oninput=$('strategy').onchange=refresh;
  $('filter').onchange=filter;
  $('study').ontoggle=openStudy;
  $('prev').onclick=()=>{ page--; list(); };
  $('next').onclick=()=>{ page++; list(); };
  $('reset').onclick=()=>{
    $('budget').value=Math.round(source.length*.2);
    $('strategy').value='confidence'; $('filter').value='review'; refresh();
  };
  $('region').onchange=renderMatrix;
  $('download').onclick=()=>{
    const url=URL.createObjectURL(new Blob([csv(ranked,size)],{type:'text/csv'}));
    const a=document.createElement('a');
    a.href=url; a.download=`millcheck-${$('strategy').value}-${size}.csv`;
    a.click(); setTimeout(()=>URL.revokeObjectURL(url),1000);
  };
  $('fields').innerHTML=fields.map(n=>`<li>${n}</li>`).join('');
  $('metrics').innerHTML=`<table><thead><tr><th>Model</th><th>Accuracy</th><th>Macro F1</th><th>Log loss</th><th>ECE</th></tr></thead><tbody>${[['baseline','Calibrated linear'],['before','Network'],['after','Calibrated network']].map(([k,title])=>{
    const m=metrics[k];return `<tr><th>${title}</th><td>${pct(m.accuracy)}</td><td>${m.macro_f1.toFixed(3)}</td><td>${m.log_loss.toFixed(3)}</td><td>${pct(m.ece)}</td></tr>`;
  }).join('')}</tbody></table>`;
  $('method').textContent=`${metrics.train.toLocaleString('en-US')} training cases · ${metrics.calibration} calibration cases · ${metrics.test} test cases. Both calibrated models use separate fitted temperatures. ECE measures the average confidence gap across ten score bins, weighted by bin size.`;
  $('score').onclick=run;
  $('input').oninput=()=>{ $('prediction').textContent='Measurements changed. Run inference to update the scores.'; };
  $('example').onclick=loadCase;
  $('app').hidden=false; $('loading').hidden=true;
  refresh(); loadCase(); route();
  window.addEventListener('hashchange',route);
  window.addEventListener('resize',()=>{ if (!$('queue').hidden) chart(); });
}
boot().catch(err=>{
  $('app').hidden=true; $('loading').hidden=false;
  $('loading').textContent='Replay unavailable. '+err.message+' Serve the docs folder over HTTP and reload.';
});
