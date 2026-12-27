// Build the README figure directly from the same measurements as the browser.
import {readFileSync,writeFileSync} from 'node:fs';
import {scoreCases,orderBy,audit} from './docs/core.mjs';
const read = path => JSON.parse(readFileSync(new URL(path,import.meta.url)));
const rows=orderBy(scoreCases(read('docs/model.json'),read('docs/cases.json')),'confidence');
const budget=78;
const result=audit(rows,budget);
const color=(c,i) => c.wrong ? (i<budget?'#e9ff8a':'#ff9c75') : (i<budget?'#6b8c67':'#32564d');
const marks=rows.map((c,i)=>`<rect x="${38+Math.floor(i/4)*9.55}" y="${129+i%4*15}" width="7.6" height="13" rx="1" fill="${color(c,i)}"/>`).join('');
const svg=`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 268" role="img">
<title>All ${rows.length} cases in order of increasing confidence. The first ${budget} contain ${result.caught} of the model's ${result.errors} errors.</title>
<rect width="1000" height="268" rx="15" fill="#112e28"/>
<g font-family="Arial, sans-serif" fill="#f7f7ef">
<text x="38" y="40" font-family="monospace" font-size="14" letter-spacing="2" fill="#e9ff8a">MILLCHECK  /  HELD-OUT BATCH</text>
<text x="38" y="87" font-size="32" font-weight="bold">${budget} reviews put ${result.caught} mistakes in front of an inspector.</text>
<text x="38" y="113" font-size="15" fill="#cadace">Each mark is one fault, ordered down each column, then left to right.</text>
${marks}
<g font-size="17">
<rect x="38" y="219" width="13" height="13" fill="#e9ff8a"/><text x="60" y="231">${result.caught} errors in the queue</text>
<rect x="301" y="219" width="13" height="13" fill="#ff9c75"/><text x="323" y="231">${result.missed} errors outside it</text>
<rect x="560" y="219" width="13" height="13" fill="#6b8c67"/><rect x="575" y="219" width="13" height="13" fill="#32564d"/><text x="600" y="231">${rows.length-result.errors} correct predictions</text>
</g></g></svg>\n`;
if (process.argv.includes('--check')) {
  if (readFileSync('review.svg','utf8')!==svg) throw new Error('Regenerate review.svg with node make_figure.mjs');
} else writeFileSync('review.svg',svg);
