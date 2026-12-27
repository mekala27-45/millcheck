import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {test} from 'node:test';
import {audit,compareSplits,csv,fields,labels,matrix,orderBy,predict,scoreCases} from '../docs/core.mjs';

const read = name => JSON.parse(readFileSync(new URL('../docs/'+name+'.json',import.meta.url)));
const model = read('model');
const cases = read('cases');
const scored = scoreCases(model,cases);
const ranked = orderBy(scored,'confidence');

test('sensitivity counts use paired splits and include both budget endpoints',()=>{
  const study = read('sensitivity');
  for (const [policy,expected] of [['margin',[8,3,9]],['entropy',[4,1,15]]]) {
    const {more,same,fewer} = compareSplits(study,78,policy);
    assert.deepEqual([more,same,fewer],expected);
    for (const n of [0,study.test]) assert.equal(compareSplits(study,n,policy).same,20);
    for (let n=0;n<=study.test;n++) {
      const result=compareSplits(study,n,policy);
      assert.equal(result.more+result.same+result.fewer,20);
      result.deltas.forEach((delta,i)=>{
        const row=study.splits[i];
        assert.equal(row.confidence[n]+delta,row[policy][n]);
      });
    }
  }
  assert.throws(()=>compareSplits(study,389,'margin'));
  assert.throws(()=>compareSplits(study,10,'unknown'));
  assert.throws(()=>compareSplits({...study,splits:[{}]},1,'margin'));
});

test('each neural layer replays independently of the stored labels and outputs',()=>{
  assert.equal(fields.length,27);
  assert.equal(labels.length,7);
  assert.equal(scored.length,388);
  for (const row of cases) {
    const p=predict(model,row.x);
    assert.equal(p.length,7);
    assert.ok(p.every((v,k)=>Math.abs(v-row.p[k])<1e-10));
    assert.ok(Math.abs(p.reduce((a,b)=>a+b,0)-1)<1e-12);
    const raw=predict(model,row.x,false);
    assert.equal(raw.indexOf(Math.max(...raw)),p.indexOf(Math.max(...p)));
  }
});

test('compare models on the same cases and reject incomplete baseline data',()=>{
  const counts = [0,0,0,0];
  for (const c of scored) counts[Number(c.wrong)*2+Number(c.baseline!==c.y)]++;
  assert.deepEqual(counts,[253,43,27,65]);
  for (const linear of [null, [1], Array(7).fill(0), [NaN,1,0,0,0,0,0], [1,1,-1,0,0,0,0]]) {
    assert.throws(()=>scoreCases(model,[{...cases[0],linear},...cases.slice(1)]));
  }
});

test('labels and source numbers cannot change review order',()=>{
  const changed=scoreCases(model,cases.map(c=>({...c,id:2000-c.id,y:(c.y+3)%7})));
  for (const mode of ['confidence','margin','entropy']) {
    assert.deepEqual(orderBy(scored,mode).map(c=>c.i),orderBy(changed,mode).map(c=>c.i));
    const tie=[{i:0,id:923,[mode]:1},{i:1,id:5,[mode]:1}];
    assert.deepEqual(orderBy(tie,mode),tie);
  }
  assert.throws(()=>orderBy(scored,'actual'));
});

test('every budget accounts for every mistake exactly once',()=>{
  for (const [mode,expected] of [['confidence',37],['margin',40],['entropy',37]]) {
    const rows=orderBy(scored,mode);
    assert.equal(audit(rows,78).caught,expected);
    for (let n=0;n<=rows.length;n++) {
      const a=audit(rows,n);
      assert.equal(a.caught+a.missed,92);
      assert.equal(a.caught,rows.slice(0,n).filter(c=>c.y!==c.predicted).length);
      assert.equal(a.remaining+n,388);
      assert.equal(a.expected,92*n/388);
    }
  }
  assert.equal(audit(ranked,388).accuracy,null);
  assert.equal(audit(ranked,0).capture,0);
  assert.equal(audit([],0).capture,null);
  for (const bad of [NaN, -1, 389, '3', 4.5]) assert.throws(()=>audit(ranked,bad));
});

test('confusion matrix partitions match the full batch at all 49 cells',()=>{
  const full=matrix(ranked), held=matrix(ranked.slice(0,78)), other=matrix(ranked.slice(78));
  assert.equal(full[5][6],32);
  assert.equal(full.flat().reduce((a,b)=>a+b),388);
  full.forEach((line,i)=>line.forEach((n,j)=>assert.equal(n,held[i][j]+other[i][j])));
});

test('CSV preserves rank, membership and full-precision confidence',()=>{
  const lines=csv(ranked,78).trimEnd().split('\r\n');
  assert.equal(lines.length,389);
  for (const [i,s] of lines.slice(1).entries()) {
    const parts=s.split(',');
    assert.equal(+parts[0],i+1);
    assert.equal(+parts[1],ranked[i].id);
    assert.equal(parts[2],String(i<78));
    assert.equal(+parts[5],ranked[i].confidence);
    assert.equal(parts[8],String(ranked[i].wrong));
    assert.equal(parts[9],labels[ranked[i].baseline]);
    assert.equal(+parts[10],Math.max(...ranked[i].linear));
  }
});

test('invalid measurements or inconsistent export files stop scoring',()=>{
  const x=cases[0].x;
  for (const bad of [x.slice(2),null,...[NaN,Infinity,1e14,'1',true].map(v=>[v,...x.slice(1)])])
    assert.throws(()=>predict(model,bad));
  assert.throws(()=>scoreCases(model,[...cases.slice(1),cases[2]]));
  assert.throws(()=>scoreCases(model,cases.slice(1)));
  assert.throws(()=>scoreCases(model,[{...cases[0],p:Array(7).fill(0)},...cases.slice(1)]));
});
