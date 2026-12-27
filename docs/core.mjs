// Pure scoring and allocation functions shared by the demo and Node checks.
export const labels = ['Pastry', 'Z scratch', 'K scratch', 'Stains', 'Dirtiness', 'Bumps', 'Other faults'];
export const fields = ('X_Minimum X_Maximum Y_Minimum Y_Maximum Pixels_Areas X_Perimeter Y_Perimeter ' +
  'Sum_of_Luminosity Minimum_of_Luminosity Maximum_of_Luminosity Length_of_Conveyer TypeOfSteel_A300 ' +
  'TypeOfSteel_A400 Steel_Plate_Thickness Edges_Index Empty_Index Square_Index Outside_X_Index ' +
  'Edges_X_Index Edges_Y_Index Outside_Global_Index LogOfAreas Log_X_Index Log_Y_Index ' +
  'Orientation_Index Luminosity_Index SigmoidOfAreas').split(' ');

export function predict(model, x, calibrated = true) {
  if (!Array.isArray(x) || x.length !== fields.length ||
      !x.every(n => Number.isFinite(n) && Math.abs(n) <= 1e12)) {
    throw new Error('Enter exactly 27 finite measurements with magnitude at most 1 trillion.');
  }
  let z = x.map((v, i) => (v - model.mean[i]) / model.scale[i]);
  for (const [k, {w, b}] of model.layers.entries()) {
    z = b.map((bias, j) => {
      const v = z.reduce((total, a, i) => total + a * w[i][j], bias);
      return k + 1 === model.layers.length ? v : Math.max(0, v);
    });
  }
  const peak = Math.max(...z);
  const exp = z.map(v => Math.exp((v - peak) / (calibrated ? model.temperature : 1)));
  const sum = exp.reduce((a,b) => a+b, 0);
  if (exp.length !== labels.length || !Number.isFinite(sum) || sum <= 0) throw new Error('Invalid model output.');
  return exp.map(v => v/sum);
}

export function scoreCases(model, cases) {
  if (!cases.length || cases.length !== model.metrics.test || new Set(cases.map(c=>c.id)).size !== cases.length)
    throw new Error('The sample is incomplete or contains duplicate IDs.');
  return cases.map(({id,x,p:reference,y,linear}, i) => {
    const p = predict(model, x);
    if (!Number.isInteger(y) || !labels[y] || !Number.isInteger(id) ||
        !Array.isArray(linear) || linear.length !== p.length ||
        !linear.every(v => Number.isFinite(v) && v >= 0 && v <= 1) ||
        Math.abs(linear.reduce((sum,v)=>sum+v,0)-1) > 1e-9 ||
        reference?.length !== p.length || p.some((v,j) => !(Math.abs(v - reference[j]) < 1e-9)))
      throw new Error('The sample and model disagree. Reload the latest build.');
    const baseline = linear.indexOf(Math.max(...linear));
    const confidence = Math.max(...p);
    const predicted = p.indexOf(confidence);
    const second = [...p].sort((a,b) => b-a)[1];
    return {id, x, y, i, p, predicted, confidence, linear, baseline, margin: confidence-second,
      entropy: -p.reduce((s,v) => v ? s+v*Math.log2(v) : s, 0), wrong: predicted !== y};
  });
}

// The source file is sorted by class. Ties retain the shuffled input order.
// Ground truth is consulted only after the ordering has been fixed.
export function orderBy(rows, strategy) {
  if (!['confidence','margin','entropy'].includes(strategy)) throw new Error('Unknown ranking');
  const sign = strategy === 'entropy' ? -1 : 1;
  return [...rows].sort((a,b) => sign*(a[strategy]-b[strategy]) || a.i-b.i);
}

export function audit(rows, budget) {
  if (!Number.isInteger(budget) || budget < 0 || budget > rows.length)
    throw new RangeError('Review budget must fit the batch.');
  const prefix = [0];
  for (const row of rows) prefix.push(prefix.at(-1)+Number(row.wrong));
  const errors = prefix.at(-1), caught = prefix[budget], remaining = rows.length - budget;
  return {prefix, caught, errors, missed: errors-caught, remaining,
    expected: rows.length ? errors*budget/rows.length : 0,
    capture: errors ? caught/errors : null,
    accuracy: remaining ? 1-(errors-caught)/remaining : null};
}

export function matrix(rows) {
  const table = labels.map(() => labels.map(() => 0));
  for (const row of rows) table[row.y][row.predicted]++;
  return table;
}

// Each column is one split. Pair the two policies before counting wins.
export function compareSplits(study, budget, policy) {
  if (!['margin','entropy'].includes(policy) || !Number.isInteger(budget) ||
      budget < 0 || budget > study.test) throw new Error('Invalid policy or budget.');
  const deltas = study.splits.map(row => {
    const n = row[policy]?.[budget], base = row.confidence?.[budget];
    if (![n,base].every(v=>Number.isInteger(v) && v>=0 && v<=Math.min(budget,row.errors)))
      throw new Error('Invalid split results.');
    return n-base;
  });
  return {deltas, more:deltas.filter(n=>n>0).length, same:deltas.filter(n=>n===0).length,
    fewer:deltas.filter(n=>n<0).length};
}

export function csv(rows, budget) {
  audit(rows, budget);
  const lines=['rank,source_row,review,actual,predicted,confidence,margin,entropy_bits,error,linear_label,linear_confidence'];
  rows.forEach((c,i) => lines.push([i+1,c.id,i<budget,labels[c.y],labels[c.predicted],
    c.confidence,c.margin,c.entropy,c.wrong,labels[c.baseline],c.linear[c.baseline]].join(',')));
  return lines.join('\r\n')+'\r\n';
}
