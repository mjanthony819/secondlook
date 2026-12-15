/* Second Look — client-side inference for the short-answer understanding checker.
   Model: TF-IDF (word 1-2 grams, answer + question/reference context) + 6 numeric
   overlap features -> multinomial logistic regression. Exported from scikit-learn. */

const state = { models: {}, metrics: null, current: "beetle" };

const NEG = ["not", "no", "never", "none", "cannot", "can't", "don't", "doesn't", "isn't", "won't", "without"];

function skTokens(text) {
  // sklearn's default token_pattern: \b\w\w+\b on lowercased text
  const m = text.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu);
  return m ? m : [];
}

function ngrams(tokens) {
  const out = [];
  for (let i = 0; i < tokens.length; i++) {
    out.push(tokens[i]);
    if (i + 1 < tokens.length) out.push(tokens[i] + " " + tokens[i + 1]);
  }
  return out;
}

function tfidf(text, spec) {
  const counts = new Map();
  for (const g of ngrams(skTokens(text))) {
    if (!(g in spec.vocab)) continue;
    counts.set(g, (counts.get(g) || 0) + 1);
  }
  const vec = new Map();
  let norm = 0;
  for (const [g, c] of counts) {
    const v = (1 + Math.log(c)) * spec.idf[spec.vocab[g]];
    vec.set(spec.vocab[g], v);
    norm += v * v;
  }
  norm = Math.sqrt(norm) || 1;
  for (const [k, v] of vec) vec.set(k, v / norm);
  return vec;
}

function wordSet(text) {
  return new Set((text.toLowerCase().match(/[a-z0-9']+/g) || []));
}

function numericFeatures(question, reference, answer) {
  const a = wordSet(answer), q = wordSet(question), r = wordSet(reference);
  const inter = (x, y) => { let n = 0; for (const t of x) if (y.has(t)) n++; return n; };
  const iqr = inter(a, r);
  const union = a.size + r.size - iqr;
  const toks = (answer.toLowerCase().match(/[a-z0-9']+/g) || []);
  return [
    iqr / Math.max(1, union),
    iqr / Math.max(1, a.size),
    inter(a, q) / Math.max(1, a.size),
    Math.log1p(toks.length),
    Math.log1p((reference.toLowerCase().match(/[a-z0-9']+/g) || []).length),
    toks.some(t => NEG.includes(t)) ? 1 : 0
  ];
}

function softmax(scores) {
  const m = Math.max(...scores);
  const e = scores.map(s => Math.exp(s - m));
  const sum = e.reduce((x, y) => x + y, 0);
  return e.map(x => x / sum);
}

function predict(dataset, question, reference, answer) {
  const model = state.models[dataset];
  if (!model) throw new Error("model not loaded");
  const nA = model.n_answer_features, nC = model.n_context_features;
  const vecA = tfidf(answer, model.answer);
  const vecC = tfidf(question + " || " + reference, model.context);
  const raw = numericFeatures(question, reference, answer);
  const num = raw.map((v, i) => (v - model.scaler_mean[i]) / model.scaler_scale[i]);

  const scores = model.classes.map((_, ci) => {
    let s = model.intercept[ci];
    for (const [idx, v] of vecA) s += model.coef[ci][idx] * v;
    for (const [idx, v] of vecC) s += model.coef[ci][nA + idx] * v;
    for (let i = 0; i < num.length; i++) s += model.coef[ci][nA + nC + i] * num[i];
    return s;
  });
  const probs = softmax(scores);

  // Which words pushed the decision? contribution = coef * tfidf for the winning class.
  const best = probs.indexOf(Math.max(...probs));
  const contrib = [];
  for (const [idx, v] of vecA) {
    const c = model.coef[best][idx] * v;
    if (Math.abs(c) > 0.001) contrib.push({ term: model.answer.inv ? model.answer.inv[idx] : null, idx, c, kind: "answer" });
  }
  return { probs, best, contrib, numeric: num, raw };
}

function termOf(model, idx) {
  if (!model._inv) {
    const inv = new Array(model.n_answer_features + model.n_context_features);
    for (const [t, i] of Object.entries(model.answer.vocab)) inv[i] = t;
    for (const [t, i] of Object.entries(model.context.vocab)) inv[model.n_answer_features + i] = t;
    model._inv = inv;
  }
  return model._inv[idx];
}

function labelText(l) {
  return l === "correct" ? "Shows understanding"
    : l === "partially_correct_incomplete" ? "Partly there"
    : "Does not show it";
}

async function boot() {
  const which = ["beetle", "sciEntsBank"];
  for (const w of which) {
    state.models[w] = await (await fetch("model-" + w + ".json")).json();
  }
  state.metrics = await (await fetch("metrics.json")).json();
  renderMetrics();
  document.getElementById("verdict").textContent = "Ready.";
}

function renderMetrics() {
  const m = state.metrics.datasets[state.current];
  document.getElementById("stat-acc").textContent = (m.accuracy * 100).toFixed(1) + "%";
  document.getElementById("stat-base").textContent = (m.baseline_majority_acc * 100).toFixed(1) + "%";
  document.getElementById("stat-f1").textContent = m.macro_f1.toFixed(2);
  document.getElementById("stat-n").textContent = m.n_test;
  const rows = m.abstention.map(r =>
    `<tr><td>${r.threshold === 0 ? "no cutoff" : r.threshold.toFixed(1)}</td>
     <td>${(r.coverage * 100).toFixed(0)}%</td>
     <td>${r.accuracy_on_kept === null ? "—" : (r.accuracy_on_kept * 100).toFixed(1) + "%"}</td></tr>`).join("");
  document.getElementById("curve").innerHTML = rows;
}

function run() {
  const q = document.getElementById("q").value.trim();
  const ref = document.getElementById("ref").value.trim();
  const ans = document.getElementById("ans").value.trim();
  const box = document.getElementById("result");
  if (!q || !ans) { box.innerHTML = "<p class='muted'>Add a question and a student answer.</p>"; return; }
  const r = predict(state.current, q, ref, ans);
  const model = state.models[state.current];
  const top = r.probs[r.best];
  const abstain = top < 0.6;
  const bars = model.classes.map((c, i) => `
    <div class="bar-row">
      <span class="bar-label">${labelText(c)}</span>
      <span class="bar"><span class="fill" style="width:${(r.probs[i] * 100).toFixed(0)}%"></span></span>
      <span class="bar-num">${(r.probs[i] * 100).toFixed(0)}%</span>
    </div>`).join("");
  const words = r.contrib
    .map(c => ({ term: termOf(model, c.idx), c: c.c }))
    .filter(x => x.term)
    .sort((a, b) => Math.abs(b.c) - Math.abs(a.c)).slice(0, 8)
    .map(x => `<span class="chip ${x.c > 0 ? "up" : "down"}">${x.term} ${x.c > 0 ? "+" : ""}${x.c.toFixed(2)}</span>`).join(" ");
  box.innerHTML = `
    <div class="verdict ${abstain ? "abstain" : ""}">
      <div class="verdict-label">${abstain ? "Not sure — send this one to a human" : labelText(model.classes[r.best])}</div>
      <div class="verdict-sub">${abstain
        ? `Best guess was ${labelText(model.classes[r.best])} at ${(top * 100).toFixed(0)}%, under the 60% cutoff.`
        : `Confidence ${(top * 100).toFixed(0)}% on ${state.current === "beetle" ? "Beetle" : "SciEntsBank"} unseen questions.`}</div>
    </div>
    <div class="bars">${bars}</div>
    <p class="muted small">Words that moved this call (positive pushes toward the verdict, negative away):</p>
    <div class="chips">${words || "<span class='muted small'>No single word dominated; the call came from the overlap features.</span>"}</div>
    <p class="muted small">Answer covers ${(Math.max(0, r.raw[1]) * 100).toFixed(0)}% of the reference answer's words.</p>`;
}

document.addEventListener("DOMContentLoaded", () => {
  document.getElementById("dataset").addEventListener("change", e => {
    state.current = e.target.value;
    renderMetrics();
  });
  document.getElementById("go").addEventListener("click", run);
  boot().catch(err => {
    document.getElementById("verdict").textContent = "Model failed to load: " + err.message;
  });
});
