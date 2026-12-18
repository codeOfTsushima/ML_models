(() => {
  const $ = (sel) => document.querySelector(sel);
  const state = { info: null, excluded: new Set() };

  const MODEL_LABELS = {
    random_forest: "Random forest",
    gradient_boosting: "Gradient boosting",
    linear: "Linear",
  };
  const num = (v, d = 2) => Number(v).toLocaleString(undefined, { maximumFractionDigits: d });
  const METRICS = {
    mae: ["Mean absolute error", (v) => num(v)],
    rmse: ["Root mean squared error", (v) => num(v)],
    r2: ["R²", (v) => num(v, 3)],
    baseline_mae: ["Error when guessing the average", (v) => num(v)],
    accuracy: ["Accuracy", (v) => `${num(v * 100, 1)}%`],
    f1: ["F1 score", (v) => num(v, 3)],
    roc_auc: ["ROC AUC", (v) => num(v, 3)],
  };

  const pretty = (name) => {
    const s = name.replace(/[_-]+/g, " ").trim();
    return s.charAt(0).toUpperCase() + s.slice(1);
  };
  const el = (tag, cls, text) => {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const reveal = (node, open) => {
    node.classList.toggle("open", open);
    node.inert = !open;
  };
  const scrollTo = (node) => {
    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    setTimeout(() => node.scrollIntoView({ behavior: still ? "auto" : "smooth", block: "start" }), 250);
  };
  const showError = (node, message) => {
    node.textContent = message || "";
    node.hidden = !message;
  };
  async function api(url, options) {
    const res = await fetch(url, options);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || "Something went wrong. Try again.");
    return data;
  }
  const postJson = (url, body) =>
    api(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

  /* ---------- Dataset + training controls ---------- */
  async function loadDataset(file) {
    const status = $("#load-status");
    status.hidden = false;
    status.classList.remove("failed");
    try {
      const info = await api("/api/dataset" + (file ? `?file=${encodeURIComponent(file)}` : ""));
      state.info = info;
      state.excluded.clear();
      renderConfig(info);
      status.hidden = true;
      reveal($("#train-wrap"), true);
    } catch (err) {
      status.textContent = `Couldn't load the dataset. ${err.message}`;
      status.classList.add("failed");
    }
  }

  function renderConfig(info) {
    $("#ds-meta").textContent = `${num(info.rows, 0)} rows and ${info.columns.length} columns in ${info.file}.`;

    const fileField = $("#file-field");
    fileField.hidden = info.files.length < 2;
    const fileSel = $("#file");
    fileSel.replaceChildren(...info.files.map((f) => new Option(f, f, false, f === info.file)));

    const targetSel = $("#target");
    targetSel.replaceChildren(
      ...info.columns.map((c) => new Option(c.name, c.name, false, c.name === info.suggested_target))
    );
    renderChips();
  }

  function renderChips() {
    const target = $("#target").value;
    state.excluded.delete(target);
    const chips = state.info.columns
      .filter((c) => c.name !== target)
      .map((c) => {
        const b = el("button", "chip", c.name);
        b.type = "button";
        b.setAttribute("aria-pressed", String(!state.excluded.has(c.name)));
        b.addEventListener("click", () => {
          if (state.excluded.has(c.name)) state.excluded.delete(c.name);
          else state.excluded.add(c.name);
          b.setAttribute("aria-pressed", String(!state.excluded.has(c.name)));
        });
        return b;
      });
    $("#chips").replaceChildren(...chips);
  }

  async function train() {
    const btn = $("#train-btn");
    const err = $("#train-error");
    showError(err, "");
    btn.disabled = true;
    btn.classList.add("loading");
    btn.textContent = "Training…";
    try {
      const meta = await postJson("/api/train", {
        file: state.info.file,
        target: $("#target").value,
        model: document.querySelector("input[name=model]:checked").value,
        exclude: [...state.excluded],
      });
      showModel(meta);
      scrollTo($("#results-wrap"));
    } catch (e) {
      showError(err, e.message);
    } finally {
      btn.disabled = false;
      btn.classList.remove("loading");
      btn.textContent = "Train model";
    }
  }

  /* ---------- Charts (plain SVG, drawn with a pencil wobble) ---------- */
  const NS = "http://www.w3.org/2000/svg";
  const svgEl = (tag, attrs = {}, text) => {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (text !== undefined) n.textContent = text;
    return n;
  };
  const clip = (t, n) => (t.length > n ? t.slice(0, n - 1) + "…" : t);

  function niceTicks(min, max, count = 5) {
    const span = max - min || 1;
    const raw = span / count;
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 5, 10].map((m) => m * mag).find((st) => st >= raw) || raw;
    const ticks = [];
    for (let v = Math.ceil(min / step) * step; v <= max + 1e-9; v += step) ticks.push(v);
    return ticks;
  }

  function figure(title, hint, svg) {
    const fig = el("figure");
    const cap = el("figcaption");
    cap.append(el("b", null, title), el("span", null, hint));
    const plot = el("div", "plot");
    plot.append(svg);
    fig.append(cap, plot);
    return fig;
  }

  function scatterChart(points, target) {
    const W = 520, H = 340, m = { l: 62, r: 18, t: 14, b: 54 };
    const all = points.flat();
    let lo = Math.min(...all), hi = Math.max(...all);
    const pad = (hi - lo || 1) * 0.06;
    lo -= pad; hi += pad;
    const x = (v) => m.l + ((v - lo) / (hi - lo)) * (W - m.l - m.r);
    const y = (v) => H - m.b - ((v - lo) / (hi - lo)) * (H - m.t - m.b);

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
      "aria-label": `Predicted against actual ${target} for test rows` });
    const lines = svgEl("g", { filter: "url(#wobble)", stroke: "#2b2a28", "stroke-width": 2, fill: "none", "stroke-linecap": "round" });
    lines.append(svgEl("path", { d: `M${m.l} ${m.t}V${H - m.b}H${W - m.r}` }));
    const labels = svgEl("g");
    niceTicks(lo, hi).forEach((t) => {
      lines.append(svgEl("path", { d: `M${x(t)} ${H - m.b}v6M${m.l - 6} ${y(t)}h6` }));
      labels.append(svgEl("text", { x: x(t), y: H - m.b + 22, "text-anchor": "middle", class: "faint" }, num(t, 1)));
      labels.append(svgEl("text", { x: m.l - 10, y: y(t) + 5, "text-anchor": "end", class: "faint" }, num(t, 1)));
    });
    const diag = svgEl("path", { d: `M${x(lo)} ${y(lo)}L${x(hi)} ${y(hi)}`, stroke: "#c8402f", "stroke-width": 2, "stroke-dasharray": "8 7", fill: "none", filter: "url(#wobble)" });
    labels.append(svgEl("text", { x: W - m.r - 4, y: y(hi) + 22, "text-anchor": "end", fill: "#c8402f", style: "fill:#c8402f" }, "perfect guess"));
    labels.append(svgEl("text", { x: (m.l + W - m.r) / 2, y: H - 8, "text-anchor": "middle", class: "axis-title" }, "What really happened"));
    const yTitle = svgEl("text", { transform: `translate(16 ${(m.t + H - m.b) / 2}) rotate(-90)`, "text-anchor": "middle", class: "axis-title" }, "What the model guessed");

    const dots = svgEl("g");
    points.forEach(([a, b], i) => {
      const c = svgEl("circle", { cx: x(a), cy: y(b), r: 4.5, class: "pt" });
      c.style.transitionDelay = `${Math.min(i * 6, 700)}ms`;
      dots.append(c);
    });
    svg.append(diag, lines, labels, yTitle, dots);
    return svg;
  }

  function confusionChart(labels, matrix) {
    const n = labels.length, W = 520, left = 120, top = 54;
    const size = Math.min(70, (W - left - 10) / n);
    const H = top + n * size + 40;
    const max = Math.max(...matrix.flat(), 1);
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Confusion matrix of actual against predicted classes" });
    const text = svgEl("g");
    const cells = svgEl("g", { filter: "url(#wobble)", stroke: "#2b2a28", "stroke-width": 2 });
    text.append(svgEl("text", { x: left + (n * size) / 2, y: 20, "text-anchor": "middle", class: "axis-title" }, "What the model guessed"));
    text.append(svgEl("text", { transform: `translate(18 ${top + (n * size) / 2}) rotate(-90)`, "text-anchor": "middle", class: "axis-title" }, "Real answer"));
    labels.forEach((lab, i) => {
      text.append(svgEl("text", { x: left + i * size + size / 2, y: top - 8, "text-anchor": "middle", class: "faint" }, clip(lab, 9)));
      text.append(svgEl("text", { x: left - 8, y: top + i * size + size / 2 + 5, "text-anchor": "end", class: "faint" }, clip(lab, 12)));
    });
    matrix.forEach((row, r) =>
      row.forEach((count, c) => {
        const k = count / max;
        const g = svgEl("g", { class: "cell" });
        g.style.transitionDelay = `${(r * n + c) * 70}ms`;
        const good = r === c;
        g.append(svgEl("rect", { x: left + c * size + 2, y: top + r * size + 2, width: size - 4, height: size - 4, rx: 5,
          fill: good ? `rgba(47,85,196,${0.12 + k * 0.6})` : `rgba(200,64,47,${count ? 0.12 + k * 0.6 : 0})` }));
        cells.append(g);
        text.append(svgEl("text", { x: left + c * size + size / 2, y: top + r * size + size / 2 + 6, "text-anchor": "middle", class: "axis-title" }, num(count, 0)));
      })
    );
    svg.append(cells, text);
    return svg;
  }

  function importanceChart(items) {
    const W = 520, row = 40, top = 8, labelW = 170, right = 56;
    const H = top + items.length * row + 8;
    const max = Math.max(...items.map((i) => i.value));
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Share of the model's accuracy that depends on each column" });
    const bars = svgEl("g", { filter: "url(#wobble)", stroke: "#2b2a28", "stroke-width": 2 });
    const text = svgEl("g");
    items.forEach((it, i) => {
      const yy = top + i * row;
      const w = Math.max(6, (it.value / max) * (W - labelW - right));
      const r = svgEl("rect", { x: labelW, y: yy + 6, width: w, height: row - 14, rx: 4, fill: "url(#hatch)", class: "bar" });
      r.style.transitionDelay = `${i * 90}ms`;
      bars.append(r);
      text.append(svgEl("text", { x: labelW - 10, y: yy + row / 2 + 5, "text-anchor": "end" }, clip(pretty(it.name), 22)));
      text.append(svgEl("text", { x: labelW + w + 8, y: yy + row / 2 + 5, class: "faint" }, it.value < 0.01 ? "<1%" : `${num(it.value * 100, 0)}%`));
    });
    svg.append(bars, text);
    return svg;
  }

  function renderCharts(meta) {
    const box = $("#charts");
    const c = meta.charts || {};
    const figs = [];
    if (c.scatter && c.scatter.points.length) {
      figs.push(figure("Guess against reality",
        "Each dot is a row the model never saw. Dots close to the dashed line are good guesses.",
        scatterChart(c.scatter.points, meta.target)));
    }
    if (c.confusion) {
      figs.push(figure("Right and wrong guesses",
        "Rows are the real answer, columns are what the model said. Blue is correct, red is a miss.",
        confusionChart(c.confusion.labels, c.confusion.matrix)));
    }
    const important = (c.importance || []).filter((i) => i.value >= 0.005);
    if (important.length) {
      figs.push(figure("What the model leans on",
        "How much of the accuracy disappears when a column is scrambled.",
        importanceChart(important)));
    }
    box.replaceChildren(...figs);
    // draw in once the panel is visible
    setTimeout(() => box.querySelectorAll(".pt, .bar, .cell").forEach((n) => n.classList.add("in")), 450);
  }

  /* ---------- Results + prediction form ---------- */
  function showModel(meta) {
    const kind = meta.task === "regression" ? "regression" : "classification";
    $("#task-line").textContent = `${MODEL_LABELS[meta.model]} ${kind} predicting “${meta.target}”.`;

    const items = Object.entries(meta.metrics)
      .filter(([k]) => METRICS[k])
      .map(([k, v]) => {
        const box = el("div", "metric");
        box.append(el("b", null, METRICS[k][1](v)), el("span", null, METRICS[k][0]));
        return box;
      });
    $("#metrics").replaceChildren(...items);
    $("#train-note").textContent =
      `Trained on ${num(meta.rows_train, 0)} rows and tested on ${num(meta.rows_test, 0)} rows it hadn't seen, in ${meta.seconds}s.`;

    renderCharts(meta);
    renderForm(meta);
    $("#predict-btn").textContent = `Predict ${pretty(meta.target).toLowerCase()}`;
    reveal($("#answer-wrap"), false);
    reveal($("#results-wrap"), true);
    reveal($("#predict-wrap"), true);
  }

  function renderForm(meta) {
    const fields = meta.features.map((f) => {
      const wrap = el("div", "field");
      const id = `f-${f.name}`;
      const label = el("label", "lab", pretty(f.name));
      label.htmlFor = id;

      let input;
      if (f.kind === "categorical") {
        input = document.createElement("select");
        input.replaceChildren(...f.choices.map((c) => new Option(c, c, false, c === f.default)));
      } else {
        input = document.createElement("input");
        input.type = f.kind === "date" ? "date" : "number";
        if (f.kind === "numeric") input.step = "any";
        input.value = f.default;
      }
      input.id = id;
      input.name = f.name;
      wrap.append(label, input);
      return wrap;
    });
    $("#fields").replaceChildren(...fields);
    showError($("#predict-error"), "");
  }

  async function predict(event) {
    event.preventDefault();
    const btn = $("#predict-btn");
    const err = $("#predict-error");
    showError(err, "");
    const values = {};
    $("#fields").querySelectorAll("input, select").forEach((i) => (values[i.name] = i.value));

    btn.disabled = true;
    try {
      const res = await postJson("/api/predict", { values });
      renderAnswer(res);
    } catch (e) {
      showError(err, e.message);
    } finally {
      btn.disabled = false;
    }
  }

  function renderAnswer(res) {
    const box = $("#answer");
    const label = el("p", "answer-label", `Predicted ${pretty(res.target).toLowerCase()}`);
    const parts = [label];

    if (res.task === "regression") {
      parts.push(el("p", "answer", num(res.value)));
    } else {
      parts.push(el("p", "answer", res.label));
      const bars = el("div", "bars");
      res.probabilities.forEach((p) => {
        const row = el("div", "bar-row");
        const track = el("div", "track");
        const fill = el("div", "fill");
        fill.dataset.width = `${(p.probability * 100).toFixed(1)}%`;
        track.append(fill);
        row.append(el("span", "name", p.label), track, el("span", "pct", `${num(p.probability * 100, 1)}%`));
        bars.append(row);
      });
      parts.push(bars);
    }
    box.replaceChildren(...parts);
    reveal($("#answer-wrap"), true);
    requestAnimationFrame(() =>
      requestAnimationFrame(() => box.querySelectorAll(".fill").forEach((f) => (f.style.width = f.dataset.width)))
    );
    scrollTo($("#answer-wrap"));
  }

  /* ---------- Init ---------- */
  $("#target").addEventListener("change", renderChips);
  $("#file").addEventListener("change", (e) => loadDataset(e.target.value));
  $("#train-btn").addEventListener("click", train);
  $("#predict-form").addEventListener("submit", predict);

  (async () => {
    try {
      const meta = await api("/api/model");
      if (meta.trained) showModel(meta); // reuse a previously trained model
    } catch (_) { /* no saved model yet */ }
    loadDataset();
  })();
})();
