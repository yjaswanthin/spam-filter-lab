/* Works with the shared chart and view helpers on both the site and the demo. */
(() => {
  'use strict';
  const root = document.getElementById('dataLab');
  const find = id => root.querySelector('#' + id);
  const directory = new URL('.', document.currentScript.src);
  const slider = find('threshold');
  const plot = find('modelPlot');
  const field = find('emailText');
  const examples = {
    meeting: 'Can you review the project schedule before our team meeting on Thursday? Thanks.',
    promotion: 'Congratulations! You have won a free cash prize. Click here to claim your exclusive offer now.',
    borderline: 'Please review this special offer before Friday.'
  };
  const buttons = [...root.querySelectorAll('[data-example]')];
  const percent = n => (100 * n).toFixed(2) + '%';
  const count = n => n.toLocaleString('en-US');

  async function read(file) {
    const response = await fetch(new URL(file, directory));
    if (!response.ok) throw new Error('Could not load ' + file);
    return response.json();
  }

  function point([threshold, tp, fp, fn, tn]) {
    return {
      threshold, tp, fp, fn, tn,
      precision: tp / Math.max(tp + fp, 1),
      recall: tp / Math.max(tp + fn, 1),
      f1: 2 * tp / Math.max(2 * tp + fp + fn, 1),
      accuracy: (tp + tn) / (tp + fp + fn + tn)
    };
  }

  async function mount() {
    const report = await read('metrics.json');
    const original = Math.round(report.model.threshold * 100);
    const sample = report.curve.map(point).filter(r =>
      r.threshold >= slider.min / 100 && r.threshold <= slider.max / 100
    );
    const current = () => sample[Number(slider.value) - Number(slider.min)];
    let scorer, loading = false;

    function scoreEmail() {
      if (find('modelEmail').hidden) return;
      if (!scorer) {
        if (loading) return;
        loading = true;
        find('verdict').textContent = 'Loading model…';
        read('model.json').then(data => {
          scorer = createSpamScorer(data);
          scoreEmail();
        }).catch(() => {
          loading = false;
          find('verdict').textContent = 'Model unavailable. Try again.';
        });
        return;
      }
      const result = scorer(field.value, current().threshold);
      const flag = result?.label === 'spam';
      find('verdict').textContent = result ? (flag ? 'Spam' : 'Genuine') : 'Enter English text';
      find('verdict').dataset.label = result?.label || '';
      find('score').textContent = result ? 'Spam score ' + result.score.toFixed(4) : '';
      for (const button of buttons) {
        button.setAttribute('aria-pressed', String(field.value === examples[button.dataset.example]));
      }
    }

    function draw() {
      if (!plot.clientWidth || !plot.clientHeight) return;
      const row = current();
      const {axes, curve, guide, marker} = plotFrame(
        plot, [.05, .25, .50, .75, .95], [.92, .94, .96, .98, 1],
        'Decision threshold', v => v.toFixed(2), v => Math.round(v * 100) + '%'
      );
      plot.innerHTML = axes +
        curve(sample.map(r => [r.threshold, r.precision]), 'precision-line') +
        curve(sample.map(r => [r.threshold, r.recall]), 'recall-line') +
        guide(row.threshold) + marker(row.threshold, row.precision, 'precision-line') +
        marker(row.threshold, row.recall, 'recall-line');
      plot.setAttribute('aria-label', 'At ' + row.threshold.toFixed(2) + ', precision is ' +
        percent(row.precision) + ' and recall is ' + percent(row.recall) + '.');
    }

    function update() {
      const row = current();
      const {threshold, tp, fp, fn, tn} = row;
      const isDefault = Number(slider.value) === original;
      setReading(slider, '', threshold.toFixed(2));
      for (const [id, value] of Object.entries({tp, fp, fn, tn})) {
        find('m' + id.toUpperCase()).textContent = count(value);
      }
      for (const key of ['precision', 'recall', 'f1', 'accuracy']) {
        find(key).textContent = percent(row[key]);
      }
      find('sampleExplain').textContent = 'The test set contains ' + count(tp + fn) +
        ' spam emails and ' + count(fp + tn) + ' genuine emails. A score of ' +
        threshold.toFixed(2) + ' or higher flags an email as spam.';
      find('pMath').textContent = 'P = ' + tp + ' / ' + (tp + fp) + ' = ' + percent(row.precision);
      find('rMath').textContent = 'R = ' + tp + ' / ' + (tp + fn) + ' = ' + percent(row.recall);
      find('fMath').textContent = 'F1 = ' + (2 * tp) + ' / ' + (2 * tp + fp + fn) + ' = ' + percent(row.f1);
      find('aMath').textContent = 'A = ' + (tp + tn) + ' / ' + (tp + tn + fp + fn) + ' = ' + percent(row.accuracy);
      find('restoreCutoff').disabled = isDefault;
      find('restoreCutoff').textContent = (isDefault ? 'Validation cutoff ' : 'Restore cutoff ') + report.model.threshold.toFixed(2);
      feedback('#modelNote', isDefault, count(tp) + ' of ' + count(tp + fn) +
        ' spam emails caught. ' + fp + ' genuine emails flagged and ' + fn + ' spam emails missed.');
      draw();
      scoreEmail();
    }

    slider.oninput = update;
    find('restoreCutoff').onclick = () => { slider.value = original; update(); };
    field.oninput = scoreEmail;
    for (const button of buttons) {
      button.onclick = () => { field.value = examples[button.dataset.example]; scoreEmail(); };
    }
    const resetView = studyView(root, update);
    find('dataReset').onclick = () => {
      slider.value = original;
      field.value = examples.borderline;
      resetView();
    };
    inspectPlot(plot, x => { slider.value = Math.round(x * 100); update(); }, draw);
    slider.value = original;
    field.value = examples.borderline;
    update();
  }

  mount().catch(() => {
    const local = location.protocol === 'file:';
    find('modelNote').querySelector('span').textContent = local
      ? 'Run python -m spamfilter.serve and visit http://127.0.0.1:8000 to use the interactive lab.'
      : 'The test results could not load. Refresh the page to try again.';
    slider.disabled = true;
  });
})();
