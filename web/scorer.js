/* The portable model and token rules match spamfilter/model.py. */
(function (root) {
  'use strict';

  const table = Uint32Array.from({length: 256}, (_, i) => {
    let c = i;
    for (let bit = 0; bit < 8; bit++) c = (c >>> 1) ^ (c & 1 ? 0xedb88320 : 0);
    return c >>> 0;
  });

  function bucket(term, size) {
    let crc = 0xffffffff;
    for (let i = 0; i < term.length; i++) {
      crc = (crc >>> 8) ^ table[(crc ^ term.charCodeAt(i)) & 255];
    }
    return ((~crc) >>> 0) % size;
  }

  function vector(encoded, size) {
    const bytes = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
    if (bytes.length !== size * 4) throw new Error('Invalid vector size');
    const view = new DataView(bytes.buffer);
    return Float32Array.from({length: size}, (_, i) => view.getFloat32(4 * i, true));
  }

  function createScorer(model) {
    if (model.format !== 1) throw new Error('Unknown model format');
    const idf = vector(model.idf, model.buckets);
    const weights = vector(model.weights, model.buckets);
    return function predict(text, threshold = model.threshold) {
      if (!Number.isFinite(threshold) || threshold <= 0 || threshold >= 1) {
        throw new RangeError('Expected a threshold between 0 and 1, exclusive.');
      }
      const words = (text.match(/[A-Za-z]{2,}/g) || []).slice(0, model.max_words);
      if (!words.length) return null;
      const counts = new Map();
      function add(term) {
        const key = bucket(term, model.buckets);
        counts.set(key, (counts.get(key) || 0) + 1);
      }
      let last;
      for (const word of words) {
        const token = word.toLowerCase();
        add(token);
        if (last && model.bigrams) add(last + ' ' + token);
        last = token;
      }
      let dot = 0, norm = 0;
      for (const [key, count] of counts) {
        const value = (1 + Math.log(count)) * idf[key];
        dot += value * weights[key];
        norm += value ** 2;
      }
      const score = 1 / (1 + Math.exp(-(model.bias + dot / Math.sqrt(norm))));
      return {label: score >= threshold ? 'spam' : 'ham', score, threshold};
    };
  }

  if (typeof module !== 'undefined') module.exports = createScorer;
  else root.createSpamScorer = createScorer;
})(globalThis);
