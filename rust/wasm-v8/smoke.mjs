// Load the embedded-V8 bundle the way the packages do -- in a bare node:vm
// context, with no TextEncoder/TextDecoder/atob/console of its own -- and run
// one pipe request through each transport.
//
//   node rust/wasm-v8/smoke.mjs <bundle dir> <audio file>
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';

const [dir, audio] = process.argv.slice(2);
const ctx = vm.createContext({ WebAssembly });
for (const f of ['shim.js', 'praatfan.js']) {
  vm.runInContext(fs.readFileSync(path.join(dir, f), 'utf8'), ctx, { filename: f });
}
ctx.wasm_b64 = fs.readFileSync(path.join(dir, 'praatfan_bg.wasm')).toString('base64');
const t0 = Date.now();
vm.runInContext('wasm_bindgen.initSync({module: praatfan_b64bytes(wasm_b64)}); delete globalThis.wasm_b64;', ctx);
const tInit = Date.now() - t0;

const req = JSON.stringify({
  wav_path: path.basename(audio),
  analyses: [{ type: 'pitch_ac' }, { type: 'formant_burg' }, { type: 'intensity' },
             { type: 'harmonicity_cc' }, { type: 'spectral_moments', times: [0.5] }],
});
ctx.audio_b64 = fs.readFileSync(audio).toString('base64');
ctx.req = req;
const fromBytes = JSON.parse(vm.runInContext(
  'wasm_bindgen.pipe_request_bytes(praatfan_b64bytes(audio_b64), req)', ctx));
if (!fromBytes.ok) throw new Error('bytes transport: ' + fromBytes.error);

// The samples transport, fed the bytes transport's own decode (round-tripped
// through the typed-class API) must give the same answer.
const fromSamples = JSON.parse(vm.runInContext(`
  (function () {
    var s = wasm_bindgen.Sound.from_wav(praatfan_b64bytes(audio_b64));
    var r = JSON.parse(req); delete r.wav_path;
    return wasm_bindgen.pipe_request_samples(s.samples(), typeof s.sample_rate === 'function' ? s.sample_rate() : s.sample_rate, JSON.stringify(r));
  })()`, ctx));
if (JSON.stringify(fromSamples) !== JSON.stringify(fromBytes)) {
  throw new Error('samples transport differs from bytes transport');
}
// The typed classes take an optional trailing compat argument. With the same
// settings they must give the pipe's numbers, bit for bit, in both modes.
const typed = vm.runInContext(`
  (function () {
    var s = wasm_bindgen.Sound.from_wav(praatfan_b64bytes(audio_b64));
    var out = {};
    [undefined, 'default', 'praat'].forEach(function (c) {
      var f = s.to_formant_burg(0, 5, 5500, 0.025, 50, c);
      out[String(c)] = {
        pitch_ac: Array.from(s.to_pitch_ac(0, 75, 600, c).values()),
        pitch_cc: Array.from(s.to_pitch_cc(0, 75, 600, c).values()),
        formant_burg: Array.from(f.formant_values(1)),
        intensity: Array.from(s.to_intensity(100, 0, c).values()),
        harmonicity_ac: Array.from(s.to_harmonicity_ac(0.01, 75, 0.1, 4.5, c).values()),
        harmonicity_cc: Array.from(s.to_harmonicity_cc(0.01, 75, 0.1, 1.0, c).values()),
      };
    });
    var threw = false;
    try { s.to_pitch_ac(0, 75, 600, 'prat'); } catch (e) { threw = /unknown compat/.test(String(e.message)); }
    out.threw = threw;
    return JSON.stringify(out, function (k, v) { return typeof v === 'number' && !isFinite(v) ? String(v) : v; });
  })()`, ctx);
const typedOut = JSON.parse(typed);
if (!typedOut.threw) throw new Error('typed API: an unknown compat value did not throw');
const viaPipe = (compat) => {
  const r = { wav_path: path.basename(audio), analyses: [
    { type: 'pitch_ac' }, { type: 'pitch_cc' }, { type: 'formant_burg' }, { type: 'intensity' },
    { type: 'harmonicity_ac' }, { type: 'harmonicity_cc' }] };
  if (compat) r.compat = compat;
  ctx.req = JSON.stringify(r);
  const resp = JSON.parse(vm.runInContext(
    'wasm_bindgen.pipe_request_bytes(praatfan_b64bytes(audio_b64), req)', ctx));
  if (!resp.ok) throw new Error('pipe: ' + resp.error);
  return resp.results;
};
const same = (a, b) => a.length === b.length && a.every((x, i) => {
  const y = b[i];
  // the typed API has NaN / infinities where the pipe's JSON has null or
  // an unvoiced 0
  if (typeof x === 'string') return y === null || y === 0 || String(y) === x;
  return Object.is(x, y) || (x === 0 && y === 0);
});
for (const [label, compat] of [['undefined', null], ['default', 'default'], ['praat', 'praat']]) {
  const res = viaPipe(compat);
  const got = typedOut[label];
  const want = {
    pitch_ac: res[0].frequencies, pitch_cc: res[1].frequencies, formant_burg: res[2].F1,
    intensity: res[3].values, harmonicity_ac: res[4].values, harmonicity_cc: res[5].values,
  };
  for (const k of Object.keys(want)) {
    if (!want[k]) throw new Error(`pipe result for ${k} has an unexpected shape`);
    if (!same(got[k], want[k])) throw new Error(`typed ${k} (compat ${label}) differs from the pipe`);
  }
}
if (JSON.stringify(typedOut.praat.pitch_ac) === JSON.stringify(typedOut.default.pitch_ac)) {
  throw new Error('typed API: compat "praat" did not change pitch');
}
console.log(`ok: praatfan ${vm.runInContext('wasm_bindgen.version()', ctx)}, init ${tInit} ms, ` +
            `${fromBytes.results.length} analyses, ${fromBytes.results[0].times.length} pitch frames`);
