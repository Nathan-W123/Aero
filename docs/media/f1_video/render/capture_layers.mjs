// Render ONE editable 3D layer of the video for a frame range, as straight-alpha RGBA PNGs:
//   <video>/layers/png/<NN_name>/%04d.png   (file number = video frame number)
//
// usage: node capture_layers.mjs <layer> [all | span | a-b | f1,f2,...] [--root <dir>] [--keep-raw] [--query 'k=v&...']
//   layer: background_road | road_shadow | car | arrow | fluid | inset | car_gloss | car_cp | smoke
//   'span' (the default) = the frames where the layer is on screen (arrow and inset from the page's
//   own windows, which follow ../numbers/text.json; every other layer: all 690 frames).
// One Chromium page per pass (car.html?layer=...).  The canvas is read with gl.readPixels
// (premultiplied RGBA8) and converted by the python worker layer_matte.py:
//   transparent layers: alpha = coverage A, colour = round(255 Cp / A)
//   fluid:              drawn into a half-float target (car.html ?fluidfloat=1) and read as 16-bit
//                       premultiplied RGBA, so the faint tracer tails keep their real colour and the
//                       tracers are accumulated without 8-bit rounding; alpha = round(255 A),
//                       colour = round(255 Cp / A)
//   background_road:    opaque
//   road_shadow:        black, alpha fitted so that black-over(background_road) = the shaded belt
// The frames3d / masks / meta capture (capture.mjs) is unchanged.
import { createRequire } from 'module';
import http from 'http';
import fs from 'fs';
import path from 'path';
import readline from 'readline';
import { spawn } from 'child_process';
import { fileURLToPath } from 'url';

const require = createRequire(import.meta.url);
let chromium;
try { ({ chromium } = require('playwright')); } catch { ({ chromium } = require('/opt/node22/lib/node_modules/playwright')); }

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..');
const args = process.argv.slice(2);
const VALUE_FLAGS = ['--root', '--query'];
const flag = (n, d) => { const i = args.indexOf(n); return i >= 0 ? args[i + 1] : d; };
const pos = args.filter((a, i) => !a.startsWith('--') && !(i > 0 && VALUE_FLAGS.includes(args[i - 1])));

// pass name -> [page layer(s), output folder, conversion]
const PASSES = {
  background_road: { page: 'background_road', dir: '01_background_road', op: 'opaque' },
  road_shadow:     { page: 'road_full',       dir: '02_road_shadow',     op: 'shadow' },
  car:             { page: 'car',             dir: '03_car',             op: 'premul' },
  arrow:           { page: 'arrow',           dir: '04_arrow',           op: 'premul' },
  fluid:           { page: 'fluid',           dir: '05_fluid',           op: 'premul16', query: 'fluidfloat=1' },
  inset:           { page: 'inset',           dir: '06_inset_underside', op: 'premul' },
  car_gloss:       { page: 'car_gloss',       dir: 'alt_car_gloss',      op: 'premul' },
  car_cp:          { page: 'car_cp',          dir: 'alt_car_cp',         op: 'premul' },
  // the smoke look (replaces 05_fluid in the smoke cut): car.html?layer=smoke, its half-float composite read as 16-bit;
  // data folder ?smoke=<dir relative to render/> (default ../smoke/final/data, from smoke/final/gen_smoke.py)
  smoke:           { page: 'smoke',           dir: '05_smoke',           op: 'premul16' },
};
const passName = pos[0];
if (!PASSES[passName]) { console.error(`usage: node capture_layers.mjs <${Object.keys(PASSES).join('|')}> [all|span|a-b|f,f,...]`); process.exit(2); }
const P = PASSES[passName];
const which = pos[1] || 'span';
const layersRoot = path.resolve(flag('--root', path.join(root, 'layers', 'png')));
const outDir = path.join(layersRoot, P.dir);
const keepRaw = args.includes('--keep-raw');
const extraQuery = flag('--query', '');
fs.mkdirSync(outDir, { recursive: true });
const shm = fs.existsSync('/dev/shm') ? '/dev/shm' : path.join(here, '_tmp');
const rawDir = fs.mkdtempSync(path.join(shm, `layer_${passName}_`));

// ---- python conversion worker ----
const worker = spawn('python3', [path.join(here, 'layer_matte.py')], { stdio: ['pipe', 'pipe', 'inherit'] });
const pending = new Map();
const results = [];
readline.createInterface({ input: worker.stdout }).on('line', (line) => {
  const r = JSON.parse(line);
  results.push(r);
  if (!r.ok) console.log('worker error:', line);
  const res = pending.get(r.out); if (res) { pending.delete(r.out); res(r); }
});
const submit = (job) => new Promise((res) => { pending.set(job.out, res); worker.stdin.write(JSON.stringify(job) + '\n'); });

// ---- page ----
const types = { '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json',
                '.html': 'text/html', '.png': 'image/png', '.css': 'text/css' };
const server = http.createServer((req, res) => {
  const file = path.join(root, decodeURIComponent(req.url.split('?')[0]));
  if (!file.startsWith(root)) { res.writeHead(403); res.end(); return; }
  fs.readFile(file, (err, body) => {
    if (err) { res.writeHead(404); res.end(); return; }
    res.writeHead(200, { 'Content-Type': types[path.extname(file)] || 'application/octet-stream' });
    res.end(body);
  });
});
await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
const port = server.address().port;
const browser = await chromium.launch({
  args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'],
});
const page = await browser.newPage({ viewport: { width: 1080, height: 1350 }, deviceScaleFactor: 1 });
page.on('pageerror', (e) => console.log('pageerror:', e.message));
page.on('console', (m) => { if (m.type() === 'error') console.log('console:', m.text()); });
const t00 = Date.now();
const q = `layer=${P.page}` + (P.query ? `&${P.query}` : '') + (extraQuery ? `&${extraQuery}` : '');
await page.goto(`http://127.0.0.1:${port}/render/car.html?${q}`);
await page.waitForFunction(() => window.__ready === true, null, { timeout: 600000 });
console.log(`${passName}: page ready in ${((Date.now() - t00) / 1000).toFixed(1)} s (car.html?${q})`);
const total = await page.evaluate(() => window.TOTAL_FRAMES);
const span = await page.evaluate((pn) => window.layerFrames(pn), passName);
let frames;
if (which === 'span') frames = span;
else if (which === 'all') frames = [...Array(total).keys()];
else if (/^\d+-\d+$/.test(which)) { const [a, b] = which.split('-').map(Number); frames = []; for (let k = a; k <= b; k++) frames.push(k); }
else frames = which.split(',').map(Number);
console.log(`${passName}: on screen ${span.length} frames [${span[0]}..${span[span.length - 1]}]; rendering ${frames.length} -> ${outDir}`);

async function grab(f, layer, tag) {
  await page.evaluate(async ([ff, ly]) => { await window.renderFrame(ff, { layer: ly }); }, [f, layer]);
  const b64 = P.op === 'premul16' ? await page.evaluate(() => window.readLayerFloat16())
                                  : await page.evaluate(() => window.readLayerRGBA());
  const p = path.join(rawDir, `${String(f).padStart(4, '0')}_${tag}.rgba`);
  fs.writeFileSync(p, Buffer.from(b64, 'base64'));
  return p;
}

const t0 = Date.now();
const times = [];
const jobs = [];
for (const f of frames) {
  const t1 = Date.now();
  const name = `${String(f).padStart(4, '0')}.png`;
  const out = path.join(outDir, name);
  let job;
  if (P.op === 'shadow') {
    const rn = await grab(f, 'background_road', 'n');
    const rf = await grab(f, 'road_full', 'f');
    job = { op: 'shadow', raw_n: rn, raw_f: rf, out, keep: keepRaw };
  } else {
    const r = await grab(f, P.page, 'l');
    job = { op: P.op, raw: r, out, keep: keepRaw };
  }
  jobs.push(submit(job));
  // the single worker answers in order: keep it at most 3 frames behind (bounded /dev/shm use)
  if (jobs.length > 3) await jobs[jobs.length - 4];
  const dt = (Date.now() - t1) / 1000;
  times.push(dt);
  if (f % 30 === 0 || frames.length < 40) console.log(`${passName} frame ${f} ${dt.toFixed(2)} s`);
}
await Promise.all(jobs);
worker.stdin.end();
await new Promise((r) => worker.on('close', r));
const wall = (Date.now() - t0) / 1000;
const sum = times.reduce((a, b) => a + b, 0);
const bad = results.filter((r) => !r.ok);
const agg = {};
for (const r of results) for (const [k, v] of Object.entries(r)) if (typeof v === 'number') agg[k] = Math.max(agg[k] ?? -Infinity, v);
const summary = { pass: passName, page_layer: P.page, dir: outDir, frames: frames.length, first: frames[0], last: frames[frames.length - 1],
  span: [span[0], span[span.length - 1]], span_frames: span.length,
  wall_s: wall, render_s_per_frame: sum / Math.max(1, times.length), wall_s_per_frame: wall / Math.max(1, frames.length),
  worker_errors: bad.length, worker_max: agg, query: q };
console.log(JSON.stringify(summary));
fs.mkdirSync(path.join(layersRoot, '..', 'logs'), { recursive: true });
fs.writeFileSync(path.join(layersRoot, '..', 'logs', `pass_${passName}${which === 'span' || which === 'all' ? '' : '_' + which.replace(/,/g, '_')}.json`), JSON.stringify(summary, null, 1));
if (!keepRaw) fs.rmSync(rawDir, { recursive: true, force: true });
await browser.close();
server.close();
if (bad.length) process.exit(1);
