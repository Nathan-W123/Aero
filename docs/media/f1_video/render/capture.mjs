// Render car.html frame by frame in headless Chromium (SwiftShader WebGL) and save
//   <out>/frames3d/%04d.png   the 3D frame (1080 x 1350)
//   <out>/masks/%04d.png      the car silhouette of the main camera, white on black
//   <out>/meta/%04d.json      camera, arrow label anchor, inset rectangle, Cp blend
//
// usage: node capture.mjs <out dir> [all | f1,f2,... | a-b] [--no-mask] [--page car.html] [--query 'assets=...']
// The http server's root is the video folder (the parent of this one), so the page can
// read ../assets.  Adapted from sparlab/docs/media/twisted_tower/capture.mjs.
import { createRequire } from 'module';
import http from 'http';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const require = createRequire(import.meta.url);
let chromium;
try { ({ chromium } = require('playwright')); } catch { ({ chromium } = require('/opt/node22/lib/node_modules/playwright')); }

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..');
const args = process.argv.slice(2);
const flag = (n, d) => { const i = args.indexOf(n); return i >= 0 ? args[i + 1] : d; };
const outDir = path.resolve(args[0] || path.join(here, 'out'));
const which = args[1] || 'all';
const doMask = !args.includes('--no-mask');
const maskOnly = args.includes('--mask-only');
const pageName = flag('--page', 'car.html');
const query = flag('--query', process.env.QUERY || '');
for (const d of ['frames3d', 'masks', 'meta']) fs.mkdirSync(path.join(outDir, d), { recursive: true });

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
page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') console.log('console:', m.text()); });
const t00 = Date.now();
await page.goto(`http://127.0.0.1:${port}/render/${pageName}?${query}`);
await page.waitForFunction(() => window.__ready === true, null, { timeout: 600000 });
console.log(`page ready in ${((Date.now() - t00) / 1000).toFixed(1)} s`);
const info = await page.evaluate(() => window.SCENE_INFO || {});
fs.writeFileSync(path.join(outDir, 'scene_info.json'), JSON.stringify(info, null, 1));
const total = await page.evaluate(() => window.TOTAL_FRAMES);
let frames;
if (which === 'all') frames = [...Array(total).keys()];
else if (/^\d+-\d+$/.test(which)) { const [a, b] = which.split('-').map(Number); frames = []; for (let k = a; k <= b; k++) frames.push(k); }
else frames = which.split(',').map(Number);
console.log(`total frames ${total}; rendering ${frames.length}`);
const t0 = Date.now();
const times = [];
for (const k of frames) {
  const t1 = Date.now();
  const name = `${String(k).padStart(4, '0')}`;
  let meta;
  if (maskOnly) {
    meta = await page.evaluate(async (f) => await window.renderFrame(f, { mask: true }), k);
    await page.screenshot({ path: path.join(outDir, 'masks', name + '.png') });
  } else {
    meta = await page.evaluate(async (f) => await window.renderFrame(f), k);
    await page.screenshot({ path: path.join(outDir, 'frames3d', name + '.png') });
  }
  if (doMask && !maskOnly) {
    await page.evaluate(async (f) => await window.renderFrame(f, { mask: true }), k);
    await page.screenshot({ path: path.join(outDir, 'masks', name + '.png') });
  }
  meta.render_s = (Date.now() - t1) / 1000;
  times.push(meta.render_s);
  fs.writeFileSync(path.join(outDir, 'meta', name + '.json'), JSON.stringify(meta));
  if (k % 30 === 0 || frames.length < 40) console.log(`frame ${k} ${meta.render_s.toFixed(2)} s`);
}
const sum = times.reduce((a, b) => a + b, 0);
console.log(`done ${frames.length} frames in ${((Date.now() - t0) / 1000).toFixed(1)} s; mean ${(sum / Math.max(1, times.length)).toFixed(2)} s/frame (incl. mask)`);
await browser.close();
server.close();
