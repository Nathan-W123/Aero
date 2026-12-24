// node voxshot.mjs <out.png> '<json opts>' [query]  -> renders window.renderVoxel(opts), writes png + .json
import { createRequire } from 'module';
import fs from 'fs'; import path from 'path'; import http from 'http';
const require = createRequire(import.meta.url);
let pw; try { pw = require('playwright'); } catch (e) { pw = require('/opt/node22/lib/node_modules/playwright'); }
const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const [outPng, optsJson = '{}', query = 'assets=../assets'] = process.argv.slice(2);
const types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.png': 'image/png' };
const srv = http.createServer((q, r) => { const p = path.join(root, decodeURIComponent(q.url.split('?')[0]));
  fs.readFile(p, (e, d) => { if (e) { r.writeHead(404); r.end(); return; } r.writeHead(200, { 'Content-Type': types[path.extname(p)] || 'application/octet-stream' }); r.end(d); }); });
await new Promise((res) => srv.listen(0, res));
const b = await pw.chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const page = await b.newPage({ viewport: { width: 1080, height: 1350 }, deviceScaleFactor: 1 });
page.on('pageerror', (e) => console.log('PAGE ERROR', e.message));
await page.goto(`http://localhost:${srv.address().port}/render/car.html?${query}`);
await page.waitForFunction(() => window.__ready === true, null, { timeout: 300000 });
const opts = JSON.parse(optsJson);
const meta = await page.evaluate(async (o) => await window.renderVoxel(o), opts);
await page.screenshot({ path: outPng });
fs.writeFileSync(outPng.replace(/\.png$/, '.json'), JSON.stringify(meta, null, 1));
await b.close(); srv.close();
console.log(JSON.stringify(meta).slice(0, 300));
