// node scripts/svg2pdf.js: μετατρέπει τα results/figures/*.svg σε διανυσματικά PDF και PNG
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');
(async () => {
  const dir = path.join(__dirname, '..', 'results', 'figures');
  const b = await chromium.launch();
  const p = await b.newPage();
  for (const f of fs.readdirSync(dir).filter(f => f.endsWith('.svg'))) {
    const s = fs.readFileSync(path.join(dir, f), 'utf8');
    const [, w, h] = s.match(/width="(\d+)" height="(\d+)"/).map(Number);
    await p.setViewportSize({ width: w, height: h });
    await p.setContent(`<style>@page{size:${w}px ${h}px;margin:0}body{margin:0}svg{display:block}</style>${s}`);
    const out = path.join(dir, f.slice(0, -4));
    await p.pdf({ path: out + '.pdf', width: w + 'px', height: h + 'px', printBackground: true, pageRanges: '1' });
    await p.screenshot({ path: out + '.png' });
  }
  await b.close();
})();
