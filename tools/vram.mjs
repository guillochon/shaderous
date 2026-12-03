#!/usr/bin/env node
// GPU memory check for runs on this machine (nvidia-smi; one line per GPU).
//
//   node tools/vram.mjs                  one reading: used / total MiB, free, GPU load
//   node tools/vram.mjs --watch 10       a reading every 10 s until stopped
//   node tools/vram.mjs --need 4000      exit 1 unless at least 4000 MiB are free
//   node tools/vram.mjs --watch 10 --warn 90   flag readings above 90% used
//
// Several sessions share this GPU (an RTX 3080, 12 GB). Before starting GPU-heavy work,
// check what is free; while it runs, watch it (a Monitor on --watch output), and stop or
// shrink the run when used memory nears the total. Windows does not report per-process
// GPU memory (WDDM), so these are totals for the whole card.
import { execFileSync } from 'node:child_process';

const args = process.argv.slice(2);
const opt = (name) => {
  const i = args.indexOf(name);
  return i >= 0 ? Number(args[i + 1]) : undefined;
};
const watch = opt('--watch');
const need = opt('--need');
const warn = opt('--warn') ?? 90;

function read() {
  const out = execFileSync('nvidia-smi', [
    '--query-gpu=index,name,memory.used,memory.total,utilization.gpu',
    '--format=csv,noheader,nounits',
  ], { encoding: 'utf8' });
  return out.trim().split(/\r?\n/).map((line) => {
    const [index, name, used, total, util] = line.split(',').map((s) => s.trim());
    return { index, name, used: Number(used), total: Number(total), util: Number(util) };
  });
}

function show(gpus) {
  const time = new Date().toTimeString().slice(0, 8);
  for (const g of gpus) {
    const pct = (100 * g.used) / g.total;
    const flag = pct >= warn ? `  HIGH (>= ${warn}%)` : '';
    console.log(`${time} gpu${g.index} ${g.name}: ${g.used}/${g.total} MiB used (${pct.toFixed(0)}%), `
      + `${g.total - g.used} MiB free, load ${g.util}%${flag}`);
  }
}

let gpus;
try {
  gpus = read();
} catch (e) {
  console.error(`nvidia-smi failed: ${e.message}`);
  process.exit(2);
}
show(gpus);
if (need !== undefined) {
  const free = Math.max(...gpus.map((g) => g.total - g.used));
  if (free < need) {
    console.error(`only ${free} MiB free, ${need} MiB needed`);
    process.exit(1);
  }
}
if (watch) {
  setInterval(() => {
    try { show(read()); } catch (e) { console.error(`nvidia-smi failed: ${e.message}`); }
  }, watch * 1000);
}
