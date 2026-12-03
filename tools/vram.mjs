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
// GPU memory (WDDM), so these are totals for the whole card. On Windows the GPU's "shared"
// memory (system RAM) is reported too: it holds WebGPU's readback (mapped) buffers and the
// desktop's own use, and takes the overflow when the card is full. Shared memory with the card
// near full means a run no longer fits; shared memory alone is not a problem.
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

// Windows: the GPU's shared memory in system RAM, which nvidia-smi does not count. Taken from
// the adapter with the most dedicated memory in use; MiB, or null.
function sharedMiB() {
  if (process.platform !== 'win32') return null;
  try {
    const out = execFileSync('powershell', ['-NoProfile', '-Command',
      "$s=(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage','\\GPU Adapter Memory(*)\\Shared Usage').CounterSamples;"
      + "$d=$s|?{$_.Path -like '*dedicated*'}|sort CookedValue -Desc|select -First 1;"
      + "$id=$d.InstanceName;($s|?{$_.Path -like '*shared*' -and $_.InstanceName -eq $id}).CookedValue"],
    { encoding: 'utf8', timeout: 15000 });
    const v = Number(out.trim());
    return Number.isFinite(v) ? Math.round(v / 2 ** 20) : null;
  } catch {
    return null;
  }
}

function show(gpus) {
  const time = new Date().toTimeString().slice(0, 8);
  const shared = sharedMiB();
  for (const g of gpus) {
    const pct = (100 * g.used) / g.total;
    const flag = pct >= warn ? `  HIGH (>= ${warn}%)` : '';
    const sh = shared === null ? '' : `, ${shared} MiB shared (system RAM)`;
    console.log(`${time} gpu${g.index} ${g.name}: ${g.used}/${g.total} MiB used (${pct.toFixed(0)}%), `
      + `${g.total - g.used} MiB free${sh}, load ${g.util}%${flag}`);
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
