// The GPU memory budget (src/gpu/memory.ts): what a lost device for want of memory teaches it.
import { beforeEach, describe, expect, it, vi } from 'vitest';

const GB = 1024 ** 3;

/** A fresh copy of the module over a storage of our own (it reads its notes when it loads). */
async function fresh(store: Map<string, string>) {
  vi.resetModules();
  vi.stubGlobal('localStorage', {
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => void store.set(k, v),
    removeItem: (k: string) => void store.delete(k),
  });
  return import('../../src/gpu/memory');
}

describe('the GPU memory budget', () => {
  beforeEach(() => vi.unstubAllGlobals());

  it('drops a budget the user set, and halves the automatic one below what the run held, when the device runs out of memory', async () => {
    const store = new Map<string, string>();
    const m = await fresh(store);
    m.setAdapter({ vendor: 'apple', architecture: 'metal-3', description: '' });
    m.setUserBudget(8 * GB);
    expect(m.memoryBudget()).toBe(8 * GB);
    // The run allocates within the 8 GB, survives its first seconds, and runs out later.
    m.noteAllocation(7.5 * GB);
    m.allocationSurvived();
    const o = m.outOfMemory();
    expect(o).toEqual({ held: 7.5 * GB, budget: 2 * GB, dropped: 8 * GB });
    expect(m.userBudget()).toBeNull();
    // The reload: the shared-memory default, its learned ceiling (3.75 GB) above it.
    const again = await fresh(store);
    again.setAdapter({ vendor: 'apple', architecture: 'metal-3', description: '' });
    expect(again.memoryBudget()).toBe(2 * GB);
    expect(again.lastCrash()).toBe(0);
  });

  it('lowers the automatic budget itself when the run held less than it', async () => {
    const store = new Map<string, string>();
    const m = await fresh(store);
    m.noteAllocation(1 * GB);
    const o = m.outOfMemory();
    expect(o!.budget).toBe(0.5 * GB);
    expect(o!.dropped).toBeNull();
    const again = await fresh(store);
    expect(again.autoBudget()).toMatchObject({ bytes: 0.5 * GB, lowered: true, reason: 'lowered after a crash' });
  });

  it('learns nothing when nothing was held', async () => {
    const m = await fresh(new Map());
    expect(m.outOfMemory()).toBeNull();
  });
});
