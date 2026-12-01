// The stepping loop's batch clock (src/gpu/timing.ts): not on Metal, where its empty timestamp
// passes lost Chrome's device for every run the page played.
import { afterEach, describe, expect, it, vi } from 'vitest';
import { batchClock, initTiming, onMetal } from '../../src/gpu/timing';

/** A device with timestamp queries, enough for the timers to be made. */
function device(): GPUDevice {
  return {
    features: new Set(['timestamp-query']),
    createQuerySet: () => ({}),
    createBuffer: () => ({}),
  } as unknown as GPUDevice;
}

const MAC = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36';
const WINDOWS = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36';

describe('the batch clock', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('is off on a Mac, whatever its GPU', () => {
    vi.stubGlobal('navigator', { userAgent: MAC });
    expect(onMetal()).toBe(true);
    initTiming(device());
    expect(batchClock.available()).toBe(false);
    expect(batchClock.begin({} as GPUCommandEncoder)).toBe(-1);
  });

  it('is on elsewhere, given timestamp queries', () => {
    vi.stubGlobal('navigator', { userAgent: WINDOWS });
    vi.stubGlobal('GPUBufferUsage', { QUERY_RESOLVE: 0x200, COPY_SRC: 0x4, COPY_DST: 0x8, MAP_READ: 0x1 });
    expect(onMetal()).toBe(false);
    initTiming(device());
    expect(batchClock.available()).toBe(true);
  });
});
