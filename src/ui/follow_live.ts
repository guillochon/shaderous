// "Follow a live run…": an entry above the presets, in the page's preset menu and the Setup
// dialog alike. A press opens a box for the relay's address of a run (what `?follow=` takes,
// src/stream/follow.ts); while a run is followed it offers to stop.

import { DEFAULT_EVERY_MS } from '../stream/cadence';

/** What the entry asks of the page. */
export interface LiveHost {
  /** The name of the run followed now, or null. */
  following(): string | null;
  /** Follow the run at a relay URL (http(s)://host/runs/NAME?key=...); rejects with what went wrong. */
  follow(url: string): Promise<void>;
  /** Stop following; the mesh stays as the last frame left it. */
  stop(): void;
  /** Show what went wrong once the menu has closed. */
  report(e: unknown): void;
  /** How often to ask for a frame (ms), and a new choice of it (taken at once by a run followed). */
  every(): number;
  setEvery(ms: number): void;
}

/** The choices of how often to ask for a frame: 30 a second to one a minute. */
export const EVERY_CHOICES: { ms: number; label: string }[] = [
  { ms: 33, label: '30 fps' },
  { ms: 50, label: '20 fps' },
  { ms: 100, label: '10 fps' },
  { ms: 200, label: '5 fps' },
  { ms: 500, label: '2 fps' },
  { ms: 1000, label: '1 s' },
  { ms: 2000, label: '2 s' },
  { ms: 5000, label: '5 s' },
  { ms: 10_000, label: '10 s' },
  { ms: 30_000, label: '30 s' },
  { ms: 60_000, label: '60 s' },
];
export { DEFAULT_EVERY_MS };

/** A choice kept from before (localStorage) as one on offer, else the default. */
export const everyChoice = (ms: unknown) => (EVERY_CHOICES.some((c) => c.ms === ms) ? (ms as number) : DEFAULT_EVERY_MS);

/** How long the menu waits for the first frame before it closes and leaves the page waiting. */
const WAIT_MS = 4000;

const RUN_URL = /^https?:\/\/[^/\s]+\/(?:.*\/)?runs\/[\w.-]+\/?(?:\?.*)?$/;

/** Whether a text reads as a relay's address of a run. */
export const isRunUrl = (s: string) => RUN_URL.test(s.trim());

/**
 * The entry: a row that reads "Follow a live run…" (or "Stop following NAME"), and the address
 * box it opens. `done` runs when it has acted (the menu around it closes). Call `refresh` each
 * time the menu opens (before it shows), so the row says what is so now.
 */
export function liveEntry(host: LiveHost, done: () => void, cls = 'live-entry') {
  const el = document.createElement('div');
  el.className = cls;
  el.innerHTML = `<div class="live-row"><button type="button" class="live-open"></button>
    <select class="live-every" name="live-every" aria-label="How often to show a frame" title="How often the page asks the run for a frame: up to 30 a second, or as few as one a minute. Faster costs the job's upload and the relay's bandwidth; what arrives is also bounded by how fast frames can be sent">${EVERY_CHOICES.map((c) => `<option value="${c.ms}">${c.label}</option>`).join('')}</select></div>
    <form class="live-form" hidden>
      <input type="url" name="live-url" placeholder="https://host/runs/NAME?key=…" aria-label="Address of the live run" spellcheck="false" autocomplete="off" required />
      <button type="submit">Follow</button>
    </form>
    <div class="live-msg" hidden></div>`;
  const open = el.querySelector<HTMLButtonElement>('.live-open')!;
  const every = el.querySelector<HTMLSelectElement>('.live-every')!;
  every.addEventListener('change', () => host.setEvery(Number(every.value)));
  const form = el.querySelector<HTMLFormElement>('.live-form')!;
  const input = form.querySelector('input')!;
  const msg = el.querySelector<HTMLDivElement>('.live-msg')!;
  const say = (text: string) => {
    msg.textContent = text;
    msg.hidden = !text;
  };

  const refresh = () => {
    const run = host.following();
    open.innerHTML = run ? `<span class="live-dot on"></span>Stop following <b></b>` : `<span class="live-dot"></span>Follow a live run…`;
    if (run) open.querySelector('b')!.textContent = run;
    every.value = String(host.every());
    open.title = run
      ? 'Stop following the live run: the page keeps its last frame, and you can run or edit from there'
      : 'Watch a run streamed live through a relay (a job started with --stream): paste the address of the run';
    form.hidden = true;
    say('');
  };
  open.addEventListener('click', () => {
    if (host.following()) {
      host.stop();
      refresh();
      done();
      return;
    }
    form.hidden = !form.hidden;
    say('');
    if (!form.hidden) input.focus();
  });
  form.addEventListener('submit', (e) => {
    e.preventDefault();
    const url = input.value.trim();
    if (!isRunUrl(url)) return say('An address of a run reads https://host/runs/NAME, with ?key=… if the relay asks for one');
    say('Connecting…');
    // The menu stays open until the first frame is shown, or says here what went wrong. A run
    // not started yet is waited for: the menu then closes and the entry offers to stop.
    let settled = false;
    let closed = false;
    host.follow(url).then(
      () => {
        settled = true;
        refresh();
        if (!closed) done();
      },
      (err: unknown) => {
        settled = true;
        if (closed) host.report(err);
        else say(err instanceof Error ? err.message : String(err));
      },
    );
    setTimeout(() => {
      if (settled) return;
      closed = true;
      done();
    }, WAIT_MS);
  });
  // Keys typed here are the box's, not the page's or the menu's.
  el.addEventListener('keydown', (e) => {
    e.stopPropagation();
    if (e.key === 'Escape' && !form.hidden) {
      form.hidden = true;
      open.focus();
      e.preventDefault();
    }
  });
  // Not refreshed here: the page builds its menu before it can say what it follows.
  return { el, refresh };
}
