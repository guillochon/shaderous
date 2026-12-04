// "Follow a live run…": an entry above the presets, in the page's preset menu and the Setup
// dialog alike. A press opens a box for the relay's address of a run (what `?follow=` takes,
// src/stream/follow.ts); while a run is followed it offers to stop.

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
}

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
  el.innerHTML = `<button type="button" class="live-open"></button>
    <form class="live-form" hidden>
      <input type="url" name="live-url" placeholder="https://host/runs/NAME?key=…" aria-label="Address of the live run" spellcheck="false" autocomplete="off" required />
      <button type="submit">Follow</button>
    </form>
    <div class="live-msg" hidden></div>`;
  const open = el.querySelector<HTMLButtonElement>('.live-open')!;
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
