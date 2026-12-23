// The files and code a page fetches after it has started: their names change with every build, so
// a page still open when a new version is deployed no longer finds its own.

/** Say what did not load, and why it may be gone for good. */
export function notLoaded(what: string, why: unknown): Error {
  return new Error(
    `${what} could not be loaded (${(why as Error)?.message ?? why}). If Shaderous was updated since this page was opened, this build's files are gone: only a reload fetches the new ones, and a reload starts the run again.`,
  );
}

/** A file's bytes: from the page's assets in a browser, from disk under Node. */
export async function loadAsset(url: URL, what: string): Promise<Uint8Array<ArrayBuffer>> {
  if (url.protocol === 'file:') {
    // Under Node (the unit tests): the module's name in a variable keeps the bundler and the
    // type checker from looking for it in a browser build.
    const fsName = 'node:fs/promises';
    const { readFile } = (await import(/* @vite-ignore */ fsName)) as { readFile: (u: URL) => Promise<Uint8Array> };
    return new Uint8Array(await readFile(url));
  }
  try {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return new Uint8Array(await r.arrayBuffer());
  } catch (e) {
    throw notLoaded(what, e);
  }
}
