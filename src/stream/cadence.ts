// How often a page following a live run asks for a frame, apart from stream/follow.ts so the
// page's menus (ui/follow_live.ts) can say it without loading the follower.

/** What a page asks for unless told otherwise: 5 frames a second. */
export const DEFAULT_EVERY_MS = 200;

/** The fastest the relay serves a viewer (tools/stream/relay.mjs MIN_EVERY_MS): 30 a second. */
export const MIN_EVERY_MS = 33;
