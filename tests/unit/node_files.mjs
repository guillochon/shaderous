// Node's files for the unit tests that need them, in JavaScript: the project's TypeScript is
// checked without Node's types (tsconfig.json), which the Pages build enforces.
import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';

/** A new empty folder under the system's temporary one. */
export const tempDir = (prefix) => mkdtempSync(path.join(os.tmpdir(), prefix));
export const join = (...parts) => path.join(...parts);
export const readBytes = (file) => new Uint8Array(readFileSync(file));
export const exists = (file) => existsSync(file);
export const list = (dir) => readdirSync(dir);
export const remove = (dir) => rmSync(dir, { recursive: true, force: true });
/** Bytes as base64. */
export const base64 = (bytes) => Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('base64');
