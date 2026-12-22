// The setup dialog's search of its settings: every option of the table, every field of every
// part and refinement zone, matched by name (and, for less, by where it sits and by its tip) as
// the preset search matches setups (ui/setup_search.ts). Nothing here touches the page: the
// dialog renders each hit with the same form code its pages use.
import { factsOf, flatten, formOf, hiddenOption, OPTIONS, otherForm, PART_OPTIONS, partFields, ZONE_FIELDS, type Option, type Page } from '../../setup/options';
import { partIds } from '../../setup/parts/bodies';
import { getPath, type SetupSpec, type ZoneSpec } from '../../setup/spec';
import { matchParts } from '../setup_search';

export interface SettingHit {
  /** the whole path of the field shown in the document ('physics.cooling', 'parts.2.mass') */
  path: string;
  /** what goes before the option's path to make it whole: '', 'parts.2.', 'mesh.zones.0.' */
  prefix: string;
  /** the option to render, its path relative to the prefix (groups' fields flattened) */
  option: Option;
  /** every option of the same root, flat: a `show` condition may rest on one of their defaults */
  siblings: Option[];
  /** where it sits: the page, then the part or zone, then the groups above it */
  crumbs: string[];
  page: Page;
  /** the part or zone it belongs to, if any */
  part?: number;
  zone?: number;
  /** the letters of the label the query matched */
  hits: number[];
  score: number;
  /**
   * The field matched lies in a group that is switched off: the group is shown in its place
   * (`option` is the group), and this names the field that matched.
   */
  inside?: string;
}

/** Scores of matches in where a field sits and in its tip, against one in its name. */
const CRUMB_PENALTY = 10;
const TIP_PENALTY = 24;
/** The most hits shown: past this the query is too loose to be read through. */
export const MAX_HITS = 80;

interface Root {
  prefix: string;
  options: Option[];
  crumbs: string[];
  part?: number;
  zone?: number;
}

/** A zone's name, or a description of its shape where it has none. */
export const zoneName = (z: ZoneSpec, i: number) =>
  z.name || (z.shape === 'cone' ? `cone from ${z.from?.at ?? '?'} to ${z.to?.at ?? '?'}` : z.shape === 'sphere' ? `${z.rIn ? 'shell' : 'sphere'} about ${z.at ?? '?'}` : '') || `zone ${i + 1}`;

/** The places options live in a document: the general table, each part's fields, each zone's. */
function roots(spec: SetupSpec, pageLabel: (p: Page) => string): Root[] {
  const parts = spec.parts ?? [];
  const ids = partIds(parts);
  return [
    { prefix: '', options: OPTIONS, crumbs: [] },
    ...parts.map((p, i) => ({ prefix: `parts.${i}.`, options: partFields(p), crumbs: [pageLabel('parts'), `${PART_OPTIONS[p.kind].label} ${ids[i]}`], part: i })),
    ...(spec.mesh?.zones ?? []).map((z, i) => ({ prefix: `mesh.zones.${i}.`, options: ZONE_FIELDS, crumbs: [pageLabel('mesh'), `Zone: ${zoneName(z, i)}`], zone: i })),
  ];
}

/**
 * The settings that match a query, closest first. A field inside a switched-off group is shown
 * as that group (its checkbox turns it on); a field of a group's other shape is left out, as
 * the page leaves it out.
 */
export function searchSettings(spec: SetupSpec, query: string, pageLabel: (p: Page) => string = (p) => p): SettingHit[] {
  if (!query.trim()) return [];
  const out = new Map<string, SettingHit>();
  const facts = factsOf(spec);
  for (const root of roots(spec, pageLabel)) {
    const siblings = flatten(root.options);
    // ancestors: the groups above an option, outermost first, with their whole relative paths
    const visit = (options: Option[], base: string, above: Option[]) => {
      for (const o of options) {
        const rel = base + o.path;
        // (A setting that its page leaves out of this setup is not found either.)
        if (hiddenOption(o, root.prefix + rel, facts)) continue;
        const flat = { ...o, path: rel };
        const crumbs = [...(root.crumbs.length ? root.crumbs : [pageLabel(o.page)]), ...above.map((a) => a.label)];
        const m = matchParts(query, [o.label, crumbs.join(' '), o.tip], [0, CRUMB_PENALTY, TIP_PENALTY], [false, true, true]);
        if (m) {
          // The outermost group above it that the document does not have: shown in its place.
          let shown: Option = flat;
          let inside: string | undefined;
          let at = '';
          let skip = false;
          for (let k = 0; k < above.length; k++) {
            const g = above[k];
            const gPath = root.prefix + g.path;
            const value = getPath(spec, gPath);
            const c = g.control;
            if (c.type !== 'group') continue;
            if (c.optional && (value === undefined || value === null)) {
              shown = g;
              inside = o.label;
              at = gPath;
              break;
            }
            // A field of another shape of the group than the one it has.
            const next = k + 1 < above.length ? above[k + 1].path : rel;
            if (c.forms && otherForm(c.forms, formOf(c.forms, value), next.slice(g.path.length + 1))) {
              skip = true;
              break;
            }
          }
          if (!skip) {
            const path = at || root.prefix + rel;
            const score = m.score;
            const prev = out.get(path);
            if (!prev || prev.score < score) {
              out.set(path, {
                path,
                prefix: root.prefix,
                option: shown,
                siblings,
                crumbs: inside ? crumbs.slice(0, crumbs.length - (above.length - above.indexOf(shown))) : crumbs,
                page: o.page,
                ...(root.part !== undefined ? { part: root.part } : {}),
                ...(root.zone !== undefined ? { zone: root.zone } : {}),
                hits: inside ? [] : m.hits[0],
                score,
                ...(inside ? { inside } : {}),
              });
            }
          }
        }
        if (o.control.type === 'group') visit(o.control.fields, `${rel}.`, [...above, flat]);
      }
    };
    visit(root.options, '', []);
  }
  return [...out.values()].sort((a, b) => b.score - a.score).slice(0, MAX_HITS);
}
