// What the view can be set to: one table, read by the renderer's types, links, the scripting
// API, the generated schema and the docs. This file imports nothing, so anything may read it.

/** How the gas is drawn: a fog seen through the box, one plane, or a sum along an axis. */
export const VIEW_MODES = ['volume', 'slice', 'projection'] as const;
export type ViewMode = (typeof VIEW_MODES)[number];

/** Largest magnification of the slice view. */
export const MAX_ZOOM = 1024;
/**
 * Largest magnification of a 1D run's view, whose cells may be 262144 across: down to some 4
 * cells across the view (app.ts maxZoom), its map over what is in view (renderer.ts mapWindow).
 */
export const MAX_ZOOM_1D = 65536;
/** Volume view: the nearest and farthest the camera comes to the point it orbits, in box lengths. */
export const MIN_DIST = 0.05625;
export const MAX_DIST = 6;
/** The most a globe's camera leans, radians. */
export const MAX_TILT = 1.3;
/** Most contour lines the slice and projection views draw. */
export const MAX_CONTOURS = 40;
/** The most a planet's air is stretched in height by the view in depth. */
export const MAX_AIR_HEIGHT = 200;
/** Most field lines drawn. */
export const MAX_FIELD_LINES = 1024;

export interface ViewOption {
  /** its name in the view's state, and in `shaderous.view()` */
  key: string;
  /** its key in a link */
  link: string;
  /** 'int' is a whole number; 'mode' one of VIEW_MODES */
  type: 'number' | 'int' | 'boolean' | 'mode';
  /** a link's value is held to these (the fields and species of the run set the largest index themselves) */
  min?: number;
  max?: number;
  /** one line for the docs */
  doc: string;
}

/**
 * Every setting of the view, in the order links write them. Adding one here adds it to links,
 * to `shaderous.view()`, to the MCP tools' descriptions and to the docs; the renderer's
 * ViewState must then hold it too, or the build stops (render/renderer.ts).
 */
export const VIEW_OPTIONS = [
  { key: 'mode', link: 'mode', type: 'mode', doc: '`volume`, `slice` or `projection`. A 2D run always shows its plane, but an axisymmetric (R, z) run, whose `volume` revolves the half-plane about its axis (R = sqrt(x² + y²), the axis vertical, the box 2 R_max across). A box of four or more dimensions also takes `hypervolume`: the volume view of every axis past z at once, each point the cell where the gas peaks along w (and v and u), in gray, colored by where along w that lies, and obstacles as a gray fog as thick as the share of that line they fill' },
  { key: 'field', link: 'field', type: 'int', min: 0, doc: 'Which field is drawn: an index into `describe().fields`' },
  { key: 'species', link: 'species', type: 'int', min: 0, doc: 'Which species, for the mass-fraction field' },
  { key: 'log', link: 'log', type: 'boolean', doc: 'Logarithmic color scale' },
  { key: 'lo', link: 'lo', type: 'number', doc: 'Lower end of the color range; setting either end turns the automatic range off' },
  { key: 'hi', link: 'hi', type: 'number', doc: 'Upper end of the color range' },
  { key: 'sliceAxis', link: 'axis', type: 'int', min: 0, max: 2, doc: 'Slice and projection axis (0 x, 1 y, 2 z)' },
  { key: 'slicePos', link: 'slice', type: 'number', min: 0, max: 0.999, doc: 'Slice position along its axis (0 to 1)' },
  { key: 'minRho', link: 'rhocut', type: 'number', min: 0, max: 1, doc: 'Volume view: least density drawn, as a fraction of the way from the smallest to the largest on a log scale' },
  { key: 'opacity', link: 'opacity', type: 'number', min: 1, max: 300, doc: 'Volume view: opacity of the fog' },
  { key: 'yaw', link: 'yaw', type: 'number', doc: 'Volume view: camera angle about the vertical, in radians' },
  { key: 'pitch', link: 'pitch', type: 'number', min: -1.5, max: 1.5, doc: 'Volume view: camera angle above the horizontal, in radians' },
  { key: 'dist', link: 'dist', type: 'number', min: MIN_DIST, max: MAX_DIST, doc: 'Volume view: camera distance, in box lengths' },
  { key: 'tx', link: 'tx', type: 'number', min: 0, max: 1, doc: 'Volume view: the point the camera orbits, in fractions of the box (0.5: the center)' },
  { key: 'ty', link: 'ty', type: 'number', min: 0, max: 1, doc: 'The same, in y' },
  { key: 'tz', link: 'tz', type: 'number', min: 0, max: 1, doc: 'The same, in z' },
  { key: 'zoom', link: 'zoom', type: 'number', min: 1, max: MAX_ZOOM_1D, doc: `Slice view: magnification (1 fits the box), up to ${MAX_ZOOM} (in 1D, up to cells / 4, at most ${MAX_ZOOM_1D})` },
  { key: 'cx', link: 'cx', type: 'number', min: 0, max: 1, doc: 'Slice view: the point at the center of the view, in fractions of the box' },
  { key: 'cy', link: 'cy', type: 'number', min: 0, max: 1, doc: 'The same, along the other axis of the slice' },
  { key: 'showBlocks', link: 'blocks', type: 'boolean', doc: 'Outline the blocks of an adaptive mesh; those of a metric evolved with the gas in another color, and the gas’s where they are others' },
  { key: 'showCells', link: 'cells', type: 'boolean', doc: 'Slice view, and a planet’s globe and map: draw the boundaries of the grid’s cells, each at its own size on an adaptive mesh. They show where cells are more than about 6 pixels wide: zoom in' },
  { key: 'level', link: 'level', type: 'number', min: 0, max: 1100, doc: 'A planet’s air in many layers: the pressure the view is cut at, in hPa (850 by default, some 1.5 km up; 250 is the height of the jet streams), or with `atHeight` its height in km' },
  { key: 'atHeight', link: 'levelkm', type: 'boolean', doc: 'A planet’s air in many layers: `level` is a height above sea level in km' },
  { key: 'airVolume', link: 'airvol', type: 'boolean', doc: 'With `mode` `volume`, a planet’s air in many layers: see the air in depth over the globe, as fog (`opacity`) or as surfaces of equal value (`contours`), and not cut at `level`. A field of either sign is as opaque as it is far from zero' },
  { key: 'airHeight', link: 'airx', type: 'number', min: 1, max: MAX_AIR_HEIGHT, doc: 'With `airVolume`: how many times taller than it is the air is drawn (40 by default; at 1 the Earth’s air is a skin of 1/200 of its radius)' },
  { key: 'arrows', link: 'arrows', type: 'boolean', doc: 'A planet’s globe and map: arrows of the wind, longer for a faster one (as the root of the speed). Zooming in shows more of them' },
  { key: 'relief', link: 'relief', type: 'boolean', doc: 'A planet’s globe and map: shade the heights as on a relief map, much steeper than they are: the ground where it is uneven, with its coasts, else the surface of a layer of fluid. Air over level ground has none' },
  { key: 'night', link: 'night', type: 'boolean', doc: 'A planet: darken its night side. The star is the one that heats the air, or without one a sun that stands over the equator and goes around as the planet turns' },
  { key: 'fromSpace', link: 'space', type: 'boolean', doc: 'With `mode` `volume`, a planet with the Earth’s land or with water in its air: see it as it looks from space, its land and sea in their own colors, with clouds where the air is damp and the rain over them, and not the field’s colors' },
  { key: 'tilt', link: 'tilt', type: 'number', min: 0, max: MAX_TILT, doc: 'A planet’s globe: lean the camera over the place in the middle of the view, toward the horizon, by this angle in radians (0, the default, looks straight down)' },
  { key: 'showParticles', link: 'parts', type: 'boolean', doc: 'Draw the light particles over the gas' },
  { key: 'contours', link: 'contours', type: 'boolean', doc: 'Contour lines (isosurfaces in the volume view)' },
  { key: 'nContours', link: 'ncont', type: 'int', min: 1, max: MAX_CONTOURS, doc: 'How many contours' },
  { key: 'fog', link: 'fog', type: 'boolean', doc: 'Volume view: with contours on, draw the gas as fog too (off, the default, leaves the isosurfaces alone; without contours the fog is always drawn)' },
  { key: 'surfaceOpacity', link: 'isoa', type: 'number', min: 0.01, max: 1, doc: 'Volume view: how opaque the isosurfaces are' },
  { key: 'exact', link: 'exact', type: 'boolean', doc: 'Volume view: isosurfaces of the field’s log interpolated between cell centers (off, the default: of the value smoothed by a cubic B-spline, which places a surface within the cells it crosses and takes away their terraces)' },
  { key: 'light', link: 'light', type: 'boolean', doc: 'A white background instead of the dark one' },
  { key: 'box', link: 'box', type: 'boolean', doc: 'Volume view: outline the box (on by default)' },
  { key: 'fieldLines', link: 'flines', type: 'boolean', doc: 'A run with a magnetic field: draw field lines (on by default with a field). In 2D they are contours of the flux function' },
  { key: 'fieldLineCount', link: 'nflines', type: 'int', min: 1, max: MAX_FIELD_LINES, doc: 'How many field lines' },
  { key: 'fieldLineFloor', link: 'flfloor', type: 'number', min: 0.00001, max: 0.5, doc: 'Field lines end where |B| falls below this fraction of the largest |B|, and start only where it is above twice that (default 0.01): lower it to follow a weak field farther out, such as to the surface of a star' },
  { key: 'mirrorImages', link: 'mirror', type: 'boolean', doc: 'Show the whole configuration (on by default): an octant (or 2D quadrant) of a mirror-symmetric run with its mirror images; an axisymmetric (R, z) run’s slice across its axis, R from -R_max to R_max (v_R, v_φ, B_R, B_φ and the vorticity change sign on the far side, as the components in the plane)' },
  { key: 'turnWithFrame', link: 'turn', type: 'boolean', doc: 'Volume view of a run in a rotating frame: turn the box at the frame’s rate, so the picture is the one a camera at rest sees (a rotor turning, its wake left behind). A planet’s globe turns with its day' },
  { key: 'lensed', link: 'lens', type: 'boolean', doc: 'Volume view of a run in general relativity (gas on a black hole’s Kerr metric; a stored metric or one that evolves, as stars’ and black holes’ in orbit, on a cubic box): the picture’s rays are the paths light takes, so a hole shows its shadow and the far side of a disk is seen over it. The picture is approximate, and a chip over it and on screenshots and movies says so: an evolving metric is read from a copy of at most 128 cells across the box, and continued outside it as one mass’s. The gas is drawn as fog, with its isosurfaces where `contours` is on; field lines, particles and the outline of the horizon are not drawn (the blocks of an adaptive mesh are outlined along the bent rays). Each frame is one moment of the run, as if it stood still while the light crossed it' },
  { key: 'sky', link: 'sky', type: 'int', min: 0, max: 2, doc: 'With `lensed`: what a ray that leaves the box shows. 0 the background, 1 (the default) a grid of latitude and longitude lines 15° apart with each quadrant of each hemisphere in its own tint, 2 stars' },
] as const satisfies readonly ViewOption[];

/** What `shaderous.view()` takes besides: settings that are not part of the view's own state. */
export const VIEW_EXTRAS = [
  { key: 'colormap', link: 'cmap', doc: 'A name from `describe().colormaps`' },
  { key: 'invert', link: 'cinv', doc: 'Run the colormap backwards (true or false)' },
  { key: 'tf', link: 'tf', doc: 'Volume view: the opacity curve, as `x:a` points separated by commas (2 to 16 of them; x a fraction of the color range, a the opacity, each 0 to 1), as in a link. The default is `0:0,0.25:0.02,0.6:0.25,1:0.9`' },
  { key: 'autoRange', link: '', doc: 'Fit the color range to the data' },
] as const;

/** The view's state as the table gives it: the renderer's ViewState must be exactly this. */
export type ViewFromOptions = {
  [O in (typeof VIEW_OPTIONS)[number] as O['key']]: O['type'] extends 'boolean' ? boolean : O['type'] extends 'mode' ? ViewMode : number;
};
