# Teaching with Shaderous

Shaderous runs at a web address on whatever GPU the student has. There is nothing to install,
no account, and no cluster time to request. A setup can be handed to a class as a link. These
properties make it practical for teaching, from a ten-minute demonstration in a general
education course to a graduate project on numerical methods.

This guide suggests uses at four levels. The activities are starting points: each comes with
a link that opens the setup it describes, and the questions can be shortened or extended to
fit the time available.

- [Before class: practicalities](#before-class-practicalities)
- [Primary and secondary school](#primary-and-secondary-school)
- [Undergraduates, non-majors](#undergraduates-non-majors)
- [Undergraduates, physics and astronomy majors](#undergraduates-physics-and-astronomy-majors)
- [Graduate students](#graduate-students)
- [Further reading for students](#further-reading-for-students)

---

## Before class: practicalities

**Hardware and browsers.** Shaderous needs a browser with WebGPU: current Chrome or Edge on
Windows, macOS and ChromeOS, recent Firefox, and Safari on recent macOS and iOS. Integrated
laptop GPUs run every 2D problem and 3D problems at $`64^3`$ to $`128^3`$ comfortably. Discrete GPUs
reach $`256^3`$ and deep adaptive meshes. Phones work for 2D problems and small 3D ones, and the
right-hand panel can be hidden on a small screen. Before class, open the
[validation page](https://guillochon.github.io/shaderous/validate.html) on a lab machine. If
the tests pass, that machine is ready.

**Links are the handout.** The address bar always reflects the current setup: preset, grid,
refinement, physics options and view. Set up what you want students to see, then copy the
address or use **Share**. A link opens paused or running, depending on the **Autoplay**
checkbox. With **Autoload** off, a change of problem, grid or initial conditions waits until
you press Run (which loads and plays) or **Load** (which loads paused), so a large setup is
loaded once instead of at every change. A bare visit opens Kelvin-Helmholtz in 2D on an
adaptive mesh of three levels of refinement, $`512^2`$ at its finest. Examples used below:

| What | Link |
|---|---|
| Kelvin-Helmholtz, 2D | [`?problem=kelvin-helmholtz`](https://guillochon.github.io/shaderous/?problem=kelvin-helmholtz) |
| Sod shock tube | [`?problem=sod-x&dim=2&n=256`](https://guillochon.github.io/shaderous/?problem=sod-x&dim=2&n=256) |
| Shock hitting a helium bubble, 2D | [`?problem=shock-bubble&dim=2&n=512`](https://guillochon.github.io/shaderous/?problem=shock-bubble&dim=2&n=512) |
| Sedov-Taylor blast, 3D | [`?problem=sedov&dim=3&n=128`](https://guillochon.github.io/shaderous/?problem=sedov&dim=3&n=128) |
| Tidal disruption, 3D with refinement | [`?problem=tidal-disruption-full`](https://guillochon.github.io/shaderous/?problem=tidal-disruption-full) |

**Interacting.** Brushes add mass, velocity or heat, and in a magnetized run strengthen,
weaken or drag the field lines; the obstacle tool draws walls; the star
tool drops a polytropic star into a 3D box; the sink tool places point masses, and while one is
dragged out it draws the orbit the mass would take in the gas as it is. The query tool
shows the full state of the cell under the pointer, and of a source, sink or point mass there; a
click pins the readout to that one, or to a massless tracer let go at the spot. The view can switch between a 3D volume
rendering and a slice, and between dozens of fields (density, temperature, Mach number,
vorticity, entropy, potential, Jeans length, refinement level and more).

**Getting data out.** **Export state** writes an HDF5 file in the Athena++ layout, which
[yt](https://yt-project.org/) opens with `yt.load("file.athdf")`. Students who know Python can
then make their own plots and profiles. **Save checkpoints** writes a file at regular
intervals, which is useful for a time series.

**What it is not.** Shaderous is a teaching and exploration tool with a validated scheme. It is
not a production code: it runs on one GPU in single precision, and its radiation transport is
gray, with one opacity for all frequencies. Say so when students compare its results to the literature. For
advanced students, the reasons for its limits make good material in their own right.

---

## Primary and secondary school

*Ages about 6 to 18, in science lessons on air and water, weather, forces, energy, the Sun
and stars, or space.*

**Goals.** Spark curiosity, and practice the habit of predicting before looking. Younger
students should see that air and water flow and swirl, that hot things rise and spread out,
that stars are giant balls of hot gas, and that scientists use computers to try out things that
are too big, too far away or too dangerous to do for real. Older students can tie what they see
to ideas from their physics and chemistry courses: density and buoyancy, pressure, gravity,
energy, and the speed of sound. They can also start to ask how far a simulation can be trusted.

**Format.** For younger students, the teacher demonstrates on a projector or large screen, 5 to
10 minutes at a time, and the class watches together. Where children do touch the page, keep it
to one action at a time: a volunteer comes up to press play, or to make one stroke with a brush,
while the class watches. Older students can watch the same demonstrations, then work in pairs
on lab computers or laptops for a lesson. They can change settings, switch views, and use the
query tool to read numbers off the screen. The panel holds what concerns choosing and watching
a run: the preset menus with each preset's few main numbers, run and time control, the view
and the diagnostics. Every other setting (the grid, the equation of state, gravity, the
boundaries, the solver, the objects in the box) is behind the panel's **Setup…** button, in a
dialog that greys out what cannot be combined and says why. Older students can build a run of
their own there, from point masses, stars, disks and gas regions, save it as a file and hand
it in with a report ([setups.md](setups.md)).

**Tips for teachers.**
- Prepare each link in advance and open it paused, so nothing happens until the class is ready.
  Hide the right-hand panel so the picture fills the screen.
- Explain the colors once: bright means a lot of gas, dark means very little. With younger
  classes, keep to the default view. Older students can switch to temperature or speed and
  compare.
- Use a **predict, watch, explain** routine. Pause, ask "what do you think will happen?", take a
  show of hands, then press play.
- Pause often. Students notice more in a still picture than in a moving one.
- Pair each demonstration with a hands-on version students can see or do themselves (below).
  The simulation is most convincing when it looks like something they have watched happen.
- The sizes and speeds are not to scale, and the colors are chosen by the program. If a student
  asks "is that what it really looks like?", praise the question and discuss it. With older
  students it leads to a good conversation about what a model is.

Each demonstration below starts with what works for the whole range, followed by ideas for
**older students**.

### Demo 1: Swirls in the wind (Kelvin-Helmholtz)

Open [Kelvin-Helmholtz](https://guillochon.github.io/shaderous/?problem=kelvin-helmholtz).
Two streams of air slide past each other in opposite directions, and the line between them
curls up into waves and swirls.

- Ask: where have you seen swirls like these? (Clouds on a windy day, waves on the sea, milk
  stirred into tea, pictures of the planet Jupiter.)
- Let a volunteer stir a quiet patch with the velocity brush, then watch the swirl spread.
- *Try it:* drip a little milk or food coloring into a glass of water and watch it curl.
- **Older students:** switch the view to vorticity to show where the gas spins. Ask why wind
  blowing over the sea makes waves, and why the waves grow instead of fading.

### Demo 2: Heavy on top (Rayleigh-Taylor)

Open [Rayleigh-Taylor](https://guillochon.github.io/shaderous/?problem=rayleigh-taylor).
Heavy gas sits on top of light gas. Before pressing play, ask the class what they think will
happen. Fingers of heavy gas sink and mushroom-shaped plumes of light gas rise.

- Compare with a lava lamp, or with the mushroom cloud above a big fire or volcano.
- *Try it:* pour a little water carefully onto oil in a clear cup, and talk about which one ends
  up on top and why.
- **Older students:** connect it to density and buoyancy. Why does the less dense gas rise? Why
  does it rise in plumes rather than all at once? Link it to hot air balloons and convection in
  a pan of water or in the Sun.

### Demo 3: An explosion (Sedov blast)

Open the [3D blast](https://guillochon.github.io/shaderous/?problem=sedov&dim=3&n=64). A burst
of heat in the middle pushes out a round shell of gas in every direction.

- Ask: what shape will it make? Many students guess it will be lumpy or a star shape. It stays
  round because it pushes equally every way.
- Connect it to fireworks, and to a star that explodes at the end of its life (a supernova).
  The leftover clouds from real supernovae are some of the most beautiful pictures in astronomy.
- With a volunteer, use the heat brush in a second spot and watch the two shells meet.
- **Older students:** switch to the slice view. The shell is thin and dense, and the inside is
  hot and nearly empty. Pause at several times and measure the radius on the screen. Does the
  blast slow down as it grows? Tell the story of G. I. Taylor estimating the energy of the first
  atomic bomb from photographs of its fireball.

### Demo 4: How a star holds itself together (polytrope)

Open the [star](https://guillochon.github.io/shaderous/?problem=polytrope&dim=3&n=64). It sits
still because two things are balanced: gravity pulls all the gas inward, and the hot gas pushes
outward.

- Show balance with a body example: two students press their palms together with equal force.
  Neither moves. If one pushes harder, they both move.
- Use the heat brush on the middle of the star. Ask first: will it get bigger, smaller, or
  wobble? Then watch.
- Remind them that the Sun is a star like this, and much, much bigger than the Earth.
- **Older students:** use the query tool to read the density and temperature at the center and
  near the edge. Where is the star hottest, and why? Ask what happens when a star runs out of
  fuel and its pressure drops, and connect it to white dwarfs, neutron stars and black holes.

### Demo 5: A star gets too close to a black hole (tidal disruption)

Open the [tidal disruption](https://guillochon.github.io/shaderous/?problem=tidal-disruption-full).
A star swings close to a black hole and gets stretched out into a long stream, like spaghetti.

- Ask before playing: will the black hole swallow the whole star? (No. Some of the gas falls in
  and some is flung away.)
- Explain stretching with a simple picture: the side of the star nearer the black hole is pulled
  harder than the far side, so the star is pulled longer and longer.
- This demo is often the favorite. It works well as the last one.
- **Older students:** relate the stretching to the Moon's pull on the Earth's oceans, which makes
  the tides. Compare the variants: a star that only grazes the black hole loses its outer layers
  and survives (Partial), while one that passes deeper is torn apart (Full).

### Demo 6: Make your own (empty box)

Open the [empty box](https://guillochon.github.io/shaderous/?problem=empty&dim=2&n=256). There
is nothing in it until someone adds something. Let a few volunteers take turns, each with one
tool: one adds gas with the mass brush, the next pushes it with the velocity brush, the next
heats a spot, the next draws a wall with the obstacle tool for the gas to hit. The class
predicts what each addition will do before the volunteer presses play.

**Older students** can work in pairs to set up a situation of their own and present it to the
class: what they built, what they predicted, and what happened.

### Demo 7 (older students): A shock wave (Sod shock tube and shock bubble)

Open the [shock tube](https://guillochon.github.io/shaderous/?problem=sod-x&dim=2&n=256). High
pressure gas on one side is suddenly released into low pressure gas, as when a balloon pops.

- Identify the shock wave moving into the low pressure gas. Use the query tool to compare the
  density, pressure and temperature on either side of it.
- Discuss sonic booms and thunder: a shock is a disturbance that moves faster than sound.
- Then open the [shock hitting a bubble](https://guillochon.github.io/shaderous/?problem=shock-bubble&dim=2&n=512).
  A shock hits a bubble of light helium. Predict what happens to the bubble before playing.

### Follow-up ideas

- **Draw what you saw.** Students draw one of the demos before and after, with a sentence or
  label saying what changed.
- **Match the pictures.** Print screenshots of each demo next to photographs of clouds, a lava
  lamp, fireworks and a supernova remnant, and have the class match them up.
- **"I predicted, I saw."** A two-column chart on the board for each demo, filled in together.
- **Older students: a lab report.** Pick one demo, change one setting, and write up the question,
  the prediction, what happened, and one way the simulation differs from the real thing.

---

## Undergraduates, non-majors

*Introductory astronomy, physics for poets, general-education science.*

**Goals.** Build intuition for how gas behaves in space. Pressure pushes, gravity pulls, and
the balance between them makes stars. Shocks are where information arrives faster than sound.
Instabilities turn smooth flows into turbulence. Students should come away knowing that much of
what astronomers know about such events comes from simulations, and that simulations are
experiments with rules.

**Format.** Short instructor demonstrations projected in lecture (5 to 15 minutes), or a
single lab period where pairs of students work through one activity on laptops. No equations
are needed. Use the default views and the brushes.

### Activity 1: Why do clouds look the way they do? (Kelvin-Helmholtz)

Open [Kelvin-Helmholtz](https://guillochon.github.io/shaderous/?problem=kelvin-helmholtz). Two
layers of gas slide past each other, and waves along the boundary curl into billows.

- Ask students where they have seen this: clouds on a windy day, ocean waves, Jupiter's bands.
- Pause, use the velocity brush to stir a calm region, and resume. Does a disturbance grow or
  fade?
- Switch the view to vorticity. What does the color show? (The spinning of the gas.)

*Takeaway:* the same physics shapes weather on Earth and gas in galaxies.

### Activity 2: Heavy fluid on top (Rayleigh-Taylor)

Open [Rayleigh-Taylor](https://guillochon.github.io/shaderous/?problem=rayleigh-taylor). Dense
gas sits on top of light gas in a gravitational field. Fingers of heavy gas sink and plumes of
light gas rise.

- Connect it to the Crab Nebula's filaments and to mixing in supernova explosions.
- Ask: what would happen if gravity pointed the other way?

### Activity 3: An explosion (Sedov-Taylor blast)

Open the [3D Sedov blast](https://guillochon.github.io/shaderous/?problem=sedov&dim=3&n=128).
A sudden release of energy drives a spherical shock outward.

- Use the slice view to show that the shell is thin and dense and the inside is hot and thin.
- Tell the story of G. I. Taylor estimating the yield of the first atomic bomb from photographs
  of its fireball, using only how its radius grew with time.
- Connect it to supernova remnants.

### Activity 4: How a star holds itself up (polytrope)

Open the [polytrope](https://guillochon.github.io/shaderous/?problem=polytrope&dim=3&n=64).
The star sits still because pressure pushing out balances gravity pulling in.

- Use the heat brush on the core, or add mass with the mass brush. Does the star swell, shrink,
  or ring?
- Ask: what does a star do when its fuel runs out and the pressure drops?

### Activity 5: A star meets a black hole (tidal disruption)

Open the [tidal disruption](https://guillochon.github.io/shaderous/?problem=tidal-disruption-full).
A star passes close to a black hole and is stretched into a stream. Part of the stream falls
back, and part escapes.

- Ask students to predict, before running it, whether the whole star will be swallowed.
- Relate it to observed flares from galaxy centers.
- Compare the variants. A star that only grazes the black hole loses its outer layers and
  survives (Partial). One that passes deeper is torn apart (Full). A centrally concentrated
  $`\gamma = 4/3`$ star must pass deeper than a $`\gamma = 5/3`$ star before it comes apart.
  The impact parameter $`\beta`$ (how deep the orbit goes) can also be changed by hand.

### Activity 6: A car in a wind tunnel

Open the [wind tunnel](https://guillochon.github.io/shaderous/?problem=wind-tunnel). Air flows
past a body shaped like a car, and the Diagnostics panel gives the drag and lift coefficients:
how hard the air pushes the body back and up, for its size and the wind's speed.

- Look at the wake in the slice view, colored by vorticity. Where does the air swirl, and why
  does a car need fuel to push through it?
- Drop a 3D model of your own (an STL, OBJ, PLY or glTF file) on the Setup dialog and put it
  in the tunnel. Which shapes have the least drag? Compare a sphere, a box and a teardrop.
- Say what the run cannot do: at this resolution it resolves the large eddies of the wake but
  not the thin layer of air on the body's surface, so its drag is a guide, not a measurement.

### Assessment ideas

- A one-paragraph "observation log" of one simulation: what they changed, what they predicted,
  what happened.
- Match screenshots to astronomical images: Kelvin-Helmholtz to Jupiter's bands,
  Rayleigh-Taylor to the Crab Nebula, Sedov to a supernova remnant.

---

## Undergraduates, physics and astronomy majors

*Fluid dynamics, astrophysics (stars, ISM, high-energy), mathematical or computational methods,
upper-division labs.*

**Goals.** Connect the equations of fluid dynamics to the flows they produce. Use simulations
quantitatively: measure, compare to analytic results, and judge resolution. Meet the basic ideas
of computational physics: discretization, convergence, stability, conservation.

**Format.** Problem-set questions built on links, or a two- to three-week lab module. Students
need the Euler equations (conservation of mass, momentum and energy) and some ideal-gas
thermodynamics. The [numerics page](numerics.md) is the reference for anyone who wants to know
exactly what the code does.

### Activity 1: The Riemann problem and shock tubes

Open the [Sod shock tube](https://guillochon.github.io/shaderous/?problem=sod-x&dim=2&n=256) in
slice view.

1. Identify the rarefaction, contact discontinuity and shock in density, pressure and velocity.
   Which quantities are continuous across the contact?
2. Use the query tool to read the post-shock state and check the Rankine-Hugoniot jump
   conditions.
3. Repeat at $`n = 64`$, $`128`$, $`256`$, $`512`$. How does the width of the shock (in cells and in
   physical units) change? Why is the contact smeared more than the shock?
4. Compare limiters (add `&limiter=minmod`, `&limiter=mc` to the link). Which keeps the contact
   sharpest? Which oscillates?
5. Try the [strong shock tube](https://guillochon.github.io/shaderous/?problem=strong-shock&dim=2&n=256)
   (pressure ratio $`10^5`$). What makes it harder?

### Activity 2: Sedov-Taylor and dimensional analysis

Using only $`E`$, $`\rho`$ and $`t`$, derive $`R(t) = \xi_0\,(Et^2/\rho)^{1/5}`$. Then open the
[3D blast](https://guillochon.github.io/shaderous/?problem=sedov&dim=3&n=128), export states at
several times (or read the shock radius from the slice), and fit the exponent. Discuss why the
fit deviates early on (the blast still remembers its initial size) and late (it reaches the box
edges).

### Activity 3: Growth rates of instabilities

- **Kelvin-Helmholtz:** measure the growth of the transverse velocity (from exported states,
  or the $`v_y`$ field in slice view) in the linear phase. Compare runs at two resolutions. Is the growth rate
  converged?
- **Rayleigh-Taylor:** for an incompressible interface, linear theory gives growth at
  $`\sigma = \sqrt{A g k}`$ with $`A`$ the Atwood number. Estimate $`\sigma`$ from the run and discuss
  why compressibility and the finite interface thickness change it.
- **Jeans instability:** open [Jeans](https://guillochon.github.io/shaderous/?problem=jeans).
  Derive the dispersion relation $`\omega^2 = c_s^2k^2 - 4\pi G\rho_0`$ and the Jeans length.
  Which perturbations grow and which oscillate?

### Activity 4: Hydrostatic equilibrium and stellar structure

1. Solve the Lane-Emden equation for $`n = 1`$ (it has the closed form $`\theta = \sin\xi/\xi`$).
2. Open the [polytrope](https://guillochon.github.io/shaderous/?problem=polytrope&dim=3&n=64)
   and compare the radial density profile (from the slice or an exported file) with the
   solution.
3. Watch the central density over several dynamical times. How well does the star stay in
   balance? Turn off the well-balanced reconstruction (`&wb=0`) and compare.
4. Open the [cold white dwarf](https://guillochon.github.io/shaderous/?problem=white-dwarf&dim=3&n=64&amr=2).
   Its pressure comes from degenerate electrons. Discuss why more massive white dwarfs are
   smaller, and what happens near the Chandrasekhar mass.

### Activity 5: Thermal instability and the phases of the ISM

Open the [thermal instability](https://guillochon.github.io/shaderous/?problem=thermal-instability).
Interstellar gas that starts in an unstable balance between heating and cooling separates into
cold clouds and a warm medium.

- Plot the cooling curve and identify the stable and unstable branches (Field's criterion).
- View temperature and density. What sets the size of the smallest clouds? Compare with
  conduction off (`&kappa=0`) at two resolutions. With conduction, the clouds stop shrinking
  as the grid is refined; without it they keep shrinking.

### Activity 6: Accretion onto a binary

Open the [binary](https://guillochon.github.io/shaderous/?problem=binary). Two point masses
orbit inside a viscous disk, clear a cavity, and feed through streams. Discuss angular
momentum transport, the role of viscosity ($`\alpha`$ prescription), and why the cavity is about
twice the binary's separation.

### Activity 7: Where the Moon came from (a giant impact)

Open the [Moon-forming impact](https://guillochon.github.io/shaderous/?problem=moon-forming-impact).
Theia, a body near the mass of Mars, strikes the proto-Earth at 45 degrees. Both have iron
cores under rock mantles, and the rock and iron follow measured equations of state (ANEOS), so
they melt and vaporize where the shock heats them.

1. Before running it, ask students to predict how much of Theia ends up in orbit rather than
   in the Earth, and whether the orbiting material comes mostly from Theia or from the Earth.
2. After a few hours of simulated time (a time unit is 13.4 minutes), type
   `await shaderous.impact()` in the browser's console. It sorts the gas by its Kepler orbit into
   the planet, a disk and what escapes, and estimates the mass of the moon that the disk would
   gather into. Compare with the Moon, 0.0123 Earth masses.
3. The `fe85si15` share of the disk is how much of it is iron. The Moon has a small iron
   core. Discuss what the impact must do to keep the iron out of the disk, and why a coarse
   grid puts too much in (Theia's core is only a few cells across).
4. Change Theia's mass or the impact parameter with the sliders and repeat. Which change
   gives a bigger disk? Relate it to the angular momentum that the impact delivers.
5. Before contact (t = 3), switch the view to a slice and the field to **Vapor fraction**: it
   is zero everywhere, since both bodies start condensed. Run to t = 8 (under two hours after
   contact) and look again. The vapor lies in the arm of rock that the impact throws out, where
   up to half the mass has turned to gas; the planet's interior has none. Ask why the
   vapor is in the arm and not at the point of impact, which is now deep inside the merged body.
6. Switch the field to **Specific entropy**. The planet's interior keeps the 3 kJ/(kg K) it
   started with. The shocked arm reaches 6 to 8 kJ/(kg K). A shock raises the entropy and
   nothing in the run can lower it again, so this map records which gas has been through the
   shock, long after the gas has moved. Impact papers plot the same quantity; the zero of the
   entropy here is arbitrary, so compare differences, not values. Compare the two maps: the
   gas with the most entropy is the gas that turns to vapor as it expands. Discuss why a moon
   made from this disk would start out hot and partly vaporized.

### Activity 8: Radiation that diffuses and radiation that streams

Open the [shadow of an opaque clump](https://guillochon.github.io/shaderous/?problem=radiation-shadow)
and the [hot sphere cooling into vacuum](https://guillochon.github.io/shaderous/?problem=radiating-sphere).

- In the shadow, a beam crosses thin gas and stops at a dense clump. Why is the edge of the
  shadow sharp? What would a model in which radiation only diffuses predict behind the clump?
- In the sphere, radiation diffuses out through opaque gas and streams away from its surface.
  Estimate the diffusion time $`t_\text{diff} \sim \tau R / c`$ from the optical depth and
  compare it with how fast the sphere cools.
- Discuss what an optical depth of one means, and why the code needs a closure (M1) to treat
  both regimes with the same two equations.

### Activity 9: A vortex street in a liquid

Open the [cylinder wake](https://guillochon.github.io/shaderous/?problem=cylinder-wake). A
liquid flows past a cylinder at Reynolds number 100 and sheds vortices from alternate sides.

1. Measure the shedding frequency $`f`$: count the vortices that leave one side of the
   cylinder over a stretch of time, or read $`v_y`$ at a point behind it with the query tool at
   several times. Compute the Strouhal number $`\mathrm{St} = f D / U`$ and compare it with the
   value near 0.165 measured in experiments at this Reynolds number.
2. Raise the viscosity slider until the Reynolds number $`U D / \nu`$ falls below about 47.
   What happens to the shedding? Then lower it well below the preset's value. What changes?
3. The liquid is slightly compressible: its sound speed is 10 times the flow speed. Lower the
   sound speed slider and watch when compressibility starts to change the flow.

### Lab module: "Is it converged?"

A two- to three-week module that teaches the most important habit in computational physics:

1. Pick a problem with a known answer (Sod, Sedov, Jeans growth rate, polytrope).
2. Run it at four resolutions in one sweep of the command-line runner, which writes a slice of
   each run as a file that numpy reads:
   `npx shaderous sweep --problem sod-x --dim 2 --vary n=128,256,512,1024 --until 0.2 --slice rho --slice-res 1024 --slice-format npy --out runs/sod`.
   Compute an error norm against the analytic solution from the slices (or export each run's
   state and load it in yt). The [validation page](https://guillochon.github.io/shaderous/validate.html)
   measures the order of convergence of smooth advection in the same way: a check on the
   method.
3. Plot error against cell size on log axes and measure the order of convergence. Explain why
   shock problems converge at first order regardless of the scheme's formal order.
4. Repeat with a different limiter or Riemann solver (`&riemann=hll`) and explain the
   differences.

Deliverable: a short report with figures, written like a methods section.

---

## Graduate students

*Computational astrophysics, numerical methods for PDEs, astrophysical fluid dynamics,
research training.*

**Goals.** Understand modern Godunov methods well enough to choose, configure and criticize
them. Learn what conservation, positivity and well-balancedness mean in practice and how they
are tested. Use Shaderous to prototype a question quickly before committing to a production
code. For students interested in computing, study GPU architecture through a complete,
readable code.

**Format.** Assigned reading from [numerics.md](numerics.md) and
[architecture.md](architecture.md) alongside a textbook (see below), problem sets that
include changing the source, and term projects. The code is about 50,000 lines of WGSL and
118,000 of TypeScript (23,000 of them the validation suite), and each physics module is a small
file. Students can clone the repository, run
`npm install && npm run dev`, and change a shader in minutes.

### Topics and exercises

**Riemann solvers and dissipation.**
- Compare HLL, HLLC and low-Mach HLLC on a contact discontinuity and on a Gresho vortex
  (`&riemann=hll|hllc|hllclm`). Measure the kinetic energy lost. Explain, from the wave
  structure, why HLL smears contacts and why Godunov fluxes overdamp slow flow.
- Read [Quirk (1994)](https://doi.org/10.1002/fld.1650180603) and find the carbuncle. Disable
  the shock-flag HLL blend in `hydro/flux.wgsl` and run the
  [Mach 3 forward step](https://guillochon.github.io/shaderous/?problem=forward-step).

**Reconstruction and limiters.**
- Derive the third-order face value $`q_c + (\delta_\text{far} + 2\delta_\text{near})/6`$ and show
  where TVD limiters clip extrema. Measure the convergence order of smooth advection
  (`?problem=advection`) with each limiter.
- Change the smoothness threshold `SMOOTH` in `hydro/limiters/koren.wgsl` and explore the trade between
  peak preservation and oscillations.

**Hydrostatic equilibrium in finite precision.**
- Run a stratified atmosphere with and without the well-balanced reconstruction (`wb=0`).
  Explain from [Käppeli & Mishra (2014)](https://doi.org/10.1016/j.jcp.2013.11.028) why a
  standard scheme generates spurious velocities and why the discrete trapezoid rule removes
  them.
- Discuss why mapping a 1D stellar model onto a 3D grid excites oscillations, and how settling
  against the grid's potential fixes it
  ([Zingale et al. 2002](https://doi.org/10.1086/342754)).

**Self-gravity and energy conservation.**
- Run the [Evrard collapse](https://guillochon.github.io/shaderous/?problem=evrard&dim=3&n=128)
  and track kinetic, thermal and potential energy. Compare the flux and kick forms of the
  gravitational energy source and explain the trade (total-energy conservation against
  overheating of thin gas).
- Explain why applying the whole gravity kick after the flux update cools a star in balance
  (kick-drift-kick versus a single kick).

**Adaptive mesh refinement.**
- Compare the uniform grid with AMR (`&amr=1..3`) on a Sedov blast: cost, accuracy, and where
  the mesh refines. Explain the Löhner indicator and why first differences over-refine smooth
  gradients.
- Explain how Berger-Colella flux correction keeps AMR conservative, then how Shaderous gets
  the same result by recomputing fluxes instead of storing them.
- Turn on local timesteps (`&tbins=3` with `&amr=3`) and measure the speedup on a problem with a small refined
  region and on one where refinement fills the box. Explain the difference.

**Low Mach numbers.**
- Run the [lid-driven cavity](https://guillochon.github.io/shaderous/?problem=lid-driven-cavity)
  as a gas and as a liquid
  ([`?problem=lid-driven-cavity-liquid`](https://guillochon.github.io/shaderous/?problem=lid-driven-cavity-liquid)).
  Explain why an explicit scheme's step falls as the Mach number does, and how treating the
  pressure implicitly (a Poisson-type solve each step, [numerics.md](numerics.md#9-equations-of-state))
  removes the sound speed from the step limit. What does the solve cost, and when is it worth it?

**Equations of state from tables.**
- Compare how the white dwarf, hydrogen–helium and ANEOS tables are built
  ([numerics.md](numerics.md#9-equations-of-state), [§25](numerics.md#25-aneos-materials-and-planets)):
  the first two tabulate one free energy, so pressure and energy agree by construction, while
  ANEOS's pressure and energy are tabulated separately. What does each choice guarantee? Why
  does the temperature solve need the energy to rise with temperature between table nodes?
- Run the [protostellar second collapse](https://guillochon.github.io/shaderous/?problem=second-collapse),
  a first core of hydrogen and helium whose center has reached 2100 K, and read the center's
  temperature and density with the query tool as it goes. Where H₂ dissociates the heat
  capacity soars and $`\Gamma_1`$ falls below 4/3: explain from the virial theorem why the core
  then collapses again. Compare the
  [thermal instability with hydrogen and helium](https://guillochon.github.io/shaderous/?problem=thermal-instability-hhe)
  with the ideal-gas version.

**Resolution criteria.**
- Collapse an isothermal cloud
  ([`?problem=isothermal-collapse`](https://guillochon.github.io/shaderous/?problem=isothermal-collapse&dim=3&n=128&amr=2))
  and view the Jeans length in cells. Relate it to the Truelove criterion and to artificial
  fragmentation.
- On the thermal instability, relate the size of the smallest clouds to the Field length
  ([Koyama & Inutsuka 2004](https://doi.org/10.1086/382478)).

### Term projects

1. **Add a Riemann solver** (e.g. the exact solver or a Roe solver with an entropy fix) as a
   new module in `hydro/riemann/`, and compare it with HLLC on the validation suite.
2. **Add a test problem** with an analytic solution (an isentropic vortex, for example) as a
   preset in `src/presets/`, with a flow in `src/setup/parts/flows/` where its initial state needs
   one, plus a validation test with a pass criterion.
3. **Implement an implicit or super-time-stepping diffusion solver** and measure when it beats
   the explicit one.
4. **Single versus double precision.** Use the float64 CPU reference (`src/reference/hydro.ts`)
   to quantify where 32-bit arithmetic limits accuracy (long advection, a uniform background on a
   power of two, high Mach numbers) and how the dual-energy formalism helps.
5. **Performance study.** Use **Time GPU passes** to profile each pipeline on two GPUs. Build a
   roofline argument for why the flux update is limited by memory, and test one optimization.
6. **A science question.** Use Shaderous as a fast exploration tool, for example how the
   disruption of a star depends on $`\beta`$ and the polytropic index, or how a binary's
   accretion rate depends on viscosity. Check the key result against a production code
   such as Athena++ ([Stone et al. 2020](https://doi.org/10.3847/1538-4365/ab929b)) or FLASH
   ([Fryxell et al. 2000](https://doi.org/10.1086/317361)).

---

## Further reading for students

Introductory and textbook treatments, roughly in order of depth:

- H. Trac & U.-L. Pen (2003), *A Primer on Eulerian Computational Fluid Dynamics for
  Astrophysics*, PASP 115, 303. [doi:10.1086/367747](https://doi.org/10.1086/367747),
  [arXiv:astro-ph/0210611](https://arxiv.org/abs/astro-ph/0210611). A short, readable
  introduction for advanced undergraduates.
- M. Zingale, *Computational Hydrodynamics for Astrophysics* (open lecture notes).
  [doi:10.6084/m9.figshare.5339668](https://doi.org/10.6084/m9.figshare.5339668). Free, with
  Python examples; the notes have been revised since the archived version.
- R. J. LeVeque (2002), *Finite Volume Methods for Hyperbolic Problems*, Cambridge University
  Press. [doi:10.1017/CBO9780511791253](https://doi.org/10.1017/CBO9780511791253). The standard
  graduate text on the mathematics.
- E. F. Toro (2009), *Riemann Solvers and Numerical Methods for Fluid Dynamics*, 3rd ed.,
  Springer. [doi:10.1007/b79761](https://doi.org/10.1007/b79761). The reference for every solver
  in Shaderous.
- J. M. Stone et al. (2008), *Athena: A New Code for Astrophysical MHD*, ApJS 178, 137.
  [doi:10.1086/588755](https://doi.org/10.1086/588755). A model of how to describe and test a
  production code.
- A. Mignone et al. (2007), *PLUTO: A Numerical Code for Computational Astrophysics*, ApJS 170,
  228. [doi:10.1086/513316](https://doi.org/10.1086/513316).
