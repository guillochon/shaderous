# Relativistic MHD and general relativity: validation metrics

One run of these GPU validation tests (src/validation/gr.ts, src/validation/relmhd.ts) on 2026-12-10,
a static build of the working tree that became the commit adding `grmhd-rz-mri`, Chrome on an
NVIDIA RTX 3080. The paper's Table tab:validation-gr and the numbers of its Section sec:grmhd
take their measured values from here, and from the runs listed at the end.

## gr-bondi: pass

- l1_64: 0.0003866056273526447
- l1_32: 0.00176301173922972
- ratio: 4.560232998423425
- worst_64: 0.002723215483449337
- near_horizon_64: 0.009233453511816814
- horizon_mdot_64: 0.0038132971441584562
- horizon_mdot_32: 0.005726997394249533
- horizon_energy_per_mass_64: 0.0002637354598371555
- steps_64: 510
- t: 30
- floored: 0

## grmhd-bondi: pass

- l1_64: 0.0007221645094574225
- l1_32: 0.0031150436470540276
- ratio: 4.313482047732346
- worst_64: 0.006714275396104363
- field_64: 0.0006083206833738201
- field_32: 0.004482322789533341
- field_worst_64: 0.0028842969587210554
- sigma_max: 0.2189448861687357
- divB: 2.762734650704298e-7
- horizon_mdot_64: 0.003567705465668869
- horizon_mdot_32: 0.004855041531457216
- horizon_flux_64: 0.002332067157041262
- horizon_flux_32: 0.003210880641841607
- horizon_energy_per_mass_64: 0.0010861127320258568
- horizon_angular_momentum_per_mass_64: 3.773780930058385e-11
- lorentz_max: 1.0042567253112793
- steps_64: 712
- t: 30
- floored: 0

## grmhd-torus: pass

- magnetic_energy_growth: 7.915825483578556
- mass: -0.0000071308384534951585
- divB: 1.2315055785835227e-7
- divB_start: 8.687833630493798e-8
- not_finite: 0
- sigma_max: 44.40344605707467
- lorentz_max: 44.984192333206884
- steps: 1059

## gr-rz-bondi: pass

- l1_128: 0.00008514726076391399
- l1_64: 0.0003427523882343388
- ratio: 4.025407102463121
- worst_128: 0.0005880771562636333
- spin_128: 0
- horizon_mdot_128: 0.0007725629789385735
- horizon_mdot_64: 0.008156826651066096
- horizon_energy_per_mass_128: 0.00012046647617580675
- steps_128: 799
- t: 30
- floored: 0

## gr-rz-torus: pass

- l1_128: 0.01384959761007562
- l1_64: 0.07164922279211194
- ratio: 5.173379386848535
- peak_128: 1.0086099057041384
- peak_start: 0.9894293210318511
- mass_128: -0.000060562961026522366
- angular_momentum_128: -5.225153509869074e-8
- angular_momentum_64: -0.000005593484498578327
- horizon_mdot_128: 0.00000804593219072558
- steps_128: 1378
- floored_128: 0
- floored_64: 0
- t: 175.53648376464844

## grmhd-rz-torus: pass

- magnetic_energy_growth: 27.212292976459693
- mass: -0.0000017500793511038282
- angular_momentum: -5.287946885923489e-7
- divB: 3.156261113045081e-8
- lorentz_max: 3.51809024810791
- horizon_mdot: 0.00014419812941923738
- steps: 1416

## srmhd-balsara-1: pass

- against_same_x: 0.00067520704696528
- against_fine_x: 0.007264956338194642
- steps_x: 493
- divB_x: 0
- floored_x: 0
- against_same_y: 0.0006751573201575636
- against_fine_y: 0.007264934633963419
- steps_y: 493
- divB_y: 0
- floored_y: 0
- reference_steps: 247

## srmhd-alfven: pass

- error_64: 0.004022206996590045
- error_32: 0.022614160596395358
- ratio: 5.622326403282386
- reference_64: 0.002196456230423606
- reference_32: 0.016771699130442012
- vA: 0.3819660112501051
- steps_64: 627
- floored: 0

## srmhd-hlld: pass

- contact_width: 0
- contact_width_hlle: 8
- contact_u: 2.4006855867871513e-7
- contact_floored: 0
- layer_width: 0
- layer_width_hlle: 32
- layer_u: 0
- layer_u_hlle: 0.0023760276911856753
- alfven_64: 0.004561408067664035
- alfven_64_hlle: 0.004022206996590045
- alfven_32: 0.020470151487323722
- alfven_32_hlle: 0.022614160596395358
- alfven_reference_64: 0.0031240169994155814
- tube_fine_x: 0.004304319680965232
- tube_fine_x_hlle: 0.007264956338194642
- tube_same_x: 0.0015304794553103972
- tube_same_y: 0.0015304204803391493
- tube_steps: 493
- tube_steps_hlle: 493
- vortex_energy: -9.5870766880779e-9
- vortex_divB: 7.464142632002989e-8
- vortex_rho_max: 3.0562075378657956
- vortex_rho_max_hlle: 3.064600510014888
- vortex_floored: 0
- blocks_alfven: 0.011735277743764464
- blocks_alfven_mixed: 0.007564030469816489
- pinch_pressure: 7.514442991065878e-7
- pinch_bphi: 6.948808916006934e-7
- pinch_u_r: 0.00001016729534263107
- pinch_floored: 0
- pinch_divB: 0
- pass_alfven: 1
- pass_tube: 1
- pass_vortex: 1
- pass_blocks: 1

## grmhd-hlld: pass

- bondi_l1_64: 0.0007265853356584788
- bondi_l1_32: 0.003158794195748771
- ratio: 4.347451071092793
- bondi_l1_64_hlle: 0.0007221645094574225
- bondi_worst_64: 0.006359103745419037
- bondi_worst_64_hlle: 0.006714275396104363
- bondi_field_64: 0.0006189067609582585
- bondi_field_64_hlle: 0.0006083206833738201
- horizon_mdot_64: 0.0035318680533571456
- horizon_flux_64: 0.002331567085352093
- bondi_steps_64: 712
- bondi_steps_64_hlle: 712
- divB: 2.661138766639329e-7
- rz_l1: 0.00012163747251754159
- rz_field: 0.00016211199458157928
- rz_bphi: 0
- rz_mdot: 0.0006207809973828304
- rz_flux: 0.00011243645558511872
- blocks_l1: 0.00044512340297054394
- blocks_worst: 0.007307381778663191
- blocks_mdot: 0.0034250585107806764
- blocks_flux: 0.002330691959895992
- blocks_divB_change: -0.0008965720038569547
- torus_growth: 36.77868088797507
- torus_growth_hlle: 27.212292976459693
- torus_mass: -0.0000010184909080557247
- torus_angular_momentum: -1.2399907900473295e-7
- torus_divB: 1.8132425893258906e-8
- torus_lorentz_max: 1.939756989479065
- torus_lorentz_max_hlle: 3.51809024810791
- torus_steps: 1378
- torus_steps_hlle: 1416
- floored: 0

## grmhd-rz-mri: pass

- rate_hlle: 0.03524444225785962
- rate_hlld: 0.035357731912352926
- peak_hlle: 1.796777619308277
- peak_hlld: 1.7856558811164012
- early_hlle: 0.11520791463176454
- bad_cells: 0
- steps_hlle: 6759
- steps_hlld: 6968
- div_b: 1.5391760002812384e-8

## Runs outside the suite (headless runner, the same machine, 2026-12-10)

The growth of the magnetorotational instability (the setup of `grmhd-rz-mri`: the (R, z) torus
with a uniform vertical field B0 where the density exceeds 0.1 to 0.4 of its peak; the rate is a
fit to ln of the rms radial field over B0 in 8 M < R < 10 M, |z| < 1 M, sampled every 5 M, from
the last sample below 0.1 to the first above 1):

| cells | B0 | solver | rate per M | fitted over |
|---|---|---|---|---|
| 512 | 0.0088 | HLLE | 0.0353 | 75 to 140 M |
| 512 | 0.0088 | HLLD | 0.0353 | 75 to 140 M |
| 1024 | 0.0088 | HLLE | 0.0346 | 80 to 140 M |
| 512 | 0.0176 | HLLE | 0.0377 | 60 to 130 M |
| 1024 | 0.0044 | HLLE | 0.0407 | 135 to 190 M |
| 512, 1024 | 0.0005 | HLLE | none by 250 M (rms 0.15 and 0.05 of B0, still rising slowly) | |

Linear rate, half of |dOmega/dlnR| with Omega = u^phi/u^t for the torus's constant
l = -u_phi/u_t = 3.9699 (spin 0.9375), in the midplane: 0.0477 at R = 6 M, 0.0399 at 7,
0.0338 at 8, 0.0289 at 9, 0.0250 at 10, 0.0217 at 11, 0.0191 at 12. Gammie (2004) gives the
largest rate around a Kerr hole as that of the Newtonian formula times a factor between 1
and 4/3.

The preset `gr-torus-field-rz` (the loop, beta = 100), to 800 M, sampled every 5 M. The fastest
mode's wavelength 2 pi v_Az / Omega at the start, at 512 cells: 13.5 cells at R = 7 M, 6 at 8,
4 at 10, 9.5 at 12. The part of B_R even about the midplane (zero at the start) stays near
2e-4 to 5e-4 of the vertical field until about 350 to 400 M and then grows to order one by
600 M; two runs of the same setup at 512 cells gave 0.021 and 0.034 per M for R = 7 to 10 M, so
no rate is quoted from this setup.

| cells | solver | steps | peak magnetic energy / start | at | cells not finite | mass left | mean accretion rate, 400 to 800 M |
|---|---|---|---|---|---|---|---|
| 512 | HLLE | 37,384 | 141 | 605 M | 0 | 0.938 | 0.148 |
| 512 | HLLD | 37,860 | 166 | 535 M | 0 | 0.925 | 0.162 |
| 1024 | HLLE | 76,712 | 186 | 630 M | 0 | 0.904 | 0.238 |
| 1024 | HLLD | 76,527 | 221 | 590 M | 0 | 0.893 | 0.274 |

The largest Lorentz factor reached the limit of 50 in all four.

The preset `gr-torus-field-amr` (3D, 3 levels, 512 finest, 645 blocks) to 200 M:

| solver | steps | magnetic energy / start | largest Lorentz factor at the end | div B | mass change | cells not finite |
|---|---|---|---|---|---|---|
| HLLE | 5,910 | 49.8 | 24.8 | 1.5e-7 | -5.6e-6 | 0 |
| HLLD | 5,419 | 62.1 | 27.2 | 1.1e-7 | -5.8e-6 | 0 |

The pod measurement (13,679 blocks, 1.1 to 1.2 s a step on an A40, local timesteps 10 to 14%
less time) is in docs/numerics.md, section 31, and plans/general-relativity.md.

The five-wave solver's fall-back rates (0.03% of faces; a fifth) are from the float64 unit
tests, quoted in docs/numerics.md, section 30, "HLLD".
