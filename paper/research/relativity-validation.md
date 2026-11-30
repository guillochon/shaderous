# Special relativity: validation metrics

One run of the GPU validation suite's special-relativity tests (src/validation/sr.ts),
build of 2026-11-30 after the spherical adaptive-mesh change, Chrome on an NVIDIA RTX 3080
(the Ampere GPU of this machine). The paper's Table tab:validation-relativity takes its
measured values from here.

## sr-recovery: pass

- states: 600
- recovery_W_vs_float64: 0.001179907197161656
- recovery_rho_vs_float64: 0.0011785005870589282
- recovery_p_above_limit: 0.0030354062500000945
- below_limit_W_rho: 0.00823860243400465
- closed_form_W: 0.0002763635231639583
- closed_form_rho: 0.00027641747146844864
- floored: 0

## sr-sod: pass

- l1_x: 0.009708096943049537
- l1_y: 0.009708096943049537
- l1_z: 0.009708096943049537
- permutation_max_diff: 0

## sr-blast-1: pass

- l1: 0.022090388567347546
- shock: 0.33248673772411597
- shock_exact: 0.3313592136761614
- shock_error_cells: 0.5772923125527427
- floored: 0
- max_lorentz: 1.439307689666748
- steps: 474

## sr-blast-2: pass

- l1: 0.07631680295809404
- shell_peak: 8.168562325008143
- shock: 0.39842408433610293
- shock_exact: 0.39472170145903274
- shock_error_cells: 1.8956200330599415
- floored: 0
- max_lorentz: 3.7093920707702637
- steps: 510

## sr-diagonal: pass

- l1_axis: 0.04662769974971679
- l1_diagonal: 0.029961742383046917
- ratio: 0.6425738894235051

## sr-transverse: pass

- l1: 0.09805150603632143
- shock_speed: 0.9777957249951605
- shock_speed_exact: 0.9731435920734087
- shell_peak: 14.80518485890873
- shell_exact: 14.612571175820747
- floored: 0

## sr-newtonian: pass

- max_density_difference: 0.0014308363214570186
- mean_density_difference: 0.00010791784152266082
- where: 0.169921875

## sr-advection: pass

- order_0.9: 2.018856530494285
- l1_128_0.9: 0.001080018732723488
- pressure_deviation_0.9: 2.249081929517338e-05
- order_0.99: 2.092004677434376
- l1_128_0.99: 0.0009725831315095523
- pressure_deviation_0.99: 0.000219424565633064

## sr-conservation: pass

- D: 3.143213692254586e-09
- Sx: 5.431583551465017e-12
- Sy: 4.562530183230614e-10
- Sz: 0
- tau: 8.044798683547388e-09
- max_lorentz: 5.583954334259033
- t: 1.133655769051984
- floored: 0

## sr-reference: pass

- rho_diff: 1.3642853166718637e-06
- u_diff: 5.8709097339531785e-06
- p_diff: 5.282633106196897e-07
- t: 0.13868034118786454
- rho_diff_step1: 9.941500622723254e-09
- rho_diff_step2: 2.139153620905887e-07
- rho_diff_step5: 1.247662637648972e-06
- rho_diff_step10: 1.261198556479215e-06
- rho_diff_step15: 1.7990239294385368e-06

## sr-blast-2d: pass

- asymmetry: 2.766188676532658e-05
- mirror_x: 0
- mirror_y: 0
- diagonal: 2.766188676532658e-05
- at_x: 
- at_y: 
- at_diagonal: 57,33
- peak_density: 3.042945584954179
- max_lorentz: 12.654570579528809
- floored: 0
- steps: 88

## sr-cold-beam: pass

- pressure_deviation: 0.003154471211018861
- l1_density: 0.0009681757788369098
- steps: 321

## sr-hllc: pass

- contact_worst: 1.0967254638338808e-06
- contact_tangential_05_worst: 7.63995496980141e-06
- contact_tangential_09_worst: 0.04118130232425643
- hlle_contact_cells_spread: 10
- blast_l1_hllc: 0.021938785753590734
- blast_l1_hlle: 0.022090388567347546

## sr-amr-unrefined: pass

- max_relative_difference: 0
- steps_blocks: 199
- steps_uniform: 199

## sr-amr-blast: pass

- l1: 0.07638754172771607
- shell_peak: 8.168884422814402
- shock_error_finest_cells: 1.8953920325805882
- fraction_of_uniform_cells: 0.875
- D_drift: 5.960464477539063e-08
- tau_drift: 8.137940032959534e-08
- floored: 0
- regrids: 63
- steps: 510

## sr-amr-conservation: pass

- D: 1.5954733223466633e-07
- Sx: 1.999218475040254e-07
- Sy: 1.4994138562801905e-07
- tau: 3.0039241982748877e-08
- same_level_faces: 2048
- same_level_mismatched: 0
- coarse_fine_faces: 576
- coarse_fine_worst: 4.76837158203125e-07
- regrids: 15
- leaf_blocks: 91
- floored: 0
- steps: 550

## sr-amr-blast-2d: pass

- center_max_over_median_pressure: 2.396034594072594
- center_median_pressure: 5.8116744601951125e-08
- D_drift: 0
- max_lorentz: 50.00000762939453
- regrids: 313
- steps: 2725

## sr-sph-rest: pass

- max_u_uniform: 2.5975654733939177e-07
- max_u_logarithmic: 3.738289053840301e-07

## sr-sph-blast: pass

- shell_1d_spherical: 0.27990234375
- shell_2d_spherical: 0.27746093750000056
- shell_3d_cartesian: 0.26953125
- shell_2d_spread_over_rays: 0
- floored_1d: 23
- floored_2d: 2738
- floored_3d: 2048
- max_lorentz_1d: 50
- max_lorentz_2d: 50
- max_lorentz_3d: 50
- min_p_1d: 1.863804222068666e-09
- min_rho_1d: 3.8323809397148337e-07
- min_p_2d: 3.933874855495864e-09
- min_rho_2d: 8.451168818454366e-07

## sr-jet-breakout: pass

- reach_north: 1.294768954223853
- reach_south: 1.2682471031039249
- hemisphere_asymmetry: 0.6455573200529195
- max_lorentz: 18.93573760986328
- floored: 0
- steps: 19002

## sr-sph-amr-blast: pass

- shell_blocks: 0.2774609375000002
- shell_uniform: 0.27746093750000056
- difference_finest_cells: -1.7053025658242404e-13
- spread_finest_cells: 0
- D_drift: 1.3692786460239859e-08
- max_lorentz: 50.00000762939453
- regrids: 10
- steps: 5371

## sr-jet-breakout-amr: pass

- reach_north: 1.2880869426402117
- reach_south: 1.4138162554823175
- max_lorentz: 19.426523208618164
- leaf_blocks: 745
- regrids: 192
- floored: 0
- steps: 37801

## sr-wall: pass

- D: 7.746910513084515e-08
- tau: 6.801510099574415e-08
- floored: 0
- max_lorentz: 1.4370625019073486
- steps: 1186

## sr-species: pass

- tube_l1: 0.00023627897998057838
- tube_vs_scalar: 1.4533122066895388e-06
- uniform_sum_error: 2.176966518163681e-07
- uniform_min: 0
- uniform_max: 0.7000000476837158
- uniform_species_mass_drift: 1.6474192143789423e-07
- blocks_sum_error: 4.470348358154297e-08
- blocks_min: 0
- blocks_max: 0.7000001072883606
- blocks_species_mass_drift: 1.6117886059152653e-07
- blocks_levels: 2

## sr-cooling: pass

- rest_decay_error: 5.779442963538273e-06
- rest_decay_error_blocks: 2.498538405770745e-05
- moving_e: 0.8697413802146912
- moving_e_float64: 0.8703532850266585
- moving_e_error: 0.0007030533721127386
- moving_u: 2.389037483238286
- moving_u_float64: 2.3884281030524277
- moving_u_error: 0.0006093801858582104
- moving_u_start: 2.0647416048350564
- D_change: 3.1422777935219415e-08
- rest_frame_decay_would_be: 1.0225321267751193

## sr-cyl-rest: pass

- max_u: 8.333152306609954e-07

## sr-cyl-blast: pass

- shell_1d_spherical: 0.27990234375
- shell_grid: 0.2783203125
- grid_D_drift: 3.32263450086856e-09
- grid_max_lorentz: 50
- shell_blocks: 0.2783203125
- blocks_D_drift: 3.6290067617628097e-09
- blocks_max_lorentz: 50
- blocks_levels: 3

## sr-cyl-swirl: pass

- D: 1.0198209388079249e-08
- angular_momentum: 8.066303358589266e-08
- tau: 3.633874734454423e-08
- floored: 0
- max_lorentz: 2.097055435180664
- t: 0.43694962363224477

## sr-cyl-balance: pass

- max_u_R: 0.00011762538980496406
- max_u_phi_change: 5.204341185549577e-05
- t: 1
- floored: 0

## sr-jet-axisymmetric: pass

- head_speed: 0.442890625
- momentum_balance_speed: 0.42420931796793065
- beam_lorentz: 7.000164994436703
- max_lorentz: 7.004978179931641
- steps: 1401

## sr-amr-bins: pass

- blast_l1: 0.07930103408137136
- blast_shell_peak: 8.16400122003785
- blast_shock_error_finest_cells: 1.8884575058347082
- blast_D_drift: 0
- blast_tau_drift: 8.137940032959534e-08
- blast_floored: 0
- blast_top_bin: 3
- blast_share_of_updates: 0.8626309662398137
- blast2d_center_max_over_median_pressure: 4.634275835935737
- blast2d_D_drift: 5.960464477539063e-08
- blast2d_max_lorentz: 50.00000762939453
- blast2d_top_bin: 3
- blast2d_share_of_updates: 0.9286634801257946
- sph_shell_difference_finest_cells: 0
- sph_D_drift: 4.383164253773941e-08
- sph_top_bin: 3
- sph_share_of_updates: 0.5142023275104909
