# Test results

## Latest (dashboard release)

`python -m pytest tests -v` -> **104 passed, 1 warning in 135.78s (0:02:15)**

Live server: `python tests/e2e_gradio_client.py` -> ALL E2E CHECKS PASSED (adds: a max_disparity change redraws exactly graphs 1,2,3,7).
Real browser: `scripts/take_screenshots.py` (headless Chromium) drives upload, Load, dashboard, slider change, exploration mode.

Key dashboard tests: dependency map verified empirically for every parameter x graph x data context; image flag verified; equation text changes exactly with declared parameters; graph data equals engine data (curve, Gaussian kernels vs cv2, bilateral weights vs cv2.bilateralFilter, splat taps/holes vs soft_splat, histograms, foreground equation, EMA recurrence, full-pipeline sequence); matrices equal actual anaglyph pixels for all 5 methods; depth network never re-run; before/after comparison never fabricates a baseline; latency budget.

## Previous release

`python -m pytest tests -v` -> ============================= 64 passed in 24.23s ==============================

End-to-end (live Gradio server + client): `python tests/e2e_gradio_client.py` -> ALL E2E CHECKS PASSED (12 checks: upload+scene detection, slider->engine, preset, calibration, reference matching, research stages with identical fingerprint, graphs, 3D surface, experiments+zip, scene override, global export, per-scene export with audio).

Environment: Python 3.12.3, 1 CPU core, no GPU, no torch/transformers, depth backend = pseudo. Depth networks untested here.

## Measured audit results (original ZIP code vs unified engine)
```
1. A disparity vs unified: max|diff| = 1.621246337890625e-05
   B disparity vs unified(smooth=3): max|diff| = 1.9073486328125e-06
2. ZIP A soft splat             near-object offset L=+17px R=-17px  (L-R=+34; corr 0.98/0.98)  -> CROSSED (pop-out, correct)
2. ZIP B backward warp          near-object offset L=-20px R=+20px  (L-R=-40; corr 0.99/0.99)  -> UNCROSSED (inverted depth)
2. unified soft                 near-object offset L=+8px R=-8px  (L-R=+16; corr 0.98/0.98)  -> CROSSED (pop-out, correct)
2. unified hard                 near-object offset L=+8px R=-8px  (L-R=+16; corr 1.00/1.00)  -> CROSSED (pop-out, correct)
2. unified backward             near-object offset L=+8px R=-8px  (L-R=+16; corr 0.99/0.99)  -> CROSSED (pop-out, correct)
3. A vs unified(legacy weights) left eye: mean|diff|=0.001 p99=0  time A=0.30s unified=0.10s
4. B quality_check on its own output: {'edge_tightness': 0.01, 'smoothness': 0.0018, 'target_tightness': 20.0, 'status': '❌ too soft (double image risk)'}
```

Note: line 2 'unified' offsets are 8 px vs ZIP A's 17 px only because the unified default scales D by width/1280 and this synthetic frame is 640 px wide (test_core uses reference_width=0 for exact comparisons).

## Test list
```
tests/test_core.py::test_disparity_matches_zip_a
tests/test_core.py::test_disparity_matches_zip_b
tests/test_core.py::test_disparity_signed_and_zero_at_convergence
tests/test_core.py::test_max_relative_parallax_equals_D
tests/test_core.py::test_resolution_independence
tests/test_core.py::test_parallax_sign_is_crossed[soft]
tests/test_core.py::test_parallax_sign_is_crossed[hard]
tests/test_core.py::test_parallax_sign_is_crossed[backward]
tests/test_core.py::test_eye_balance_keeps_total_parallax
tests/test_core.py::test_zweighted_splat_reduces_background_bleed
tests/test_core.py::test_hole_detection_and_fill
tests/test_core.py::test_refiner_stage_order_and_ranges
tests/test_core.py::test_refiner_kernel_setting_is_applied
tests/test_core.py::test_temporal_ema_is_exact
tests/test_core.py::test_depth_quality_units
tests/test_core.py::test_pipeline_end_to_end_and_stage_set
tests/test_core.py::test_pipeline_parameter_changes_output
tests/test_core.py::test_anaglyph_methods_shapes[dubois]
tests/test_core.py::test_anaglyph_methods_shapes[optimized]
tests/test_core.py::test_anaglyph_methods_shapes[gray]
tests/test_core.py::test_anaglyph_methods_shapes[color]
tests/test_core.py::test_anaglyph_methods_shapes[true]
tests/test_core.py::test_config_roundtrip_and_legacy
tests/test_core.py::test_config_validation_clamps_and_makes_odd
tests/test_integration.py::test_single_implementation_of_each_core_function
tests/test_integration.py::test_ui_modules_never_reimplement_math
tests/test_integration.py::test_every_core_parameter_is_read_by_the_engine
tests/test_integration.py::test_studio_and_research_share_state_and_engine
tests/test_integration.py::test_video_frame_equals_preview_pipeline
tests/test_studio_research.py::test_every_control_maps_to_a_real_config_field
tests/test_studio_research.py::test_slider_values_roundtrip_and_reach_engine
tests/test_studio_research.py::test_custom_kernels_survive_roundtrip
tests/test_studio_research.py::test_presets_valid_and_levels
tests/test_studio_research.py::test_depth_cache_avoids_second_inference
tests/test_studio_research.py::test_image_upload_and_render
tests/test_studio_research.py::test_studio_video_render_global_and_scenes
tests/test_studio_research.py::test_analyzer_depth_and_risk_are_measured
tests/test_studio_research.py::test_depth_profile_known_geometry
tests/test_studio_research.py::test_calibrator_explains_and_stays_in_bounds
tests/test_studio_research.py::test_reference_fit_moves_strength_toward_target
tests/test_studio_research.py::test_every_graph_renders[Depth -> disparity (linear vs non-linear)]
tests/test_studio_research.py::test_every_graph_renders[Disparity exponent comparison]
tests/test_studio_research.py::test_every_graph_renders[Convergence adjustment]
tests/test_studio_research.py::test_every_graph_renders[Gaussian kernels (depth cascade + splat taps)]
tests/test_studio_research.py::test_every_graph_renders[Splat weight function]
tests/test_studio_research.py::test_every_graph_renders[Depth histogram]
tests/test_studio_research.py::test_every_graph_renders[Disparity histogram]
tests/test_studio_research.py::test_every_graph_renders[Foreground enhancement]
tests/test_studio_research.py::test_every_graph_renders[Temporal stabilisation]
tests/test_studio_research.py::test_result_graphs_refuse_without_data
tests/test_studio_research.py::test_graph_curve_equals_pipeline_disparity
tests/test_studio_research.py::test_equations_show_active_values
tests/test_studio_research.py::test_surface_is_the_actual_depth
tests/test_studio_research.py::test_metrics_consistent_with_result
tests/test_studio_research.py::test_experiments_run_and_save
tests/test_studio_research.py::test_single_image_temporal_metric_is_na
tests/test_studio_research.py::test_parameter_sweep_monotonic
tests/test_video.py::test_scene_detection_finds_cut
tests/test_video.py::test_scene_detection_keeps_strongest_cuts
tests/test_video.py::test_blend_configs_interpolates_numeric_only
tests/test_video.py::test_video_roundtrip_scenes_overrides_fps_and_audio
tests/test_video.py::test_scene_override_changes_those_frames_only
tests/test_video.py::test_cancel_stops_and_removes_partial
tests/test_video.py::test_streaming_memory_is_flat
```


## Test list (104)
```
tests/test_core.py::test_disparity_matches_zip_a
tests/test_core.py::test_disparity_matches_zip_b
tests/test_core.py::test_disparity_signed_and_zero_at_convergence
tests/test_core.py::test_max_relative_parallax_equals_D
tests/test_core.py::test_resolution_independence
tests/test_core.py::test_parallax_sign_is_crossed[soft]
tests/test_core.py::test_parallax_sign_is_crossed[hard]
tests/test_core.py::test_parallax_sign_is_crossed[backward]
tests/test_core.py::test_eye_balance_keeps_total_parallax
tests/test_core.py::test_zweighted_splat_reduces_background_bleed
tests/test_core.py::test_hole_detection_and_fill
tests/test_core.py::test_refiner_stage_order_and_ranges
tests/test_core.py::test_refiner_kernel_setting_is_applied
tests/test_core.py::test_temporal_ema_is_exact
tests/test_core.py::test_depth_quality_units
tests/test_core.py::test_pipeline_end_to_end_and_stage_set
tests/test_core.py::test_pipeline_parameter_changes_output
tests/test_core.py::test_anaglyph_methods_shapes[dubois]
tests/test_core.py::test_anaglyph_methods_shapes[optimized]
tests/test_core.py::test_anaglyph_methods_shapes[gray]
tests/test_core.py::test_anaglyph_methods_shapes[color]
tests/test_core.py::test_anaglyph_methods_shapes[true]
tests/test_core.py::test_config_roundtrip_and_legacy
tests/test_core.py::test_config_validation_clamps_and_makes_odd
tests/test_dashboard.py::test_dependency_map_is_empirically_correct
tests/test_dashboard.py::test_image_flag_is_empirically_correct
tests/test_dashboard.py::test_hole_parameters_change_the_image_when_disocclusions_exist
tests/test_dashboard.py::test_non_pipeline_sections_do_not_change_output
tests/test_dashboard.py::test_equation_text_changes_exactly_with_declared_params
tests/test_dashboard.py::test_g1_curve_is_the_pipeline_disparity
tests/test_dashboard.py::test_g1_reacts_to_reference_width_and_shows_previous
tests/test_dashboard.py::test_g1_mapping_mode_label
tests/test_dashboard.py::test_g4_kernels_are_what_cv2_applies
tests/test_dashboard.py::test_g4_bilateral_weights_reproduce_cv2_bilateral
tests/test_dashboard.py::test_g5_taps_weights_and_holes_match_the_splat_code
tests/test_dashboard.py::test_g6_g7_g8_use_real_processed_data
tests/test_dashboard.py::test_stale_frame_data_is_flagged
tests/test_dashboard.py::test_graphs_needing_data_refuse
tests/test_dashboard.py::test_g9_real_signals_follow_the_ema_recurrence
tests/test_dashboard.py::test_g9_matches_full_pipeline_sequence
tests/test_dashboard.py::test_g9_synthetic_is_labelled_and_responds_to_alpha
tests/test_dashboard.py::test_every_figure_has_title_axes_badge_and_params
tests/test_dashboard.py::test_matrix_calculation_equals_actual_pixels[1.0-1.05-dubois]
tests/test_dashboard.py::test_matrix_calculation_equals_actual_pixels[1.0-1.05-optimized]
tests/test_dashboard.py::test_matrix_calculation_equals_actual_pixels[1.0-1.05-gray]
tests/test_dashboard.py::test_matrix_calculation_equals_actual_pixels[1.0-1.05-color]
tests/test_dashboard.py::test_matrix_calculation_equals_actual_pixels[1.0-1.05-true]
tests/test_dashboard.py::test_matrix_calculation_equals_actual_pixels[1.4-1.2-dubois]
tests/test_dashboard.py::test_matrix_calculation_equals_actual_pixels[1.4-1.2-optimized]
tests/test_dashboard.py::test_matrix_calculation_equals_actual_pixels[1.4-1.2-gray]
tests/test_dashboard.py::test_matrix_calculation_equals_actual_pixels[1.4-1.2-color]
tests/test_dashboard.py::test_matrix_calculation_equals_actual_pixels[1.4-1.2-true]
tests/test_dashboard.py::test_dubois_matrices_are_the_code_constants_and_marked_fixed
tests/test_dashboard.py::test_probed_matrices_are_flagged
tests/test_dashboard.py::test_only_affected_graphs_are_redrawn_and_pipeline_runs_only_when_needed
tests/test_dashboard.py::test_depth_network_is_never_rerun_by_parameter_changes
tests/test_dashboard.py::test_graph_cache_and_reuse
tests/test_dashboard.py::test_previous_and_pinned_comparison
tests/test_dashboard.py::test_explanation_is_measured
tests/test_dashboard.py::test_every_documented_param_has_all_explanations
tests/test_dashboard.py::test_temporal_graph_uses_real_video_frames
tests/test_dashboard.py::test_image_media_uses_synthetic_temporal_label
tests/test_dashboard.py::test_responsiveness_budget
tests/test_dashboard.py::test_effects_table_consistent_with_declarations
tests/test_integration.py::test_single_implementation_of_each_core_function
tests/test_integration.py::test_ui_modules_never_reimplement_math
tests/test_integration.py::test_every_core_parameter_is_read_by_the_engine
tests/test_integration.py::test_studio_and_research_share_state_and_engine
tests/test_integration.py::test_video_frame_equals_preview_pipeline
tests/test_studio_research.py::test_every_control_maps_to_a_real_config_field
tests/test_studio_research.py::test_slider_values_roundtrip_and_reach_engine
tests/test_studio_research.py::test_custom_kernels_survive_roundtrip
tests/test_studio_research.py::test_presets_valid_and_levels
tests/test_studio_research.py::test_depth_cache_avoids_second_inference
tests/test_studio_research.py::test_image_upload_and_render
tests/test_studio_research.py::test_studio_video_render_global_and_scenes
tests/test_studio_research.py::test_analyzer_depth_and_risk_are_measured
tests/test_studio_research.py::test_depth_profile_known_geometry
tests/test_studio_research.py::test_calibrator_explains_and_stays_in_bounds
tests/test_studio_research.py::test_reference_fit_moves_strength_toward_target
tests/test_studio_research.py::test_every_graph_renders[Depth -> disparity (linear vs non-linear)]
tests/test_studio_research.py::test_every_graph_renders[Disparity exponent comparison]
tests/test_studio_research.py::test_every_graph_renders[Convergence adjustment]
tests/test_studio_research.py::test_every_graph_renders[Gaussian kernels (depth cascade + splat taps)]
tests/test_studio_research.py::test_every_graph_renders[Splat weight function]
tests/test_studio_research.py::test_every_graph_renders[Depth histogram]
tests/test_studio_research.py::test_every_graph_renders[Disparity histogram]
tests/test_studio_research.py::test_every_graph_renders[Foreground enhancement]
tests/test_studio_research.py::test_every_graph_renders[Temporal stabilisation]
tests/test_studio_research.py::test_result_graphs_refuse_without_data
tests/test_studio_research.py::test_graph_curve_equals_pipeline_disparity
tests/test_studio_research.py::test_equations_show_active_values
tests/test_studio_research.py::test_surface_is_the_actual_depth
tests/test_studio_research.py::test_metrics_consistent_with_result
tests/test_studio_research.py::test_experiments_run_and_save
tests/test_studio_research.py::test_single_image_temporal_metric_is_na
tests/test_studio_research.py::test_parameter_sweep_monotonic
tests/test_video.py::test_scene_detection_finds_cut
tests/test_video.py::test_scene_detection_keeps_strongest_cuts
tests/test_video.py::test_blend_configs_interpolates_numeric_only
tests/test_video.py::test_video_roundtrip_scenes_overrides_fps_and_audio
tests/test_video.py::test_scene_override_changes_those_frames_only
tests/test_video.py::test_cancel_stops_and_removes_partial
tests/test_video.py::test_streaming_memory_is_flat
```

## Current editor / Research Studio extension verification

The following focused suites were rerun after the timeline, project-persistence, keyframe, and Research Studio synchronization work:

- `python -m pytest -q tests/test_timeline_project.py tests/test_timeline_render.py` -> **25 passed** (portable media packaging, project config roundtrip, track mute/solo/visibility, clip offsets, transitions, audio fades, transform/title/3D keyframes, audio preservation).
- `python -m pytest -q tests/test_integration.py` -> **5 passed**.
- `python -m pytest -q tests/test_studio_research.py tests/test_integration.py` -> **33 passed**.
- `python -m pytest -q tests/test_dashboard.py -k 'not dependency_map_is_empirically_correct'` -> **41 passed, 1 deselected**. The excluded empirical dependency-map test is computationally expensive and was not verified in the current extension run.
- `python -m pytest -q tests/test_core.py tests/test_video.py tests/test_keyframes.py` -> **35 passed**.
- Python compilation, Colab notebook JSON validation, and `build_app()` in `both`, `studio`, and `research` modes -> passed.

Windows runtime, real Depth Anything V2 inference, and a live Colab GPU session remain unverified.
