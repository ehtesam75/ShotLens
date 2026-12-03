"""Canonical 60-feature schema from the final Phase 5 experiment."""
FEATURES = [
    "distance", "angle", "dx", "dy_abs", "bp_head", "bp_other",
    "tech_volley", "tech_half_volley", "tech_lob", "tech_backheel",
    "tech_diving_header", "tech_overhead_kick", "st_free_kick", "st_corner",
    "st_kick_off", "pp_from_corner", "pp_from_free_kick", "pp_from_throw_in",
    "pp_from_counter", "pp_from_goal_kick", "pp_from_keeper", "pp_from_kick_off",
    "pp_other", "under_pressure", "first_time", "aerial_won", "follows_dribble",
    "redirect", "is_rebound", "kp_present", "kp_cross", "kp_cut_back",
    "kp_through_ball", "kp_switch", "kp_under_pressure", "kp_high", "kp_low",
    "kp_set_piece", "kp_headed", "kp_length", "prev_carry", "poss_duration_s",
    "ff_available", "ff_n_opponents", "ff_n_teammates", "n_def_in_triangle",
    "n_att_in_triangle", "n_def_within_2y", "n_def_within_5y", "n_def_goal_side",
    "nearest_def_dist", "gk_found", "gk_dist_to_shot", "gk_dist_to_goal_line",
    "gk_dist_to_goal_center", "gk_offset_from_shot_line", "gk_in_triangle",
    "gk_goal_side", "goal_visible_frac", "goal_visible_frac_no_gk",
]
EXCLUDED_FEATURES = ["one_on_one", "open_goal"]
FEATURE_GROUPS = {
    "Shot geometry": ["distance", "angle", "dx", "dy_abs"],
    "Body part": ["bp_head", "bp_other"],
    "Shot technique": ["tech_volley", "tech_half_volley", "tech_lob", "tech_backheel", "tech_diving_header", "tech_overhead_kick"],
    "Shot type and play pattern": ["st_free_kick", "st_corner", "st_kick_off", "pp_from_corner", "pp_from_free_kick", "pp_from_throw_in", "pp_from_counter", "pp_from_goal_kick", "pp_from_keeper", "pp_from_kick_off", "pp_other"],
    "Shot context": ["under_pressure", "first_time", "aerial_won", "follows_dribble", "redirect", "is_rebound"],
    "Preceding pass": ["kp_present", "kp_cross", "kp_cut_back", "kp_through_ball", "kp_switch", "kp_under_pressure", "kp_high", "kp_low", "kp_set_piece", "kp_headed", "kp_length"],
    "Possession context": ["prev_carry", "poss_duration_s"],
    "Freeze-frame context": ["ff_available", "ff_n_opponents", "ff_n_teammates", "n_def_in_triangle", "n_att_in_triangle", "n_def_within_2y", "n_def_within_5y", "n_def_goal_side", "nearest_def_dist"],
    "Goalkeeper context": ["gk_found", "gk_dist_to_shot", "gk_dist_to_goal_line", "gk_dist_to_goal_center", "gk_offset_from_shot_line", "gk_in_triangle", "gk_goal_side"],
    "Goal visibility": ["goal_visible_frac", "goal_visible_frac_no_gk"],
}
assert len(FEATURES) == 60
assert not (set(FEATURES) & set(EXCLUDED_FEATURES))
