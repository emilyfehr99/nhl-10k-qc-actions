"""NHL domain knowledge for micro-event detection & analytics (broad + thorough).

Source of truth for rink geometry, possession/pass taxonomy, zone plays, and
shot/xG conventions used by `events.py`. Physics gates implement these rules;
this module is the readable, versioned knowledge base — not clip-specific hacks.

Rink: 200 × 85 ft, blue lines ±25 from center, goal line ±89, mouth |y|≤3.0–4.2 ft
(league crease/mouth tolerances as used in tracking). Attack direction flips each
period; we infer it from crease goalie Lab/side, not scorebug OCR.
"""
from __future__ import annotations

# --- Rink invariants (feet, center-ice origin, +x toward one end) ---
RINK = {
    "length_ft": 200.0,
    "width_ft": 85.0,
    "corner_radius_ft": 28.0,
    "blue_line_ft": 25.0,
    "goal_line_ft": 89.0,
    "goal_mouth_half_width_ft": 3.0,  # strict mouth; tracking may use ≤4.2
    "boards_y_ft": 42.5,
    "faceoff_dots": [
        (0.0, 0.0),
        (-69.0, -22.0), (-69.0, 22.0),
        (69.0, -22.0), (69.0, 22.0),
    ],
    "skater_speed_cap_mph": 24.5,
    "slapshot_cap_mph": 130.0,
}

# --- Roster / on-ice ---
ROSTER = {
    "max_skaters_per_team_on_ice": 6,
    "max_goalies_per_team_on_ice": 1,
    "max_refs_visible": 2,
    "roles": {"skater": 4, "goalie": 3, "ref": 6},
}

# --- Event taxonomy: each class lists scenario ids used to classify / disambiguate ---
EVENTS = {
    "FACEOFF": {
        "def": "Puck on a faceoff dot with ≥2 opposing skaters engaged and low skate speed.",
        "subtypes": {},
        "scenarios": ["fo_center", "fo_oz_dz", "fo_after_icing", "fo_after_goal", "offside_fo"],
    },
    "ZONE_ENTRY": {
        "def": "Attacking team crosses opponent blue line with possession or dump.",
        "subtypes": {
            "CARRY": "Carrier within ~8 ft of puck at cross, entry speed ≲32 mph.",
            "DUMP_IN": "Puck crosses without a controlled carrier (rim/chip).",
            "PASS": "Same-team pass flight crosses attacking blue (controlled entry via pass).",
        },
        "scenarios": ["oz_entry_carry", "oz_entry_pass", "nz_dump", "nz_regoup", "nz_carry"],
        "subtype_scenarios": {
            "CARRY": ["oz_entry_carry", "nz_carry"],
            "DUMP_IN": ["nz_dump", "vis_glass", "vis_boards"],
            "PASS": ["oz_entry_pass", "nz_stretch", "pass_saucer"],
        },
    },
    "ZONE_EXIT": {
        "def": "Team leaves their defensive zone across the blue line.",
        "subtypes": {
            "CARRY": "Skater exits with puck on stick.",
            "CLEAR": "Puck exits without carrier (icing-risk clear / rim out).",
        },
        "scenarios": ["dz_clear", "dz_breakout_rim", "pk_clear", "nz_regoup"],
        "subtype_scenarios": {
            "CARRY": ["dz_breakout_up", "nz_carry"],
            "CLEAR": ["dz_clear", "pk_clear", "fo_after_icing"],
        },
    },
    "ENTRY_DENIAL": {
        "def": "Defending team kills an entry near the blue (takeaway / reject).",
        "subtypes": {"BLUE_LINE_TAKEAWAY": "", "BLUE_LINE_REJECT": "", "BLUE_LINE_PASS_INTERCEPT": ""},
        "scenarios": ["oz_entry_carry", "hit_turnover", "pass_intercept", "nz_regoup"],
    },
    "PASS_COMPLETE": {
        "def": "Same-team intentional transfer that does not match a spatial subtype.",
        "subtypes": {},
        "scenarios": ["pass_missed_tape", "pass_saucer", "oz_cycle", "vis_blade", "qc_keep_stale"],
    },
    "D_TO_D_PASS": {
        "def": "Lateral pass between teammates deep in own defensive zone (both ends "
               "toward own net past ~top of circles), not advancing into breakout.",
        "subtypes": {},
        "scenarios": ["dz_dtd", "dz_breakout_up", "id_twins"],
    },
    "BREAKOUT_PASS": {
        "def": "Pass originating in DZ that advances toward attack (leaves own-net depth).",
        "subtypes": {},
        "scenarios": ["dz_breakout_up", "dz_breakout_rim", "dz_dtd", "pass_missed_tape"],
    },
    "STRETCH_PASS": {
        "def": "Long (≥35 ft) pass that changes rink zone (NZ/DZ/OZ).",
        "subtypes": {},
        "scenarios": ["nz_stretch", "oz_entry_pass", "vis_air", "pass_saucer"],
    },
    "ROYAL_ROAD_PASS": {
        "def": "OZ pass that crosses the royal road (opposite y-signs, both |y|≥4).",
        "subtypes": {},
        "scenarios": ["oz_royal_road", "oz_slot_shot", "oz_high_low"],
    },
    "LOW_TO_HIGH_PASS": {
        "def": "OZ pass from below the hash marks / net-front up to the point.",
        "subtypes": {},
        "scenarios": ["oz_high_low", "oz_cycle"],
    },
    "HIGH_TO_LOW_PASS": {
        "def": "OZ pass from the point down toward the net / slot.",
        "subtypes": {},
        "scenarios": ["oz_high_low", "oz_royal_road", "oz_point_shot"],
    },
    "BOARD_PASS": {
        "def": "Short/medium transfer along the boards (|y|≥34 both ends).",
        "subtypes": {},
        "scenarios": ["oz_cycle", "dz_breakout_rim", "vis_boards", "battle_corner"],
    },
    "DROP_PASS": {
        "def": "Soft short transfer to a teammate behind the passer vs attack direction.",
        "subtypes": {},
        "scenarios": ["pass_drop", "pass_missed_tape"],
    },
    "TURNOVER": {
        "def": "Uncontested change of possession (takeaway / intercept / giveaway).",
        "subtypes": {},
        "scenarios": ["pass_intercept", "hit_turnover", "battle_corner", "battle_front"],
    },
    "SHOT_ATTEMPT": {
        "def": "Directed shot toward opponent net (Fenwick: includes misses/blocks per meta).",
        "subtypes": {
            "SLOT_SHOT_SOG": "Slot release, on goal.",
            "CREASE_SHOT_SOG": "Crease/home-plate release, on goal.",
            "WIDE": "Missed net.",
        },
        "scenarios": ["oz_slot_shot", "oz_point_shot", "sog", "wide", "blocked", "vis_air"],
        "subtype_scenarios": {
            "SLOT_SHOT_SOG": ["oz_slot_shot", "sog"],
            "CREASE_SHOT_SOG": ["oz_slot_shot", "oz_wrap", "sog"],
            "WIDE": ["wide", "oz_point_shot"],
        },
    },
    "BLOCKED_SHOT": {
        "def": "Shot path interrupted by defending skater.",
        "subtypes": {},
        "scenarios": ["blocked", "dz_pk_box", "oz_point_shot"],
    },
    "ONE_TIMER": {
        "def": "Shot immediately off a received pass.",
        "subtypes": {"FROM_PASS": ""},
        "scenarios": ["oz_royal_road", "oz_high_low", "oz_slot_shot"],
    },
    "GOAL": {
        "def": "Puck crosses opponent goal line inside mouth (|x|≥89-ish, |y|≤~4).",
        "subtypes": {},
        "scenarios": ["goal_clean", "goal_blackout", "empty_net", "own_goal", "fo_after_goal", "battle_front"],
    },
    "DUMP_IN_RECOVERY": {
        "def": "Dump-in recovered by dumping team (forecheck win).",
        "subtypes": {},
        "scenarios": ["nz_dump", "oz_entry_carry", "vis_boards"],
    },
    "ICING": {
        "def": "Untouched clear from own side past opponent goal line.",
        "subtypes": {},
        "scenarios": ["fo_after_icing", "dz_clear", "pk_clear"],
    },
    "PUCK_BATTLE": {
        "def": "Contested scrum with multi-player proximity + motion.",
        "subtypes": {},
        "scenarios": ["battle_corner", "battle_front", "dz_scrum_netfront", "vis_body", "vis_snow"],
    },
}

# Analytics / team metrics → scenarios that define how to count them
METRICS = {
    "xG": {"def": "Fenwick expected goals from unblocked shot attempts",
           "scenarios": ["sog", "wide", "blocked", "empty_net", "oz_slot_shot", "oz_point_shot"]},
    "shots": {"def": "SHOT_ATTEMPT count", "scenarios": ["sog", "wide", "blocked", "oz_slot_shot"]},
    "fenwick": {"def": "Unblocked shot attempts", "scenarios": ["sog", "wide", "oz_point_shot"]},
    "sog": {"def": "Shots on goal", "scenarios": ["sog", "save_freeze", "goal_clean"]},
    "shots_wide": {"def": "Missed nets", "scenarios": ["wide"]},
    "shots_blocked": {"def": "Blocked attempts", "scenarios": ["blocked", "dz_pk_box"]},
    "goals": {"def": "GOAL events", "scenarios": ["goal_clean", "goal_blackout", "empty_net", "own_goal"]},
    "passes_completed": {"def": "All PASS_* subtypes",
                         "scenarios": ["pass_missed_tape", "dz_dtd", "dz_breakout_up", "oz_royal_road",
                                       "oz_high_low", "pass_drop", "nz_stretch", "oz_cycle"]},
    "pass_completion_pct": {"def": "Completed / (completed + intercept giveaways)",
                            "scenarios": ["pass_missed_tape", "pass_intercept", "hit_turnover"]},
    "royal_road_passes": {"def": "ROYAL_ROAD_PASS count", "scenarios": ["oz_royal_road"]},
    "zone_entries": {"def": "ZONE_ENTRY count by subtype",
                     "scenarios": ["oz_entry_carry", "oz_entry_pass", "nz_dump"]},
    "zone_exits_carry": {"def": "ZONE_EXIT CARRY", "scenarios": ["dz_breakout_up", "nz_carry"]},
    "zone_exits_clear": {"def": "ZONE_EXIT CLEAR", "scenarios": ["dz_clear", "pk_clear"]},
    "possession_s": {"def": "Confirmed possession time",
                     "scenarios": ["vis_blade", "vis_boards", "vis_body", "pass_missed_tape"]},
    "oz_time_s": {"def": "Time with puck in attacking OZ",
                  "scenarios": ["oz_cycle", "oz_entry_carry", "oz_slot_shot"]},
    "avg_entry_gap_ft": {"def": "Gap to nearest defender at entry",
                         "scenarios": ["oz_entry_carry", "oz_entry_pass"]},
    "hd_shots": {"def": "High-danger slot/crease shots", "scenarios": ["oz_slot_shot", "oz_wrap"]},
    "md_shots": {"def": "Medium-danger shots", "scenarios": ["oz_point_shot", "oz_high_low"]},
    "ld_shots": {"def": "Low-danger / perimeter shots", "scenarios": ["oz_point_shot", "wide"]},
}

# --- Pass vs not-pass (operational gates; keep in sync with detect_events) ---
PASS_VS_NONPASS = {
    "pass": (
        "Same-team transfer (distinct roster slots), travel ~10..95 ft, dt ~0.12..2.2 s, "
        "speed ~16..140 ft/s; or ballistic ray v≥22 ft/s with teammate on ray (perp≲7 ft). "
        "Board-pressure touches seed last_touch at dist≤4.5 when uniquely nearest (margin≥0.5)."
    ),
    "not_pass_handoff": "Travel <10 ft or soft speed <16 ft/s (unless DROP_PASS gates).",
    "not_pass_board_rim": "Both ends |y|≥38 ft and travel >48 ft (rim, not a pass).",
    "not_pass_deflection_rebound": "Within 0.30 s after SHOT_ATTEMPT.",
    "not_pass_turnover": "Opposing uncontested takeaway/intercept (confirmed possession flip).",
    "not_pass_dump_clear": "Blue-line cross as DUMP_IN/CLEAR without same-team pass endpoints.",
    "d_to_d": (
        "Both ends in own DZ with depth toward own net ≥40 ft, |Δy|≥14, |Δx|≤16, "
        "and not advancing (≥10 ft of own-net depth lost → BREAKOUT instead)."
    ),
    "zone_entry_pass": (
        "Same-team pass with start outside attacking OZ and end in attacking OZ; "
        "emit ZONE_ENTRY/PASS at blue-line interpolate (cooldown 0.6 s)."
    ),
}

# --- Detection model stack (Colab-trained; prefer v2 when present) ---
MODELS = {
    "puck_ensemble": [
        "HockeyAI_model_weight.pt (class puck)",
        "puck_det_v2.pt@1280 if present else puck_det_v1.pt@960 (Colab specialist)",
        "puck_blade_temporal_v1.pt (class puck=1; blade occlusion / airborne)",
    ],
    "players": "HockeyAI + rink-space Lab team lock + twin/bridge cleanup",
    "sticks": "stick_shaft_seg_v1 + stick_det_v3",
    "accuracy_policy": (
        "No model is 100% accurate. Trust video ground truth over labels. "
        "Fix physics/identity gates; encode failures as regressions; do not pin stale KEEP_EVENTS "
        "when PASS/ZONE/GOAL signatures drift after retrack."
    ),
}

# --- Possible misclassifications across a full NHL game situation space ---
# Each entry: what goes wrong → typical confuse-with → detector cue / audit flag.
# The "agent" layer uses these to tag risky play-log rows for human/video QC.
MISCLASSIFICATIONS: dict[str, list[dict]] = {
    "identity_tracking": [
        {"id": "twin_box", "wrong": "Two rings/IDs on one skater", "as": "two players",
         "cue": "same-frame same-team d_ft<4 or cross-team IoU>0.5 with bridged NaN-L"},
        {"id": "ghost_bridge", "wrong": "Ring where no one is", "as": "skater",
         "cue": "bridged=1 or NaN L+max_iou; no raw players.csv neighbor"},
        {"id": "board_cam", "wrong": "Board camera / glass fixture", "as": "skater",
         "cue": "squat aspect, low speed, mid-|y| boards"},
        {"id": "jersey_flip", "wrong": "HOME/AWAY Lab swap in traffic", "as": "wrong team",
         "cue": "track L jumps across team medians mid-shift"},
        {"id": "id_stitch", "wrong": "Two shifts glued across cut", "as": "one continuous player",
         "cue": "stitch gap large + mid NaN-L stretch"},
        {"id": "slot_reuse", "wrong": "Pass subtype S01→S01", "as": "same player pass",
         "cue": "subtype ends identical after roster coloring"},
        {"id": "goalie_as_skater", "wrong": "Butterfly / crouch mid-ice", "as": "goalie or skater wrong role",
         "cue": "role_cid=3 with |x|<74"},
        {"id": "ref_as_skater", "wrong": "Official in stripes", "as": "skater",
         "cue": "role flicker 6↔4"},
    ],
    "possession": [
        {"id": "contested_credit", "wrong": "Scrum nearest-skater credit", "as": "clean possession",
         "cue": "margin<1.5 but confirmed_owner set"},
        {"id": "stale_touch", "wrong": "Old last_touch after blackout", "as": "passer",
         "cue": "pass after puck gap>0.35s without on-stick landing"},
        {"id": "blade_occlude_loss", "wrong": "Puck far side of blade lost", "as": "loose puck / dump",
         "cue": "carry gap with blade within 4ft of coast"},
        {"id": "goalie_freeze", "wrong": "Goalie cover", "as": "skater possession or shot",
         "cue": "puck in crease + goalie nearest"},
    ],
    # Puck not visible / track blackout — physical & broadcast reasons (not “lost possession”)
    "puck_visibility": [
        {"id": "near_boards", "wrong": "Puck on/under dasher or in feet at boards", "as": "gap / teleport / false dump",
         "cue": "puck |y|≳36–42 before gap; glass glare; board cam confusion"},
        {"id": "in_glass_glare", "wrong": "Plexi reflection / camera flare at boards", "as": "no det or logo false-puck",
         "cue": "high white_frac / motion near boards with score collapse"},
        {"id": "behind_skater", "wrong": "Body/legs fully occlude puck", "as": "possession handoff or gap",
         "cue": "puck under player bbox; max_iou high on nearest skater"},
        {"id": "far_blade_face", "wrong": "Camera-far face of stick blade", "as": "YOLO blackout mid-carry",
         "cue": "blade det remains, puck score drops; blade-occlusion refine target"},
        {"id": "in_feet_scrum", "wrong": "Puck buried in skate scrum", "as": "battle / contested / no track",
         "cue": "≥3 skaters within 6ft + puck gap"},
        {"id": "netting_mesh", "wrong": "Camera through protective netting", "as": "missed tiny puck",
         "cue": "end-zone tight FOV + low puck recall"},
        {"id": "crease_traffic", "wrong": "Pads / goalie / traffic in crease", "as": "shot blackout or false goal coast",
         "cue": "|x|≥75 gap then blackout_lookahead GOAL/SHOT"},
        {"id": "airborne_blur", "wrong": "Saucer / slapshot motion blur", "as": "ballistic gap mid-flight",
         "cue": "spd≳55mph with multi-frame hole; temporal model should recover"},
        {"id": "logo_ice_camo", "wrong": "Center-ice / painted logo camouflage", "as": "missed det on logo",
         "cue": "static dark blob on logo, low motion unary kill"},
        {"id": "scorebug_crop", "wrong": "Puck under lower-third / bug", "as": "missing track bottom frame",
         "cue": "image y near bottom HUD band"},
        {"id": "cut_replay", "wrong": "Hard cut / replay wipe", "as": "segment break false events",
         "cue": "seg_id jump; FOV collapse"},
        {"id": "snow_spray", "wrong": "Snow / ice spray on stop-up", "as": "lost puck 1–5 frames",
         "cue": "carry stop + white burst near feet"},
        {"id": "rim_along_glass", "wrong": "Rim along glass out of broadcast crop", "as": "DUMP/CLEAR with long gap",
         "cue": "|y|≥40 path then reappear down-ice"},
        {"id": "kickplate_shadow", "wrong": "Yellow kickplate / shadow false or hide", "as": "board false-puck or miss",
         "cue": "near kickplate extract cols; dark stripe"},
    ],
    "passes": [
        {"id": "rim_as_pass", "wrong": "Board rim / chip", "as": "BOARD_PASS or PASS_COMPLETE",
         "cue": "both |y|≥38 and travel>35"},
        {"id": "handoff_as_pass", "wrong": "Soft exchange / skate-by", "as": "PASS",
         "cue": "travel<10 or spd<16"},
        {"id": "rebound_as_pass", "wrong": "Shot rebound to teammate", "as": "PASS",
         "cue": "dt_from_shot≤0.30s"},
        {"id": "intercept_as_pass", "wrong": "Opponent tip/intercept", "as": "PASS_COMPLETE",
         "cue": "receiver team ≠ passer within flight"},
        {"id": "dump_as_stretch", "wrong": "Dump-in / clear", "as": "STRETCH_PASS",
         "cue": "zone change + no teammate receive within 8ft"},
        {"id": "dtd_as_breakout", "wrong": "Deep DZ lateral", "as": "BREAKOUT_PASS",
         "cue": "in_dz lateral but advancing depth gate fired"},
        {"id": "breakout_as_dtd", "wrong": "Breakout up ice", "as": "D_TO_D_PASS",
         "cue": "labeled D_TO_D but (d0-d1)≥10 toward attack"},
        {"id": "oz_lateral_as_dtd", "wrong": "OZ point-to-point / cycle", "as": "D_TO_D_PASS",
         "cue": "D_TO_D while both ends in attacking OZ"},
        {"id": "rr_miss", "wrong": "Slot royal-road feed", "as": "PASS_COMPLETE",
         "cue": "OZ opposite y, |y|≥4, not tagged ROYAL_ROAD"},
        {"id": "hl_swap", "wrong": "High-to-low vs low-to-high", "as": "wrong OZ subtype",
         "cue": "|x| order vs net depth inverted"},
        {"id": "drop_as_pass", "wrong": "Drop pass", "as": "PASS_COMPLETE",
         "cue": "receiver behind passer vs attack, soft spd"},
        {"id": "ghost_pass", "wrong": "Blackout teleport A→B", "as": "PASS",
         "cue": "seg_gap or island jump without stick landing"},
        {"id": "self_pass", "wrong": "Same slot both ends", "as": "PASS",
         "cue": "subtype left==right"},
        {"id": "missed_pass", "wrong": "Real teammate saucer/board pressure pass", "as": "(no event)",
         "cue": "puck flight 18–55mph 15–70ft between same-team touches, no PASS row"},
    ],
    "zone_plays": [
        {"id": "regroup_as_entry", "wrong": "Defenders skating back into DZ", "as": "ZONE_ENTRY",
         "cue": "def nearest, att far, confirmed def owner"},
        {"id": "carry_as_dump", "wrong": "Controlled carry", "as": "DUMP_IN",
         "cue": "carrier d≤8 and v≤32 but subtype DUMP_IN"},
        {"id": "dump_as_carry", "wrong": "Chip/dump", "as": "CARRY",
         "cue": "no carrier near puck at blue"},
        {"id": "pass_entry_miss", "wrong": "Entry via pass", "as": "DUMP_IN or no entry",
         "cue": "pass crosses attacking blue without ZONE_ENTRY PASS"},
        {"id": "pass_entry_false", "wrong": "Loose dump that a teammate later gets", "as": "ZONE_ENTRY PASS",
         "cue": "ENTRY PASS but receive >1.2s after cross"},
        {"id": "exit_clear_as_carry", "wrong": "Rim clear", "as": "ZONE_EXIT CARRY",
         "cue": "exit with d_ex>7"},
        {"id": "teleport_bl", "wrong": "Viterbi hop across blue", "as": "ZONE_ENTRY/EXIT",
         "cue": "dt≥0.09 and |Δx|>12 at blue"},
        {"id": "behind_net_entry", "wrong": "Below goal line / wrap", "as": "ZONE_ENTRY",
         "cue": "|x|≥86 at claimed entry"},
        {"id": "icing_as_clear", "wrong": "Icing", "as": "ZONE_EXIT CLEAR",
         "cue": "untouched past far goal line from own side"},
        {"id": "denial_miss", "wrong": "Blue-line stand-up", "as": "TURNOVER only",
         "cue": "takeaway ≤2s after pending_entry"},
    ],
    "shots_goals": [
        {"id": "pass_as_shot", "wrong": "Pass toward slot", "as": "SHOT_ATTEMPT",
         "cue": "teammate receives inside 0.45s on ray"},
        {"id": "shot_as_pass", "wrong": "Shot wide/block to teammate", "as": "PASS",
         "cue": "toward net mouth + high spd then rebound"},
        {"id": "block_as_sog", "wrong": "Blocked attempt", "as": "SOG",
         "cue": "defender on ray before goal line"},
        {"id": "save_as_goal", "wrong": "Pad save / freeze", "as": "GOAL",
         "cue": "puck |x| short of 89 or |y|>4.2"},
        {"id": "blackout_goal", "wrong": "Coast into net after track loss", "as": "GOAL or miss",
         "cue": "blackout_lookahead meta; verify release frame"},
        {"id": "wrong_net", "wrong": "Shot/goal vs own net", "as": "SOG/GOAL for team",
         "cue": "attack_gx disagree with goalie side"},
        {"id": "one_timer_false", "wrong": "Settled shot after pass", "as": "ONE_TIMER",
         "cue": "dt_from_pass>0.35s"},
        {"id": "rebound_merge", "wrong": "Second chance", "as": "same SHOT",
         "cue": "new release >0.5s after prior shot"},
        {"id": "mph_wrong", "wrong": "Shot speed from teleport", "as": "mph label",
         "cue": "gap-filled Δx/Δt > slapshot cap"},
    ],
    "faceoff_special": [
        {"id": "board_lock_fo", "wrong": "Board battle near wall", "as": "FACEOFF",
         "cue": "not on faceoff dot"},
        {"id": "post_goal_pass", "wrong": "Celebration / replay", "as": "PASS/SHOT",
         "cue": "event after GOAL before next FACEOFF"},
        {"id": "replay_live", "wrong": "Tight replay FOV", "as": "live micro-events",
         "cue": "med FOV≪42 after live segment"},
    ],
    "systems_context": [
        {"id": "period_flip", "wrong": "Attack net after period change", "as": "wrong OZ/DZ",
         "cue": "goalie sides flipped mid-clip without segment break"},
        {"id": "pp_pk_ignore", "wrong": "4v5 / 3v5 / EN", "as": "even-strength counts",
         "cue": "on-ice skater count ≠5+5 for long stretch (future)"},
        {"id": "pull_goalie", "wrong": "Empty net", "as": "normal OZ shot xG",
         "cue": "no defending goalie in crease"},
    ],
}


def list_misclassification_ids() -> list[str]:
    out: list[str] = []
    for bucket, items in MISCLASSIFICATIONS.items():
        for it in items:
            out.append(f"{bucket}.{it['id']}")
    return out


def audit_event_row(ev: dict, attack_gx: dict | None = None) -> list[dict]:
    """Tag a single play-log row with applicable misclassification risks (heuristic)."""
    flags: list[dict] = []
    name = str(ev.get("event", "") or "")
    sub = str(ev.get("subtype", "") or "")
    meta = str(ev.get("meta", "") or "")
    x = float(ev.get("x_ft", ev.get("x", 0)) or 0)
    y = float(ev.get("y_ft", ev.get("y", 0)) or 0)

    def add(bucket_id: str, detail: str = ""):
        bucket, mid = bucket_id.split(".", 1) if "." in bucket_id else ("misc", bucket_id)
        item = next((i for i in MISCLASSIFICATIONS.get(bucket, []) if i["id"] == mid), None)
        flags.append({
            "id": bucket_id,
            "wrong": item["wrong"] if item else bucket_id,
            "as": item["as"] if item else "",
            "detail": detail,
        })

    # Self-pass / identical endpoints
    if "->" in sub:
        a, b = sub.split("->", 1)
        a, b = a.strip().lstrip("#"), b.strip().lstrip("#")
        if a == b:
            add("identity_tracking.slot_reuse", sub)
            add("passes.self_pass", sub)

    if name in ("PASS_COMPLETE", "D_TO_D_PASS", "BREAKOUT_PASS", "STRETCH_PASS",
                "ROYAL_ROAD_PASS", "LOW_TO_HIGH_PASS", "HIGH_TO_LOW_PASS", "BOARD_PASS", "DROP_PASS"):
        if abs(y) >= 38.0 and "len=" in meta:
            try:
                trav = float(meta.split("len=")[1].split("ft")[0])
                if trav > 35:
                    add("passes.rim_as_pass", meta)
            except Exception:
                pass
        xs = ev.get("x_start_ft")
        xe = ev.get("x_end_ft")
        if xs is not None and xe is not None and attack_gx:
            tm = str(ev.get("team", ""))
            agx = attack_gx.get(tm)
            if agx is not None and name == "D_TO_D_PASS":
                # OZ D-to-D is almost always wrong under our definition
                in_oz = (agx > 0 and float(xs) > 25 and float(xe) > 25) or (
                    agx < 0 and float(xs) < -25 and float(xe) < -25
                )
                if in_oz:
                    add("passes.oz_lateral_as_dtd", f"x {xs}→{xe}")
                d0 = float(xs) * (1.0 if -agx > 0 else -1.0)
                d1 = float(xe) * (1.0 if -agx > 0 else -1.0)
                if (d0 - d1) >= 10.0:
                    add("passes.breakout_as_dtd", f"depth {d0:.0f}→{d1:.0f}")

    if name == "ZONE_ENTRY":
        if sub == "DUMP_IN" and "gap=" in meta:
            add("zone_plays.carry_as_dump", "verify carrier distance")
        if sub == "CARRY" and abs(x) >= 86:
            add("zone_plays.behind_net_entry", f"x={x}")
        if sub == "PASS":
            add("zone_plays.pass_entry_false", "confirm receive timing")

    if name == "ZONE_EXIT" and sub == "CARRY":
        add("zone_plays.exit_clear_as_carry", "verify stick possession at blue")

    if name == "GOAL" and "blackout" in meta.lower():
        add("shots_goals.blackout_goal", meta)
    if name == "SHOT_ATTEMPT" and "v=" in meta:
        try:
            mph = float(meta.split("v=")[1].split("mph")[0])
            if mph > 120:
                add("shots_goals.mph_wrong", meta)
        except Exception:
            pass

    if name in ("PASS_COMPLETE", "SHOT_ATTEMPT", "ZONE_ENTRY") and "GOAL" in meta:
        pass  # placeholder

    return flags


def audit_events_df(events_df, attack_gx: dict | None = None) -> list[dict]:
    """Audit all rows; returns list of {frame,t,event,subtype,flags} for flagged rows only."""
    if events_df is None or not len(events_df):
        return []
    out = []
    for _, r in events_df.iterrows():
        flags = audit_event_row(r.to_dict(), attack_gx=attack_gx)
        if flags:
            out.append({
                "frame": int(r.get("frame", -1)),
                "t": float(r.get("t", 0)),
                "event": str(r.get("event", "")),
                "subtype": str(r.get("subtype", "")),
                "team": str(r.get("team", "")),
                "flags": flags,
            })
    return out


def audit_puck_visibility_gaps(puck_df, gap_s: float = 0.12) -> list[dict]:
    """Flag puck track holes with likely visibility cause (boards, crease, airborne, …)."""
    import math
    import pandas as pd
    if puck_df is None or not len(puck_df) or "t" not in puck_df.columns:
        return []
    pk = puck_df.dropna(subset=["x_ft", "y_ft"]).sort_values("t").reset_index(drop=True)
    if len(pk) < 2:
        return []
    out: list[dict] = []
    for i in range(len(pk) - 1):
        a, b = pk.iloc[i], pk.iloc[i + 1]
        dt = float(b["t"] - a["t"])
        if dt < gap_s:
            continue
        xa, ya = float(a["x_ft"]), float(a["y_ft"])
        xb, yb = float(b["x_ft"]), float(b["y_ft"])
        dist = math.hypot(xb - xa, yb - ya)
        spd_mph = (dist / max(dt, 1e-3)) * 0.681818
        y_edge = max(abs(ya), abs(yb))
        x_abs = max(abs(xa), abs(xb))
        flags: list[dict] = []

        def add(mid: str, detail: str = ""):
            item = next((it for it in MISCLASSIFICATIONS["puck_visibility"] if it["id"] == mid), None)
            flags.append({
                "id": f"puck_visibility.{mid}",
                "wrong": item["wrong"] if item else mid,
                "as": item["as"] if item else "",
                "detail": detail,
            })

        if y_edge >= 36.0:
            add("near_boards", f"|y|={y_edge:.1f} before/after gap")
        if y_edge >= 40.0 and dist >= 25.0:
            add("rim_along_glass", f"travel={dist:.0f}ft along glass")
        if x_abs >= 75.0:
            add("crease_traffic", f"|x|={x_abs:.1f}")
        if spd_mph >= 55.0 and dt >= 0.15:
            add("airborne_blur", f"implied {spd_mph:.0f}mph across {dt:.2f}s hole")
        if abs(xa) <= 15 and abs(xb) <= 15 and abs(ya) <= 20 and abs(yb) <= 20:
            add("logo_ice_camo", "gap near center ice")
        if dt >= 0.25 and dist <= 12.0 and y_edge < 34.0:
            add("behind_skater", "short travel long hole — likely body occlusion")
        if dt >= 0.20 and dist <= 18.0 and 20.0 <= y_edge < 38.0:
            add("far_blade_face", "carry-like hole mid-slot/boards")
        if not flags:
            add("near_boards" if y_edge >= 30 else "behind_skater", f"generic gap dt={dt:.2f}s")

        out.append({
            "frame_a": int(a["frame"]),
            "frame_b": int(b["frame"]),
            "t_a": float(a["t"]),
            "t_b": float(b["t"]),
            "dt_s": round(dt, 3),
            "dist_ft": round(dist, 1),
            "spd_mph": round(spd_mph, 1),
            "y_edge_ft": round(y_edge, 1),
            "flags": flags,
        })
    return out


def _attach_scenario_docs(events: dict, metrics: dict) -> tuple[dict, dict]:
    """Expand scenario id lists into full {id,situation,what_goes_wrong,address} docs."""
    import nhl_game_scenarios as GS
    idx = {s["id"]: s for s in GS.GAME_SCENARIOS}

    def expand(ids: list[str]) -> list[dict]:
        out = []
        for i in ids or []:
            s = idx.get(i)
            if s:
                out.append({
                    "id": s["id"],
                    "phase": s["phase"],
                    "situation": s["situation"],
                    "what_goes_wrong": s["what_goes_wrong"],
                    "address": s["address"],
                })
            else:
                out.append({"id": i, "situation": "(missing scenario)", "address": "add to nhl_game_scenarios.py"})
        return out

    ev_out = {}
    for name, meta in events.items():
        m = dict(meta)
        m["scenario_docs"] = expand(m.get("scenarios") or [])
        if "subtype_scenarios" in m:
            m["subtype_scenario_docs"] = {
                st: expand(ids) for st, ids in m["subtype_scenarios"].items()
            }
        ev_out[name] = m

    met_out = {}
    for name, meta in metrics.items():
        m = dict(meta)
        m["scenario_docs"] = expand(m.get("scenarios") or [])
        met_out[name] = m
    return ev_out, met_out


def classification_playbook() -> dict:
    """Every event + metric with attached scenarios (how to classify / disambiguate)."""
    ev, met = _attach_scenario_docs(EVENTS, METRICS)
    missing_ev = [k for k, v in ev.items() if not v.get("scenarios")]
    missing_met = [k for k, v in met.items() if not v.get("scenarios")]
    return {
        "events": ev,
        "metrics": met,
        "coverage": {
            "events_total": len(ev),
            "events_with_scenarios": len(ev) - len(missing_ev),
            "events_missing_scenarios": missing_ev,
            "metrics_total": len(met),
            "metrics_with_scenarios": len(met) - len(missing_met),
            "metrics_missing_scenarios": missing_met,
        },
    }


def knowledge_manifest() -> dict:
    """Full knowledge blob for analytics.json / QC reports."""
    import nhl_game_scenarios as GS
    playbook = classification_playbook()
    return {
        "rink": RINK,
        "roster": ROSTER,
        "events": playbook["events"],
        "metrics": playbook["metrics"],
        "classification_coverage": playbook["coverage"],
        "pass_vs_nonpass_rules": PASS_VS_NONPASS,
        "misclassifications": MISCLASSIFICATIONS,
        "misclassification_ids": list_misclassification_ids(),
        "game_scenarios": GS.scenario_manifest(),
        "models": MODELS,
        "version": "nhl_knowledge_v5",
    }
