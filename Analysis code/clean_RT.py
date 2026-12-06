"""Trial-level data cleaning with RT-only participant screening.

Default pipeline:
1. Apply a single-pass +/-3 sample SD filter to correct Search RTs within each
   participant_run x search_condition.
2. Exclude the second and subsequent WM trials in each consecutive WM sequence
   within a block, using the original full formal trial order.
3. Calculate each participant's mean Search RT from unique correct Search
   trials retained after trial-level cleaning, pooled across conditions with
   equal weight per retained trial.
4. Give each participant one equal-weight RT mean, calculate the group mean
   and sample SD once (ddof=1), and exclude the participant if their mean RT is
   strictly below or above the group mean +/-2.5 SD. Do not iterate or group
   participants by the counterbalancing code, condition_id.

Overall Search RT is the ONLY metric used for participant outlier screening.
Search accuracy and mean absolute WM error are reported descriptively; their
values or missingness do not exclude participants or affect RT thresholds.
A participant without a finite overall Search RT cannot be screened and is
separately marked missing_overall_search_rt and excluded from final outputs.
This missing-data exclusion is not counted as a +/-2.5 SD outlier.
With fewer than two finite participant RT means, or a zero group SD, no finite
RT mean is classified as an SD outlier.

Search accuracy uses eligible formal Search trials before RT trimming;
timeouts and noncorrect responses count as errors. Overall Search RT must not
be calculated from the overlapping rows in the four-group reporting table.
Consecutive WM exclusion is enabled by default. Set EXCLUDE_CONSECUTIVE_WM=False
or use --keep-consecutive-wm to disable it. Sequences reset at block boundaries.
No trial-level SD filter is applied to WM errors. Multiple formal sessions for
the same participant_id raise an error; select the session before running.

Key outputs:
- participant_qc_2_5sd.csv: participant RT thresholds/z scores, descriptive metrics, and
  exclusion reasons.
- participant_2_5sd_thresholds.csv: the fixed group RT threshold.
- excluded_participants.csv: excluded participants.
- all_trials_with_participant_qc.csv: audit table containing all participants.
Other pivot-table exports and model inputs contain retained participants only.
The wm_for_memtoolbox folder can be read directly by the modified two-component
MATLAB fitting script.

Install dependencies: python -m pip install pandas numpy
To run directly, edit INPUT_DIR below and then run this file.
Alternatively: python clean_RT.py --input-dir "D:\\your_data"

Original CSV files are not modified. WM trials are not filtered by correct==1,
and no +/-3 SD filter is applied to WM errors. condition_id is a counterbalancing
code; search_condition defines the RT-cleaning conditions used by this script.

Target suppression: on distractor-absent trials only, compare RTs when the
target is at the HPL versus the other three cardinal positions (1, 3, 5, 7).
The LPL category in target_prob excludes diagonal positions. Diagonal positions
(2, 4, 6, 8) are labeled Diagonal, receive a separate +/-3 SD filter, and remain
in the original-row exports. Use target_suppression_for_pivot.csv for this
analysis, with target_prob distinguishing HPL and LPL. Thresholds for absent
HPL, cardinal LPL, and Diagonal trials are calculated separately before
trimming; position categories are not selected after pooled RT cleaning.
On distractor-present trials, RTs are grouped by distractor_prob, targets may
occupy any of the eight positions, and the WM rules remain unchanged.

Four-group reporting: Diagonal, HPL, LPL, and LPL_including_Diagonal.
LPL contains only the other three cardinal positions. LPL_including_Diagonal
contains all seven positions other than the HPL.
Dedicated trial file: target_four_groups_for_pivot.csv.
Pivot table: rows = participant_run; columns = target_group;
values = mean of rt_ms_for_pivot.
Alternatively, target_four_groups_wide.csv provides one row per participant
run, with the four group means in separate columns.
Recalculate +/-3 SD thresholds for each group from eligible correct RTs before
trimming. The pooled group is not a concatenation of two already-cleaned groups.
The pooled group shares trials with LPL and Diagonal: these are overlapping
reporting groups, not mutually exclusive experimental conditions. Do not use
the long-table grand mean as an overall mean across unique trials.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
import sys

import numpy as np
import pandas as pd

# ====================== EDIT THESE SETTINGS ======================
INPUT_DIR = Path(r"C:\Users\hlqst\Desktop\博士论文素材稿\博士论文实验\jan’s ideas\实验2\data")
OUTPUT_DIR = None  # None: save to INPUT_DIR / "processed_trial3sd_subjectRT2_5sd"
FILE_PATTERN = "*.csv"
STD_MULTIPLIER = 3     # Set to 2.0 to use +/-2 SD.
PARTICIPANT_SD_MULTIPLIER = 2.5  # Participant level: overall Search RT outside the group mean +/-2.5 SD only.
EXCLUDE_CONSECUTIVE_WM = True   # Exclude consecutive WM trials; set False to retain them.
MIN_BLOCK_NUMBER = 1         # 1: all formal blocks; 2: mixed-task blocks 2-10 only.
SPLIT_BY_BLOCK_TYPE = False  # True: calculate separate thresholds for search_only and mixed blocks.
# Search only the specified folder; do not recurse or search alternative paths.
# ===========================================================

REQUIRED = {"participant_id", "session", "phase", "task", "block_number",
            "trial_number", "high_location_index", "target_pos",
            "distractor_present", "distractor_pos", "wm_probe_pos",
            "correct", "rt_ms", "wm_abs_error_deg"}
CARDINAL = [1, 3, 5, 7]
TARGET_SUPPRESSION_CONDITIONS = ["absent_target_HPL", "absent_target_LPL"]
SEARCH_CONDITIONS = ["absent_target_HPL", "absent_target_LPL",
                     "absent_target_Diagonal",
                     "present_distractor_HPL", "present_distractor_LPL"]
TARGET_REPORT_GROUPS = ["Diagonal", "HPL", "LPL", "LPL_including_Diagonal"]


def number(df, column):
    return pd.to_numeric(df[column], errors="coerce")


def flagged(df, column):
    if column not in df:
        return pd.Series(False, index=df.index)
    return df[column].astype(str).str.strip().str.lower().isin(["1", "1.0", "true", "yes"])


def label_and_clean(raw, n_sd=3.0, min_block=1, split_block_type=False):
    """Calculate sample SDs once per participant_run x search_condition; no iteration."""
    if not np.isfinite(n_sd) or n_sd <= 0:
        raise ValueError("STD_MULTIPLIER must be a finite number greater than 0.")
    missing = REQUIRED - set(raw.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df = raw.copy().reset_index(drop=True)
    if df[["participant_id", "session"]].apply(lambda s: s.astype(str).str.strip().eq("")).any().any():
        raise ValueError("participant_id or session is empty; processing stopped because the participant/run cannot be identified.")
    df["participant_run"] = df["participant_id"].astype(str) + "__" + df["session"].astype(str)
    task = df["task"].str.strip().str.lower()
    search, wm = task.eq("search"), task.eq("wm")
    formal = df["phase"].str.strip().str.lower().eq("formal")
    block = number(df, "block_number")
    in_blocks = block.ge(min_block)
    interrupted, simulated = flagged(df, "aborted"), flagged(df, "synthetic_response")
    scope = formal & in_blocks & ~interrupted & ~simulated
    high, target = number(df, "high_location_index"), number(df, "target_pos")
    distractor, present = number(df, "distractor_pos"), number(df, "distractor_present")
    probe, rt = number(df, "wm_probe_pos"), number(df, "rt_ms")
    correct, wm_error = number(df, "correct"), number(df, "wm_abs_error_deg")
    valid_high = high.isin(CARDINAL)
    valid_target = target.isin(range(1, 9))

    df["analysis_stage"] = np.where(block.eq(1), "search_only", "mixed")
    df["target_prob"] = ""
    df["target_is_cardinal"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    usable_target = search & valid_high & valid_target
    # Separate HPL and the other three cardinal LPL positions from the four diagonals.
    # Do not include diagonal trials when calculating LPL thresholds.
    df.loc[usable_target, "target_prob"] = np.select(
        [target[usable_target].eq(high[usable_target]), target[usable_target].isin(CARDINAL)],
        ["HPL", "LPL"], default="Diagonal")
    df.loc[usable_target, "target_is_cardinal"] = target[usable_target].isin(CARDINAL).astype(int)
    df["distractor_prob"] = ""
    df.loc[search & present.eq(0), "distractor_prob"] = "Absent"
    usable_distractor = search & valid_high & present.eq(1) & distractor.isin(CARDINAL)
    df.loc[usable_distractor, "distractor_prob"] = np.where(
        distractor[usable_distractor].eq(high[usable_distractor]), "HPL", "LPL")
    df["search_condition"] = ""
    no_distractor = usable_target & present.eq(0)
    with_distractor = usable_target & usable_distractor & target.ne(distractor)
    df.loc[no_distractor, "search_condition"] = "absent_target_" + df.loc[no_distractor, "target_prob"]
    df.loc[with_distractor, "search_condition"] = "present_distractor_" + df.loc[with_distractor, "distractor_prob"]
    df["wm_prob"] = ""
    usable_probe = wm & valid_high & probe.isin(CARDINAL)
    df.loc[usable_probe, "wm_prob"] = np.where(probe[usable_probe].eq(high[usable_probe]), "HPL", "LPL")
    df["analysis_condition"] = df["search_condition"]
    df.loc[usable_probe, "analysis_condition"] = "WM_" + df.loc[usable_probe, "wm_prob"]

    valid_rt = rt.gt(0) & np.isfinite(rt)
    base = (search & scope & df["search_condition"].isin(SEARCH_CONDITIONS)
            & correct.eq(1) & valid_rt & ~flagged(df, "response_timeout"))
    groups = ["participant_run", "search_condition"]
    if split_block_type:
        groups.append("analysis_stage")
    fitting = df.loc[base, groups].copy()
    fitting["_rt"] = rt[base]
    stats = fitting.groupby(groups, sort=False, dropna=False)["_rt"].agg(
        rt_group_n="count", rt_group_mean_ms="mean", rt_group_sd_ms="std")
    # pandas std uses ddof=1 (sample SD) by default; calculate once per group, without iterative trimming.
    stats["rt_lower_ms"] = stats["rt_group_mean_ms"] - n_sd * stats["rt_group_sd_ms"]
    stats["rt_upper_ms"] = stats["rt_group_mean_ms"] + n_sd * stats["rt_group_sd_ms"]
    lookup = pd.MultiIndex.from_frame(df[groups])
    for column in stats.columns:
        df[column] = stats[column].reindex(lookup).to_numpy()
    can_trim = df["rt_group_n"].ge(2) & df["rt_group_sd_ms"].gt(0)
    outlier = base & can_trim & (rt.lt(df["rt_lower_ms"]) | rt.gt(df["rt_upper_ms"]))
    # Do not trim when n<2 or SD=0, avoiding false outliers from floating-point rounding of identical RTs.
    # For n<2, sample SDs and thresholds remain missing in the threshold table.
    df["rt_is_3sd_outlier"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    df.loc[base, "rt_is_3sd_outlier"] = outlier[base].astype(int)
    include_rt = base & ~outlier
    df["rt_include_in_pivot"] = include_rt.astype(int)
    df["rt_excluded_from_pivot"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    df.loc[search, "rt_excluded_from_pivot"] = (~include_rt[search]).astype(int)
    df["rt_ms_for_pivot"] = rt.where(include_rt)
    # Target-suppression comparison only: distractor absent, correct, retained after RT cleaning, and a cardinal target position.
    # Diagonal trials may remain in general Search exports but are excluded from this dedicated dataset.
    include_target_suppression = include_rt & df["search_condition"].isin(TARGET_SUPPRESSION_CONDITIONS)
    df["target_suppression_include_in_pivot"] = include_target_suppression.astype(int)
    df["target_suppression_rt_ms_for_pivot"] = rt.where(include_target_suppression)
    reasons = pd.Series("", index=df.index)

    def add_reason(mask, reason):
        mask = search & mask
        reasons.loc[mask] = reasons.loc[mask].map(lambda s: f"{s};{reason}" if s else reason)

    add_reason(~formal, "not_formal")
    add_reason(~in_blocks, "outside_selected_blocks")
    add_reason(interrupted, "interrupted_trial")
    add_reason(simulated, "synthetic_trial")
    add_reason(~df["search_condition"].isin(SEARCH_CONDITIONS), "invalid_spatial_fields")
    add_reason(~correct.eq(1), "incorrect_or_missing_accuracy")
    add_reason(~valid_rt, "invalid_or_missing_rt")
    add_reason(flagged(df, "response_timeout"), "response_timeout")
    add_reason(outlier, "outside_sd_limits")
    df["rt_exclusion_reason"] = reasons
    # Missing correct values are expected for WM; do not apply Search accuracy filtering to WM trials.
    valid_wm = scope & usable_probe & wm_error.between(0, 90) & np.isfinite(wm_error)
    df["wm_include_in_pivot"] = valid_wm.astype(int)
    df["wm_abs_error_for_pivot"] = wm_error.where(valid_wm)
    df["selected_formal_trial"] = (formal & in_blocks).astype(int)
    threshold_table = stats.reset_index()
    threshold_table["sd_multiplier"] = n_sd
    threshold_table["sd_ddof"] = 1
    threshold_table["minimum_block"] = min_block
    threshold_table["sd_available"] = threshold_table["rt_group_sd_ms"].notna().astype(int)
    return df, threshold_table


def apply_wm_sequence_filter(cleaned, exclude_consecutive=True):
    """Identify consecutive trials in the original full formal sequence, not in WM-only or RT-filtered data."""
    df = cleaned.copy()
    formal = df["phase"].astype(str).str.strip().str.lower().eq("formal")
    task = df["task"].astype(str).str.strip().str.lower()
    trial, block = number(df, "trial_number"), number(df, "block_number")
    if (formal & (~np.isfinite(trial) | trial.lt(1) | trial.mod(1).ne(0)
                  | ~np.isfinite(block) | block.lt(1) | block.mod(1).ne(0))).any():
        raise ValueError("Formal trial_number and block_number values must be valid positive integers.")
    stream = df.loc[formal, ["participant_id", "session"]].copy()
    stream["_trial"] = trial[formal]
    stream["_block"] = block[formal]
    stream["_task"] = task[formal]
    if stream.duplicated(["participant_id", "session", "_trial"]).any():
        raise ValueError("Duplicate formal trial_number values found within a session.")
    for _, rows in stream.groupby(["participant_id", "session"], sort=False):
        if rows["_task"].eq("wm").any() and not rows["_task"].eq("search").any():
            raise ValueError("Run this script on the original Search+WM files, not on WM-only files.")
    stream = stream.sort_values(["participant_id", "session", "_trial"], kind="stable")
    grouped = stream.groupby(["participant_id", "session"], sort=False)
    previous_task = grouped["_task"].shift(1)
    previous_trial = grouped["_trial"].shift(1)
    previous_block = grouped["_block"].shift(1)
    repeated = (stream["_task"].eq("wm") & previous_task.eq("wm")
                & stream["_trial"].sub(previous_trial).eq(1)
                & stream["_block"].eq(previous_block))
    df["wm_excluded_consecutive"] = 0
    if exclude_consecutive:
        df.loc[stream.index, "wm_excluded_consecutive"] = repeated.astype(int).to_numpy()
    df["wm_was_consecutive_in_original_stream"] = 0
    df.loc[stream.index, "wm_was_consecutive_in_original_stream"] = repeated.astype(int).to_numpy()
    df["wm_sequence_keep"] = (task.eq("wm") & df["selected_formal_trial"].eq(1)
                              & df["wm_excluded_consecutive"].eq(0)).astype(int)
    df["wm_include_before_sequence_filter"] = df["wm_include_in_pivot"]
    keep = (df["wm_include_in_pivot"].eq(1) & df["wm_sequence_keep"].eq(1)
            & ~flagged(df, "response_timeout"))
    df["wm_include_in_pivot"] = keep.astype(int)
    df["wm_abs_error_for_pivot"] = number(df, "wm_abs_error_deg").where(keep)
    return df


def screen_participants(cleaned, n_sd=2.5):
    """Screen participants using overall Search RT only, with fixed two-sided limits.

    Accuracy and WM error are descriptive and never determine inclusion or the
    RT reference population. Missing RT is flagged separately from an outlier.
    Thresholds use one finite mean RT per participant and sample SD (ddof=1).
    """
    if not np.isfinite(n_sd) or n_sd <= 0:
        raise ValueError("PARTICIPANT_SD_MULTIPLIER must be a finite number greater than 0.")
    selected = cleaned.loc[cleaned["selected_formal_trial"].eq(1)].copy()
    sessions = selected.groupby("participant_id", sort=False)["session"].nunique()
    multiple = sessions.loc[sessions.gt(1)]
    if not multiple.empty:
        details = selected.loc[selected["participant_id"].isin(multiple.index),
                               ["participant_id", "session"]].drop_duplicates().to_dict("records")
        raise ValueError(f"Multiple formal sessions found for the same PID. Select the run to include first; sessions are not pooled automatically: {details}")
    records = []
    for pid, rows in selected.groupby("participant_id", sort=False):
        search = rows["task"].astype(str).str.strip().str.lower().eq("search")
        accuracy_rows = (search & ~flagged(rows, "aborted") & ~flagged(rows, "synthetic_response"))
        accuracy_values = number(rows.loc[accuracy_rows], "correct")
        # Include timeouts, missing responses, and other noncorrect responses in the accuracy denominator; exclude aborted/synthetic trials.
        accuracy_correct = accuracy_values.eq(1) & ~flagged(rows.loc[accuracy_rows], "response_timeout")
        rt = number(rows.loc[rows["rt_include_in_pivot"].eq(1)], "rt_ms")
        wm = number(rows.loc[rows["wm_include_in_pivot"].eq(1)], "wm_abs_error_deg")
        records.append({"participant_id": pid, "session": rows["session"].iloc[0],
            "participant_run": rows["participant_run"].iloc[0],
            "condition_id": rows["condition_id"].iloc[0] if "condition_id" in rows else "",
            "n_search_accuracy_trials": int(accuracy_rows.sum()),
            "n_search_correct": int(accuracy_correct.sum()),
            "n_search_accuracy_missing_or_nonbinary": int((~accuracy_values.isin([0, 1])).sum()),
            "n_search_rt_after_trial_3sd": len(rt),
            "n_wm_before_sequence": int(rows["wm_include_before_sequence_filter"].sum()),
            "n_wm_excluded_consecutive": int(rows["wm_excluded_consecutive"].sum()),
            "n_wm_after_trial_filters": len(wm),
            "overall_search_rt_ms": rt.mean(),
            "search_accuracy": accuracy_correct.mean() if len(accuracy_correct) else np.nan,
            "mean_wm_abs_error_deg": wm.mean()})
    if not records:
        raise ValueError("No formal records in the selected blocks are available for participant screening.")
    qc = pd.DataFrame(records)
    metric = "overall_search_rt_ms"
    rt_available = np.isfinite(qc[metric])
    values = qc.loc[rt_available, metric]
    average, sd = values.mean(), values.std(ddof=1)
    can_screen = len(values) >= 2 and np.isfinite(sd) and sd > 0
    lower, upper = average - n_sd * sd, average + n_sd * sd
    below = rt_available & qc[metric].lt(lower) if can_screen else pd.Series(False, index=qc.index)
    above = rt_available & qc[metric].gt(upper) if can_screen else pd.Series(False, index=qc.index)
    outlier = below | above

    # Descriptive completeness is retained for auditing, not for exclusions.
    descriptive_metrics = ["overall_search_rt_ms", "search_accuracy", "mean_wm_abs_error_deg"]
    qc["metrics_complete"] = np.isfinite(qc[descriptive_metrics]).all(axis=1).astype(int)
    qc["rt_metric_available"] = rt_available.astype(int)
    qc[f"{metric}_group_mean"] = average
    qc[f"{metric}_group_sd"] = sd
    qc[f"{metric}_lower"] = lower
    qc[f"{metric}_upper"] = upper
    qc[f"{metric}_z"] = (qc[metric] - average) / sd if can_screen else np.nan
    qc[f"{metric}_is_outlier"] = outlier.astype(int)
    qc["participant_exclusion_reason"] = np.where(rt_available, "", "missing_overall_search_rt")
    qc.loc[below, "participant_exclusion_reason"] = f"{metric}_below_{n_sd:g}sd"
    qc.loc[above, "participant_exclusion_reason"] = f"{metric}_above_{n_sd:g}sd"
    qc["participant_excluded_2_5sd"] = outlier.astype(int)
    qc["participant_excluded_missing_rt"] = (~rt_available).astype(int)
    qc["participant_include"] = (rt_available & ~outlier).astype(int)

    threshold = {"metric": metric, "n_reference_participants": len(values),
        "group_mean": average, "group_sample_sd": sd, "lower": lower, "upper": upper,
        "sd_multiplier": n_sd, "sd_ddof": 1, "tails": "two_sided",
        "iterative": False, "threshold_available": int(can_screen),
        "reference_population": "One finite overall Search RT mean per participant before any participant-level SD exclusion; accuracy and WM error do not affect the reference population."}
    return qc, pd.DataFrame([threshold])


def build_target_four_groups(cleaned, n_sd=3.0, min_block=1, split_block_type=False):
    """Report distractor-absent target RTs in four groups.

    Only this dedicated long table has overlapping rows; the original merged
    table does not duplicate trials. A nonmissing rt_is_3sd_outlier value
    identifies eligible correct RTs used in the original SD calculation,
    including flagged outliers. Thus, the pooled seven-position group is
    constructed before any SD trimming, without a second round of trimming.
    """
    if not np.isfinite(n_sd) or n_sd <= 0:
        raise ValueError("STD_MULTIPLIER must be a finite number greater than 0.")
    absent = cleaned["search_condition"].isin([
        "absent_target_HPL", "absent_target_LPL", "absent_target_Diagonal"])
    eligible = absent & cleaned["rt_is_3sd_outlier"].notna()
    identity = ["participant_run", "participant_id", "session", "condition_id",
                "phase", "task", "block_number", "trial_number", "analysis_stage",
                "high_location_index", "target_pos", "target_prob",
                "distractor_present", "correct", "rt_ms", "source_file", "source_data_row"]
    columns = [c for c in identity if c in cleaned]
    base = cleaned.loc[eligible, columns].copy()
    base["source_trial_row"] = np.flatnonzero(eligible.to_numpy()) + 1
    base["rt_ms"] = number(base, "rt_ms")
    parts = []
    for label in TARGET_REPORT_GROUPS:
        mask = (base["target_prob"].isin(["LPL", "Diagonal"])
                if label == "LPL_including_Diagonal" else base["target_prob"].eq(label))
        part = base.loc[mask].copy()
        part["target_group"] = label
        part["is_pooled_group"] = int(label == "LPL_including_Diagonal")
        parts.append(part)
    reported = pd.concat(parts, ignore_index=True)
    groups = ["participant_run", "target_group"]
    if split_block_type:
        groups.append("analysis_stage")
    stats = reported.groupby(groups, sort=False, dropna=False)["rt_ms"].agg(
        rt_group_n="count", rt_group_mean_ms="mean", rt_group_sd_ms="std")
    stats["rt_lower_ms"] = stats["rt_group_mean_ms"] - n_sd * stats["rt_group_sd_ms"]
    stats["rt_upper_ms"] = stats["rt_group_mean_ms"] + n_sd * stats["rt_group_sd_ms"]
    lookup = pd.MultiIndex.from_frame(reported[groups])
    for column in stats.columns:
        reported[column] = stats[column].reindex(lookup).to_numpy()
    can_trim = reported["rt_group_n"].ge(2) & reported["rt_group_sd_ms"].gt(0)
    outlier = can_trim & (reported["rt_ms"].lt(reported["rt_lower_ms"])
                          | reported["rt_ms"].gt(reported["rt_upper_ms"]))
    reported["rt_is_3sd_outlier"] = outlier.astype(int)
    reported["rt_include_in_pivot"] = (~outlier).astype(int)
    reported["rt_excluded_from_pivot"] = outlier.astype(int)
    reported["rt_ms_for_pivot"] = reported["rt_ms"].where(~outlier)
    reported["rt_exclusion_reason"] = np.where(outlier, "outside_sd_limits", "")
    thresholds = stats.reset_index()
    thresholds["sd_multiplier"] = n_sd
    thresholds["sd_ddof"] = 1
    thresholds["minimum_block"] = min_block
    thresholds["sd_available"] = thresholds["rt_group_sd_ms"].notna().astype(int)

    # Apply the optional stage-specific cleaning before summarizing selected blocks.
    # Average retained trials directly, rather than averaging position means.
    summary = reported.groupby(["participant_run", "target_group"], sort=False).agg(
        n_correct_rt_before_3sd=("rt_ms", "size"),
        n_3sd_outliers=("rt_is_3sd_outlier", "sum"),
        n_search_rt_retained=("rt_include_in_pivot", "sum"),
        mean_rt_ms_after_3sd=("rt_ms_for_pivot", "mean"))
    selected_runs = cleaned.loc[cleaned["selected_formal_trial"].eq(1), "participant_run"].drop_duplicates()
    grid = pd.MultiIndex.from_product([selected_runs, TARGET_REPORT_GROUPS],
                                     names=["participant_run", "target_group"])
    summary = summary.reindex(grid)
    for column in ["n_correct_rt_before_3sd", "n_3sd_outliers", "n_search_rt_retained"]:
        summary[column] = summary[column].fillna(0).astype(int)
    wide = summary["mean_rt_ms_after_3sd"].unstack("target_group").reindex(columns=TARGET_REPORT_GROUPS)
    wide.columns.name = None
    summary = summary.reset_index()
    wide = wide.reset_index()
    metadata_columns = [c for c in ["participant_run", "participant_id", "session", "condition_id"] if c in cleaned]
    metadata = cleaned[metadata_columns].drop_duplicates("participant_run")
    summary = summary.merge(metadata, on="participant_run", how="left", validate="many_to_one")
    wide = metadata.merge(wide, on="participant_run", how="right", validate="one_to_one")
    return reported, thresholds, summary, wide


def process_folder(input_dir, output_dir=None, pattern=FILE_PATTERN,
                   n_sd=STD_MULTIPLIER, min_block=MIN_BLOCK_NUMBER,
                   split_block_type=SPLIT_BY_BLOCK_TYPE,
                   participant_sd=PARTICIPANT_SD_MULTIPLIER,
                   exclude_consecutive_wm=EXCLUDE_CONSECUTIVE_WM):
    input_dir = Path(input_dir).expanduser().resolve()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input folder does not exist: {input_dir}\nEdit INPUT_DIR; this script does not search other folders.")
    if "/" in pattern or "\\" in pattern:
        raise ValueError("FILE_PATTERN must be a filename wildcard without a directory path; only files directly inside INPUT_DIR are read.")
    output_dir = Path(output_dir).expanduser().resolve() if output_dir else input_dir / "processed_trial3sd_subjectRT2_5sd"
    if output_dir == input_dir:
        raise ValueError("The output folder must differ from the raw-data folder to prevent overwriting or repeated reading.")
    paths = sorted(input_dir.glob(pattern))  # Read only files directly inside the specified folder.
    if not paths:
        raise FileNotFoundError(f"No files matching {pattern!r} were found in the specified folder: {input_dir}")
    frames, log, hashes = [], [], {}
    for path in paths:
        if not path.is_file():
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in hashes:
            log.append({"source_file": path.name, "status": "skipped_identical_file",
                        "detail": hashes[digest]})
            continue
        try:
            raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
            raw.columns = raw.columns.str.strip()
            missing = REQUIRED - set(raw.columns)
            if missing:
                log.append({"source_file": path.name, "status": "skipped_wrong_schema",
                            "detail": "Missing: " + ", ".join(sorted(missing))})
                continue
            if "rt_is_3sd_outlier" in raw or "wm_excluded_consecutive" in raw:
                log.append({"source_file": path.name, "status": "skipped_already_processed", "detail": ""})
                continue
            if raw.empty:
                log.append({"source_file": path.name, "status": "skipped_empty_file", "detail": ""})
                continue
            raw["source_file"] = path.name
            raw["source_data_row"] = np.arange(1, len(raw) + 1)
            frames.append(raw)
            hashes[digest] = path.name
            log.append({"source_file": path.name, "status": "loaded", "detail": "", "input_rows": len(raw)})
        except Exception as error:
            log.append({"source_file": path.name, "status": "read_error", "detail": str(error)})
    output_dir.mkdir(parents=True, exist_ok=True)

    def save(frame, name):
        frame.to_csv(output_dir / name, index=False, encoding="utf-8-sig")

    save(pd.DataFrame(log), "processing_log.csv")
    if not frames:
        raise ValueError(f"No processable raw-trial CSV files were found. See {output_dir / 'processing_log.csv'}")
    merged = pd.concat(frames, ignore_index=True, sort=False).fillna("")
    # Keep different sessions under the same PID as distinct runs at this stage; do not count duplicate trials within a session more than once.
    key = ["participant_id", "session", "phase", "trial_number"]
    duplicate = merged.duplicated(key, keep=False)
    if duplicate.any():
        original_columns = [c for c in merged.columns if c not in ["source_file", "source_data_row"]]
        conflicts = []
        for _, group in merged.loc[duplicate].groupby(key, sort=False, dropna=False):
            if len(group[original_columns].drop_duplicates()) > 1:
                conflicts.append(group)
        if conflicts:
            save(pd.concat(conflicts, ignore_index=True), "conflicting_duplicate_trials.csv")
            raise ValueError("Conflicting duplicate trials found within a session. Saved conflicting_duplicate_trials.csv; retain only the final raw file for that run and rerun.")
        before = len(merged)
        merged = merged.drop_duplicates(key, keep="first").reset_index(drop=True)
        log.append({"source_file": "", "status": "removed_identical_trial_copies",
                    "detail": str(before - len(merged))})
    cleaned, thresholds = label_and_clean(merged, n_sd, min_block, split_block_type)
    cleaned = apply_wm_sequence_filter(cleaned, exclude_consecutive_wm)
    qc, subject_thresholds = screen_participants(cleaned, participant_sd)
    save(qc, "participant_qc_2_5sd.csv")
    save(subject_thresholds, "participant_2_5sd_thresholds.csv")
    save(qc.loc[qc["participant_include"].eq(0)], "excluded_participants.csv")
    save(qc.loc[qc["participant_include"].eq(1)], "included_participants.csv")
    qc_flags = ["participant_id", "participant_include", "participant_excluded_2_5sd",
                "participant_excluded_missing_rt", "participant_exclusion_reason"]
    cleaned = cleaned.merge(qc[qc_flags], on="participant_id", how="left", validate="many_to_one")
    save(cleaned, "all_trials_with_participant_qc.csv")
    fitting = output_dir / "wm_for_memtoolbox"
    fitting.mkdir(exist_ok=True)
    for path in fitting.glob("retained_wm_*.csv"):
        path.unlink()  # Remove previous fitting inputs generated by this script, including when no participants pass the current screening.
    # Original data and the audit table retain all participants; all subsequent pivot-table exports, summaries, and model inputs use the same inclusion list.
    cleaned = cleaned.loc[cleaned["participant_include"].eq(1)].copy()
    if cleaned.empty:
        raise ValueError("No participants passed screening. Review the saved participant QC table and full audit table.")
    save(cleaned, "merged_all_trials_labeled.csv")
    save(cleaned.loc[cleaned["rt_include_in_pivot"].eq(1)], "search_rt_for_pivot.csv")
    save(cleaned.loc[cleaned["target_suppression_include_in_pivot"].eq(1)], "target_suppression_for_pivot.csv")
    save(cleaned.loc[cleaned["wm_include_in_pivot"].eq(1)], "wm_for_pivot.csv")
    save(thresholds, "rt_3sd_thresholds.csv")
    four, four_thresholds, four_summary, four_wide = build_target_four_groups(
        cleaned, n_sd, min_block, split_block_type)
    save(four, "target_four_groups_all_eligible.csv")
    save(four.loc[four["rt_include_in_pivot"].eq(1)], "target_four_groups_for_pivot.csv")
    save(four_thresholds, "target_four_groups_3sd_thresholds.csv")
    save(four_summary, "target_four_groups_summary.csv")
    save(four_wide, "target_four_groups_wide.csv")
    # Export only valid WM trials from retained participants to the dedicated fitting folder, preserving the original angle, array, and filter columns required by MATLAB.
    for (pid, session), group in cleaned.loc[cleaned["wm_include_in_pivot"].eq(1)].groupby(
            ["participant_id", "session"], sort=False):
        tag = re.sub(r"[^A-Za-z0-9_-]", "_", str(pid))[:64]
        token = hashlib.sha256(json.dumps([str(pid), str(session)]).encode()).hexdigest()[:16]
        group.sort_values("trial_number", key=lambda s: pd.to_numeric(s, errors="coerce")).to_csv(
            fitting / f"retained_wm_{tag}_{token}.csv", index=False, encoding="utf-8-sig")

    summaries = []
    selected = cleaned.loc[cleaned["selected_formal_trial"].eq(1) & cleaned["analysis_condition"].ne("")]
    for (run, condition), group in selected.groupby(["participant_run", "analysis_condition"], sort=False):
        search = group["task"].str.strip().str.lower().eq("search")
        performance_rows = ~flagged(group, "aborted") & ~flagged(group, "synthetic_response")
        accuracy_trials = group.loc[search & performance_rows]
        search_accuracy = ((number(accuracy_trials, "correct").eq(1)
                            & ~flagged(accuracy_trials, "response_timeout")).mean()
                           if len(accuracy_trials) else np.nan)
        row = {"participant_run": run, "participant_id": group["participant_id"].iloc[0],
               "session": group["session"].iloc[0], "condition_id": group.get("condition_id", pd.Series([""])).iloc[0],
               "task": group["task"].iloc[0], "analysis_condition": condition, "n_trials": len(group),
               "search_accuracy": search_accuracy,
               "n_correct_rt_before_3sd": group["rt_is_3sd_outlier"].notna().sum(),
               "n_3sd_outliers": group["rt_is_3sd_outlier"].eq(1).sum(),
               "n_search_rt_retained": group["rt_include_in_pivot"].sum(),
               "mean_rt_ms_after_3sd": group["rt_ms_for_pivot"].mean(),
               "n_wm_retained": group["wm_include_in_pivot"].sum(),
               "mean_wm_abs_error_deg": group["wm_abs_error_for_pivot"].mean()}
        summaries.append(row)
    summary_table = pd.DataFrame(summaries)
    save(summary_table, "participant_condition_summary.csv")
    if "analysis_condition" in summary_table:
        target_summary = summary_table.loc[summary_table["analysis_condition"].isin(TARGET_SUPPRESSION_CONDITIONS)]
    else:
        target_summary = summary_table.copy()
    save(target_summary, "target_suppression_summary.csv")
    runs = []
    for run, group in cleaned.groupby("participant_run", sort=False):
        formal = group.loc[group["phase"].str.strip().str.lower().eq("formal")]
        complete_numbers = set(number(formal, "trial_number").dropna()) == set(range(1, 849))
        runs.append({"participant_run": run, "participant_id": group["participant_id"].iloc[0],
                     "session": group["session"].iloc[0], "n_formal_records": len(formal),
                     "formal_trial_numbers_1_to_848_present": int(complete_numbers),
                     "n_interrupted_trials": int(flagged(formal, "aborted").sum()),
                     "n_search_rt_retained": int(group["rt_include_in_pivot"].sum()),
                     "n_wm_retained": int(group["wm_include_in_pivot"].sum()),
                     "note": "Trial coverage only; does not verify final questions or server completion."})
    run_table = pd.DataFrame(runs)
    run_table["n_sessions_for_this_participant"] = run_table.groupby("participant_id")["session"].transform("nunique")
    save(run_table, "run_summary.csv")
    save(pd.DataFrame(log), "processing_log.csv")
    (output_dir / "analysis_settings.json").write_text(json.dumps({
        "input_dir": str(input_dir), "output_dir": str(output_dir), "pattern": pattern,
        "std_multiplier": n_sd, "sd_ddof": 1, "iterative_trimming": False,
        "participant_sd_multiplier": participant_sd,
        "participant_screening_tails": "two_sided",
        "participant_screening_metrics": ["overall_search_rt_ms"],
        "descriptive_only_metrics": ["search_accuracy", "mean_wm_abs_error_deg"],
        "participant_screening_rule": "Exclude the entire participant only when their overall Search RT is outside the fixed group mean +/- participant_sd * sample SD. Search accuracy and WM error are descriptive only. Participants without finite overall Search RT are excluded separately as missing_overall_search_rt, not as SD outliers.",
        "participant_threshold_population": "All participants with finite overall Search RT, one equal-weight RT mean per PID before any participant SD exclusion; no iterative removal and no grouping by counterbalancing code. Accuracy and WM error availability do not affect this population.",
        "search_accuracy_definition": "All selected formal nonsynthetic/nonaborted Search trials BEFORE RT cleaning; only correct==1 and no timeout count as correct. Missing/noncorrect responses remain in the denominator.",
        "overall_search_rt_definition": "Trial-weighted mean of unique correct Search trials retained after condition-specific trial-level SD cleaning; not a mean of condition means and not the four-group duplicated report table.",
        "overall_wm_error_definition": "Trial-weighted mean absolute orientation error over all valid WM positions after the selected sequence rule; no trial-level error SD trimming.",
        "exclude_consecutive_wm": exclude_consecutive_wm,
        "consecutive_wm_rule": "Based on the original complete formal sequence, reset each block, numeric trial_number difference must equal 1; three WM in a row retain only the first.",
        "all_final_outputs_use_same_included_participants": True,
        "wm_fitting_input_directory": str(fitting),
        "minimum_block": min_block, "split_by_block_type": split_block_type,
        "rt_grouping": ["participant_run", "search_condition"] + (["analysis_stage"] if split_block_type else []),
        "target_HPL_definition": "Target at the high-probability distractor location, one of [1, 3, 5, 7].",
        "target_LPL_definition": "Only the other 3 cardinal target positions in [1, 3, 5, 7]; diagonal positions are excluded.",
        "target_Diagonal_definition": "Target positions [2, 4, 6, 8], labeled Diagonal, retained and trimmed in a separate absent-target group.",
        "target_suppression_conditions": TARGET_SUPPRESSION_CONDITIONS,
        "target_suppression_trial_file": "target_suppression_for_pivot.csv",
        "target_suppression_summary_file": "target_suppression_summary.csv",
        "target_suppression_comparison": "Distractor absent only: HPL versus the other 3 cardinal LPL positions, after separate within-condition RT trimming.",
        "target_four_groups": TARGET_REPORT_GROUPS,
        "target_four_groups_trial_file": "target_four_groups_for_pivot.csv",
        "target_four_groups_wide_file": "target_four_groups_wide.csv",
        "target_four_groups_pivot": {"rows": "participant_run", "columns": "target_group", "values": "mean of rt_ms_for_pivot"},
        "target_four_groups_pooling": "LPL_including_Diagonal pools the other 3 cardinal and 4 diagonal positions; thresholds are recalculated from all eligible correct RT before any SD trimming.",
        "target_four_groups_overlap": "LPL_including_Diagonal reuses LPL and Diagonal trials. These are overlapping reporting groups, not four mutually exclusive conditions. Do not use long-table grand totals as unique trial counts or overall means.",
        "present_distractor_target_positions": "All 8 valid target positions retained, with target != distractor; original distractor-group trimming unchanged.",
        "wm_trimming": "No RT/absolute-error SD trimming; no correct==1 filter.",
        "participant_sessions_are_not_automatically_pooled": True}, ensure_ascii=False, indent=2), encoding="utf-8")
    result = {"output_dir": str(output_dir), "participant_runs": len(run_table),
              "participants_before_qc": len(qc),
              "participants_excluded_rt_2_5sd": int(qc["participant_excluded_2_5sd"].sum()),
              "participants_excluded_missing_rt": int(qc["participant_excluded_missing_rt"].sum()),
              "participants_excluded_total": int(qc["participant_include"].eq(0).sum()),
              "participants_included": int(qc["participant_include"].sum()),
              "merged_rows": len(cleaned), "search_rt_retained": int(cleaned["rt_include_in_pivot"].sum()),
              "target_suppression_rt_retained": int(cleaned["target_suppression_include_in_pivot"].sum()),
              "target_four_group_report_rows_retained": int(four["rt_include_in_pivot"].sum()),
              "search_rt_3sd_outliers": int(cleaned["rt_is_3sd_outlier"].eq(1).sum()),
              "wm_retained": int(cleaned["wm_include_in_pivot"].sum())}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--pattern", default=FILE_PATTERN)
    parser.add_argument("--std", type=float, default=STD_MULTIPLIER)
    parser.add_argument("--min-block", type=int, default=MIN_BLOCK_NUMBER)
    parser.add_argument("--split-block-type", action="store_true", default=SPLIT_BY_BLOCK_TYPE)
    parser.add_argument("--participant-std", type=float, default=PARTICIPANT_SD_MULTIPLIER)
    parser.add_argument("--keep-consecutive-wm", action="store_true",
                        help="Retain consecutive WM trials for analyses without sequence filtering. Consecutive WM exclusion is enabled by default.")
    args = parser.parse_args()
    if args.min_block < 1 or args.min_block > 10:
        parser.error("--min-block must be between 1 and 10.")
    process_folder(args.input_dir, args.output_dir, args.pattern, args.std, args.min_block, args.split_block_type,
                   args.participant_std, EXCLUDE_CONSECUTIVE_WM and not args.keep_consecutive_wm)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nProcessing failed: {error}", file=sys.stderr)
        sys.exit(1)
