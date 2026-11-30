import pandas as pd
import glob
import os
import re
from scipy.signal import butter, filtfilt
import numpy as np
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt

# ---------- Load individual .txt file ---------- 
def load_new_format_txt(file_path):
    """
    Loads angular momentum data from a .txt file into WBAM and segment DataFrames.
    Returns wbam_df and segment_df with standardized structure.
    """
    filename = os.path.basename(file_path)
    match = re.match(r"(pp\d+)_(\d+)\.txt", filename)
    if not match:
        raise ValueError("Filename must be like 'ppX_00Y.txt'")
    participant, trial = match.groups()
    trial = int(trial.lstrip("0"))

    df = pd.read_csv(file_path, skiprows=4, sep="\t")
    df.dropna(axis=1, how="all", inplace=True)
    df.rename(columns={df.columns[0]: "Frame"}, inplace=True)

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    segment_labels = lines[1].strip().split("\t")[1:]  # skip "ITEM"

    reshaped_data = []
    for i in range(0, len(segment_labels), 3):
        raw_label = segment_labels[i]
        segment = raw_label.replace("Normalized_", "")
        if raw_label == "NORMALIZED_WBAM":
            segment = "WBAM"

        x_col, y_col, z_col = df.columns[i + 1], df.columns[i + 2], df.columns[i + 3]
        temp_df = df[["Frame", x_col, y_col, z_col]].copy()
        temp_df.columns = ["Frame", "X", "Y", "Z"]
        temp_df["Participant"] = participant
        temp_df["Trial"] = trial
        temp_df["Segment"] = segment
        reshaped_data.append(temp_df)

    full_df = pd.concat(reshaped_data, ignore_index=True)
    wbam_df = full_df[full_df["Segment"] == "WBAM"].copy()
    segment_df = full_df[full_df["Segment"] != "WBAM"].copy()

    return wbam_df, segment_df


# ---------- Load all .txt files in a folder ----------
def load_all_txt_files(folder_path):
    """
    Loads all .txt files and returns merged wbam_df and segment_df.
    """
    txt_files = glob.glob(os.path.join(folder_path, "*.txt"))
    all_wbam = []
    all_segments = []

    for file_path in txt_files:
        try:
            wbam, segments = load_new_format_txt(file_path)
            all_wbam.append(wbam)
            all_segments.append(segments)
        except Exception as e:
            print(f"Error with {file_path}: {e}")

    wbam_df = pd.concat(all_wbam, ignore_index=True)
    segment_df = pd.concat(all_segments, ignore_index=True)

    return wbam_df, segment_df


# ---------- Set folder path and run ----------
# Replace this with your local folder path
folder_path = "Sidestep angular momentum data files"
wbam_df, segment_df = load_all_txt_files(folder_path)

events_df = pd.read_csv("Sidestep angular momentum data files/Computation_relavants.csv")

PREPARATION_FRAMES = 60
RECOVERY_FRAMES = 60

def assign_sidestep_phase(row, event_data):
    """
    Determines the phase (Preparation, Sidestep, Recovery) for each frame.
    
    Parameters:
    - row: The current row in WBAM or segment data.
    - event_data: DataFrame containing event frames for the participant & trial.

    Returns:
    - String indicating the movement phase ("Preparation", "Sidestep", "Recovery", "Outside")
    """
    participant = row["Participant"]
    trial = row["Trial"]
    frame = row["Frame"]

    event_row = event_data[(event_data["Participant"] == participant) & (event_data["Trial"] == trial)]

    if event_row.empty:
        return "Outside" 

    footstrike_ic = int(event_row["FootStrike_IC"].values[0])
    footoff_opp = int(event_row["FootOff_OPP"].values[0])

    if frame < footstrike_ic - PREPARATION_FRAMES:
        return "Outside" 
    elif footstrike_ic - PREPARATION_FRAMES <= frame < footstrike_ic:
        return "Preparation"
    elif footstrike_ic <= frame <= footoff_opp:
        return "Sidestep"
    elif footoff_opp < frame <= footoff_opp + RECOVERY_FRAMES:
        return "Recovery"
    else:
        return "Outside" 

wbam_df["Phase"] = wbam_df.apply(lambda row: assign_sidestep_phase(row, events_df), axis=1)
segment_df["Phase"] = segment_df.apply(lambda row: assign_sidestep_phase(row, events_df), axis=1)

# Count frames per phase in WBAM data
phase_counts = (
    wbam_df.groupby(["Participant", "Trial", "Phase"])["Frame"]
    .count()
    .unstack(fill_value=0)  
    .reset_index()
)

# Compute total frames across all three phases
phase_counts["Total_Frames"] = (
    phase_counts.get("Preparation", 0) + 
    phase_counts.get("Sidestep", 0) + 
    phase_counts.get("Recovery", 0)
)

max_sidestep_frames = phase_counts["Sidestep"].max()
print(
    f"Max number of frames for the sidestep phase is {max_sidestep_frames}"
    )

CUTOFF_FREQ = 6
SAMPLING_RATE = 60
FILTER_ORDER = 4

def butter_lowpass_filter(data, cutoff=CUTOFF_FREQ, fs=SAMPLING_RATE, order=FILTER_ORDER):
    """
    Apply a Butterworth low-pass filter to the given data.
    
    Parameters:
    - data: The signal to filter (numpy array).
    - cutoff: The cutoff frequency in Hz.
    - fs: Sampling frequency (frame rate), typically 60 Hz.
    - order: Order of the Butterworth filter.
    
    Returns:
    - Filtered signal (numpy array).
    """
    nyquist = 0.5 * fs  # Nyquist frequency
    normal_cutoff = cutoff / nyquist  # Convert to Nyquist domain
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return filtfilt(b, a, data)  # Apply zero-phase filtering

# remove all NA values that are not in the sidestep phase
wbam_df_mask = (~pd.isnull(wbam_df).any(axis=1)) | (wbam_df["Phase"] == "Sidestep")
segment_df_mask = (~pd.isnull(segment_df).any(axis=1)) | (segment_df["Phase"] == "Sidestep")
wbam_df_filt = wbam_df[wbam_df_mask].copy()
segment_df_filt = segment_df[segment_df_mask].copy()

assert not pd.isnull(wbam_df_filt).any().any()
assert not pd.isnull(segment_df_filt).any().any()


wbam_df_filt[["X", "Y", "Z"]] = wbam_df_filt.groupby(["Participant", "Trial"])[["X", "Y", "Z"]].transform(
    lambda col: butter_lowpass_filter(col.to_numpy())
)

segment_df_filt[["X", "Y", "Z"]] = segment_df_filt.groupby(["Participant", "Trial", "Segment"])[["X", "Y", "Z"]].transform(
    lambda col: butter_lowpass_filter(col.to_numpy())
)

TARGET_SIDESTEP_FRAMES = max_sidestep_frames

def extract_and_interpolate(df):
    """
    Extracts the three movement phases and interpolates the Sidestep phase to a fixed number of frames.

    Parameters:
    - df: DataFrame containing a single trial's data
    
    Returns:
    - DataFrame with combined original Preparation, interpolated Sidestep, and Recovery phases
    """
    preparation_df = df[df["Phase"] == "Preparation"].copy()
    sidestep_df = df[df["Phase"] == "Sidestep"].copy()
    recovery_df = df[df["Phase"] == "Recovery"].copy()

    if len(preparation_df) != PREPARATION_FRAMES or len(recovery_df) != RECOVERY_FRAMES:
        print(f"Warning: Incorrect frame count for {df['Participant'].iloc[0]}, Trial {df['Trial'].iloc[0]}")
        return None  

    if sidestep_df.empty:
        print(f"Warning: No sidestep data for {df['Participant'].iloc[0]}, Trial {df['Trial'].iloc[0]}")
        return None  

    original_frames = np.linspace(0, len(sidestep_df) - 1, len(sidestep_df))
    target_frames = np.linspace(0, len(sidestep_df) - 1, TARGET_SIDESTEP_FRAMES)

    interp_x = interp1d(original_frames, sidestep_df["X"], kind="linear")
    interp_y = interp1d(original_frames, sidestep_df["Y"], kind="linear")
    interp_z = interp1d(original_frames, sidestep_df["Z"], kind="linear")

    sidestep_interp_df = pd.DataFrame({
        "Frame": np.arange(PREPARATION_FRAMES, PREPARATION_FRAMES + TARGET_SIDESTEP_FRAMES),
        "X": interp_x(target_frames),
        "Y": interp_y(target_frames),
        "Z": interp_z(target_frames),
        "Participant": sidestep_df["Participant"].iloc[0],
        "Trial": sidestep_df["Trial"].iloc[0],
        "Segment": sidestep_df["Segment"].iloc[0],
        "Phase": "Sidestep"
    })

    preparation_df["Frame"] = np.arange(0, PREPARATION_FRAMES)
    recovery_df["Frame"] = np.arange(PREPARATION_FRAMES + TARGET_SIDESTEP_FRAMES, PREPARATION_FRAMES + TARGET_SIDESTEP_FRAMES + RECOVERY_FRAMES)
    combined_df = pd.concat([preparation_df, sidestep_interp_df, recovery_df], ignore_index=True)

    return combined_df

wbam_interpolated = wbam_df_filt.groupby(["Participant", "Trial"]).apply(extract_and_interpolate).reset_index(drop=True)
segment_interpolated = segment_df_filt.groupby(["Participant", "Trial", "Segment"]).apply(extract_and_interpolate).reset_index(drop=True)
print(wbam_interpolated.tail())



def get_participant_averaged_values(df):
    meaned_signals = []
    phases = ["Preparation", "Sidestep", "Recovery"]
    for participant in df["Participant"].unique():
        temp_df = df[(df["Participant"]==participant) & (df["Phase"].isin(phases))]
        mean_signal = temp_df.groupby(["Frame", "Segment"])[["X", "Y", "Z"]].mean().reset_index()
        combined = pd.merge(mean_signal, temp_df[["Phase", "Frame", "Participant", "Segment"]], on=["Frame", "Segment"], how="left").drop_duplicates()
        meaned_signals.append(combined)
    
    return pd.concat(meaned_signals, axis=0, ignore_index=True)

wbam_averaged = get_participant_averaged_values(wbam_interpolated)
segment_averaged = get_participant_averaged_values(segment_interpolated)



events_df["Stance_IC"] = events_df["FootOff_IC"] - events_df["FootStrike_IC"]
events_df["Stance_OPP"] = events_df["FootOff_OPP"] - events_df["FootStrike_OPP"]
events_df["Sidestep_Duration"] = events_df["FootOff_OPP"] - events_df["FootStrike_IC"]

events_df["Stance_IC_%"] = (events_df["Stance_IC"] / events_df["Sidestep_Duration"]) * 100
events_df["Stance_OPP_%"] = (events_df["Stance_OPP"] / events_df["Sidestep_Duration"]) * 100

avg_stance_ic_pct = events_df["Stance_IC_%"].mean()
avg_stance_opp_pct = events_df["Stance_OPP_%"].mean()

print(f"\nAverage % of Sidestep spent in Stance_IC (initial contact foot): {avg_stance_ic_pct:.1f}%")
print(f"Average % of Sidestep spent in Stance_OPP (opposite foot): {avg_stance_opp_pct:.1f}%")


# ============================================================
# Revised Figure 2: participant trajectories + 95% bootstrap CI
# ============================================================
# Figure 2 is based on participant-level mean trajectories (wbam_averaged),
# not on 40 trials treated as independent observations.
#
# Display coordinate:
#   Preparation: -1 to 0 (fixed 1-s window)
#   Sidestep:     0 to 1 (0-100% normalized sidestep phase)
#   Recovery:     1 to 2 (fixed 1-s window)
#
# IMPORTANT: this composite x-coordinate is for visualization only. The
# time-normalized sidestep phase is NOT interpreted as physical seconds.

FIGURE2_BOOTSTRAP_REPLICATES = 2000
FIGURE2_BOOTSTRAP_SEED = 20260922


def add_figure2_phase_coordinate(df):
    """
    Add a composite plotting coordinate for revised Figure 2.

    Preparation is the fixed 1-s window before left foot strike and is shown
    from -1 to 0. The sidestep is time-normalized and shown from 0 to 1,
    corresponding to 0-100% of the sidestep phase. Recovery is the fixed
    1-s window after right toe-off and is shown from 1 to 2.

    The resulting coordinate is a display coordinate, not a continuous
    physical-time axis across the full movement.
    """
    output = df.copy()
    output["Plot_X"] = np.nan

    sidestep_start_frame = PREPARATION_FRAMES
    recovery_start_frame = PREPARATION_FRAMES + TARGET_SIDESTEP_FRAMES

    # Preparation: native 60-Hz frames, fixed 1-s window.
    prep_mask = output["Phase"] == "Preparation"
    output.loc[prep_mask, "Plot_X"] = (
        output.loc[prep_mask, "Frame"] - PREPARATION_FRAMES
    ) / PREPARATION_FRAMES

    # Sidestep: explicitly map interpolated frames to 0-100% phase.
    sidestep_mask = output["Phase"] == "Sidestep"
    if TARGET_SIDESTEP_FRAMES <= 1:
        raise ValueError("TARGET_SIDESTEP_FRAMES must be > 1.")

    output.loc[sidestep_mask, "Plot_X"] = (
        output.loc[sidestep_mask, "Frame"] - sidestep_start_frame
    ) / (TARGET_SIDESTEP_FRAMES - 1)

    # Recovery: native 60-Hz frames, fixed 1-s window after right toe-off.
    # The first recovery sample is plotted just after x=1.
    recovery_mask = output["Phase"] == "Recovery"
    output.loc[recovery_mask, "Plot_X"] = (
        1.0
        + (
            output.loc[recovery_mask, "Frame"]
            - recovery_start_frame
            + 1
        ) / RECOVERY_FRAMES
    )

    return output


def participant_bootstrap_waveform_ci(
    participant_waveforms,
    axis,
    n_bootstrap=FIGURE2_BOOTSTRAP_REPLICATES,
    seed=FIGURE2_BOOTSTRAP_SEED
):
    """
    Calculate pointwise 95% participant-bootstrap confidence intervals around
    the group mean waveform.

    Parameters
    ----------
    participant_waveforms : DataFrame
        Must contain participant-level mean trajectories, i.e. one value per
        participant, phase, and frame. For this script, use wbam_averaged.
    axis : str
        One of "X", "Y", or "Z".
    n_bootstrap : int
        Number of participant-level bootstrap resamples.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    DataFrame
        Phase/frame-specific 2.5th and 97.5th percentile confidence limits.
    """
    required_columns = {"Participant", "Phase", "Frame", axis}
    missing_columns = required_columns.difference(participant_waveforms.columns)
    if missing_columns:
        raise ValueError(
            f"Missing required columns for Figure 2 bootstrap: {sorted(missing_columns)}"
        )

    wide = participant_waveforms.pivot_table(
        index="Participant",
        columns=["Phase", "Frame"],
        values=axis,
        aggfunc="mean"
    )

    if wide.shape[0] < 2:
        raise ValueError("At least two participants are required for bootstrap CIs.")

    # All participants should contribute the same normalized waveform positions.
    if wide.isna().any().any():
        missing_by_participant = wide.isna().sum(axis=1)
        raise ValueError(
            "Participant-level Figure 2 waveforms contain missing phase/frame "
            "positions. Inspect participants with missing values:\n"
            f"{missing_by_participant[missing_by_participant > 0]}"
        )

    values = wide.to_numpy(dtype=float)
    n_participants = values.shape[0]
    rng = np.random.default_rng(seed)

    bootstrap_means = np.empty(
        (n_bootstrap, values.shape[1]),
        dtype=float
    )

    for b in range(n_bootstrap):
        sampled_indices = rng.integers(
            low=0,
            high=n_participants,
            size=n_participants
        )
        bootstrap_means[b, :] = values[sampled_indices, :].mean(axis=0)

    lower = np.percentile(bootstrap_means, 2.5, axis=0)
    upper = np.percentile(bootstrap_means, 97.5, axis=0)

    return pd.DataFrame({
        "Phase": wide.columns.get_level_values("Phase"),
        "Frame": wide.columns.get_level_values("Frame"),
        "CI_lower": lower,
        "CI_upper": upper,
    })


def prepare_figure2_event_timing(event_data):
    """
    Summarize intermediate event timing within the sidestep phase.

    Event percentages are first calculated for every trial. To keep the
    participant as the biological sampling unit for the figure summary,
    trial-level percentages are then averaged within participant. The plotted
    mean and SD therefore describe the distribution of participant-level mean
    event timings.
    """
    event_plot = event_data.copy()

    event_plot["Sidestep_Duration"] = (
        event_plot["FootOff_OPP"] - event_plot["FootStrike_IC"]
    )

    if (event_plot["Sidestep_Duration"] <= 0).any():
        raise ValueError("At least one sidestep has a non-positive duration.")

    event_plot["FootOff_IC_%"] = (
        (event_plot["FootOff_IC"] - event_plot["FootStrike_IC"])
        / event_plot["Sidestep_Duration"]
        * 100.0
    )

    event_plot["FootStrike_OPP_%"] = (
        (event_plot["FootStrike_OPP"] - event_plot["FootStrike_IC"])
        / event_plot["Sidestep_Duration"]
        * 100.0
    )

    participant_event_timing = (
        event_plot
        .groupby("Participant")[["FootOff_IC_%", "FootStrike_OPP_%"]]
        .mean()
        .reset_index()
    )

    summary = pd.DataFrame({
        "Event": ["Left toe-off", "Right foot strike"],
        "Mean_percent_sidestep": [
            participant_event_timing["FootOff_IC_%"].mean(),
            participant_event_timing["FootStrike_OPP_%"].mean(),
        ],
        "SD_percent_sidestep": [
            participant_event_timing["FootOff_IC_%"].std(ddof=1),
            participant_event_timing["FootStrike_OPP_%"].std(ddof=1),
        ],
        "N_participants": [
            participant_event_timing["Participant"].nunique(),
            participant_event_timing["Participant"].nunique(),
        ]
    })

    return participant_event_timing, summary


def plot_revised_figure2(wbam_participant_data, event_data):
    """
    Generate revised Figure 2.

    The figure displays:
    - all participant-level mean WBAM trajectories as thin gray lines;
    - the group mean trajectory for each movement phase;
    - pointwise 95% participant-bootstrap confidence intervals;
    - the sidestep explicitly as 0-100% normalized phase;
    - left toe-off and right foot-strike mean relative timing, with ±1 SD
      vertical bands based on participant-level mean event timings.

    The figure contains no embedded manuscript caption.
    """
    plot_df = add_figure2_phase_coordinate(wbam_participant_data)

    participant_count = plot_df["Participant"].nunique()
    if participant_count != 14:
        print(
            f"Warning: revised Figure 2 contains {participant_count} participants "
            "rather than the expected 14."
        )

    axis_map = {
        "X": "Frontal",
        "Y": "Sagittal",
        "Z": "Transverse"
    }

    phases = ["Preparation", "Sidestep", "Recovery"]
    phase_colors = {
        "Preparation": "tab:blue",
        "Sidestep": "tab:orange",
        "Recovery": "tab:green"
    }

    participant_event_timing, event_summary = prepare_figure2_event_timing(
        event_data
    )

    # event_summary.to_csv(
    #     "Figure2_event_timing_summary.csv",
    #     index=False
    # )
    # participant_event_timing.to_csv(
    #     "Figure2_participant_event_timing.csv",
    #     index=False
    # )

    print("\n================ FIGURE 2 EVENT TIMING ================")
    print(event_summary.to_string(index=False))

    left_toeoff_mean = (
        event_summary.loc[
            event_summary["Event"] == "Left toe-off",
            "Mean_percent_sidestep"
        ].iloc[0]
        / 100.0
    )
    left_toeoff_sd = (
        event_summary.loc[
            event_summary["Event"] == "Left toe-off",
            "SD_percent_sidestep"
        ].iloc[0]
        / 100.0
    )

    right_footstrike_mean = (
        event_summary.loc[
            event_summary["Event"] == "Right foot strike",
            "Mean_percent_sidestep"
        ].iloc[0]
        / 100.0
    )
    right_footstrike_sd = (
        event_summary.loc[
            event_summary["Event"] == "Right foot strike",
            "SD_percent_sidestep"
        ].iloc[0]
        / 100.0
    )

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(14, 13),
        sharex=True
    )

    legend_handles = []
    legend_labels = []

    for panel_index, (axis_name, plane_name) in enumerate(axis_map.items()):
        ax = axes[panel_index]

        # ----------------------------------------------------
        # Individual participant-level mean trajectories
        # ----------------------------------------------------
        for participant in sorted(plot_df["Participant"].unique()):
            participant_data = plot_df[
                plot_df["Participant"] == participant
            ]

            # Plot each phase separately so no line is drawn across phase
            # boundaries where the x-axis scale changes.
            for phase in phases:
                phase_data = (
                    participant_data[
                        participant_data["Phase"] == phase
                    ]
                    .sort_values("Plot_X")
                )

                ax.plot(
                    phase_data["Plot_X"],
                    phase_data[axis_name],
                    color="0.70",
                    linewidth=0.8,
                    alpha=0.40,
                    zorder=1
                )

        # ----------------------------------------------------
        # Group mean and participant-bootstrap 95% CI
        # ----------------------------------------------------
        group_mean = (
            plot_df
            .groupby(
                ["Phase", "Frame", "Plot_X"],
                observed=True
            )[axis_name]
            .mean()
            .reset_index(name="Mean")
        )

        ci_df = participant_bootstrap_waveform_ci(
            plot_df,
            axis=axis_name,
            n_bootstrap=FIGURE2_BOOTSTRAP_REPLICATES,
            seed=FIGURE2_BOOTSTRAP_SEED
        )

        group_summary = group_mean.merge(
            ci_df,
            on=["Phase", "Frame"],
            how="left"
        )

        for phase in phases:
            phase_summary = (
                group_summary[
                    group_summary["Phase"] == phase
                ]
                .sort_values("Plot_X")
            )

            ax.fill_between(
                phase_summary["Plot_X"].to_numpy(),
                phase_summary["CI_lower"].to_numpy(),
                phase_summary["CI_upper"].to_numpy(),
                color=phase_colors[phase],
                alpha=0.18,
                linewidth=0,
                zorder=2
            )

            mean_line, = ax.plot(
                phase_summary["Plot_X"],
                phase_summary["Mean"],
                color=phase_colors[phase],
                linewidth=3.0,
                zorder=4
            )

            if panel_index == 0:
                legend_handles.append(mean_line)
                legend_labels.append(f"{phase} mean")

        # ----------------------------------------------------
        # Reference line at zero
        # ----------------------------------------------------
        ax.axhline(
            0,
            color="0.45",
            linestyle="--",
            linewidth=1.0,
            zorder=0
        )

        # ----------------------------------------------------
        # Intermediate event variability: participant mean ±1 SD
        # ----------------------------------------------------
        ax.axvspan(
            max(0.0, left_toeoff_mean - left_toeoff_sd),
            min(1.0, left_toeoff_mean + left_toeoff_sd),
            color="red",
            alpha=0.07,
            linewidth=0,
            zorder=0
        )

        ax.axvspan(
            max(0.0, right_footstrike_mean - right_footstrike_sd),
            min(1.0, right_footstrike_mean + right_footstrike_sd),
            color="blue",
            alpha=0.07,
            linewidth=0,
            zorder=0
        )

        # ----------------------------------------------------
        # Movement events
        # ----------------------------------------------------
        # Left foot strike defines sidestep start (0%).
        left_fs_line = ax.axvline(
            0.0,
            color="red",
            linestyle="-",
            linewidth=1.5,
            zorder=5
        )

        left_to_line = ax.axvline(
            left_toeoff_mean,
            color="red",
            linestyle=":",
            linewidth=2.0,
            zorder=5
        )

        right_fs_line = ax.axvline(
            right_footstrike_mean,
            color="blue",
            linestyle="-",
            linewidth=1.5,
            zorder=5
        )

        # Right toe-off defines sidestep end (100%).
        right_to_line = ax.axvline(
            1.0,
            color="blue",
            linestyle=":",
            linewidth=2.0,
            zorder=5
        )

        if panel_index == 0:
            legend_handles.extend([
                left_fs_line,
                left_to_line,
                right_fs_line,
                right_to_line
            ])
            legend_labels.extend([
                "Left foot strike",
                "Left toe-off",
                "Right foot strike",
                "Right toe-off"
            ])

        # ----------------------------------------------------
        # Panel formatting
        # ----------------------------------------------------
        ax.set_ylabel(
            plane_name,
            fontsize=22
        )
        ax.set_ylim(-0.05, 0.04)
        ax.tick_params(axis="both", labelsize=16)

    # --------------------------------------------------------
    # Composite x-axis
    # --------------------------------------------------------
    axes[-1].set_xlim(-1.0, 2.0)
    axes[-1].set_xticks([
        -1.0,
        -0.5,
        0.0,
        0.25,
        0.50,
        0.75,
        1.0,
        1.5,
        2.0
    ])
    axes[-1].set_xticklabels([
        "-1 s",
        "-0.5 s",
        "0%",
        "25%",
        "50%",
        "75%",
        "100%",
        "+0.5 s",
        "+1 s"
    ])

    # Phase labels below the x-axis.
    axes[-1].text(
        -0.5,
        -0.22,
        "Preparation",
        ha="center",
        va="top",
        transform=axes[-1].get_xaxis_transform(),
        fontsize=17,
        fontweight="bold"
    )
    axes[-1].text(
        0.5,
        -0.22,
        "Sidestep",
        ha="center",
        va="top",
        transform=axes[-1].get_xaxis_transform(),
        fontsize=17,
        fontweight="bold"
    )
    axes[-1].text(
        1.5,
        -0.22,
        "Recovery",
        ha="center",
        va="top",
        transform=axes[-1].get_xaxis_transform(),
        fontsize=17,
        fontweight="bold"
    )

    axes[-1].set_xlabel(
        "Movement Phase",
        fontsize=22,
        labelpad=50
    )

    fig.text(
        0.015,
        0.5,
        "Normalized Whole-body Angular Momentum",
        va="center",
        rotation="vertical",
        fontsize=22,
        fontweight="bold"
    )

    fig.legend(
        legend_handles,
        legend_labels,
        loc="center left",
        bbox_to_anchor=(0.89, 0.5),
        frameon=False,
        fontsize=15
    )

    plt.tight_layout(
        rect=[0.05, 0.04, 0.88, 1]
    )

    fig.savefig(
        "Figure2_revised.png",
        dpi=600,
        bbox_inches="tight"
    )

    plt.show()

    return group_summary, event_summary


# Generate revised Figure 2.
figure2_group_summary, figure2_event_summary = plot_revised_figure2(
    wbam_averaged,
    events_df
)


# ============================================================
# Figure 2 waveform checks for manuscript description
# ============================================================
# These are descriptive checks only. They are not frame-by-frame inferential
# tests. They help verify the wording used for Reviewer E6/E8/E9.

figure2_plot_df = add_figure2_phase_coordinate(wbam_averaged)

figure2_mean = (
    figure2_plot_df
    .groupby(
        ["Phase", "Frame", "Plot_X"],
        observed=True
    )[["X", "Y", "Z"]]
    .mean()
    .reset_index()
)


def nearest_waveform_value(df, phase, target_x, variable):
    phase_df = df[df["Phase"] == phase].copy()
    if phase_df.empty:
        raise ValueError(f"No Figure 2 data available for phase: {phase}")

    idx = (phase_df["Plot_X"] - target_x).abs().idxmin()
    row = phase_df.loc[idx]

    return {
        "Phase": phase,
        "Target_X": target_x,
        "Observed_X": float(row["Plot_X"]),
        "Variable": variable,
        "Value": float(row[variable])
    }


waveform_check_rows = []

for variable, plane in [
    ("X", "Frontal"),
    ("Y", "Sagittal"),
    ("Z", "Transverse")
]:
    for phase, target in [
        ("Preparation", -0.5),
        ("Sidestep", 0.0),
        ("Sidestep", 0.25),
        ("Sidestep", 0.50),
        ("Sidestep", 0.75),
        ("Sidestep", 1.0),
        ("Recovery", 1.5),
        ("Recovery", 2.0)
    ]:
        result = nearest_waveform_value(
            figure2_mean,
            phase,
            target,
            variable
        )
        result["Plane"] = plane
        waveform_check_rows.append(result)

figure2_waveform_checks = pd.DataFrame(waveform_check_rows)

print("\n================ FIGURE 2 WAVEFORM CHECKS ================")
print(
    figure2_waveform_checks[
        ["Plane", "Phase", "Target_X", "Observed_X", "Value"]
    ].to_string(index=False)
)

# figure2_waveform_checks.to_csv(
#     "Figure2_waveform_checks.csv",
#     index=False
# )


segment_groups = {
    "Trunk (RPV, RTX, RHE)": ["RPV", "RTX", "RHE"],
    "Upper Limbs (Hands, Forearms, Arms)": ["LHA", "RHA", "LFA", "RFA", "LAR", "RAR"],
    "Lower Limbs (Toes to Thighs)": ["LTO", "RTO", "LFT", "RFT", "LSK", "RSK", "LTH", "RTH"]
}

segment_color_groups = {
    "HA": "tab:blue",
    "FA": "tab:red",
    "AR": "tab:green",
    "TO": "tab:blue",
    "FT": "tab:gray",
    "SK": "tab:green",
    "TH": "tab:red",
    "PV": "tab:gray",   # Pelvis
    "TX": "tab:olive",  # Thorax
    "HE": "tab:cyan"    # Head
}

segment_labels = {
    "LHA": "Hand", "RHA": "Hand",
    "LFA": "Forearm", "RFA": "Forearm",
    "LAR": "Arm", "RAR": "Arm",
    "LTO": "Toes", "RTO": "Toes",
    "LFT": "Foot", "RFT": "Foot",
    "LSK": "Shank", "RSK": "Shank",
    "LTH": "Thigh", "RTH": "Thigh",
    "RPV": "Pelvis", "RTX": "Thorax", "RHE": "Head"
}

segment_colors = {
    seg: segment_color_groups.get(seg[1:], "black")
    for seg in segment_labels
}

midline_segments = ["RPV", "RTX", "RHE"]
segment_styles = {
    seg: "-" if seg.startswith("L") or seg in midline_segments else ":"
    for seg in segment_labels
}

subplot_titles = ["Frontal", "Sagittal", "Transverse"]
SAMPLING_RATE = 60
footstrike_ic_time = PREPARATION_FRAMES / SAMPLING_RATE
footoff_opp_time = (PREPARATION_FRAMES + TARGET_SIDESTEP_FRAMES) / SAMPLING_RATE


# %%
import warnings
import scipy.stats as stats
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

PLANE_ORDER = ["Frontal", "Sagittal", "Transverse"]
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20260914

# ============================================================
# Trial-level peak-difference analysis
# ============================================================

sidestep_trial_df = wbam_interpolated[
    wbam_interpolated["Phase"] == "Sidestep"
].copy()

trial_peak_wide = (
    sidestep_trial_df
    .groupby(["Participant", "Trial"])[["X", "Y", "Z"]]
    .agg(lambda x: x.max() - x.min())
    .reset_index()
    .rename(columns={
        "X": "Frontal",
        "Y": "Sagittal",
        "Z": "Transverse"
    })
)

trial_peak_long = trial_peak_wide.melt(
    id_vars=["Participant", "Trial"],
    value_vars=PLANE_ORDER,
    var_name="Plane",
    value_name="Peak_LWB"
)

trial_peak_long["Plane"] = pd.Categorical(
    trial_peak_long["Plane"],
    categories=PLANE_ORDER,
    ordered=True
)
trial_peak_long["TrialID"] = (
    trial_peak_long["Participant"].astype(str)
    + "_trial_"
    + trial_peak_long["Trial"].astype(str)
)

if not (trial_peak_long["Peak_LWB"] > 0).all():
    raise ValueError("All peak-difference values must be > 0 for log transformation.")

trial_peak_long["Log_Peak_LWB"] = np.log(trial_peak_long["Peak_LWB"])

# Data structure checks
trial_counts = trial_peak_wide.groupby("Participant")["Trial"].nunique()
planes_per_trial = trial_peak_long.groupby(
    ["Participant", "Trial"], observed=True
)["Plane"].nunique()

if not (planes_per_trial == 3).all():
    raise ValueError("At least one trial is missing one or more anatomical planes.")

print("\n================ DATA STRUCTURE ================")
print("Number of valid trials per participant:")
print(trial_counts.sort_index())
print(f"Participants: {trial_counts.size}")
print(f"Trials: {len(trial_peak_wide)}")
print(f"Trial-level plane observations: {len(trial_peak_long)}")

# Raw-scale descriptive statistics
trial_descriptives = (
    trial_peak_long
    .groupby("Plane", observed=True)["Peak_LWB"]
    .agg(
        count="count",
        mean="mean",
        sd="std",
        median="median",
        minimum="min",
        maximum="max"
    )
    .reset_index()
)

quartiles = (
    trial_peak_long
    .groupby("Plane", observed=True)["Peak_LWB"]
    .quantile([0.25, 0.75])
    .unstack()
    .rename(columns={0.25: "q1", 0.75: "q3"})
    .reset_index()
)
trial_descriptives = trial_descriptives.merge(quartiles, on="Plane", how="left")

geometric_means = (
    trial_peak_long
    .groupby("Plane", observed=True)["Log_Peak_LWB"]
    .mean()
    .apply(np.exp)
    .rename("geometric_mean")
    .reset_index()
)
trial_descriptives = trial_descriptives.merge(geometric_means, on="Plane", how="left")

print("\nTrial-level peak-difference descriptives:")
print(trial_descriptives.to_string(index=False))

# Participant-level summaries used for paired standardized effect sizes
participant_trial_means = (
    trial_peak_long
    .groupby(["Participant", "Plane"], observed=True)["Peak_LWB"]
    .mean()
    .unstack("Plane")[PLANE_ORDER]
)

participant_log_trial_means = (
    trial_peak_long
    .groupby(["Participant", "Plane"], observed=True)["Log_Peak_LWB"]
    .mean()
    .unstack("Plane")[PLANE_ORDER]
)


def paired_dz_from_wide(wide_df, plane_a, plane_b):
    difference = (wide_df[plane_a] - wide_df[plane_b]).dropna()
    return float(difference.mean() / difference.std(ddof=1))


# ============================================================
# Primary linear mixed-effects model
# ============================================================

MODEL_FORMULA = "Log_Peak_LWB ~ C(Plane, Treatment(reference='Transverse'))"
VARIANCE_COMPONENTS = {"Trial": "0 + C(TrialID)"}
COEF_FRONTAL = "C(Plane, Treatment(reference='Transverse'))[T.Frontal]"
COEF_SAGITTAL = "C(Plane, Treatment(reference='Transverse'))[T.Sagittal]"


def fit_primary_lmm(data):
    model = smf.mixedlm(
        MODEL_FORMULA,
        data=data,
        groups=data["Participant"],
        re_formula="1",
        vc_formula=VARIANCE_COMPONENTS
    )

    fit_attempts = []
    selected_result = None

    for method in ["lbfgs", "powell"]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                result = model.fit(
                    reml=True,
                    method=method,
                    maxiter=5000,
                    disp=False
                )
                fit_attempts.append({
                    "optimizer": method,
                    "converged": bool(result.converged),
                    "finite_loglikelihood": bool(np.isfinite(result.llf)),
                    "warnings": " | ".join(
                        f"{type(w.message).__name__}: {w.message}" for w in caught
                    )
                })
                if result.converged and np.isfinite(result.llf):
                    selected_result = result
                    break
                if selected_result is None:
                    selected_result = result
            except Exception as exc:
                fit_attempts.append({
                    "optimizer": method,
                    "converged": False,
                    "finite_loglikelihood": False,
                    "warnings": repr(exc)
                })

    if selected_result is None or not selected_result.converged:
        raise RuntimeError("Primary mixed-effects model did not converge.")

    return selected_result, pd.DataFrame(fit_attempts)


primary_lmm, lmm_fit_attempts = fit_primary_lmm(trial_peak_long)

print("\n================ PRIMARY LOG-SCALE LMM ================")
print(primary_lmm.summary())
print("\nOptimizer information:")
print(lmm_fit_attempts.to_string(index=False))

# Joint Wald test for the fixed effect of Plane
fixed_effect_names = list(primary_lmm.fe_params.index)
fixed_effect_cov = primary_lmm.cov_params().loc[
    fixed_effect_names, fixed_effect_names
]

plane_coefficients = [COEF_FRONTAL, COEF_SAGITTAL]
b = primary_lmm.fe_params.loc[plane_coefficients].to_numpy(dtype=float)
V = fixed_effect_cov.loc[plane_coefficients, plane_coefficients].to_numpy(dtype=float)
omnibus_wald = float(b.T @ np.linalg.pinv(V) @ b)
omnibus_df = 2
omnibus_p = float(stats.chi2.sf(omnibus_wald, omnibus_df))

omnibus_result = pd.DataFrame([{
    "Wald_chi2": omnibus_wald,
    "df": omnibus_df,
    "p_value": omnibus_p
}])

print(
    f"\nOmnibus effect of Plane: Wald chi-square({omnibus_df}) = "
    f"{omnibus_wald:.4f}, p = {omnibus_p:.10g}"
)

# Pairwise fixed-effect contrasts
CONTRAST_SPECS = {
    "Frontal - Sagittal": {COEF_FRONTAL: 1.0, COEF_SAGITTAL: -1.0},
    "Frontal - Transverse": {COEF_FRONTAL: 1.0},
    "Sagittal - Transverse": {COEF_SAGITTAL: 1.0},
}


def make_contrast_vector(result, weights):
    vector = pd.Series(0.0, index=result.fe_params.index)
    for name, weight in weights.items():
        vector[name] = weight
    return vector


pairwise_rows = []
for label, weights in CONTRAST_SPECS.items():
    vector = make_contrast_vector(primary_lmm, weights)
    log_estimate = float(vector @ primary_lmm.fe_params)
    se_log = float(np.sqrt(vector @ fixed_effect_cov @ vector))
    z_value = log_estimate / se_log
    p_raw = float(2 * stats.norm.sf(abs(z_value)))

    log_ci_lower = log_estimate - 1.96 * se_log
    log_ci_upper = log_estimate + 1.96 * se_log

    ratio = float(np.exp(log_estimate))
    ratio_ci_lower = float(np.exp(log_ci_lower))
    ratio_ci_upper = float(np.exp(log_ci_upper))

    plane_a, plane_b = label.split(" - ")

    pairwise_rows.append({
        "Contrast": label,
        "Log_estimate": log_estimate,
        "SE_log": se_log,
        "Geometric_mean_ratio": ratio,
        "Wald_ratio_CI_lower": ratio_ci_lower,
        "Wald_ratio_CI_upper": ratio_ci_upper,
        "Percent_difference": (ratio - 1.0) * 100.0,
        "z": z_value,
        "p_raw": p_raw,
        "Cohen_dz_participant_mean_logs": paired_dz_from_wide(
            participant_log_trial_means, plane_a, plane_b
        )
    })

pairwise_results = pd.DataFrame(pairwise_rows)
pairwise_results["p_Holm"] = multipletests(
    pairwise_results["p_raw"].to_numpy(),
    method="holm"
)[1]


# ============================================================
# Participant-cluster bootstrap for pairwise ratio confidence intervals
# ============================================================


def fit_bootstrap_lmm(bootstrap_data):
    bootstrap_model = smf.mixedlm(
        MODEL_FORMULA,
        data=bootstrap_data,
        groups=bootstrap_data["Participant"],
        re_formula="1",
        vc_formula={"Trial": "0 + C(TrialID)"}
    )

    for method in ["lbfgs", "powell"]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                result = bootstrap_model.fit(
                    reml=True,
                    method=method,
                    maxiter=3000,
                    disp=False
                )
                if result.converged and np.isfinite(result.llf):
                    return result
            except Exception:
                pass
    return None


def participant_cluster_bootstrap(data, n_bootstrap, seed):
    rng = np.random.default_rng(seed)
    original_participants = np.array(sorted(data["Participant"].unique()))
    n_participants = len(original_participants)

    bootstrap_estimates = []
    failed = 0

    for iteration in range(n_bootstrap):
        sampled_participants = rng.choice(
            original_participants,
            size=n_participants,
            replace=True
        )

        sampled_blocks = []
        for draw_index, participant in enumerate(sampled_participants):
            block = data[data["Participant"] == participant].copy()
            bootstrap_participant = f"boot_{draw_index:02d}"
            block["Participant"] = bootstrap_participant
            block["TrialID"] = (
                bootstrap_participant
                + "_trial_"
                + block["Trial"].astype(str)
            )
            sampled_blocks.append(block)

        bootstrap_data = pd.concat(sampled_blocks, ignore_index=True)
        bootstrap_data["Plane"] = pd.Categorical(
            bootstrap_data["Plane"],
            categories=PLANE_ORDER,
            ordered=True
        )

        result = fit_bootstrap_lmm(bootstrap_data)
        if result is None:
            failed += 1
            continue

        fe = result.fe_params
        estimates = {"Bootstrap_iteration": iteration + 1}

        for label, weights in CONTRAST_SPECS.items():
            vector = make_contrast_vector(result, weights)
            log_estimate = float(vector @ fe)
            estimates[label] = float(np.exp(log_estimate))

        bootstrap_estimates.append(estimates)

        if (iteration + 1) % 100 == 0:
            print(
                f"Bootstrap progress: {iteration + 1}/{n_bootstrap} "
                f"({len(bootstrap_estimates)} successful fits)"
            )

    bootstrap_df = pd.DataFrame(bootstrap_estimates)
    if bootstrap_df.empty:
        raise RuntimeError("All participant-cluster bootstrap model fits failed.")

    success_rate = len(bootstrap_df) / n_bootstrap
    if success_rate < 0.90:
        warnings.warn(
            f"Only {success_rate:.1%} of bootstrap mixed-model fits converged. "
            "Inspect the bootstrap results before reporting percentile intervals."
        )

    summary_rows = []
    for label in CONTRAST_SPECS:
        values = bootstrap_df[label].dropna().to_numpy(dtype=float)
        summary_rows.append({
            "Contrast": label,
            "Bootstrap_successful_fits": len(bootstrap_df),
            "Bootstrap_failed_fits": failed,
            "Bootstrap_success_rate": success_rate,
            "Bootstrap_ratio_median": float(np.median(values)),
            "Bootstrap_ratio_CI_lower": float(np.percentile(values, 2.5)),
            "Bootstrap_ratio_CI_upper": float(np.percentile(values, 97.5)),
        })

    return bootstrap_df, pd.DataFrame(summary_rows)


print("\n================ PARTICIPANT-CLUSTER BOOTSTRAP ================")
bootstrap_estimates, bootstrap_summary = participant_cluster_bootstrap(
    trial_peak_long,
    n_bootstrap=BOOTSTRAP_REPLICATES,
    seed=BOOTSTRAP_SEED
)

pairwise_results = pairwise_results.merge(
    bootstrap_summary,
    on="Contrast",
    how="left"
)

print("\nPairwise contrasts:")
print(pairwise_results.to_string(index=False))


# ============================================================
# Primary model diagnostics
# ============================================================

conditional_residuals = np.asarray(primary_lmm.resid, dtype=float)
conditional_fitted = np.asarray(primary_lmm.fittedvalues, dtype=float)

residual_table = trial_peak_long[["Participant", "Trial", "Plane"]].copy()
residual_table["Fitted_log_peak"] = conditional_fitted
residual_table["Conditional_residual"] = conditional_residuals

shapiro_result = stats.shapiro(conditional_residuals)
residual_skewness = float(stats.skew(conditional_residuals, bias=False))
residual_kurtosis = float(
    stats.kurtosis(conditional_residuals, fisher=True, bias=False)
)
residual_sd_by_plane = (
    residual_table
    .groupby("Plane", observed=True)["Conditional_residual"]
    .std()
)

brown_forsythe_stat, brown_forsythe_p = stats.levene(
    *[
        residual_table.loc[
            residual_table["Plane"] == plane,
            "Conditional_residual"
        ].to_numpy()
        for plane in PLANE_ORDER
    ],
    center="median"
)

participant_random_variance = float(primary_lmm.cov_re.iloc[0, 0])
trial_random_variance = float(primary_lmm.vcomp[0])
residual_variance = float(primary_lmm.scale)

diagnostic_result = pd.DataFrame([{
    "Converged": bool(primary_lmm.converged),
    "Participant_random_variance": participant_random_variance,
    "Trial_random_variance": trial_random_variance,
    "Residual_variance": residual_variance,
    "Residual_Shapiro_W": float(shapiro_result.statistic),
    "Residual_Shapiro_p": float(shapiro_result.pvalue),
    "Residual_skewness": residual_skewness,
    "Residual_excess_kurtosis": residual_kurtosis,
    "Residual_SD_Frontal": float(residual_sd_by_plane["Frontal"]),
    "Residual_SD_Sagittal": float(residual_sd_by_plane["Sagittal"]),
    "Residual_SD_Transverse": float(residual_sd_by_plane["Transverse"]),
    "Residual_SD_max_min_ratio": float(
        residual_sd_by_plane.max() / residual_sd_by_plane.min()
    ),
    "Brown_Forsythe_stat": float(brown_forsythe_stat),
    "Brown_Forsythe_p": float(brown_forsythe_p),
}])

print("\n================ MODEL DIAGNOSTICS ================")
print(diagnostic_result.to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 6))
stats.probplot(conditional_residuals, dist="norm", plot=ax)
ax.set_title("Q-Q plot of conditional residuals")
fig.tight_layout()
fig.savefig("lmm_residual_qq.png", dpi=300, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(conditional_fitted, conditional_residuals, alpha=0.7)
ax.axhline(0, linestyle="--", linewidth=1)
ax.set_xlabel("Fitted log peak difference")
ax.set_ylabel("Conditional residual")
ax.set_title("Conditional residuals versus fitted values")
fig.tight_layout()
fig.savefig("lmm_residual_vs_fitted.png", dpi=300, bbox_inches="tight")
plt.close(fig)


# %%============================================================
# Raw-scale versus log-scale LMM diagnostic comparison
#
# Purpose:
# The primary analysis uses log-transformed peak differences.
# This section fits the same mixed-effects structure on the
# untransformed peak differences solely to evaluate whether
# the log transformation improves model residual behaviour.
#
# IMPORTANT:
# This raw-scale model is a diagnostic comparison only.
# It does not replace the primary log-scale model.
# ============================================================

RAW_MODEL_FORMULA = (
    "Peak_LWB ~ C(Plane, Treatment(reference='Transverse'))"
)


def fit_lmm_same_structure(data, formula):
    """
    Fit an LMM using the same random-effects structure as the
    primary model, but allowing the response formula to differ.

    Random-effects structure:
    - participant random intercept
    - trial nested within participant as a variance component
    """

    model = smf.mixedlm(
        formula,
        data=data,
        groups=data["Participant"],
        re_formula="1",
        vc_formula=VARIANCE_COMPONENTS
    )

    fit_attempts = []
    selected_result = None

    for method in ["lbfgs", "powell"]:

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            try:
                result = model.fit(
                    reml=True,
                    method=method,
                    maxiter=5000,
                    disp=False
                )

                fit_attempts.append({
                    "optimizer": method,
                    "converged": bool(result.converged),
                    "finite_loglikelihood": bool(
                        np.isfinite(result.llf)
                    ),
                    "warnings": " | ".join(
                        f"{type(w.message).__name__}: {w.message}"
                        for w in caught
                    )
                })

                if (
                    result.converged
                    and np.isfinite(result.llf)
                ):
                    selected_result = result
                    break

                if selected_result is None:
                    selected_result = result

            except Exception as exc:

                fit_attempts.append({
                    "optimizer": method,
                    "converged": False,
                    "finite_loglikelihood": False,
                    "warnings": repr(exc)
                })

    if (
        selected_result is None
        or not selected_result.converged
    ):
        raise RuntimeError(
            "Raw-scale comparison LMM did not converge."
        )

    return (
        selected_result,
        pd.DataFrame(fit_attempts)
    )


# ------------------------------------------------------------
# Fit raw-scale comparison model
# ------------------------------------------------------------

raw_scale_lmm, raw_scale_fit_attempts = (
    fit_lmm_same_structure(
        trial_peak_long,
        RAW_MODEL_FORMULA
    )
)

print(
    "\n================ "
    "RAW-SCALE COMPARISON LMM "
    "================"
)

print(raw_scale_lmm.summary())

print("\nRaw-scale optimizer information:")
print(
    raw_scale_fit_attempts.to_string(index=False)
)


# ============================================================
# Function for directly comparable residual diagnostics
# ============================================================

def summarize_model_diagnostics(
    result,
    data,
    model_label
):
    """
    Calculate the same residual diagnostics for raw-scale
    and log-scale models.

    These diagnostics are intended to compare model behaviour,
    not to define a pass/fail criterion based on one test.
    """

    residuals = np.asarray(
        result.resid,
        dtype=float
    )

    fitted = np.asarray(
        result.fittedvalues,
        dtype=float
    )

    diagnostic_data = (
        data[
            ["Participant", "Trial", "Plane"]
        ]
        .copy()
        .reset_index(drop=True)
    )

    diagnostic_data["Fitted"] = fitted
    diagnostic_data["Residual"] = residuals
    diagnostic_data["Model"] = model_label

    # --------------------------------------------------------
    # Residual distribution
    # --------------------------------------------------------

    shapiro = stats.shapiro(residuals)

    skewness = float(
        stats.skew(
            residuals,
            bias=False
        )
    )

    excess_kurtosis = float(
        stats.kurtosis(
            residuals,
            fisher=True,
            bias=False
        )
    )

    # Q-Q correlation.
    # A value closer to 1 indicates closer agreement with
    # the theoretical normal quantiles.
    probplot_result = stats.probplot(
        residuals,
        dist="norm",
        fit=True
    )

    qq_correlation = float(
        probplot_result[1][2]
    )

    # --------------------------------------------------------
    # Residual dispersion by anatomical plane
    # --------------------------------------------------------

    residual_sd_by_plane = (
        diagnostic_data
        .groupby(
            "Plane",
            observed=True
        )["Residual"]
        .std()
    )

    residual_sd_ratio = float(
        residual_sd_by_plane.max()
        /
        residual_sd_by_plane.min()
    )

    # Brown-Forsythe test:
    # Levene test centred on the median.
    brown_forsythe_stat, brown_forsythe_p = (
        stats.levene(
            *[
                diagnostic_data.loc[
                    diagnostic_data["Plane"] == plane,
                    "Residual"
                ].to_numpy(dtype=float)
                for plane in PLANE_ORDER
            ],
            center="median"
        )
    )

    summary = {
        "Model": model_label,

        "Converged":
            bool(result.converged),

        "N_observations":
            len(residuals),

        "Residual_Shapiro_W":
            float(shapiro.statistic),

        "Residual_Shapiro_p":
            float(shapiro.pvalue),

        "Residual_skewness":
            skewness,

        "Absolute_residual_skewness":
            abs(skewness),

        "Residual_excess_kurtosis":
            excess_kurtosis,

        "Absolute_excess_kurtosis":
            abs(excess_kurtosis),

        "QQ_correlation":
            qq_correlation,

        "Residual_SD_Frontal":
            float(
                residual_sd_by_plane["Frontal"]
            ),

        "Residual_SD_Sagittal":
            float(
                residual_sd_by_plane["Sagittal"]
            ),

        "Residual_SD_Transverse":
            float(
                residual_sd_by_plane["Transverse"]
            ),

        "Residual_SD_max_min_ratio":
            residual_sd_ratio,

        "Brown_Forsythe_stat":
            float(brown_forsythe_stat),

        "Brown_Forsythe_p":
            float(brown_forsythe_p)
    }

    return (
        summary,
        diagnostic_data
    )


# ------------------------------------------------------------
# Apply identical diagnostics to both models
# ------------------------------------------------------------

raw_diagnostics, raw_residual_table = (
    summarize_model_diagnostics(
        raw_scale_lmm,
        trial_peak_long,
        "Raw scale"
    )
)

log_diagnostics, log_residual_table = (
    summarize_model_diagnostics(
        primary_lmm,
        trial_peak_long,
        "Log scale"
    )
)


raw_vs_log_diagnostics = pd.DataFrame(
    [
        raw_diagnostics,
        log_diagnostics
    ]
)


print(
    "\n================ "
    "RAW VS LOG DIAGNOSTIC COMPARISON "
    "================"
)

print(
    raw_vs_log_diagnostics
    .round(6)
    .to_string(index=False)
)


# ============================================================
# Additional concise comparison metrics
# ============================================================

comparison_metrics = pd.DataFrame({
    "Diagnostic": [
        "Absolute residual skewness",
        "Absolute excess kurtosis",
        "Q-Q correlation",
        "Residual SD max/min ratio",
        "Brown-Forsythe p-value",
        "Shapiro-Wilk p-value"
    ],

    "Raw_scale": [
        raw_diagnostics[
            "Absolute_residual_skewness"
        ],
        raw_diagnostics[
            "Absolute_excess_kurtosis"
        ],
        raw_diagnostics[
            "QQ_correlation"
        ],
        raw_diagnostics[
            "Residual_SD_max_min_ratio"
        ],
        raw_diagnostics[
            "Brown_Forsythe_p"
        ],
        raw_diagnostics[
            "Residual_Shapiro_p"
        ]
    ],

    "Log_scale": [
        log_diagnostics[
            "Absolute_residual_skewness"
        ],
        log_diagnostics[
            "Absolute_excess_kurtosis"
        ],
        log_diagnostics[
            "QQ_correlation"
        ],
        log_diagnostics[
            "Residual_SD_max_min_ratio"
        ],
        log_diagnostics[
            "Brown_Forsythe_p"
        ],
        log_diagnostics[
            "Residual_Shapiro_p"
        ]
    ]
})


print(
    "\n================ "
    "SELECTED TRANSFORMATION DIAGNOSTICS "
    "================"
)

print(
    comparison_metrics
    .round(6)
    .to_string(index=False)
)


# ============================================================
# Diagnostic plots: raw versus log scale
# ============================================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(12, 10)
)


# Raw-scale Q-Q plot
stats.probplot(
    raw_residual_table["Residual"],
    dist="norm",
    plot=axes[0, 0]
)

axes[0, 0].set_title(
    "Raw-scale LMM: Q-Q plot"
)


# Raw-scale residual versus fitted
axes[0, 1].scatter(
    raw_residual_table["Fitted"],
    raw_residual_table["Residual"],
    alpha=0.7
)

axes[0, 1].axhline(
    0,
    linestyle="--",
    linewidth=1
)

axes[0, 1].set_xlabel(
    "Fitted peak difference"
)

axes[0, 1].set_ylabel(
    "Conditional residual"
)

axes[0, 1].set_title(
    "Raw-scale LMM: residuals vs fitted"
)


# Log-scale Q-Q plot
stats.probplot(
    log_residual_table["Residual"],
    dist="norm",
    plot=axes[1, 0]
)

axes[1, 0].set_title(
    "Log-scale LMM: Q-Q plot"
)


# Log-scale residual versus fitted
axes[1, 1].scatter(
    log_residual_table["Fitted"],
    log_residual_table["Residual"],
    alpha=0.7
)

axes[1, 1].axhline(
    0,
    linestyle="--",
    linewidth=1
)

axes[1, 1].set_xlabel(
    "Fitted log peak difference"
)

axes[1, 1].set_ylabel(
    "Conditional residual"
)

axes[1, 1].set_title(
    "Log-scale LMM: residuals vs fitted"
)


fig.tight_layout()

fig.savefig(
    "lmm_raw_vs_log_diagnostic_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# Save transformation-diagnostic outputs
# ============================================================

# raw_vs_log_diagnostics.to_csv(
#     "lmm_raw_vs_log_diagnostics.csv",
#     index=False
# )

# comparison_metrics.to_csv(
#     "lmm_raw_vs_log_selected_diagnostics.csv",
#     index=False
# )

# raw_residual_table.to_csv(
#     "lmm_raw_scale_residuals.csv",
#     index=False
# )

# raw_scale_fit_attempts.to_csv(
#     "lmm_raw_scale_optimizer_information.csv",
#     index=False
# )


print(
    "\n================ "
    "RAW VS LOG DIAGNOSTIC FILES CREATED "
    "================"
)

for filename in [
    "lmm_raw_vs_log_diagnostics.csv",
    "lmm_raw_vs_log_selected_diagnostics.csv",
    "lmm_raw_scale_residuals.csv",
    "lmm_raw_scale_optimizer_information.csv",
    "lmm_raw_vs_log_diagnostic_comparison.png"
]:
    print(filename)


#%% ============================================================
# Peak-definition sensitivity analysis
# ============================================================

sidestep_participant_average = wbam_averaged[
    wbam_averaged["Phase"] == "Sidestep"
].copy()

range_after_waveform_averaging = (
    sidestep_participant_average
    .groupby("Participant")[["X", "Y", "Z"]]
    .agg(lambda x: x.max() - x.min())
    .reset_index()
    .rename(columns={
        "X": "Frontal",
        "Y": "Sagittal",
        "Z": "Transverse"
    })
)

mean_trial_ranges = (
    trial_peak_wide
    .groupby("Participant")[PLANE_ORDER]
    .mean()
    .reset_index()
)

range_after_waveform_long = range_after_waveform_averaging.melt(
    id_vars="Participant",
    value_vars=PLANE_ORDER,
    var_name="Plane",
    value_name="Range_after_waveform_averaging"
)

mean_trial_ranges_long = mean_trial_ranges.melt(
    id_vars="Participant",
    value_vars=PLANE_ORDER,
    var_name="Plane",
    value_name="Mean_trial_range"
)

peak_definition_sensitivity = range_after_waveform_long.merge(
    mean_trial_ranges_long,
    on=["Participant", "Plane"],
    how="inner"
)
peak_definition_sensitivity["Difference_mean_trial_minus_waveform_range"] = (
    peak_definition_sensitivity["Mean_trial_range"]
    - peak_definition_sensitivity["Range_after_waveform_averaging"]
)
peak_definition_sensitivity["Percent_difference_relative_to_waveform_range"] = (
    peak_definition_sensitivity["Difference_mean_trial_minus_waveform_range"]
    / peak_definition_sensitivity["Range_after_waveform_averaging"]
    * 100.0
)

sensitivity_summary_rows = []
for plane in PLANE_ORDER:
    plane_values = peak_definition_sensitivity.loc[
        peak_definition_sensitivity["Plane"] == plane
    ].copy()

    differences = plane_values[
        "Difference_mean_trial_minus_waveform_range"
    ].to_numpy(dtype=float)
    n = len(differences)
    mean_difference = float(differences.mean())
    standard_error = float(stats.sem(differences))
    t_critical = float(stats.t.ppf(0.975, df=n - 1))

    sensitivity_summary_rows.append({
        "Plane": plane,
        "n_participants": n,
        "Mean_difference": mean_difference,
        "Difference_CI_lower": mean_difference - t_critical * standard_error,
        "Difference_CI_upper": mean_difference + t_critical * standard_error,
        "Mean_percent_difference": float(
            plane_values[
                "Percent_difference_relative_to_waveform_range"
            ].mean()
        )
    })

peak_definition_sensitivity_summary = pd.DataFrame(
    sensitivity_summary_rows
)

print("\n================ PEAK-DEFINITION SENSITIVITY ================")
print(peak_definition_sensitivity_summary.to_string(index=False))


# ============================================================
# Participant-level repeated-measures sensitivity analyses
# ============================================================


def mauchly_sphericity_wide(wide_df, alpha=0.05):
    X = wide_df.dropna().to_numpy(dtype=float)
    n, k = X.shape
    d = k - 1

    if k <= 2:
        return {
            "sphericity": True,
            "W": np.nan,
            "chi2": np.nan,
            "df": 1,
            "p": 1.0
        }

    S = np.cov(X, rowvar=False, ddof=1)
    S_pop = S - S.mean(axis=0)[:, None] - S.mean(axis=1)[None, :] + S.mean()

    eigenvalues = np.linalg.eigvalsh(S_pop)[1:]
    tolerance = np.finfo(float).eps * np.max(eigenvalues) * d
    eigenvalues = eigenvalues[eigenvalues > tolerance]

    if len(eigenvalues) != d:
        raise RuntimeError(
            f"Expected {d} positive eigenvalues for Mauchly's test, "
            f"but found {len(eigenvalues)}."
        )

    W = float(
        np.prod(eigenvalues)
        / (eigenvalues.sum() / d) ** d
    )
    logW = np.log(W)

    degrees_of_freedom = (d * (d + 1)) / 2 - 1
    if degrees_of_freedom == 0:
        degrees_of_freedom = 1

    f = 1 - (2 * d**2 + d + 2) / (6 * d * (n - 1))
    w2 = (
        (d + 2) * (d - 1) * (d - 2)
        * (2 * d**3 + 6 * d**2 + 3 * k + 2)
        / (288 * ((n - 1) * d * f) ** 2)
    )

    chi_square = -(n - 1) * f * logW
    p1 = stats.chi2.sf(chi_square, degrees_of_freedom)
    p2 = stats.chi2.sf(chi_square, degrees_of_freedom + 4)
    p_value = float(p1 + w2 * (p2 - p1))

    return {
        "sphericity": bool(p_value > alpha),
        "W": W,
        "chi2": float(chi_square),
        "df": int(degrees_of_freedom),
        "p": p_value
    }



def greenhouse_geisser_epsilon(wide_df):
    X = wide_df.dropna().to_numpy(dtype=float)
    _, k = X.shape
    S = np.cov(X, rowvar=False, ddof=1)

    mean_variance = np.diag(S).mean()
    grand_covariance_mean = S.mean()
    sum_squared_matrix = np.sum(S**2)
    row_means = S.mean(axis=1)
    sum_squared_row_means = np.sum(row_means**2)

    numerator = (k * (mean_variance - grand_covariance_mean)) ** 2
    denominator = (
        (k - 1)
        * (
            sum_squared_matrix
            - 2 * k * sum_squared_row_means
            + k**2 * grand_covariance_mean**2
        )
    )
    return float(min(numerator / denominator, 1.0))



def repeated_measures_anova_wide(wide_df):
    X = wide_df.dropna().to_numpy(dtype=float)
    n, k = X.shape

    grand_mean = X.mean()
    plane_means = X.mean(axis=0)
    participant_means = X.mean(axis=1)

    ss_total = np.sum((X - grand_mean) ** 2)
    ss_plane = n * np.sum((plane_means - grand_mean) ** 2)
    ss_participant = k * np.sum((participant_means - grand_mean) ** 2)
    ss_error = ss_total - ss_plane - ss_participant

    df_plane = k - 1
    df_error = (n - 1) * (k - 1)

    ms_plane = ss_plane / df_plane
    ms_error = ss_error / df_error
    F_value = float(ms_plane / ms_error)
    p_uncorrected = float(stats.f.sf(F_value, df_plane, df_error))

    epsilon = greenhouse_geisser_epsilon(wide_df)
    gg_df1 = epsilon * df_plane
    gg_df2 = epsilon * df_error
    p_gg = float(stats.f.sf(F_value, gg_df1, gg_df2))

    generalized_eta_squared = float(
        ss_plane / (ss_plane + ss_participant + ss_error)
    )

    return {
        "n_participants": n,
        "F": F_value,
        "df1": df_plane,
        "df2": df_error,
        "p_uncorrected": p_uncorrected,
        "GG_epsilon": epsilon,
        "GG_df1": gg_df1,
        "GG_df2": gg_df2,
        "p_GG": p_gg,
        "generalized_eta_squared": generalized_eta_squared,
    }



def paired_plane_contrasts_wide(wide_df, analysis_name):
    pair_definitions = [
        ("Frontal", "Sagittal"),
        ("Frontal", "Transverse"),
        ("Sagittal", "Transverse")
    ]
    rows = []

    for plane_a, plane_b in pair_definitions:
        a = wide_df[plane_a].to_numpy(dtype=float)
        b = wide_df[plane_b].to_numpy(dtype=float)
        difference = a - b
        n = len(difference)

        t_value, p_raw = stats.ttest_rel(a, b)
        mean_difference = float(difference.mean())
        standard_error = float(stats.sem(difference))
        t_critical = float(stats.t.ppf(0.975, df=n - 1))

        rows.append({
            "Analysis": analysis_name,
            "Contrast": f"{plane_a} - {plane_b}",
            "Mean_difference": mean_difference,
            "CI_lower": mean_difference - t_critical * standard_error,
            "CI_upper": mean_difference + t_critical * standard_error,
            "t": float(t_value),
            "df": n - 1,
            "p_raw": float(p_raw),
            "Cohen_dz": float(
                difference.mean() / difference.std(ddof=1)
            )
        })

    output = pd.DataFrame(rows)
    output["p_Holm"] = multipletests(
        output["p_raw"].to_numpy(),
        method="holm"
    )[1]
    return output



def run_repeated_measures_sensitivity(wide_data, analysis_name):
    wide = wide_data.set_index("Participant")[PLANE_ORDER].copy()
    mauchly = mauchly_sphericity_wide(wide)
    anova = repeated_measures_anova_wide(wide)
    contrasts = paired_plane_contrasts_wide(wide, analysis_name)

    summary = {
        "Analysis": analysis_name,
        "Mauchly_W": mauchly["W"],
        "Mauchly_chi2": mauchly["chi2"],
        "Mauchly_df": mauchly["df"],
        "Mauchly_p": mauchly["p"],
        "Sphericity_met": mauchly["sphericity"],
        **anova
    }

    print(f"\n--- {analysis_name} ---")
    print("Sphericity:")
    print(mauchly)
    print("Repeated-measures ANOVA:")
    print(anova)
    print("Paired contrasts:")
    print(contrasts.to_string(index=False))

    return pd.DataFrame([summary]), contrasts


rm_waveform_summary, rm_waveform_contrasts = run_repeated_measures_sensitivity(
    range_after_waveform_averaging,
    "Range after waveform averaging"
)
rm_trial_summary, rm_trial_contrasts = run_repeated_measures_sensitivity(
    mean_trial_ranges,
    "Mean of individual-trial ranges"
)

rm_sensitivity_summary = pd.concat(
    [rm_waveform_summary, rm_trial_summary],
    ignore_index=True
)
rm_sensitivity_contrasts = pd.concat(
    [rm_waveform_contrasts, rm_trial_contrasts],
    ignore_index=True
)

# Participant-level data used by the descriptive peak-difference figure later
# in this script. Each participant contributes one value per anatomical plane.
df_long = mean_trial_ranges.melt(
    id_vars="Participant",
    value_vars=PLANE_ORDER,
    var_name="Plane",
    value_name="Peak_LWB"
)
df_long["Plane"] = pd.Categorical(
    df_long["Plane"],
    categories=PLANE_ORDER,
    ordered=True
)


# ============================================================
# Save analysis outputs
# ============================================================

# trial_peak_long.to_csv("trial_level_peak_differences.csv", index=False)
# trial_descriptives.to_csv("peak_difference_descriptive_statistics.csv", index=False)
# omnibus_result.to_csv("lmm_omnibus_wald.csv", index=False)
# pairwise_results.to_csv("lmm_pairwise_contrasts.csv", index=False)
# lmm_fit_attempts.to_csv("lmm_optimizer_information.csv", index=False)
# diagnostic_result.to_csv("lmm_model_diagnostics.csv", index=False)
# residual_table.to_csv("lmm_residuals.csv", index=False)
# bootstrap_estimates.to_csv("participant_cluster_bootstrap_estimates.csv", index=False)
# bootstrap_summary.to_csv("participant_cluster_bootstrap_summary.csv", index=False)
# peak_definition_sensitivity.to_csv(
#     "peak_definition_sensitivity_by_participant.csv",
#     index=False
# )
# peak_definition_sensitivity_summary.to_csv(
#     "peak_definition_sensitivity_summary.csv",
#     index=False
# )
# rm_sensitivity_summary.to_csv(
#     "repeated_measures_sensitivity_anova.csv",
#     index=False
# )
# rm_sensitivity_contrasts.to_csv(
#     "repeated_measures_sensitivity_pairwise.csv",
#     index=False
# )

# print("\n================ ANALYSIS FILES SAVED ================")
# for filename in [
#     "trial_level_peak_differences.csv",
#     "peak_difference_descriptive_statistics.csv",
#     "lmm_omnibus_wald.csv",
#     "lmm_pairwise_contrasts.csv",
#     "lmm_optimizer_information.csv",
#     "lmm_model_diagnostics.csv",
#     "lmm_residuals.csv",
#     "participant_cluster_bootstrap_estimates.csv",
#     "participant_cluster_bootstrap_summary.csv",
#     "peak_definition_sensitivity_by_participant.csv",
#     "peak_definition_sensitivity_summary.csv",
#     "repeated_measures_sensitivity_anova.csv",
#     "repeated_measures_sensitivity_pairwise.csv",
#     "lmm_residual_qq.png",
#     "lmm_residual_vs_fitted.png",
# ]:
#     print(filename)


# %%
# ============================================================
# PCA for segmental coordination
# Reference PCA + participant-resampled bootstrap stability
# ============================================================

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.optimize import linear_sum_assignment
import matplotlib.patches as mpatches

# ------------------------------------------------------------
# Settings
# ------------------------------------------------------------

PCA_BOOTSTRAP_REPLICATES = 2000
PCA_BOOTSTRAP_SEED = 20261101

SEGMENT_ORDER = [
    "LHA", "LFA", "LAR",
    "RHA", "RFA", "RAR",
    "LTO", "LFT", "LSK", "LTH",
    "RTO", "RFT", "RSK", "RTH",
    "RPV", "RTX", "RHE"
]

PLANE_AXES = {
    "Frontal": "X",
    "Sagittal": "Y",
    "Transverse": "Z"
}

segment_label_legend = {
    "LHA": "Left hand",
    "LFA": "Left forearm",
    "LAR": "Left upper arm",
    "RHA": "Right hand",
    "RFA": "Right forearm",
    "RAR": "Right upper arm",

    "LTO": "Left toes",
    "LFT": "Left foot",
    "LSK": "Left shank",
    "LTH": "Left thigh",

    "RTO": "Right toes",
    "RFT": "Right foot",
    "RSK": "Right shank",
    "RTH": "Right thigh",

    "RPV": "Pelvis",
    "RTX": "Thorax",
    "RHE": "Head"
}

segment_display_labels = [
    seg.replace("RPV", "PV")
       .replace("RTX", "TX")
       .replace("RHE", "HE")
    for seg in SEGMENT_ORDER
]

legend_display = {
    seg.replace("RPV", "PV")
       .replace("RTX", "TX")
       .replace("RHE", "HE"): name
    for seg, name in segment_label_legend.items()
}

segment_colors = {
    "LHA": "#E5A84C",
    "LFA": "#E5A84C",
    "LAR": "#E5A84C",
    "RHA": "#E5A84C",
    "RFA": "#E5A84C",
    "RAR": "#E5A84C",

    "LTO": "#72A7E0",
    "LFT": "#72A7E0",
    "LSK": "#72A7E0",
    "LTH": "#72A7E0",
    "RTO": "#72A7E0",
    "RFT": "#72A7E0",
    "RSK": "#72A7E0",
    "RTH": "#72A7E0",

    "RPV": "#74B97E",
    "RTX": "#74B97E",
    "RHE": "#74B97E"
}

segment_hatches = {
    "LHA": "//",
    "LFA": "//",
    "LAR": "//",
    "LTO": "//",
    "LFT": "//",
    "LSK": "//",
    "LTH": "//",

    "RHA": "\\",
    "RFA": "\\",
    "RAR": "\\",
    "RTO": "\\",
    "RFT": "\\",
    "RSK": "\\",
    "RTH": "\\",

    "RPV": "",
    "RTX": "",
    "RHE": ""
}


# ------------------------------------------------------------
# Sidestep participant-level segmental trajectories
#
# segment_averaged already contains one mean trajectory per
# participant after averaging all valid trials within that
# participant.
# ------------------------------------------------------------

sidestep_segments = segment_averaged[
    segment_averaged["Phase"] == "Sidestep"
].copy()

pca_participants = np.array(
    sorted(sidestep_segments["Participant"].unique())
)

print("\n================ PCA DATA STRUCTURE ================")
print(
    f"Participants available for PCA: "
    f"{len(pca_participants)}"
)
print(
    f"Participants: "
    f"{list(pca_participants)}"
)


# ------------------------------------------------------------
# Function: construct the PCA input matrix
#
# Rows = time-normalized sidestep frames
# Columns = 17 segmental angular momentum trajectories
#
# For the reference PCA, all participants contribute once.
# For bootstrap PCA, participants are sampled with replacement.
# ------------------------------------------------------------

def make_group_mean_pca_matrix(
    participant_segment_data,
    axis,
    sampled_participants=None
):

    if sampled_participants is None:

        analysis_data = (
            participant_segment_data.copy()
        )

    else:

        sampled_blocks = []

        for draw_number, participant in enumerate(
            sampled_participants
        ):

            block = participant_segment_data[
                participant_segment_data["Participant"]
                == participant
            ].copy()

            # A participant may be drawn multiple times.
            # Keeping each draw as a separate block ensures that
            # repeated draws receive the appropriate bootstrap
            # weighting when the group mean is calculated.
            block["Bootstrap_draw"] = draw_number

            sampled_blocks.append(block)

        analysis_data = pd.concat(
            sampled_blocks,
            ignore_index=True
        )

    group_mean_matrix = (
        analysis_data
        .groupby(
            ["Frame", "Segment"],
            observed=True
        )[axis]
        .mean()
        .unstack("Segment")
        .reindex(columns=SEGMENT_ORDER)
        .sort_index()
    )

    if group_mean_matrix.isna().any().any():

        raise ValueError(
            "Missing values detected in the PCA matrix."
        )

    return group_mean_matrix


# ============================================================
# REFERENCE PCA
# ============================================================

pca_results = {}
reference_summary_rows = []

for plane_name, axis in PLANE_AXES.items():

    print(
        f"\n================ REFERENCE PCA: "
        f"{plane_name} ================"
    )

    # --------------------------------------------------------
    # Construct 59-frame x 17-segment group-mean matrix
    # --------------------------------------------------------

    pca_input = make_group_mean_pca_matrix(
        sidestep_segments,
        axis
    )

    print(
        f"PCA matrix dimensions: "
        f"{pca_input.shape[0]} frames x "
        f"{pca_input.shape[1]} segments"
    )

    # --------------------------------------------------------
    # Standardize each segment trajectory
    # --------------------------------------------------------

    scaler = StandardScaler()

    pca_input_standardized = (
        scaler.fit_transform(pca_input)
    )

    # --------------------------------------------------------
    # Full PCA
    #
    # Used to obtain all eigenvalues and the scree plot.
    # --------------------------------------------------------

    pca_full = PCA()

    pca_full.fit(
        pca_input_standardized
    )

    eigenvalues = (
        pca_full.explained_variance_
    )

    full_explained_variance = (
        pca_full.explained_variance_ratio_
        * 100.0
    )

    # --------------------------------------------------------
    # Original retention rule: Kaiser eigenvalue > 1
    # --------------------------------------------------------

    num_pcs_kaiser = int(
        np.sum(eigenvalues > 1.0)
    )

    if num_pcs_kaiser < 1:

        raise RuntimeError(
            f"No PC retained for {plane_name} "
            "using the Kaiser criterion."
        )

    print(
        f"PCs retained using Kaiser criterion: "
        f"{num_pcs_kaiser}"
    )

    # --------------------------------------------------------
    # PCA using retained components
    # --------------------------------------------------------

    pca = PCA(
        n_components=num_pcs_kaiser
    )

    principal_component_scores = (
        pca.fit_transform(
            pca_input_standardized
        )
    )

    explained_variance_selected = (
        pca.explained_variance_ratio_
        * 100.0
    )

    # IMPORTANT:
    # pca.components_.T contains eigenvector coefficients.
    # We therefore call them PCA coefficients rather than
    # physical segmental contributions or mechanical
    # cancellation measures.
    coefficients = pd.DataFrame(
        pca.components_.T,
        index=SEGMENT_ORDER,
        columns=[
            f"PC{i + 1}"
            for i in range(num_pcs_kaiser)
        ]
    )

    scores = pd.DataFrame(
        principal_component_scores,
        columns=[
            f"PC{i + 1}"
            for i in range(num_pcs_kaiser)
        ]
    )

    scores["Frame"] = (
        pca_input.index.to_numpy()
    )

    pca_results[plane_name] = {
        "axis": axis,
        "matrix": pca_input,
        "scaler": scaler,
        "pca": pca,
        "eigenvalues": eigenvalues,
        "full_explained_variance":
            full_explained_variance,
        "num_pcs": num_pcs_kaiser,
        "explained_variance":
            explained_variance_selected,
        "coefficients": coefficients,
        "scores": scores
    }

    # --------------------------------------------------------
    # Reference summary for ALL PCs
    # --------------------------------------------------------

    for pc_index in range(
        len(eigenvalues)
    ):

        reference_summary_rows.append({
            "Plane": plane_name,
            "PC": f"PC{pc_index + 1}",
            "Eigenvalue":
                float(eigenvalues[pc_index]),
            "Explained_variance_percent":
                float(
                    full_explained_variance[
                        pc_index
                    ]
                ),
            "Retained_by_Kaiser":
                bool(
                    eigenvalues[pc_index] > 1.0
                )
        })

    print(
        "Explained variance of retained PCs (%): "
        f"{np.round(explained_variance_selected, 2)}"
    )

    print(
        "Total explained variance of retained PCs (%): "
        f"{explained_variance_selected.sum():.2f}"
    )

    print("\nPCA coefficients:")
    print(
        coefficients.round(4).to_string()
    )

    # # Save reference coefficients and PC scores.
    # coefficients.to_csv(
    #     f"PCA_reference_coefficients_"
    #     f"{plane_name.lower()}.csv"
    # )

    # scores.to_csv(
    #     f"PCA_reference_scores_"
    #     f"{plane_name.lower()}.csv",
    #     index=False
    # )


reference_summary_df = pd.DataFrame(
    reference_summary_rows
)

# reference_summary_df.to_csv(
#     "PCA_reference_summary.csv",
#     index=False
# )


# ============================================================
# SCREE PLOT
# ============================================================

fig, axes = plt.subplots(
    1,
    3,
    figsize=(16, 5),
    sharey=True
)

for ax, plane_name in zip(
    axes,
    PLANE_AXES.keys()
):

    eigenvalues = (
        pca_results[
            plane_name
        ]["eigenvalues"]
    )

    component_numbers = np.arange(
        1,
        len(eigenvalues) + 1
    )

    ax.plot(
        component_numbers,
        eigenvalues,
        marker="o",
        linewidth=1.5
    )

    # Kaiser threshold
    ax.axhline(
        1.0,
        linestyle="--",
        linewidth=1.2
    )

    ax.set_title(
        plane_name,
        fontsize=15
    )

    ax.set_xlabel(
        "Principal Component",
        fontsize=12
    )

    ax.tick_params(
        axis="both",
        labelsize=10
    )

axes[0].set_ylabel(
    "Eigenvalue",
    fontsize=12
)

fig.tight_layout()

fig.savefig(
    "PCA_scree_plots.png",
    dpi=600,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# PARTICIPANT-RESAMPLED PCA BOOTSTRAP
#
# Participants, rather than frames, are resampled.
#
# Each bootstrap sample:
# 1. Draws 14 participants with replacement.
# 2. Recalculates the group-mean waveform.
# 3. Standardizes the 17 segment trajectories.
# 4. Repeats the PCA.
# 5. Records Kaiser retention.
# 6. Fits the same number of PCs as the reference solution
#    to evaluate component stability.
# 7. Matches bootstrap PCs to reference PCs.
# 8. Resolves the arbitrary sign of PCA components.
# ============================================================

rng = np.random.default_rng(
    PCA_BOOTSTRAP_SEED
)

n_pca_participants = len(
    pca_participants
)

bootstrap_component_rows = []
bootstrap_coefficient_rows = []
bootstrap_retention_rows = []


for plane_name, axis in PLANE_AXES.items():

    print(
        f"\n================ PCA BOOTSTRAP: "
        f"{plane_name} ================"
    )

    reference_coefficients = (
        pca_results[
            plane_name
        ]["coefficients"]
        .to_numpy(dtype=float)
    )

    reference_n_pcs = (
        pca_results[
            plane_name
        ]["num_pcs"]
    )

    for bootstrap_index in range(
        PCA_BOOTSTRAP_REPLICATES
    ):

        # ----------------------------------------------------
        # Resample participants with replacement
        # ----------------------------------------------------

        sampled_participants = rng.choice(
            pca_participants,
            size=n_pca_participants,
            replace=True
        )

        bootstrap_matrix = (
            make_group_mean_pca_matrix(
                sidestep_segments,
                axis,
                sampled_participants=
                    sampled_participants
            )
        )

        bootstrap_standardized = (
            StandardScaler().fit_transform(
                bootstrap_matrix
            )
        )

        # ----------------------------------------------------
        # Full PCA for Kaiser-retention stability
        # ----------------------------------------------------

        bootstrap_full = PCA()

        bootstrap_full.fit(
            bootstrap_standardized
        )

        bootstrap_eigenvalues = (
            bootstrap_full.explained_variance_
        )

        bootstrap_kaiser_count = int(
            np.sum(
                bootstrap_eigenvalues > 1.0
            )
        )

        bootstrap_retention_rows.append({
            "Plane": plane_name,
            "Bootstrap_iteration":
                bootstrap_index + 1,
            "Kaiser_PC_count":
                bootstrap_kaiser_count
        })

        # ----------------------------------------------------
        # Fit same number of PCs as reference solution
        #
        # This permits direct stability comparison.
        # ----------------------------------------------------

        bootstrap_pca = PCA(
            n_components=reference_n_pcs
        )

        bootstrap_pca.fit(
            bootstrap_standardized
        )

        bootstrap_coefficients = (
            bootstrap_pca.components_.T
        )

        bootstrap_explained_variance = (
            bootstrap_pca
            .explained_variance_ratio_
            * 100.0
        )

        # ----------------------------------------------------
        # Component matching
        #
        # Bootstrap PC order may switch.
        # Similarity is based on absolute dot product
        # between unit-length eigenvectors.
        # ----------------------------------------------------

        similarity_matrix = np.abs(
            reference_coefficients.T
            @ bootstrap_coefficients
        )

        reference_indices, bootstrap_indices = (
            linear_sum_assignment(
                -similarity_matrix
            )
        )

        aligned_coefficients = np.empty(
            (
                len(SEGMENT_ORDER),
                reference_n_pcs
            ),
            dtype=float
        )

        aligned_explained_variance = np.empty(
            reference_n_pcs,
            dtype=float
        )

        component_similarity = np.empty(
            reference_n_pcs,
            dtype=float
        )

        # ----------------------------------------------------
        # Align component order and sign
        # ----------------------------------------------------

        for (
            reference_index,
            bootstrap_component_index
        ) in zip(
            reference_indices,
            bootstrap_indices
        ):

            coefficient_vector = (
                bootstrap_coefficients[
                    :,
                    bootstrap_component_index
                ]
                .copy()
            )

            signed_similarity = float(
                reference_coefficients[
                    :,
                    reference_index
                ]
                @ coefficient_vector
            )

            # PCA component signs are arbitrary.
            # Flip the bootstrap component when required.
            if signed_similarity < 0:

                coefficient_vector *= -1.0

            aligned_coefficients[
                :,
                reference_index
            ] = coefficient_vector

            aligned_explained_variance[
                reference_index
            ] = (
                bootstrap_explained_variance[
                    bootstrap_component_index
                ]
            )

            component_similarity[
                reference_index
            ] = abs(
                signed_similarity
            )

        # ----------------------------------------------------
        # Store component-level results
        # ----------------------------------------------------

        for pc_index in range(
            reference_n_pcs
        ):

            bootstrap_component_rows.append({
                "Plane": plane_name,
                "Bootstrap_iteration":
                    bootstrap_index + 1,
                "PC":
                    f"PC{pc_index + 1}",
                "Explained_variance_percent":
                    float(
                        aligned_explained_variance[
                            pc_index
                        ]
                    ),
                "Coefficient_similarity":
                    float(
                        component_similarity[
                            pc_index
                        ]
                    )
            })

        # ----------------------------------------------------
        # Store segment-level PCA coefficients
        # ----------------------------------------------------

        for pc_index in range(
            reference_n_pcs
        ):

            for (
                segment_index,
                segment
            ) in enumerate(
                SEGMENT_ORDER
            ):

                bootstrap_coefficient_rows.append({
                    "Plane":
                        plane_name,
                    "Bootstrap_iteration":
                        bootstrap_index + 1,
                    "PC":
                        f"PC{pc_index + 1}",
                    "Segment":
                        segment,
                    "Coefficient":
                        float(
                            aligned_coefficients[
                                segment_index,
                                pc_index
                            ]
                        )
                })

        if (
            bootstrap_index + 1
        ) % 250 == 0:

            print(
                f"{plane_name}: "
                f"{bootstrap_index + 1}/"
                f"{PCA_BOOTSTRAP_REPLICATES}"
            )


# Convert bootstrap output to DataFrames.
bootstrap_component_df = pd.DataFrame(
    bootstrap_component_rows
)

bootstrap_coefficient_df = pd.DataFrame(
    bootstrap_coefficient_rows
)

bootstrap_retention_df = pd.DataFrame(
    bootstrap_retention_rows
)


# ============================================================
# BOOTSTRAP COMPONENT-STABILITY SUMMARY
# ============================================================

component_stability_summary = (
    bootstrap_component_df
    .groupby(
        ["Plane", "PC"],
        observed=True
    )
    .agg(
        Explained_variance_median=(
            "Explained_variance_percent",
            "median"
        ),

        Explained_variance_CI_lower=(
            "Explained_variance_percent",
            lambda x:
                np.percentile(x, 2.5)
        ),

        Explained_variance_CI_upper=(
            "Explained_variance_percent",
            lambda x:
                np.percentile(x, 97.5)
        ),

        Coefficient_similarity_median=(
            "Coefficient_similarity",
            "median"
        ),

        Coefficient_similarity_CI_lower=(
            "Coefficient_similarity",
            lambda x:
                np.percentile(x, 2.5)
        ),

        Coefficient_similarity_CI_upper=(
            "Coefficient_similarity",
            lambda x:
                np.percentile(x, 97.5)
        )
    )
    .reset_index()
)


# ============================================================
# BOOTSTRAP SEGMENT-COEFFICIENT SUMMARY
# ============================================================

coefficient_stability_summary = (
    bootstrap_coefficient_df
    .groupby(
        [
            "Plane",
            "PC",
            "Segment"
        ],
        observed=True
    )["Coefficient"]
    .agg(
        Bootstrap_median="median",

        CI_lower=lambda x:
            np.percentile(x, 2.5),

        CI_upper=lambda x:
            np.percentile(x, 97.5)
    )
    .reset_index()
)


# ------------------------------------------------------------
# Add original/reference coefficients
# and bootstrap sign consistency.
# ------------------------------------------------------------

reference_coefficient_rows = []

for plane_name in PLANE_AXES:

    reference_coefficients_df = (
        pca_results[
            plane_name
        ]["coefficients"]
    )

    for pc in (
        reference_coefficients_df.columns
    ):

        for segment in (
            reference_coefficients_df.index
        ):

            reference_value = float(
                reference_coefficients_df
                .loc[
                    segment,
                    pc
                ]
            )

            bootstrap_values = (
                bootstrap_coefficient_df.loc[
                    (
                        bootstrap_coefficient_df[
                            "Plane"
                        ]
                        == plane_name
                    )
                    &
                    (
                        bootstrap_coefficient_df[
                            "PC"
                        ]
                        == pc
                    )
                    &
                    (
                        bootstrap_coefficient_df[
                            "Segment"
                        ]
                        == segment
                    ),
                    "Coefficient"
                ]
                .to_numpy(dtype=float)
            )

            # For coefficients exactly at zero, sign consistency
            # is not meaningful. In practice this is unlikely.
            if reference_value == 0:

                sign_consistency = np.nan

            else:

                sign_consistency = float(
                    np.mean(
                        np.sign(
                            bootstrap_values
                        )
                        ==
                        np.sign(
                            reference_value
                        )
                    )
                )

            reference_coefficient_rows.append({
                "Plane":
                    plane_name,
                "PC":
                    pc,
                "Segment":
                    segment,
                "Reference_coefficient":
                    reference_value,
                "Sign_consistency":
                    sign_consistency
            })


reference_coefficient_df = pd.DataFrame(
    reference_coefficient_rows
)

coefficient_stability_summary = (
    coefficient_stability_summary
    .merge(
        reference_coefficient_df,
        on=[
            "Plane",
            "PC",
            "Segment"
        ],
        how="left"
    )
)

# Whether the 95% bootstrap interval excludes zero.
coefficient_stability_summary[
    "Bootstrap_CI_excludes_zero"
] = (
    (
        coefficient_stability_summary[
            "CI_lower"
        ] > 0
    )
    |
    (
        coefficient_stability_summary[
            "CI_upper"
        ] < 0
    )
)


# ============================================================
# KAISER RETENTION STABILITY
# ============================================================

retention_summary = (
    bootstrap_retention_df
    .groupby(
        [
            "Plane",
            "Kaiser_PC_count"
        ],
        observed=True
    )
    .size()
    .reset_index(
        name="Frequency"
    )
)

retention_summary[
    "Proportion"
] = (
    retention_summary[
        "Frequency"
    ]
    /
    PCA_BOOTSTRAP_REPLICATES
)

retention_summary = (
    retention_summary
    .sort_values(
        [
            "Plane",
            "Kaiser_PC_count"
        ]
    )
    .reset_index(drop=True)
)


# ============================================================
# SAVE PCA STABILITY TABLES
# ============================================================

# bootstrap_component_df.to_csv(
#     "PCA_bootstrap_component_results_full.csv",
#     index=False
# )

# bootstrap_retention_df.to_csv(
#     "PCA_bootstrap_Kaiser_retention_full.csv",
#     index=False
# )

# component_stability_summary.to_csv(
#     "PCA_bootstrap_component_stability.csv",
#     index=False
# )

# coefficient_stability_summary.to_csv(
#     "PCA_bootstrap_coefficient_stability.csv",
#     index=False
# )

# retention_summary.to_csv(
#     "PCA_bootstrap_Kaiser_retention.csv",
#     index=False
# )


# ============================================================
# PRINT IMPORTANT PCA OUTPUT
# ============================================================

print(
    "\n================ "
    "PCA REFERENCE SUMMARY "
    "================"
)

for plane_name in PLANE_AXES:

    retained_rows = (
        reference_summary_df[
            (
                reference_summary_df[
                    "Plane"
                ]
                == plane_name
            )
            &
            (
                reference_summary_df[
                    "Retained_by_Kaiser"
                ]
                == True
            )
        ]
    )

    print(f"\n{plane_name}")

    print(
        retained_rows[
            [
                "PC",
                "Eigenvalue",
                "Explained_variance_percent"
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


print(
    "\n================ "
    "PCA BOOTSTRAP COMPONENT STABILITY "
    "================"
)

print(
    component_stability_summary
    .round(4)
    .to_string(index=False)
)


print(
    "\n================ "
    "PCA KAISER RETENTION STABILITY "
    "================"
)

print(
    retention_summary
    .round(4)
    .to_string(index=False)
)


# ============================================================
# UPDATED MAIN PCA FIGURES
# Figures 4-6
#
# These display PCA COEFFICIENTS rather than calling the
# values physical segmental contributions or loadings.
# ============================================================

color_patches = [
    mpatches.Patch(
        color="#E5A84C",
        label="Upper limbs"
    ),
    mpatches.Patch(
        color="#72A7E0",
        label="Lower limbs"
    ),
    mpatches.Patch(
        color="#74B97E",
        label="Trunk"
    ),
    mpatches.Patch(
        facecolor="white",
        edgecolor="black",
        hatch="//",
        label="Left side"
    ),
    mpatches.Patch(
        facecolor="white",
        edgecolor="black",
        hatch="\\",
        label="Right side"
    ),
    mpatches.Patch(
        facecolor="white",
        edgecolor="black",
        hatch="",
        label="Core"
    )
]


for plane_name in PLANE_AXES:

    coefficients_df = (
        pca_results[
            plane_name
        ]["coefficients"]
    )

    num_pcs = (
        pca_results[
            plane_name
        ]["num_pcs"]
    )

    explained_variance = (
        pca_results[
            plane_name
        ]["explained_variance"]
    )

    fig, axes = plt.subplots(
        num_pcs,
        1,
        figsize=(
            18,
            4 * num_pcs
        ),
        sharex=True
    )

    if num_pcs == 1:
        axes = [axes]

    # Symmetric y-limits across PCs within each plane.
    maximum_absolute_coefficient = (
        np.abs(
            coefficients_df.to_numpy()
        )
        .max()
    )

    y_limit = (
        maximum_absolute_coefficient
        * 1.15
    )

    x_positions = np.arange(
        len(SEGMENT_ORDER)
    )

    for pc_index in range(
        num_pcs
    ):

        ax = axes[pc_index]

        pc_values = (
            coefficients_df.iloc[
                :,
                pc_index
            ]
        )

        for (
            segment_index,
            segment
        ) in enumerate(
            SEGMENT_ORDER
        ):

            ax.bar(
                x_positions[
                    segment_index
                ],
                pc_values.iloc[
                    segment_index
                ],
                color=
                    segment_colors[
                        segment
                    ],
                hatch=
                    segment_hatches[
                        segment
                    ],
                edgecolor="black",
                alpha=0.9
            )

        ax.axhline(
            0,
            color="black",
            linewidth=1
        )

        ax.set_ylim(
            -y_limit,
            y_limit
        )

        ax.set_ylabel(
            f"PC{pc_index + 1}\n"
            "PCA Coefficient",
            fontsize=22,
            labelpad=10
        )

        ax.set_title(
            f"{plane_name} Plane - "
            f"PC{pc_index + 1} "
            f"({explained_variance[pc_index]:.1f}%)",
            fontsize=26
        )

        ax.tick_params(
            axis="y",
            labelsize=18
        )

        ax.grid(
            True,
            linestyle="--",
            alpha=0.4
        )

    axes[-1].set_xticks(
        x_positions
    )

    axes[-1].set_xticklabels(
        [
            legend_display[label]
            for label
            in segment_display_labels
        ],
        fontsize=16,
        ha="right",
        rotation=45
    )

    fig.legend(
        handles=color_patches,
        ncols=2,
        bbox_to_anchor=(
            0.5,
            -0.02
        ),
        fontsize=16,
        loc="lower center",
        frameon=True
    )

    fig.tight_layout(
        rect=[
            0,
            0.10,
            1,
            1
        ]
    )

    filename = (
        f"PCA_coefficients_"
        f"{plane_name.lower()}.png"
    )

    fig.savefig(
        filename,
        dpi=600,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# SUPPLEMENTARY PCA COEFFICIENT STABILITY FIGURES
#
# Reference coefficient:
#     point
#
# Participant-bootstrap uncertainty:
#     95% percentile interval
#
# These figures are useful for an appendix/supplement and for
# responding to Reviewer B3-B5.
# ============================================================

for plane_name in PLANE_AXES:

    num_pcs = (
        pca_results[
            plane_name
        ]["num_pcs"]
    )

    fig, axes = plt.subplots(
        num_pcs,
        1,
        figsize=(
            18,
            4 * num_pcs
        ),
        sharex=True
    )

    if num_pcs == 1:
        axes = [axes]

    plane_stability = (
        coefficient_stability_summary[
            coefficient_stability_summary[
                "Plane"
            ]
            == plane_name
        ]
    )

    for pc_index in range(
        num_pcs
    ):

        pc_name = (
            f"PC{pc_index + 1}"
        )

        ax = axes[
            pc_index
        ]

        pc_data = (
            plane_stability[
                plane_stability[
                    "PC"
                ]
                == pc_name
            ]
            .set_index(
                "Segment"
            )
            .reindex(
                SEGMENT_ORDER
            )
        )

        reference_values = (
            pc_data[
                "Reference_coefficient"
            ]
            .to_numpy(dtype=float)
        )

        lower_values = (
            pc_data[
                "CI_lower"
            ]
            .to_numpy(dtype=float)
        )

        upper_values = (
            pc_data[
                "CI_upper"
            ]
            .to_numpy(dtype=float)
        )

        lower_error = (
            reference_values
            - lower_values
        )

        upper_error = (
            upper_values
            - reference_values
        )

        # Numerical protection in case percentile interval
        # does not contain the exact original estimate.
        lower_error = np.maximum(
            lower_error,
            0
        )

        upper_error = np.maximum(
            upper_error,
            0
        )

        ax.errorbar(
            np.arange(
                len(SEGMENT_ORDER)
            ),
            reference_values,
            yerr=np.vstack(
                [
                    lower_error,
                    upper_error
                ]
            ),
            fmt="o",
            capsize=3,
            linewidth=1
        )

        ax.axhline(
            0,
            color="black",
            linewidth=1
        )

        ax.set_ylabel(
            f"{pc_name}\n"
            "PCA Coefficient",
            fontsize=18
        )

        ax.set_title(
            f"{plane_name} Plane - "
            f"{pc_name}",
            fontsize=21
        )

        ax.grid(
            True,
            linestyle="--",
            alpha=0.35
        )

    axes[-1].set_xticks(
        np.arange(
            len(SEGMENT_ORDER)
        )
    )

    axes[-1].set_xticklabels(
        [
            legend_display[label]
            for label
            in segment_display_labels
        ],
        fontsize=14,
        ha="right",
        rotation=45
    )

    fig.tight_layout()

    fig.savefig(
        f"PCA_bootstrap_stability_"
        f"{plane_name.lower()}.png",
        dpi=600,
        bbox_inches="tight"
    )

    plt.close(fig)


print(
    "\n================ "
    "PCA OUTPUT FILES CREATED "
    "================"
)

for filename in [
    "PCA_reference_summary.csv",

    "PCA_reference_coefficients_frontal.csv",
    "PCA_reference_coefficients_sagittal.csv",
    "PCA_reference_coefficients_transverse.csv",

    "PCA_reference_scores_frontal.csv",
    "PCA_reference_scores_sagittal.csv",
    "PCA_reference_scores_transverse.csv",

    "PCA_bootstrap_component_stability.csv",
    "PCA_bootstrap_coefficient_stability.csv",
    "PCA_bootstrap_Kaiser_retention.csv",

    "PCA_scree_plots.png",

    "PCA_coefficients_frontal.png",
    "PCA_coefficients_sagittal.png",
    "PCA_coefficients_transverse.png",

    "PCA_bootstrap_stability_frontal.png",
    "PCA_bootstrap_stability_sagittal.png",
    "PCA_bootstrap_stability_transverse.png"
]:
    print(filename)


# %%
# Figure 3: Participant-level paired WBAM fluctuation magnitudes

fig, ax = plt.subplots(figsize=(7, 6))

x_positions = np.arange(len(PLANE_ORDER))

# Connect the three anatomical-plane values from the same participant
for participant, participant_data in df_long.groupby("Participant"):

    participant_data = (
        participant_data
        .set_index("Plane")
        .reindex(PLANE_ORDER)
    )

    y_values = participant_data["Peak_LWB"].to_numpy(dtype=float)

    ax.plot(
        x_positions,
        y_values,
        color="0.7",
        linewidth=1,
        alpha=0.7,
        zorder=1
    )

# Plot participant-level values for each anatomical plane
for i, plane in enumerate(PLANE_ORDER):

    plane_values = df_long.loc[
        df_long["Plane"] == plane,
        "Peak_LWB"
    ].to_numpy(dtype=float)

    ax.scatter(
        np.full(len(plane_values), i),
        plane_values,
        s=40,
        zorder=2,
        label=plane
    )

# Axis formatting
ax.set_xticks(x_positions)
ax.set_xticklabels(PLANE_ORDER, fontsize=14)

ax.set_xlabel(
    "Anatomical Plane",
    fontsize=14
)

ax.set_ylabel(
    "Peak Difference in Normalized\nWhole-body Angular Momentum",
    fontsize=14
)

ax.tick_params(
    axis="y",
    labelsize=12
)

# Remove unnecessary top and right borders
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout()

fig.savefig(
    "Figure3_paired_peak_difference.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# %%
# ============================================================
# Representative individual trial selection
#
# The representative trial is defined as the trial with the
# smallest RMSE relative to the participant-balanced group mean
# WBAM trajectories across all three anatomical planes and the
# full analyzed movement window (Preparation + Sidestep +
# Recovery).
# ============================================================

REPRESENTATIVE_PHASES = [
    "Preparation",
    "Sidestep",
    "Recovery"
]

REPRESENTATIVE_AXES = {
    "Frontal": "X",
    "Sagittal": "Y",
    "Transverse": "Z"
}


# ------------------------------------------------------------
# Participant-balanced group mean reference waveform
#
# wbam_averaged already contains one mean trajectory per
# participant, so averaging this dataframe gives equal weight
# to each participant rather than to each trial.
# ------------------------------------------------------------

representative_reference = (
    wbam_averaged[
        wbam_averaged["Phase"].isin(
            REPRESENTATIVE_PHASES
        )
    ]
    .groupby(
        ["Frame", "Phase"],
        observed=True
    )[["X", "Y", "Z"]]
    .mean()
    .reset_index()
    .sort_values("Frame")
)


# ------------------------------------------------------------
# Calculate RMSE for every individual trial
# ------------------------------------------------------------

representative_trial_rows = []

trial_data_for_selection = (
    wbam_interpolated[
        wbam_interpolated["Phase"].isin(
            REPRESENTATIVE_PHASES
        )
    ]
    .copy()
)


for (
    participant,
    trial
), trial_data in trial_data_for_selection.groupby(
    ["Participant", "Trial"]
):

    trial_data = (
        trial_data[
            [
                "Frame",
                "Phase",
                "X",
                "Y",
                "Z"
            ]
        ]
        .sort_values("Frame")
    )

    comparison = representative_reference.merge(
        trial_data,
        on=["Frame", "Phase"],
        how="inner",
        suffixes=("_Group", "_Trial")
    )

    if len(comparison) != len(
        representative_reference
    ):
        raise ValueError(
            f"Frame mismatch for "
            f"{participant}, trial {trial}. "
            f"Expected "
            f"{len(representative_reference)} "
            f"rows but found "
            f"{len(comparison)}."
        )

    plane_rmses = {}

    for plane, axis in (
        REPRESENTATIVE_AXES.items()
    ):

        differences = (
            comparison[
                f"{axis}_Trial"
            ].to_numpy(dtype=float)
            -
            comparison[
                f"{axis}_Group"
            ].to_numpy(dtype=float)
        )

        plane_rmses[plane] = float(
            np.sqrt(
                np.mean(
                    differences ** 2
                )
            )
        )

    # Combined RMSE across all frames and all three planes.
    all_differences = np.column_stack([
        comparison["X_Trial"].to_numpy(
            dtype=float
        )
        -
        comparison["X_Group"].to_numpy(
            dtype=float
        ),

        comparison["Y_Trial"].to_numpy(
            dtype=float
        )
        -
        comparison["Y_Group"].to_numpy(
            dtype=float
        ),

        comparison["Z_Trial"].to_numpy(
            dtype=float
        )
        -
        comparison["Z_Group"].to_numpy(
            dtype=float
        )
    ])

    combined_rmse = float(
        np.sqrt(
            np.mean(
                all_differences ** 2
            )
        )
    )


    # Also calculate sidestep-only RMSE for descriptive
    # checking, although it is not used for selection.
    sidestep_comparison = comparison[
        comparison["Phase"] == "Sidestep"
    ]

    sidestep_differences = np.column_stack([
        sidestep_comparison[
            "X_Trial"
        ].to_numpy(dtype=float)
        -
        sidestep_comparison[
            "X_Group"
        ].to_numpy(dtype=float),

        sidestep_comparison[
            "Y_Trial"
        ].to_numpy(dtype=float)
        -
        sidestep_comparison[
            "Y_Group"
        ].to_numpy(dtype=float),

        sidestep_comparison[
            "Z_Trial"
        ].to_numpy(dtype=float)
        -
        sidestep_comparison[
            "Z_Group"
        ].to_numpy(dtype=float)
    ])

    sidestep_rmse = float(
        np.sqrt(
            np.mean(
                sidestep_differences ** 2
            )
        )
    )


    representative_trial_rows.append({
        "Participant": participant,
        "Trial": trial,
        "RMSE_Frontal":
            plane_rmses["Frontal"],
        "RMSE_Sagittal":
            plane_rmses["Sagittal"],
        "RMSE_Transverse":
            plane_rmses["Transverse"],
        "Combined_RMSE_full_window":
            combined_rmse,
        "Combined_RMSE_sidestep_only":
            sidestep_rmse
    })


representative_trial_ranking = (
    pd.DataFrame(
        representative_trial_rows
    )
    .sort_values(
        "Combined_RMSE_full_window"
    )
    .reset_index(drop=True)
)

representative_trial_ranking[
    "RMSE_rank"
] = (
    np.arange(
        1,
        len(
            representative_trial_ranking
        ) + 1
    )
)


# ------------------------------------------------------------
# Selected representative trial
# ------------------------------------------------------------

selected_representative = (
    representative_trial_ranking.iloc[0]
)

REPRESENTATIVE_PARTICIPANT = (
    selected_representative[
        "Participant"
    ]
)

REPRESENTATIVE_TRIAL = int(
    selected_representative[
        "Trial"
    ]
)


print(
    "\n================ "
    "REPRESENTATIVE TRIAL SELECTION "
    "================"
)

print(
    "\nTop 10 trials ranked by "
    "combined WBAM RMSE:"
)

print(
    representative_trial_ranking
    .head(10)
    .round(6)
    .to_string(index=False)
)

print(
    "\nSelected representative trial:"
)

print(
    f"Participant = "
    f"{REPRESENTATIVE_PARTICIPANT}"
)

print(
    f"Trial = "
    f"{REPRESENTATIVE_TRIAL}"
)

print(
    "Combined full-window RMSE = "
    f"{selected_representative['Combined_RMSE_full_window']:.6f}"
)

print(
    "Combined sidestep-only RMSE = "
    f"{selected_representative['Combined_RMSE_sidestep_only']:.6f}"
)


# ------------------------------------------------------------
# Peak-difference values for the selected representative trial
# ------------------------------------------------------------

selected_trial_sidestep = (
    wbam_interpolated[
        (
            wbam_interpolated[
                "Participant"
            ]
            == REPRESENTATIVE_PARTICIPANT
        )
        &
        (
            wbam_interpolated[
                "Trial"
            ]
            == REPRESENTATIVE_TRIAL
        )
        &
        (
            wbam_interpolated[
                "Phase"
            ]
            == "Sidestep"
        )
    ]
    .copy()
)


representative_peak_rows = []

for plane, axis in (
    REPRESENTATIVE_AXES.items()
):

    values = (
        selected_trial_sidestep[
            axis
        ]
        .to_numpy(dtype=float)
    )

    maximum = float(
        np.max(values)
    )

    minimum = float(
        np.min(values)
    )

    peak_difference = (
        maximum - minimum
    )

    representative_peak_rows.append({
        "Plane": plane,
        "Minimum": minimum,
        "Maximum": maximum,
        "Peak_difference":
            peak_difference
    })


representative_peak_summary = (
    pd.DataFrame(
        representative_peak_rows
    )
)


print(
    "\nPeak differences of selected "
    "representative trial:"
)

print(
    representative_peak_summary
    .round(6)
    .to_string(index=False)
)


# ------------------------------------------------------------
# Save outputs
# ------------------------------------------------------------

# representative_trial_ranking.to_csv(
#     "representative_trial_RMSE_ranking.csv",
#     index=False
# )

# representative_peak_summary.to_csv(
#     "representative_trial_peak_differences.csv",
#     index=False
# )


# print(
#     "\nRepresentative-trial files created:"
# )

# print(
#     "representative_trial_RMSE_ranking.csv"
# )

# print(
#     "representative_trial_peak_differences.csv"
# )

# %%
# ============================================================
# Supplementary figure:
# Representative individual trial
#
# Panel A:
# Processed representative WBAM trajectory versus the
# participant-balanced group mean across Preparation,
# Sidestep, and Recovery.
#
# Panel B:
# Minimally processed segmental angular momentum trajectories
# during the original sidestep frames, together with the
# processed WBAM trajectory used for the peak-difference
# calculation.
# ============================================================

from matplotlib.lines import Line2D


# ============================================================
# 1. PREPARE REPRESENTATIVE WBAM DATA
# ============================================================

representative_wbam_full = (
    wbam_interpolated[
        (
            wbam_interpolated["Participant"]
            == REPRESENTATIVE_PARTICIPANT
        )
        &
        (
            wbam_interpolated["Trial"]
            == REPRESENTATIVE_TRIAL
        )
        &
        (
            wbam_interpolated["Phase"].isin(
                REPRESENTATIVE_PHASES
            )
        )
    ]
    .copy()
)


# ------------------------------------------------------------
# Participant-balanced group mean
#
# wbam_averaged contains one participant-level mean waveform
# per participant. Averaging these trajectories therefore gives
# equal weight to each participant.
# ------------------------------------------------------------

representative_group_mean = (
    wbam_averaged[
        wbam_averaged["Phase"].isin(
            REPRESENTATIVE_PHASES
        )
    ]
    .groupby(
        ["Frame", "Phase"],
        observed=True
    )[["X", "Y", "Z"]]
    .mean()
    .reset_index()
)


# ------------------------------------------------------------
# Composite plotting coordinate for Panel A
# ------------------------------------------------------------

representative_wbam_plot = (
    add_figure2_phase_coordinate(
        representative_wbam_full
    )
)

representative_group_plot = (
    add_figure2_phase_coordinate(
        representative_group_mean
    )
)


# ============================================================
# 2. PREPARE MINIMALLY PROCESSED SEGMENTAL TRAJECTORIES
#
# IMPORTANT:
# segment_df is used here rather than segment_interpolated.
#
# Therefore, the segmental trajectories shown in Panel B are
# taken from the exported normalized angular-momentum data
# before the Python 6-Hz filtering and time interpolation.
# ============================================================

representative_segments_raw = (
    segment_df[
        (
            segment_df["Participant"]
            == REPRESENTATIVE_PARTICIPANT
        )
        &
        (
            segment_df["Trial"]
            == REPRESENTATIVE_TRIAL
        )
        &
        (
            segment_df["Phase"]
            == "Sidestep"
        )
    ]
    .copy()
)


# ============================================================
# 3. GET ORIGINAL SIDESTEP EVENT FRAMES
# ============================================================

representative_event_row = (
    events_df[
        (
            events_df["Participant"]
            == REPRESENTATIVE_PARTICIPANT
        )
        &
        (
            events_df["Trial"]
            == REPRESENTATIVE_TRIAL
        )
    ]
)


if representative_event_row.empty:

    raise ValueError(
        "No event information found for the selected "
        "representative trial."
    )


representative_footstrike_ic = int(
    representative_event_row[
        "FootStrike_IC"
    ].iloc[0]
)

representative_footoff_opp = int(
    representative_event_row[
        "FootOff_OPP"
    ].iloc[0]
)


representative_original_sidestep_frames = (
    representative_footoff_opp
    - representative_footstrike_ic
)


if representative_original_sidestep_frames <= 0:

    raise ValueError(
        "Invalid sidestep event timing for the "
        "representative trial."
    )


# ------------------------------------------------------------
# Convert ORIGINAL sidestep frames to 0-100%
#
# This is only an x-axis representation.
# No interpolation is performed here.
# ------------------------------------------------------------

representative_segments_raw[
    "Sidestep_percent"
] = (
    (
        representative_segments_raw["Frame"]
        - representative_footstrike_ic
    )
    /
    representative_original_sidestep_frames
    * 100.0
)


# ============================================================
# 4. PREPARE PROCESSED WBAM DURING SIDESTEP
#
# This is the trajectory actually used in the statistical
# peak-difference analysis.
# ============================================================

representative_wbam_sidestep = (
    representative_wbam_full[
        representative_wbam_full["Phase"]
        == "Sidestep"
    ]
    .copy()
)


representative_wbam_sidestep[
    "Sidestep_percent"
] = (
    (
        representative_wbam_sidestep["Frame"]
        - PREPARATION_FRAMES
    )
    /
    (
        TARGET_SIDESTEP_FRAMES
        - 1
    )
    * 100.0
)


# ============================================================
# 5. PLANE DEFINITIONS
# ============================================================

representative_plane_axes = {
    "Frontal": "X",
    "Sagittal": "Y",
    "Transverse": "Z"
}


# ============================================================
# 6. SEGMENT DEFINITIONS
#
# RPV = pelvis
# RTX = thorax
# RHE = head
#
# These are treated as trunk segments, not right-side segments.
# ============================================================

representative_trunk_segments = {
    "RPV",
    "RTX",
    "RHE"
}


# ------------------------------------------------------------
# Line styles
#
# Left limb  = solid
# Right limb = dashed
# Trunk      = solid
#
# Segment group is indicated primarily by color.
# ------------------------------------------------------------

representative_segment_linestyles = {}


for segment in SEGMENT_ORDER:

    if segment in representative_trunk_segments:

        representative_segment_linestyles[
            segment
        ] = "-"

    elif segment.startswith("L"):

        representative_segment_linestyles[
            segment
        ] = "-"

    elif segment.startswith("R"):

        representative_segment_linestyles[
            segment
        ] = "--"

    else:

        representative_segment_linestyles[
            segment
        ] = "-"


# ============================================================
# 7. CREATE FIGURE
#
# Panel B is intentionally larger because it contains
# 17 segmental trajectories.
# ============================================================

fig, axes = plt.subplots(
    2,
    3,
    figsize=(18, 14),
    gridspec_kw={
        "height_ratios": [
            0.8,
            1.45
        ]
    }
)


# ============================================================
# PANEL A
# Representative processed WBAM versus group mean
# ============================================================

for column_index, (
    plane_name,
    axis_name
) in enumerate(
    representative_plane_axes.items()
):

    ax = axes[
        0,
        column_index
    ]


    # --------------------------------------------------------
    # Participant-balanced group mean
    # --------------------------------------------------------

    for phase in REPRESENTATIVE_PHASES:

        group_phase = (
            representative_group_plot[
                representative_group_plot[
                    "Phase"
                ]
                == phase
            ]
            .sort_values(
                "Plot_X"
            )
        )


        ax.plot(
            group_phase[
                "Plot_X"
            ],
            group_phase[
                axis_name
            ],
            color="0.65",
            linestyle="--",
            linewidth=2.0,
            zorder=1
        )


    # --------------------------------------------------------
    # Representative individual trial
    # --------------------------------------------------------

    for phase in REPRESENTATIVE_PHASES:

        trial_phase = (
            representative_wbam_plot[
                representative_wbam_plot[
                    "Phase"
                ]
                == phase
            ]
            .sort_values(
                "Plot_X"
            )
        )


        ax.plot(
            trial_phase[
                "Plot_X"
            ],
            trial_phase[
                axis_name
            ],
            color="black",
            linewidth=2.5,
            zorder=2
        )


    # --------------------------------------------------------
    # Reference lines
    # --------------------------------------------------------

    ax.axhline(
        0,
        color="0.75",
        linestyle=":",
        linewidth=1
    )


    # Sidestep start
    ax.axvline(
        0,
        color="0.75",
        linewidth=1
    )


    # Sidestep end
    ax.axvline(
        1,
        color="0.75",
        linewidth=1
    )


    # --------------------------------------------------------
    # Axis formatting
    # --------------------------------------------------------

    ax.set_xlim(
        -1,
        2
    )


    ax.set_xticks([
        -1,
        -0.5,
        0,
        0.5,
        1,
        1.5,
        2
    ])


    ax.set_xticklabels([
        "-1 s",
        "-0.5 s",
        "0%",
        "50%",
        "100%",
        "+0.5 s",
        "+1 s"
    ])


    ax.set_title(
        f"{plane_name} plane",
        fontsize=17
    )


    if column_index == 0:

        ax.set_ylabel(
            "Normalized whole-body\nangular momentum",
            fontsize=14
        )


    ax.tick_params(
        axis="both",
        labelsize=11
    )


# ------------------------------------------------------------
# Panel A legend
# ------------------------------------------------------------

top_legend_handles = [

    Line2D(
        [0],
        [0],
        color="black",
        linewidth=2.5,
        label=(
            f"Representative trial "
            f"({REPRESENTATIVE_PARTICIPANT}, "
            f"trial {REPRESENTATIVE_TRIAL})"
        )
    ),

    Line2D(
        [0],
        [0],
        color="0.65",
        linestyle="--",
        linewidth=2,
        label="Participant group mean"
    )
]


axes[
    0,
    2
].legend(
    handles=top_legend_handles,
    loc="upper right",
    frameon=False,
    fontsize=10
)


# ============================================================
# PANEL B
# Minimally processed segmental trajectories +
# processed WBAM peak-difference calculation
# ============================================================

for column_index, (
    plane_name,
    axis_name
) in enumerate(
    representative_plane_axes.items()
):

    ax = axes[
        1,
        column_index
    ]


    # --------------------------------------------------------
    # Minimally processed segmental trajectories
    # --------------------------------------------------------

    for segment in SEGMENT_ORDER:

        segment_data = (
            representative_segments_raw[
                representative_segments_raw[
                    "Segment"
                ]
                == segment
            ]
            .dropna(
                subset=[
                    "Sidestep_percent",
                    axis_name
                ]
            )
            .sort_values(
                "Sidestep_percent"
            )
        )


        ax.plot(
            segment_data[
                "Sidestep_percent"
            ],
            segment_data[
                axis_name
            ],
            color=segment_colors[
                segment
            ],
            linestyle=
                representative_segment_linestyles[
                    segment
                ],
            linewidth=1.35,
            alpha=0.72,
            zorder=1
        )


    # --------------------------------------------------------
    # Processed WBAM used in analysis
    # --------------------------------------------------------

    wbam_plane = (
        representative_wbam_sidestep
        .sort_values(
            "Sidestep_percent"
        )
    )


    ax.plot(
        wbam_plane[
            "Sidestep_percent"
        ],
        wbam_plane[
            axis_name
        ],
        color="black",
        linewidth=3.0,
        zorder=4
    )


    # ========================================================
    # Peak-difference calculation
    # ========================================================

    values = (
        wbam_plane[
            axis_name
        ]
        .to_numpy(
            dtype=float
        )
    )


    x_values = (
        wbam_plane[
            "Sidestep_percent"
        ]
        .to_numpy(
            dtype=float
        )
    )


    maximum_index = int(
        np.argmax(
            values
        )
    )

    minimum_index = int(
        np.argmin(
            values
        )
    )


    maximum_value = float(
        values[
            maximum_index
        ]
    )

    minimum_value = float(
        values[
            minimum_index
        ]
    )


    maximum_x = float(
        x_values[
            maximum_index
        ]
    )

    minimum_x = float(
        x_values[
            minimum_index
        ]
    )


    peak_difference = (
        maximum_value
        - minimum_value
    )


    # --------------------------------------------------------
    # Mark maximum and minimum
    # --------------------------------------------------------

    ax.scatter(
        maximum_x,
        maximum_value,
        color="black",
        s=48,
        zorder=5
    )


    ax.scatter(
        minimum_x,
        minimum_value,
        color="black",
        s=48,
        zorder=5
    )


    # --------------------------------------------------------
    # Horizontal maximum/minimum guides
    # --------------------------------------------------------

    ax.axhline(
        maximum_value,
        color="0.45",
        linestyle=":",
        linewidth=1
    )


    ax.axhline(
        minimum_value,
        color="0.45",
        linestyle=":",
        linewidth=1
    )


    # --------------------------------------------------------
    # Peak-difference double arrow
    # --------------------------------------------------------

    arrow_x = 104.0


    ax.annotate(
        "",
        xy=(
            arrow_x,
            maximum_value
        ),
        xytext=(
            arrow_x,
            minimum_value
        ),
        arrowprops=dict(
            arrowstyle="<->",
            color="black",
            linewidth=1.6
        ),
        annotation_clip=False
    )


    ax.text(
        108,
        (
            maximum_value
            + minimum_value
        )
        / 2,
        (
            f"Peak difference\n"
            f"= {peak_difference:.4f}"
        ),
        va="center",
        fontsize=11
    )


    # --------------------------------------------------------
    # Zero reference line
    # --------------------------------------------------------

    ax.axhline(
        0,
        color="0.75",
        linestyle="--",
        linewidth=1,
        zorder=0
    )


    # --------------------------------------------------------
    # Axis formatting
    # --------------------------------------------------------

    ax.set_xlim(
        0,
        128
    )


    ax.set_xticks([
        0,
        25,
        50,
        75,
        100
    ])


    ax.set_xlabel(
        "Sidestep phase (%)",
        fontsize=13
    )


    if column_index == 0:

        ax.set_ylabel(
            "Normalized segmental and\nwhole-body angular momentum",
            fontsize=14
        )


    ax.tick_params(
        axis="both",
        labelsize=11
    )


# ============================================================
# 8. PANEL B LEGEND
# ============================================================

segment_legend_handles = [

    # --------------------------------------------------------
    # Segment groups
    # --------------------------------------------------------

    Line2D(
        [0],
        [0],
        color="#E5A84C",
        linewidth=2.2,
        label="Upper-limb segments"
    ),

    Line2D(
        [0],
        [0],
        color="#72A7E0",
        linewidth=2.2,
        label="Lower-limb segments"
    ),

    Line2D(
        [0],
        [0],
        color="#74B97E",
        linewidth=2.2,
        label="Trunk segments"
    ),

    # --------------------------------------------------------
    # WBAM
    # --------------------------------------------------------

    Line2D(
        [0],
        [0],
        color="black",
        linewidth=3,
        label="Whole-body angular momentum"
    ),

    # --------------------------------------------------------
    # Limb side
    # --------------------------------------------------------

    Line2D(
        [0],
        [0],
        color="0.4",
        linestyle="-",
        linewidth=1.7,
        label="Left-side limb segment"
    ),

    Line2D(
        [0],
        [0],
        color="0.4",
        linestyle="--",
        linewidth=1.7,
        label="Right-side limb segment"
    )
]


fig.legend(
    handles=segment_legend_handles,
    loc="lower center",
    ncol=3,
    frameon=False,
    fontsize=11,
    bbox_to_anchor=(
        0.5,
        0.012
    )
)


# ============================================================
# 9. PANEL LABELS
# ============================================================

fig.text(
    0.012,
    0.755,
    "A",
    fontsize=20,
    fontweight="bold"
)


fig.text(
    0.012,
    0.325,
    "B",
    fontsize=20,
    fontweight="bold"
)


# ============================================================
# 10. LAYOUT AND SAVE
# ============================================================

fig.tight_layout(
    rect=[
        0.03,
        0.075,
        1,
        1
    ]
)


fig.savefig(
    "Supplementary_representative_trial.png",
    dpi=600,
    bbox_inches="tight"
)


plt.close(fig)


# ============================================================
# 11. OUTPUT INFORMATION
# ============================================================

print(
    "\n================ "
    "FINAL REPRESENTATIVE TRIAL FIGURE CREATED "
    "================"
)


print(
    f"Representative participant: "
    f"{REPRESENTATIVE_PARTICIPANT}"
)


print(
    f"Representative trial: "
    f"{REPRESENTATIVE_TRIAL}"
)


print(
    f"Original sidestep frames: "
    f"{representative_footstrike_ic} "
    f"to "
    f"{representative_footoff_opp}"
)


print(
    "Segmental trajectories in Panel B: "
    "exported normalized data before Python filtering "
    "and interpolation"
)


print(
    "WBAM trajectory in Panel B: "
    "filtered and interpolated trajectory used in "
    "the peak-difference analysis"
)


print(
    "Saved as: "
    "Supplementary_representative_trial.png"
)
# %%
