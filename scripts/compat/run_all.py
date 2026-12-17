"""Re-run every discovery script and compare its output with the saved one.

    python scripts/compat/run_all.py [--update] [--only NAME ...] [--list]

Each entry below is one search (a script and its arguments). Its printed
output is compared, line for line, with scripts/compat/expected/NAME.txt;
--update rewrites that file instead. The saved outputs are the record the
findings document quotes: a search whose winner changes shows up as a diff.

Entries marked "dev set" read the compat dev set (devset.py; TIMIT and
Buckeye copies, licensed, not in the repository) and are skipped when it
is absent. The others need only parselmouth and run anywhere. Scores
against the dev set also need the pipe binary (rust/target/release).

Outputs were saved with Praat 6.1.38 (parselmouth 0.4.7) on x86_64 Linux;
on another platform the last printed digit of an error may differ.
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
EXPECTED = os.path.join(HERE, "expected")
DEVSET = os.path.expanduser("~/local/scr/praatfan-compat/dev")

# name, script (relative to scripts/), arguments, needs the dev set
RUNS = [
    ("resample_blackbox", "compat/resample_blackbox.py", [], False),
    ("resample_pad", "compat/resample_pad.py", ["A", "B", "C"], False),
    ("resample_axis_forms", "compat/resample_axis_forms.py", [], False),
    ("resample_doubling_verify", "cleanroom/resample_doubling/s19_verify.py", [], False),
    ("resample_doubling_sweeps", "cleanroom/resample_doubling/s16_sweeps.py", ["5", "48", "49", "300", "2096", "2097"], False),
    ("resample_doubling_tolerance", "cleanroom/resample_doubling/s18_tolerance.py", [], False),
    ("resample_lowpass_verify", "cleanroom/resample_lowpass/s15_verify.py", [], False),
    ("resample_lowpass_size_offset", "cleanroom/resample_lowpass/s14_NF_offset.py", [], False),
    ("resample_lowpass_cut", "cleanroom/resample_lowpass/s13_Jrule.py", [], False),
    ("cc_frames_grid", "cleanroom/pitch_cc_frames/s45_grid_and_edges.py", [], False),
    ("cc_frames_ties", "cleanroom/pitch_cc_frames/s47_ties.py", [], False),
    ("cc_frames_segments", "cleanroom/pitch_cc_frames/s11_segments.py", [], False),
    ("cc_frames_low_lag_depth", "cleanroom/pitch_cc_frames/s34_lowlag_parabola.py", [], False),
    ("cc_frames_top_lag", "cleanroom/pitch_cc_frames/s41_top_lag_formulas.py", [], False),
    ("cc_depth_every_integer", "cleanroom/pitch_cc_frames/s93_depth_every_integer.py", [], False),
    ("cc_depth_switch_forms", "cleanroom/pitch_cc_frames/s94_depth_switch_forms.py", [], False),
    ("hnr_cc_last_lag_forms", "cleanroom/pitch_cc_frames/s95_hnr_last_lag_forms.py", [], False),
    ("hnr_cc_local_peak", "cleanroom/pitch_cc_frames/s96_hnr_local_peak.py", [], False),
    ("cc_frames_final", "cleanroom/pitch_cc_frames/s39_final_check.py", [], False),
    ("hnr_cc_grid", "cleanroom/pitch_cc_frames/s30_hnr_frames.py", [], False),
    ("hnr_cc_zero_r", "cleanroom/pitch_cc_frames/s70_hnr_zero_r.py", [], False),
    ("hnr_cc_final", "cleanroom/pitch_cc_frames/s71_hnr_final.py", [], False),
    ("formant_window_support", "cleanroom/pitch_cc_frames/s80_formant_support.py", [], False),
    ("formant_window_support_fit", "cleanroom/pitch_cc_frames/s81_formant_support_fit.py", [], False),
    ("formant_window_shape", "cleanroom/pitch_cc_frames/s82_formant_window.py", [], False),
    ("formant_window_edges", "cleanroom/pitch_cc_frames/s85_formant_burg_edge.py", [], False),
    ("formant_window_misc", "cleanroom/pitch_cc_frames/s86_formant_misc.py", [], False),
    ("resample_precision_1", "cleanroom/pitch_cc_frames/s90_resample_p1.py", [], False),
    ("frame_grid_forms", "compat/frame_grid_forms.py", [], False),
    ("markers_and_references", "compat/markers_and_references.py", [], False),
    ("local_peak_region", "compat/local_peak_region.py", [], False),
    ("candidate_rules", "compat/candidate_rules.py", [], False),
    ("hnr_ceiling", "compat/hnr_ceiling.py", [], False),
    ("window_support", "compat/window_support.py", [], False),
    ("intensity_mean", "compat/intensity_mean.py", [], False),
    ("longest_lag", "compat/longest_lag.py", [], False),
    ("sinc_depth", "compat/sinc_depth.py", [], False),
    ("edge_cases", "compat/edge_cases.py", [], False),
    ("default_checks", "compat/default_checks.py", [], False),
    ("spectrogram_grid", "compat/spectrogram_grid.py", [], False),
    ("window_lengths", "compat/window_lengths.py", ["fmt", "ac", "cc", "hnr", "int"], False),
    ("cc_lag_limit", "compat/cc_lag_limit.py", [], False),
    ("int_impulse", "compat/int_impulse.py", [], False),
    ("synthetic_truth", "compat/synthetic_truth.py", [], False),
    ("t1_forms", "compat/t1_forms.py", [], True),
    ("fmt_t1_forms", "compat/fmt_t1_forms.py", [], True),
    ("fmt_tie_index", "compat/fmt_tie_index.py", ["timit_FADG0_SI1279.wav"], True),
    ("fmt_frame_search", "compat/fmt_frame_search.py", [], True),
    ("frame_times", "compat/frame_times.py", [], True),
    ("center_index_ac_75", "compat/center_index_forms.py", ["ac", "12", "75"], True),
    ("center_index_ac_77", "compat/center_index_forms.py", ["ac", "12", "77"], True),
    ("center_index_ac_110", "compat/center_index_forms.py", ["ac", "12", "110"], True),
    ("ac_frame_search", "compat/ac_frame_search.py", [], True),
    ("ac_tail_lags", "compat/ac_tail_lags.py", [], True),
    ("ac_taper_depth_search", "compat/ac_taper_depth_search.py", [], True),
    ("cc_conv_search", "compat/cc_conv_search.py", [], True),
    ("hnr_frame_search", "compat/hnr_frame_search.py", [], True),
    ("int_frame_search", "compat/int_frame_search.py", [], True),
    ("viterbi_ac", "compat/viterbi_praat_cands.py", ["ac"], True),
    ("viterbi_cc", "compat/viterbi_praat_cands.py", ["cc"], True),
    ("score_rust_compat", "compat/score.py", ["rust_compat"], True),
    ("score_rust_default", "compat/score.py", ["rust_base"], True),
]


# Searches that instrumented the compat cross-correlation path as it was up
# to commit a49b41b. That path was replaced by the rules derived in
# scripts/cleanroom/pitch_cc_frames (the cc_frames_* runs above), so these no
# longer run against the current engine. Their saved outputs in expected/
# are the record; check out a49b41b to repeat them.
RETIRED = [
    ("center_index_cc_75", "compat/center_index_forms.py", ["cc", "12", "75"], True),
    ("center_index_cc_110", "compat/center_index_forms.py", ["cc", "12", "110"], True),
    ("cc_frame_search", "compat/cc_frame_search.py", [], True),
]

# Runs whose per-setting lines include frames that Praat itself does not
# repeat from call to call (scripts/compat/hnr_cc_edge_repeat.py): only the
# lines that start with these prefixes are compared.
KEEP_LINES = {"hnr_cc_final": ("SUMMARY", "ppw")}

def main():
    args = sys.argv[1:]
    update = "--update" in args
    only = args[args.index("--only") + 1:] if "--only" in args else None
    if "--list" in args:
        for name, script, a, dev in RUNS:
            print(f"{name:30s} {script} {' '.join(a)}{'   [dev set]' if dev else ''}")
        for name, script, a, dev in RETIRED:
            print(f"{name:30s} {script} {' '.join(a)}   [retired: reproduces at commit a49b41b]")
        return 0
    os.makedirs(EXPECTED, exist_ok=True)
    have_dev = os.path.isdir(DEVSET)
    bad = 0
    for name, script, a, dev in RUNS:
        if only is not None and name not in only:
            continue
        if dev and not have_dev:
            print(f"skipped   {name} (no dev set)")
            continue
        path = os.path.join(REPO, "scripts", script)
        t0 = time.time()
        # compat scripts name fixtures relative to the repository root; the
        # clean-room ones are self-contained in their own directory
        cwd = REPO if script.startswith("compat/") else os.path.dirname(path)
        run = subprocess.run([sys.executable, path] + a, cwd=cwd,
                             capture_output=True, text=True)
        took = time.time() - t0
        out = run.stdout
        if name in KEEP_LINES:
            out = "".join(line + "\n" for line in out.splitlines() if line.lstrip().startswith(KEEP_LINES[name]))
        saved = os.path.join(EXPECTED, name + ".txt")
        if run.returncode != 0:
            bad += 1
            print(f"FAILED    {name} ({took:.0f} s): {run.stderr.strip().splitlines()[-1:]}")
        elif update:
            with open(saved, "w") as f:
                f.write(out)
            print(f"saved     {name} ({took:.0f} s, {len(out.splitlines())} lines)")
        elif not os.path.exists(saved):
            bad += 1
            print(f"no saved output for {name}")
        else:
            want = open(saved).read().splitlines()
            got = out.splitlines()
            diff = [i for i, (x, y) in enumerate(zip(want, got)) if x != y]
            if diff or len(want) != len(got):
                bad += 1
                print(f"DIFFERS   {name} ({took:.0f} s): {len(diff)} lines"
                      f"{', length ' + str(len(got)) + ' vs ' + str(len(want)) if len(want) != len(got) else ''}")
                for i in diff[:3]:
                    print(f"    saved: {want[i]}\n    now:   {got[i]}")
            else:
                print(f"same      {name} ({took:.0f} s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
