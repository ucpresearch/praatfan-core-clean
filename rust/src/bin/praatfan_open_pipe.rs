//! praatfan-open-pipe: reads one JSON request from stdin, writes one JSON response to stdout.

use std::io::Read;

const HELP: &str = r#"praatfan-open-pipe — JSON stdin → JSON stdout acoustic analysis

USAGE:
    praatfan-open-pipe             read one JSON request from stdin, write one JSON response to stdout
    praatfan-open-pipe --help      show this message
    praatfan-open-pipe --version   print version and exit
    praatfan-open-pipe --licenses  print the license and third-party notices

REQUEST:
    { "wav_path": "audio.wav",          // any format the library reads (WAV/FLAC/MP3/OGG/SPHERE...)
      "channel": 0,                     // optional, 0-based; required for multi-channel files
      "gapless": true,                  // optional; false keeps an MP3's encoder delay and
                                        //   padding, "praat" cuts it to Praat's start and
                                        //   end (no other format changes)
      "compat": "default",              // optional; "praat" follows Praat's own
                                        //   conventions in every analysis except
                                        //   spectrogram, and makes "gapless" default
                                        //   to "praat". An explicit "gapless" and
                                        //   explicit parameters still apply.
      "analyses": [ { "type": "...", ...params }, ... ] }

    All analyses run against the one file; results come back in request order.
    Omitted parameters take Praat's command defaults. Unknown types or
    parameter keys are errors.

ANALYSES (defaults shown):
    pitch_ac / pitch_cc
        time_step 0 (auto), pitch_floor 75, pitch_ceiling 600,
        voicing_threshold 0.45, silence_threshold 0.03, octave_cost 0.01,
        octave_jump_cost 0.35, voiced_unvoiced_cost 0.14,
        max_candidates (absent = praatfan's default; n >= 2 = Praat's
        setting, counting the unvoiced candidate), very_accurate false
        (AC: Gaussian window twice as long; CC: no effect unless
        compat is "praat", then every candidate is interpolated deeper)
        → times[], frequencies[] (0 = unvoiced), strengths[]

    formant_burg
        time_step 0 (auto), max_num_formants 5 (any multiple of 0.5:
        poles = 2 x it; k = floor of it), max_formant_hz 5500,
        window_length 0.025, pre_emphasis_from 50
        → times[], n_formants[], F1..Fk[], B1..Bk[] (null = not found)

    intensity
        min_pitch 100, time_step 0 (auto), subtract_mean true
        → times[], values[] (dB)

    harmonicity_ac / harmonicity_cc
        time_step 0.01, min_pitch 75, silence_threshold 0.1,
        periods_per_window 4.5 (ac) / 1.0 (cc)
        → times[], values[] (dB)

    spectral_moments
        times[] (required), window_length 0.025, power 2
        → times[], center_of_gravity[], standard_deviation[], skewness[], kurtosis[]

    band_energy
        times[] (required), window_length 0.025, f_min 0, f_max 0 (0 = Nyquist)
        → times[], values[] (Pa²·s, as Praat's "Get band energy")

    spectrogram
        window_length 0.005, max_frequency 5000 (<= 0 or > Nyquist = Nyquist),
        time_step 0.002, frequency_step 20, window_shape "gaussian" | "hanning",
        dtype "f64le" | "f32le", start_time / end_time (optional: limit the
        returned frames; the grid stays the whole file's)
        → n_times, n_freqs, time_step, frequency_step (as used), times[],
          freqs[], layout "time-major", dtype, power_b64 (base64 of
          n_times×n_freqs little-endian values, frame by frame; linear power).
        A plain STFT: the grid and values are not Praat-exact.

    sound
        dtype "f64le" | "f32le", start_time / end_time (optional: only the
        samples whose center time lies in [start_time, end_time])
        → sample_rate, n_samples, first_sample (0-based index in the file),
          x1 (center time of that sample, s), dtype, samples_b64 (base64 of
          n_samples little-endian values in [-1, 1]).
        The decoded audio itself (after channel selection), so callers can
        read any format the engine reads.

RESPONSE:
    { "ok": true, "version": "...", "duration": ..., "sample_rate": ..., "results": [...],
      "warnings": [...],                // only when there are any; also printed to stderr
      "compat": "..." }                 // only when the request gave "compat"
    { "ok": false, "version": "...", "error": "..." } on any failure.
    Non-finite values (absent formants, undefined moments, undefined HNR) are JSON null.

EXAMPLES:
    echo '{"wav_path":"audio.wav","analyses":[{"type":"pitch_ac"}]}' | praatfan-open-pipe

    echo '{"wav_path":"audio.wav","analyses":[
      {"type":"formant_burg","max_formant_hz":5000.0},
      {"type":"spectral_moments","times":[0.10,0.15,0.20]}]}' | praatfan-open-pipe
"#;

const LICENSE: &str = include_str!("../../LICENSE");
const THIRD_PARTY: &str = include_str!("../../LICENSE-THIRD-PARTY");

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    for arg in &args {
        match arg.as_str() {
            "--help" | "-h" | "help" => {
                print!("{}", HELP);
                return;
            }
            "--licenses" | "--license" => {
                // Third-party notices travel inside the binary, so a
                // standalone download still carries them.
                use std::io::Write;
                let text = format!("{}\n\n{}", LICENSE, THIRD_PARTY);
                let _ = std::io::stdout().write_all(text.as_bytes()); // ignore EPIPE (| head)
                return;
            }
            "--version" | "-V" => {
                println!("praatfan-open-pipe {}", env!("CARGO_PKG_VERSION"));
                return;
            }
            other => {
                eprintln!("praatfan-open-pipe: unknown argument: {}", other);
                eprintln!("Try 'praatfan-open-pipe --help'.");
                std::process::exit(2);
            }
        }
    }

    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input).unwrap_or_else(|e| {
        eprintln!("failed to read stdin: {}", e);
        std::process::exit(1);
    });

    println!("{}", praatfan_rust::pipe::handle_request(&input));
}
