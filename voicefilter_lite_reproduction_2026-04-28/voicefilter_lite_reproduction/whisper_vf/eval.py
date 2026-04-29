"""Evaluate a trained VoiceFilter-Lite frontend with frozen Whisper ASR.

Computes WER under four conditions: noisy (input), enhanced (frontend
output), clean (oracle target-speaker audio), and optionally wrong_dvec
(sanity check that the frontend is speaker-conditional).

Supports MiniLibriMix and Libri2Mix/Libri3Mix via `--data_root`.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_vf.asr import OpenAIWhisperASR
from whisper_vf.data import MiniCase, build_cases_multi, read_librispeech_transcripts
from whisper_vf.features import WhisperFeatureConfig, WhisperMelExtractor, crop_pair, load_audio, pad_feature_list
from whisper_vf.metrics import normalize_text, wer_stats
from whisper_vf.model import WhisperVFConfig, WhisperVoiceFilterLite
from whisper_vf.speaker import SpeakerEmbeddingCache


@torch.no_grad()
def case_features(case: MiniCase, extractor: WhisperMelExtractor, feature_device: torch.device, model_device: torch.device):
    sr = extractor.config.sample_rate
    noisy = extractor(load_audio(str(case.mix_path), sr, feature_device)).to(model_device)
    clean = extractor(load_audio(str(case.clean_path), sr, feature_device)).to(model_device)
    return crop_pair(noisy, clean)


def load_vf(path: Path, device: torch.device):
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=device)
    cfg_dict = dict(ckpt["model_config"])
    # Strip unknown fields so old/newer checkpoints stay loadable; missing fields
    # take WhisperVFConfig defaults (e.g. adaptive_suppression=False).
    valid = {f.name for f in __import__("dataclasses").fields(WhisperVFConfig)}
    cfg_dict = {k: v for k, v in cfg_dict.items() if k in valid}
    model = WhisperVoiceFilterLite(WhisperVFConfig(**cfg_dict)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    feat_cfg = WhisperFeatureConfig(**ckpt.get("feature_config", {}))
    return model, feat_cfg


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def ratio(a, b):
    return None if abs(b) < 1e-12 else a / b


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--minilibrimix_root", type=Path, default=Path("data_whisper_vf/MiniLibriMix"))
    p.add_argument(
        "--data_root",
        type=Path,
        default=None,
        help="Generic dataset root. Overrides --minilibrimix_root. "
             "Can point to MiniLibriMix or Libri2Mix/wav16k/max.",
    )
    p.add_argument("--librispeech_root", type=Path, default=Path("data_whisper_vf/LibriSpeech"))
    p.add_argument("--split", default="val")
    p.add_argument("--mix_type", choices=["mix_clean", "mix_both", "mix_single"], default="mix_clean")
    p.add_argument("--num_speakers", type=int, default=2)
    p.add_argument("--librimix_mode", type=str, default="max", choices=["max", "min"])
    p.add_argument("--sample_rate", type=int, default=16000)
    p.add_argument("--max_examples", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--vf_checkpoint", type=Path, default=None)
    p.add_argument("--whisper_model", default="small.en")
    p.add_argument("--beam_size", type=int, default=1)
    p.add_argument("--speaker_backend", choices=["speechbrain", "resemblyzer"], default="speechbrain")
    p.add_argument("--speaker_device", default="cpu")
    p.add_argument("--speaker_cache", type=Path, default=Path("cache/whisper_vf_speaker"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--feature_device", default="auto")
    p.add_argument("--output_dir", type=Path, default=Path("eval_outputs/whisper_vf_minilibrimix"))
    p.add_argument("--eval_wrong_dvec", action="store_true")
    p.add_argument("--print_examples", type=int, default=5)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument(
        "--adaptive_suppression",
        action="store_true",
        help="Enable VoiceFilter-Lite adaptive suppression at inference. "
             "Modulates the residual/mask by the trained overlap-head prediction "
             "so non-overlap frames pass through. Override applies even if the "
             "loaded checkpoint was trained without it.",
    )
    p.add_argument("--adaptive_w_n", type=float, default=0.0,
                   help="Suppression strength multiplier for non-overlap frames.")
    p.add_argument("--adaptive_w_o", type=float, default=1.0,
                   help="Suppression strength multiplier for overlap frames.")
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    feature_device = device if args.feature_device == "auto" else torch.device(args.feature_device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[device] model/asr={device}, features={feature_device}, speaker={args.speaker_device}")

    if args.vf_checkpoint is not None:
        vf, feat_cfg = load_vf(args.vf_checkpoint, device)
        print(f"[ok] loaded VF: {args.vf_checkpoint}")

        if args.adaptive_suppression:
            vf.config.adaptive_suppression = True
            vf.config.adaptive_w_n = float(args.adaptive_w_n)
            vf.config.adaptive_w_o = float(args.adaptive_w_o)
            print(f"[adaptive] suppression ON  w_n={vf.config.adaptive_w_n}  w_o={vf.config.adaptive_w_o}")
        else:
            print("[adaptive] suppression OFF (default; pass --adaptive_suppression to enable)")
    else:
        vf, feat_cfg = None, WhisperFeatureConfig()
        print("[info] no VF checkpoint; enhanced condition equals noisy")

    extractor = WhisperMelExtractor(feat_cfg).to(feature_device).eval()
    if vf is not None or args.eval_wrong_dvec:
        spk_cache = SpeakerEmbeddingCache(args.speaker_backend, args.speaker_device, args.speaker_cache, feat_cfg.sample_rate)
    else:
        spk_cache = None
        print("[info] no VF checkpoint; speaker encoder will not be loaded for baseline-only eval")
    asr = OpenAIWhisperASR(args.whisper_model, str(device), beam_size=args.beam_size)

    transcripts = read_librispeech_transcripts(args.librispeech_root)
    data_root = args.data_root if args.data_root is not None else args.minilibrimix_root

    cases = build_cases_multi(
        root=data_root,
        splits=[args.split],
        mix_types=[args.mix_type],
        num_speakers_list=[args.num_speakers],
        transcripts=transcripts,
        require_transcript=True,
        max_examples=args.max_examples,
        seed=args.seed,
        compute_duration=True,
        sample_rate=args.sample_rate,
        mode=args.librimix_mode,
    )
    print(f"[data] examples={len(cases)} transcripts={len(transcripts)}")

    totals: Dict[str, Dict[str, int]] = {k: {"edits": 0, "words": 0} for k in ["noisy", "enhanced", "clean"]}
    if args.eval_wrong_dvec:
        totals["wrong_dvec"] = {"edits": 0, "words": 0}
    rows: List[dict] = []
    total_audio = sum(c.duration_sec for c in cases)
    t_all = time.perf_counter(); t_feat = t_vf = t_asr = 0.0

    for start in range(0, len(cases), args.batch_size):
        bc = cases[start:start + args.batch_size]
        print(f"[batch] {start//args.batch_size + 1}/{(len(cases)+args.batch_size-1)//args.batch_size}")

        t0 = time.perf_counter()
        noisy_l = []; clean_l = []
        for c in bc:
            n, cl = case_features(c, extractor, feature_device, device)
            noisy_l.append(n); clean_l.append(cl)
        noisy, _ = pad_feature_list(noisy_l)
        clean, _ = pad_feature_list(clean_l)
        sync(feature_device); t_feat += time.perf_counter() - t0

        if vf is not None:
            if spk_cache is None:
                raise RuntimeError("internal error: spk_cache is None while VF is enabled")
            dvec = torch.stack([spk_cache.embed_file(c.enrollment_path) for c in bc]).float().to(device)
            t0 = time.perf_counter()
            enhanced, _, _, _ = vf(noisy, dvec)
            sync(device); t_vf += time.perf_counter() - t0
        else:
            enhanced = noisy

        conds = {"noisy": noisy, "enhanced": enhanced, "clean": clean}
        if args.eval_wrong_dvec and vf is not None:
            wrong = torch.roll(dvec, 1, 0) if len(bc) > 1 else -dvec
            t0 = time.perf_counter()
            conds["wrong_dvec"] = vf(noisy, wrong)[0]
            sync(device); t_vf += time.perf_counter() - t0
        elif args.eval_wrong_dvec and vf is None:
            print("[warn] --eval_wrong_dvec was requested but no VF checkpoint was given; skipping wrong-dvector condition")

        hyps = {}
        t0 = time.perf_counter()
        for name, feats in conds.items():
            hyps[name] = asr.transcribe_batch(feats)
        sync(device); t_asr += time.perf_counter() - t0

        for i, c in enumerate(bc):
            row = {
                "mix_id": c.mix_id, "target_index": c.target_index, "target_utt_id": c.target_utt_id,
                "target_speaker": c.target_speaker, "reference": c.reference,
                "mix_wav": str(c.mix_path), "clean_wav": str(c.clean_path),
                "enrollment_wav": str(c.enrollment_path), "duration_sec": f"{c.duration_sec:.3f}",
            }
            for name in conds:
                hyp = normalize_text(hyps[name][i])
                e, w = wer_stats(c.reference, hyp)
                totals[name]["edits"] += e; totals[name]["words"] += w
                row[f"hyp_{name}"] = hyp; row[f"wer_{name}"] = f"{e/max(1,w):.6f}"
            rows.append(row)
            if len(rows) <= args.print_examples:
                print("[example]")
                print("  ref:     ", c.reference)
                print("  noisy:   ", row["hyp_noisy"])
                print("  enhanced:", row["hyp_enhanced"])
                print("  clean:   ", row["hyp_clean"])

    wall = time.perf_counter() - t_all
    summary = {}
    for name, st in totals.items():
        w = st["edits"] / max(1, st["words"])
        summary[name] = {"edits": st["edits"], "words": st["words"], "wer": w, "wer_percent": 100*w}
    wn, we, wc = summary["noisy"]["wer"], summary["enhanced"]["wer"], summary["clean"]["wer"]
    summary["comparison"] = {"relative_wer_reduction": ratio(wn - we, wn), "oracle_gap_closed": ratio(wn - we, wn - wc)}
    summary["runtime"] = {
        "num_examples": len(cases), "total_audio_sec": total_audio, "wall_time_sec": wall,
        "feature_time_sec": t_feat, "voicefilter_time_sec": t_vf, "asr_time_sec": t_asr,
        "wall_rtf": ratio(wall, total_audio), "voicefilter_rtf": ratio(t_vf, total_audio), "asr_rtf": ratio(t_asr, total_audio),
    }

    csv_path = args.output_dir / f"predictions_{args.mix_type}.csv"
    json_path = args.output_dir / f"summary_{args.mix_type}.json"
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader(); wr.writerows(rows)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    def pct(x): return "n/a" if x is None else f"{100*x:.2f}%"
    print("\n========== Whisper-VF evaluation summary ==========")
    print(f"WER clean:     {summary['clean']['wer_percent']:.2f}%")
    print(f"WER noisy:     {summary['noisy']['wer_percent']:.2f}%")
    print(f"WER enhanced:  {summary['enhanced']['wer_percent']:.2f}%")
    if "wrong_dvec" in summary:
        print(f"WER wrong dv:  {summary['wrong_dvec']['wer_percent']:.2f}%")
    print(f"rel WER red.:  {pct(summary['comparison']['relative_wer_reduction'])}")
    print(f"oracle gap:    {pct(summary['comparison']['oracle_gap_closed'])}")
    print(f"wall RTF:      {summary['runtime']['wall_rtf']:.4f}")
    print(f"wrote: {csv_path}")
    print(f"wrote: {json_path}")


if __name__ == "__main__":
    main()
