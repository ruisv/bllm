#!/usr/bin/env python3
"""Assemble a BLLM model directory: symlinks + a validated `model.json` manifest.

`model.json` is the seam between conversion (offline, on an x86 host) and the
runtime (which must never guess). This script is the only thing that should ever
write one — hand-editing manifests is how a model dir ends up with an eos id that
belongs to a different tokenizer.

Ships with the package, so `conda install bllm` puts it on PATH:

    bllm-make-model-dir ...          # or: python -m bllm.make_model_dir ...

    # dense text model (Qwen2.5 / DeepSeek / InternLM2 / GLM / Phi …)
    bllm-make-model-dir dense  out_dir --hbm qwen2.5-1.5b.hbm --tokenizer tokenizer.json

    # hybrid Gated-DeltaNet / SSM (Qwen3.5)
    bllm-make-model-dir hybrid out_dir --hbm qwen3.5-0.8b.hbm --tokenizer tokenizer.json \
        --embed embed_tokens_fp16.bin --graph qwen35 --rope-theta 1e7

    # multimodal (Qwen2.5-Omni): text + vision (+ audio) towers
    bllm-make-model-dir omni   out_dir --hbm Text.hbm --visual Visual.hbm \
        --audio Audio.hbm --mel-filters mel_filters_t.txt \
        --embed embed_tokens.bin --tokenizer tokenizer.json

    # multimodal hybrid (Qwen3.5): the SAME hybrid text .hbm plus a vision tower.
    # Qwen3.5 ships as image-text-to-text; a text-only package is just a build that
    # dropped the vision half. Patch geometry, normalization and the interleaved
    # mrope layout are NOT discoverable from the .hbm, so they are all required.
    bllm-make-model-dir hybrid out_dir --hbm qwen3.5-0.8b.hbm --embed embed_tokens_fp16.bin \
        --tokenizer tokenizer.json --visual qwen35_visual_448.hbm \
        --mrope-section 11 11 10 --mrope-interleaved \
        --vision-patch 16 --vision-mean 0.5 --vision-std 0.5

    # PaddleOCR-VL: an omni-style decoder (host embeddings, 3-D mrope) with a NaViT tower
    # that keeps each image's aspect ratio. The ERNIE template is picked from the
    # tokenizer; the tower's pixel bounds and position table have to be stated.
    bllm-make-model-dir omni   out_dir --hbm text.hbm --visual visual.hbm \
        --embed embed_tokens.bin --tokenizer PaddleOCR-VL-1.8/tokenizer.json \
        --vision-kind navit --pos-table pos_embed.bin --vision-patch 14 \
        --vision-mean 0.5 --vision-std 0.5 --max-pixels 200704 --rope-theta 5e5

    # an official D-Robotics LLM 2.0 package dir: everything is read from the .hbm
    bllm-make-model-dir official out_dir Qwen3-1.7B_w4/      # board only (reads the .hbm)

For the official D-Robotics Omni release, every input already exists in the SDK —
note that `embed_tokens.bin` sits in `model/` under a name that does not mention
Omni, and is a separate download in `resolve_model_nash-m.txt`:

    R=<sdk>/oellm_runtime
    bllm-make-model-dir omni ~/models/qwen2.5-omni-3b \
        --hbm         $R/model/Qwen2.5_Omni_3B_Text.hbm \
        --visual      $R/model/Qwen2.5_Omni_3B_Visual.hbm \
        --audio       $R/model/Qwen2.5_Omni_3B_Audio.hbm \
        --embed       $R/model/embed_tokens.bin \
        --mel-filters $R/config/Qwen2.5_Omni_3B_config/mel_filters_t.txt \
        --tokenizer   $R/config/Qwen2.5_Omni_3B_config/tokenizer.json \
        --cache-len 2048

`--eos` is resolved from the most authoritative source present, and the tool prints
which one it used: `generation_config.json:eos_token_id` (what HF generates with),
then `special_tokens_map.json` + the tokenizer's declared specials, then — only for
legacy sentencepiece tokenizers, which declare no added_tokens — the vocabulary.
Plain BPE entries are never matched: Qwen2.5's vocabulary contains a literal "</s>"
at id 128247, and using it as eos yields a model that never stops.

Pass `--copy` to copy the payload instead of symlinking it.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

# Fallback stop tokens, most-specific first. Only ever matched against tokens the
# tokenizer DECLARES as added/special — never plain BPE entries. Qwen2.5's vocabulary
# contains a literal "</s>" at id 128247; using it as eos yields a model that never stops.
EOS_CANDIDATES = ["<|im_end|>", "<|endoftext|>", "<｜end▁of▁sentence｜>", "<|end|>", "<|eot_id|>"]
CHATML_START, CHATML_END = "<|im_start|>", "<|im_end|>"
# Phi-style role markers: each turn is `<role>content<|end|>`, no role text (the marker
# is the role). Detected when the tokenizer declares <|user|>/<|assistant|>/<|end|>.
PHI_USER, PHI_ASSISTANT, PHI_SYSTEM, PHI_END = "<|user|>", "<|assistant|>", "<|system|>", "<|end|>"
# Legacy sentencepiece tokenizers carry no added_tokens at all (InternLM2); there the
# stop token genuinely does live in the vocabulary.
SENTENCEPIECE_EOS = ["</s>", "<eos>"]
# ERNIE (PaddleOCR-VL): `<|begin_of_sentence|>User: ...\nAssistant:\n`, a reply closed by
# </s>. Detected when the tokenizer declares the sentence marker and the image brackets.
ERNIE_BOS, ERNIE_IMAGE_START = "<|begin_of_sentence|>", "<|IMAGE_START|>"
DEFAULT_SYSTEM = "You are a helpful assistant."

# The official Omni release splits its inputs across model/ and config/, and the host
# embedding table is named without any hint that it belongs to Omni — so a user who
# downloads the three `*_Omni_3B_*.hbm` files reasonably believes the set is complete.
# Say where each missing piece comes from rather than just naming the flag.
OMNI_SOURCES = {
    "--embed": "model/embed_tokens.bin (a SEPARATE 1.2 GB download in the official "
               "resolve_model_nash-m.txt — its name does not mention Omni, so it is "
               "easy to miss alongside the three *_Omni_3B_*.hbm files)",
    "--visual": "model/Qwen2.5_Omni_3B_Visual.hbm",
    "--audio": "model/Qwen2.5_Omni_3B_Audio.hbm",
    "--mel-filters": "config/Qwen2.5_Omni_3B_config/mel_filters_t.txt",
}


def load_tokenizer(tokenizer_json: Path) -> tuple[dict, dict, bool]:
    """-> (declared_tokens, bpe_vocab, has_added_tokens)."""
    with tokenizer_json.open(encoding="utf-8") as f:
        tk = json.load(f)
    if "model" not in tk:
        raise SystemExit(f"{tokenizer_json}: not a tokenizer.json (no `model` key)")
    added = tk.get("added_tokens", [])
    flagged = {t["content"]: t["id"] for t in added if t.get("special")}
    declared = flagged or {t["content"]: t["id"] for t in added}   # older files omit `special`
    return declared, dict(tk.get("model", {}).get("vocab", {})), bool(added)


def resolve_eos(tokenizer_json: Path, declared: dict, vocab: dict, has_added: bool):
    """Stop-token ids, from the most authoritative source available.

    HF generates with `generation_config.json:eos_token_id`, so that wins outright.
    """
    cfg_dir = tokenizer_json.parent

    gen = cfg_dir / "generation_config.json"
    if gen.is_file():
        val = json.loads(gen.read_text(encoding="utf-8")).get("eos_token_id")
        if isinstance(val, int):
            return [val], "generation_config.json"
        if isinstance(val, list) and val:
            return list(val), "generation_config.json"

    ids: list[int] = []
    stm = cfg_dir / "special_tokens_map.json"
    if stm.is_file():
        tok = json.loads(stm.read_text(encoding="utf-8")).get("eos_token")
        content = tok if isinstance(tok, str) else (tok or {}).get("content")
        if content and content in declared:
            ids.append(declared[content])
    for c in EOS_CANDIDATES:
        if c in declared and declared[c] not in ids:
            ids.append(declared[c])
    if ids:
        return ids, "special_tokens_map.json + tokenizer specials" if stm.is_file() else "tokenizer specials"

    if not has_added:                       # legacy sentencepiece
        ids = [vocab[c] for c in SENTENCEPIECE_EOS if c in vocab]
        if ids:
            return ids, "sentencepiece vocabulary"

    raise SystemExit(
        f"{tokenizer_json}: could not determine a stop token "
        f"(no generation_config.json, no declared special among {', '.join(EOS_CANDIDATES)}). "
        "Pass --eos explicitly.")


def link_or_copy(src: Path, dst: Path, copy: bool) -> None:
    if not src.exists():
        raise SystemExit(f"missing: {src}")
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        shutil.copy2(src, dst)
    else:
        dst.symlink_to(src.resolve())


SMOLVLA_EXPERT_WIDTH = 720          # the action expert's hidden size; cond_table is [steps, 720]


def _main_official(argv: list[str]) -> int:
    """`bllm-make-model-dir official <out_dir> <package_dir>` — the same synthesis
    `bllm.load(<package_dir>)` does, written to a dir of your choosing (for C++ users)."""
    from bllm._modelmeta import find_official_package, write_official_dir
    ap = argparse.ArgumentParser(
        prog="bllm-make-model-dir official",
        description="Build a model dir from an official D-Robotics LLM 2.0 package. Reads "
                    "the description embedded in its language .hbm, so it runs on the board.")
    ap.add_argument("out_dir")
    ap.add_argument("package_dir")
    ap.add_argument("--name", help="display name (default: model · ctx · quant · board)")
    ap.add_argument("--eos", type=int, nargs="+", help="override the stop-token ids")
    ap.add_argument("--system", default=None,
                    help="system prompt (default: the chat template's own — usually none)")
    ap.add_argument("--copy", action="store_true", help="copy payload instead of symlinking")
    ap.add_argument("--text-only", action="store_true",
                    help="VLM package: leave the vision tower out (text tower alone)")
    args = ap.parse_args(argv)
    pkg = find_official_package(args.package_dir)
    if pkg is None:
        print(f"error: {args.package_dir} is not an official LLM 2.0 package (expected one "
              "*_language_*.hbm and one *_embed_tokens.bin)", file=sys.stderr)
        return 2
    out = write_official_dir(pkg, Path(args.out_dir), system=args.system, name=args.name,
                             eos=args.eos, copy=args.copy, vision=not args.text_only)
    cfg = json.loads((out / "model.json").read_text(encoding="utf-8"))
    ch = cfg["chat"]
    think = ("always" if ch["think_on"] and ch["think_on"] == ch["think_off"] else
             "switch (default " + ("on" if ch["thinking_default"] else "off") + ")"
             if ch["think_on"] != ch["think_off"] else "none")
    vis = (f"  vision=patch {cfg['vision']['patch']}, temporal {cfg['vision']['temporal']}"
           if "visual" in cfg else "")
    print(f"wrote {out / 'model.json'}: {cfg['name']}  chat={ch['format']}  eos={cfg['eos']}  "
          f"thinking={think}  system={ch['system']!r}{vis}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "official":
        return _main_official(argv[1:])
    ap = argparse.ArgumentParser(
        prog="bllm-make-model-dir",
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arch", choices=["dense", "hybrid", "omni", "pi05", "smolvla"])
    ap.add_argument("out_dir")
    ap.add_argument("--hbm", required=True,
                    help="text .hbm (prefill+decode); for pi05, the PaliGemma prefill")
    ap.add_argument("--tokenizer", required=True, help="tokenizer.json")
    # --- pi05 (openpi VLA) ---------------------------------------------------
    ap.add_argument("--expert", help="pi05: action-expert .hbm")
    ap.add_argument("--cond-table", help="pi05: cond_table.f32")
    ap.add_argument("--norm-stats", help="pi05: norm_stats.json from export_pi05_package.py")
    ap.add_argument("--cameras", type=int, default=2, help="pi05: camera slots in the prefix")
    ap.add_argument("--prompt-len", type=int, default=32, help="pi05: prompt slots in the prefix")
    ap.add_argument("--horizon", type=int, default=10, help="pi05: action chunk length")
    ap.add_argument("--steps", type=int, default=0,
                    help="pi05/smolvla: denoising steps. Default: 10 for pi05, 4 for "
                         "smolvla — see the note where it is applied.")
    # --- smolvla (LeRobot VLA) ----------------------------------------------
    ap.add_argument("--state-proj", help="smolvla: state_proj.f32")
    ap.add_argument("--embed", help="host embedding table (required: hybrid, omni)")
    ap.add_argument("--visual", help="vision tower .hbm (omni, or a hybrid VLM like Qwen3.5)")
    ap.add_argument("--vision-patch", type=int, help="vision patch size (14 omni, 16 Qwen3.5)")
    ap.add_argument("--vision-merge", type=int, help="spatial merge size (default 2)")
    ap.add_argument("--vision-mean", type=float, nargs="+",
                    help="pixel mean, 1 or 3 values (CLIP for omni, 0.5 for Qwen3.5)")
    ap.add_argument("--vision-std", type=float, nargs="+", help="pixel std, 1 or 3 values")
    ap.add_argument("--vision-kind", choices=["fixed", "navit"],
                    help="navit: the tower keeps each image's aspect ratio and runs in "
                         "patch-count buckets (PaddleOCR-VL); default fixed (one square side)")
    ap.add_argument("--pos-table", help="navit: the tower's position-embedding table "
                                        "([side*side, hidden] f32)")
    ap.add_argument("--min-pixels", type=int, help="navit: smart_resize lower bound "
                                                    "(default 112896, HF's)")
    ap.add_argument("--max-pixels", type=int,
                    help="navit: smart_resize upper bound; the runtime lowers it further to "
                         "what the largest compiled bucket holds")
    ap.add_argument("--mrope-interleaved", action="store_true",
                    help="rope layout is [THWTHW...] (Qwen3.5) rather than contiguous runs (omni)")
    ap.add_argument("--audio", help="audio tower .hbm (omni)")
    ap.add_argument("--mel-filters", help="mel_filters_t.txt (omni audio)")
    ap.add_argument("--name", help="display name (default: out_dir basename)")
    ap.add_argument("--graph", help="graph name inside the .hbm (hybrid; default qwen35)")
    ap.add_argument("--hbm-prefill", help="optional seq_len=N prefill graph .hbm (hybrid). "
                                          "Amortizes the weight stream over N tokens; without "
                                          "it prefill runs one token at a time.")
    ap.add_argument("--prefill-pads", action="store_true",
                    help="hybrid: the prefill graph gates pad rows (a graph built with tail "
                         "padding), so a prompt tail shorter than a chunk is one padded "
                         "prefill instead of a decode step per token. Wrong on a graph "
                         "that does not: its I/O looks the same, so only you can say.")
    ap.add_argument("--prefill-min-tail", type=int,
                    help="hybrid: shortest prompt tail sent through the prefill graph as one "
                         "padded chunk (needs a graph that takes pads; default: the engine's "
                         "7, measured on 0.8B). Shorter tails are decode-stepped.")
    ap.add_argument("--rope-theta", type=float, help="rope base (default: 1e7 hybrid, 1e6 omni)")
    ap.add_argument("--cache-len", type=int, default=0, help="informational")
    ap.add_argument("--bpu-cores", type=int, choices=[1, 2, 4],
                    help="BPU core count the .hbm was compiled for (S600/nash-p; a "
                         "core_num=N hbm must be bound to N specific cores at runtime)")
    ap.add_argument("--mrope-section", type=int, nargs=3, metavar=("T", "H", "W"),
                    help="rope dim split (omni default 16 24 24; Qwen3.5 is 11 11 10)")
    ap.add_argument("--eos", type=int, nargs="+", help="override the stop-token ids")
    ap.add_argument("--system", default=None,
                    help=f"system prompt (ChatML/Phi default: \"{DEFAULT_SYSTEM}\"; "
                         "ERNIE default: none, as in PaddleOCR-VL's template)")
    ap.add_argument("--dialect", choices=["qwen2.5", "qwen3", "qwen3-instruct", "qwen3.5"],
                    help="ChatML template family the OpenAI server renders conversations by — "
                         "default system, thinking in history, tool calls (Qwen3.5: qwen3.5); "
                         "without it the server renders plain ChatML and refuses tools")
    ap.add_argument("--copy", action="store_true", help="copy payload instead of symlinking")
    args = ap.parse_args(argv)

    if args.arch == "pi05":
        # Each of these is separately fatal at load, so fail here where the
        # message can name the flag rather than the manifest field.
        for flag, val in (("--visual (SigLIP tower .hbm)", args.visual),
                          ("--expert (action expert .hbm)", args.expert),
                          ("--embed (embedding table, pre-scaled)", args.embed),
                          ("--cond-table (cond_table.f32)", args.cond_table),
                          ("--norm-stats (norm_stats.json)", args.norm_stats)):
            if not val:
                ap.error(f"pi05 needs {flag} — all of these come out of "
                         f"host_toolchain/convert/pi05/export_pi05_package.py")
    if args.arch == "smolvla":
        for flag, val in (("--visual (SmolVLM vision tower .hbm)", args.visual),
                          ("--expert (action expert .hbm)", args.expert),
                          ("--embed (embedding table, pre-scaled)", args.embed),
                          ("--cond-table (cond_table.f32)", args.cond_table),
                          ("--state-proj (state_proj.f32)", args.state_proj),
                          ("--norm-stats (norm_stats.json)", args.norm_stats)):
            if not val:
                ap.error(f"smolvla needs {flag} — all of these come out of "
                         f"host_toolchain/convert/smolvla/export_smolvla_package.py")
    if args.arch in ("hybrid", "omni") and not args.embed:
        hint = f"  For the official Omni release it is {OMNI_SOURCES['--embed']}." \
            if args.arch == "omni" else ""
        ap.error(f"{args.arch} needs --embed (the host embedding table).{hint}")
    if args.arch == "omni" and not args.visual:
        ap.error(f"omni needs --visual (the vision tower .hbm) — {OMNI_SOURCES['--visual']}.")
    if args.visual and args.arch == "hybrid":
        # Qwen3.5 is natively image-text-to-text; the vision half is only absent from
        # a build because the compile dropped it. Nothing about the tower .hbm reveals
        # its patch size or normalization, and mrope layout differs from omni's, so
        # both have to be stated or the images silently decode as noise.
        if not args.mrope_section:
            ap.error("a hybrid VLM needs --mrope-section (Qwen3.5: 11 11 10)")
        if not args.mrope_interleaved:
            ap.error("a hybrid VLM needs --mrope-interleaved (Qwen3.5 lays rope out "
                     "[THWTHW...]; without it every image position is wrong)")
        if not args.vision_patch:
            ap.error("a hybrid VLM needs --vision-patch (Qwen3.5: 16)")
        if not args.vision_mean or not args.vision_std:
            ap.error("a hybrid VLM needs --vision-mean and --vision-std (Qwen3.5: 0.5 0.5)")
    if args.vision_kind == "navit":
        # Nothing in the tower .hbm says how big an image may get or where the
        # position table is, and a wrong patch or normalisation decodes as noise.
        if args.arch != "omni":
            ap.error("--vision-kind navit goes with arch omni (PaddleOCR-VL)")
        if not args.pos_table:
            ap.error("a NaViT tower needs --pos-table (its position-embedding table)")
        if not args.vision_patch:
            ap.error("a NaViT tower needs --vision-patch (PaddleOCR-VL: 14)")
        if not args.vision_mean or not args.vision_std:
            ap.error("a NaViT tower needs --vision-mean and --vision-std (PaddleOCR-VL: 0.5 0.5)")
    elif args.pos_table or args.min_pixels or args.max_pixels:
        ap.error("--pos-table, --min-pixels and --max-pixels are for --vision-kind navit")
    if bool(args.audio) != bool(args.mel_filters):
        ap.error("--audio and --mel-filters go together: the audio tower needs its mel "
                 f"filter bank ({OMNI_SOURCES['--mel-filters']}). Pass both, or neither "
                 "for a vision-only Omni.")

    if not args.steps:
        # SmolVLA defaults to FOUR denoising steps, not the reference's ten.
        # The expert graph runs once per step, so this is the one latency knob
        # that costs no rebuild, and on the board it is 741 -> 562 ms per chunk.
        # Scored, not assumed: libero_spatial 68/100 against 70/100 at ten steps,
        # which at n=100 is inside a 4.6-point standard error and leaves the
        # per-task profile unchanged. Pass --steps 10 for the reference schedule.
        args.steps = 4 if args.arch == "smolvla" else 10

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer_src = Path(args.tokenizer)
    specials, vocab, has_added = load_tokenizer(tokenizer_src)

    if args.eos:
        eos, eos_src = args.eos, "--eos"
    elif args.arch in ("pi05", "smolvla"):
        # A policy emits a fixed-length action chunk; there is nothing to stop on.
        eos, eos_src = [], "n/a (policy)"
    else:
        eos, eos_src = resolve_eos(tokenizer_src, specials, vocab, has_added)

    cfg: dict = {
        "name": args.name or out.name,
        "arch": args.arch,
        "backend": "native",
        **({"bpu_cores": args.bpu_cores} if args.bpu_cores else {}),
        "hbm": "model.hbm",
        "tokenizer": "tokenizer.json",
        "eos": eos,
    }
    payload = {"model.hbm": Path(args.hbm), "tokenizer.json": tokenizer_src}

    if args.cache_len:
        cfg["cache_len"] = args.cache_len

    # Pick the chat template from the markers the tokenizer actually declares.
    system = DEFAULT_SYSTEM if args.system is None else args.system
    if CHATML_START in specials and CHATML_END in specials:
        cfg["chat"] = {"format": "chatml", "im_start": specials[CHATML_START],
                       "im_end": specials[CHATML_END], "system": system}
        if args.dialect:
            cfg["chat"]["dialect"] = args.dialect
    elif PHI_USER in specials and PHI_ASSISTANT in specials and PHI_END in specials:
        cfg["chat"] = {"format": "phi", "r_user": specials[PHI_USER],
                       "r_assistant": specials[PHI_ASSISTANT], "r_end": specials[PHI_END],
                       "system": system}
        if PHI_SYSTEM in specials:
            cfg["chat"]["r_system"] = specials[PHI_SYSTEM]
    elif ERNIE_BOS in specials and ERNIE_IMAGE_START in specials:
        # The template also closes each reply with eos[0] (</s>), so eos must be HF's.
        cfg["chat"] = {"format": "ernie", "bos": specials[ERNIE_BOS],
                       "system": args.system or ""}
    elif args.arch == "pi05":
        cfg["chat"] = {"format": "none"}          # a policy has no chat template
    else:
        cfg["chat"] = {"format": "none"}
        print(f"[warn] {tokenizer_src.name} has no ChatML markers — chat.format=none "
              "(raw completion only)", file=sys.stderr)

    if args.arch in ("hybrid", "omni", "pi05", "smolvla"):
        cfg["embed"] = "embed_tokens.bin"
        payload["embed_tokens.bin"] = Path(args.embed)
    if args.arch == "smolvla":
        stats = json.loads(Path(args.norm_stats).read_text())
        if stats.get("quantile"):
            raise SystemExit("[smolvla] norm_stats.json is quantile-normalised; SmolVLA's "
                             "normalization_mapping is MEAN_STD, and the two are not "
                             "interchangeable")
        for k in ("state_mean", "state_std", "action_mean", "action_std"):
            if k not in stats:
                raise SystemExit(f"[smolvla] norm_stats.json is missing {k}")
        cfg["visual"] = "visual.hbm"
        cfg["chat"] = {"format": "none"}      # a policy has no chat template
        cfg["smolvla"] = {
            "expert": "expert.hbm",
            "cond_table": "cond_table.f32",
            "state_proj": "state_proj.f32",
            "cameras": args.cameras,
            "prompt_len": args.prompt_len,
            "horizon": args.horizon,
            "steps": args.steps,
            "vocab": max([*vocab.values(), *specials.values()], default=0) + 1,
            "state_dim_real": stats["state_dim_real"],
            "action_dim_real": stats["action_dim_real"],
            "state_mean": stats["state_mean"], "state_std": stats["state_std"],
            "action_mean": stats["action_mean"], "action_std": stats["action_std"],
            # `apply_rope`'s hardcoded default. The checkpoint's config.json says
            # 100000, and using that value costs cosine 0.686 — measured.
            "rope_theta": 1e4,
            # `embed_prefix` scales the tied row by sqrt(hidden) OUTSIDE the table
            # lookup; the exported table already carries it, and the runtime
            # refuses one that does not say so.
            "embed_prescaled": True,
        }
        payload["visual.hbm"] = Path(args.visual)
        payload["expert.hbm"] = Path(args.expert)
        payload["cond_table.f32"] = Path(args.cond_table)
        payload["state_proj.f32"] = Path(args.state_proj)

        # The cond table encodes the SCHEDULE, not just per-step constants: row s
        # is the time term for t = 1 + s*(-1/steps). A 10-row table under steps=4
        # therefore does not mean "use the first four" — 10 steps visits
        # 1.0, 0.9, 0.8 … where 4 visits 1.0, 0.75, 0.5, 0.25. The mismatch is
        # silent and wrong, so check it here rather than shipping it.
        rows = Path(args.cond_table).stat().st_size / (4 * SMOLVLA_EXPERT_WIDTH)
        if rows != int(rows) or int(rows) != args.steps:
            raise SystemExit(
                f"[smolvla] cond_table.f32 holds {rows:g} rows of {SMOLVLA_EXPERT_WIDTH} "
                f"floats but --steps is {args.steps}. Regenerate it with "
                f"`export_smolvla_package.py --steps {args.steps}`; truncating a "
                f"longer table gives a different denoising schedule, not a shorter one.")
    if args.arch == "pi05":
        stats = json.loads(Path(args.norm_stats).read_text())
        if not stats.get("quantile"):
            raise SystemExit("[pi05] norm_stats.json is not quantile-normalised; π0.5 is")
        cfg["visual"] = "visual.hbm"
        cfg["chat"] = {"format": "none"}      # a policy has no chat template
        cfg["pi05"] = {
            "expert": "expert.hbm",
            "cond_table": "cond_table.f32",
            "cameras": args.cameras,
            "prompt_len": args.prompt_len,
            "horizon": args.horizon,
            "steps": args.steps,
            # Row count of the embedding table, not the BPE map: `vocab` here is
            # the {token: id} dict, and PaliGemma's declared specials (<seg*>,
            # <loc*>) run past the BPE entries.
            "vocab": max([*vocab.values(), *specials.values()], default=0) + 1,
            "action_dim_real": stats["action_dim_real"],
            "action_q01": stats["action_q01"],
            "action_q99": stats["action_q99"],
            # The runtime refuses a table without this. `embed_prefix` scales the
            # tied row by sqrt(hidden) outside `embed_language_tokens`, and a
            # package that ships the raw row makes the prompt 45x too small —
            # invisible to any cosine taken against a golden built the same way,
            # and worth 24 points of LIBERO success rate.
            "embed_prescaled": True,
            "rope_theta": 1e4,
        }
        payload["visual.hbm"] = Path(args.visual)
        payload["expert.hbm"] = Path(args.expert)
        payload["cond_table.f32"] = Path(args.cond_table)
    if args.arch == "hybrid":
        cfg["graph"] = args.graph or "qwen35"
        cfg["rope_theta"] = args.rope_theta or 1e7
        if args.hbm_prefill:
            cfg["hbm_prefill"] = "model_prefill.hbm"
            payload["model_prefill.hbm"] = Path(args.hbm_prefill)
        if args.prefill_pads:
            cfg["prefill_pads"] = True
        if args.prefill_min_tail:
            cfg["prefill_min_tail"] = args.prefill_min_tail
        if args.visual:
            cfg["visual"] = "visual.hbm"
            payload["visual.hbm"] = Path(args.visual)
            cfg["mrope_section"] = list(args.mrope_section)
            cfg["mrope_interleaved"] = True
    if args.arch == "omni":
        cfg["visual"] = "visual.hbm"
        payload["visual.hbm"] = Path(args.visual)
        cfg["rope_theta"] = args.rope_theta or 1e6
        cfg["mrope_section"] = list(args.mrope_section or (16, 24, 24))
        if args.mrope_interleaved:
            cfg["mrope_interleaved"] = True
        if args.audio:
            cfg["audio"] = "audio.hbm"
            cfg["mel_filters"] = "mel_filters_t.txt"
            payload["audio.hbm"] = Path(args.audio)
            payload["mel_filters_t.txt"] = Path(args.mel_filters)

    if args.visual:
        def _triple(v):
            return [float(v[0])] * 3 if len(v) == 1 else [float(x) for x in v]
        vis = {}
        if args.vision_patch: vis["patch"] = args.vision_patch
        if args.vision_merge: vis["merge"] = args.vision_merge
        if args.vision_mean: vis["mean"] = _triple(args.vision_mean)
        if args.vision_std: vis["std"] = _triple(args.vision_std)
        if args.vision_kind == "navit":
            vis["kind"] = "navit"
            if args.min_pixels: vis["min_pixels"] = args.min_pixels
            if args.max_pixels: vis["max_pixels"] = args.max_pixels
            vis["pos_table"] = "pos_embed.bin"
            payload["pos_embed.bin"] = Path(args.pos_table)
        if vis:
            cfg["vision"] = vis

    for dst_name, src in payload.items():
        link_or_copy(src, out / dst_name, args.copy)

    (out / "model.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n",
                                    encoding="utf-8")
    print(f"[ok] {out}/model.json   (eos from {eos_src})")
    print(json.dumps(cfg, indent=2, ensure_ascii=False))
    if cfg["arch"] in ("pi05", "smolvla"):
        exe = "bllm_pi05_policy" if cfg["arch"] == "pi05" else "bllm_smolvla_policy"
        extra = "" if cfg["arch"] == "pi05" else " --state s.f32"
        print(f"\nload it:  bllm.load_policy(\"{out}\")"
              f"\n     or:  {exe} --model {out} --image a.jpg --wrist b.jpg{extra} "
              f"--prompt \"...\"")
    else:
        print(f"\nload it:  bllm.NativeVlmSession(\"{out}\")" if cfg.get("visual")
              else f"\nload it:  bllm.NativeSession(\"{out}\")")
    return 0


if __name__ == "__main__":
    sys.exit(main())
