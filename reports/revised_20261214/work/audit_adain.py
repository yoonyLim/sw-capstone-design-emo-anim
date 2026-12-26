"""Measure how the legacy epoch 20 generator projects unit slider changes.

Run in the emo-anim environment:
    python -B reports/revised_20261214/work/audit_adain.py
No motion generation is needed. If a sibling audit_swap.json is present, verify
that the slider settings, model and input offsets agree with that experiment.
"""
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[3]
LEGACY = ROOT / "emotion_embedding"
sys.path[:0] = [str(LEGACY), str(ROOT)]
from limb_training.config import file_hash
from motion_generator import MotionGenerator

WEIGHTS = LEGACY / "motion_generator_epoch_20.pth"
ANCHORS = ROOT / "audio_emotion_vector_extraction/master_emotion_anchors_raw.json"
TARGETS = ("Happiness", "Sadness")
STYLE_MULTIPLIER = 1.0


def cosine(x, y):
    return float(torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0))


def check_swap(path, results):
    audit = json.loads(path.read_text(encoding="utf-8"))
    if any(audit["sha256"][k] != v for k, v in results["sha256"].items()):
        raise ValueError("The swap used different model files or anchors")
    if audit["style_multiplier"] != STYLE_MULTIPLIER or audit["anchor_input_delta_l2"] != results["input_delta_l2"]:
        raise ValueError("The slider settings or input distances differ from the swap")
    windows = [rec["measurements"]["all_free"] for rec in audit["recordings"]]
    h_larger = sum(r["happiness_vs_neutral_deg"] > r["sadness_vs_neutral_deg"] for r in windows)
    positive = sum(r["delta_cosine"] > 0 for r in windows)
    negative = sum(r["delta_cosine"] < 0 for r in windows)
    counts = audit["all_sources"]["all_free"]["counts"]
    if h_larger != counts["happiness_delta_larger_than_sadness"] or positive != counts["positive_delta_cosine"]:
        raise ValueError("Swap window counts disagree with summary")
    return dict(sha256=file_hash(path), windows=len(windows), larger_happiness_effect=h_larger,
                positive_output_cosines=positive, negative_output_cosines=negative)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    generator = MotionGenerator()
    generator.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True), strict=True)
    generator.eval()
    raw = json.loads(ANCHORS.read_text(encoding="utf-8"))
    anchors = {k: torch.tensor(raw[k], dtype=torch.float32).reshape(1, 64) for k in ("Neutral", *TARGETS)}
    neutral = anchors["Neutral"] * STYLE_MULTIPLIER
    # Match inference.py's slider arithmetic, including its float32 rounding.
    vectors = {k: (anchors["Neutral"] + (anchors[k] - anchors["Neutral"]) * 1.) * STYLE_MULTIPLIER
               for k in TARGETS}
    changes = {k: x.double() - neutral.double() for k, x in vectors.items()}
    results = dict(
        scope="Deterministic affine parameter differences for three anchors. No motion features, "
              "generated poses, or perceptual labels are used to calculate these norms.",
        formula="For gamma and beta separately, delta = W @ (e_target - e_neutral). The bias cancels. "
                "Combined L2 is the norm of the concatenated 64 gamma and 64 beta differences.",
        verification="Compare each projection in float64 with direct float32 Linear(anchor) minus "
                     "Linear(Neutral). Check both unit-slider and raw anchor representations.",
        torch=torch.__version__, device="cpu", style_multiplier=STYLE_MULTIPLIER, slider_intensity=1.,
        sha256={f.name: file_hash(f) for f in (WEIGHTS, ANCHORS, LEGACY / "motion_generator.py")},
        input_delta_l2={k: float((vectors[k] - neutral).double().norm()) for k in TARGETS},
        input_delta_cosine=cosine(*changes.values()), layers={},
    )
    for name in ("adain1", "adain2"):
        block = getattr(generator, name)
        layer = {}
        combined = {}
        for k in TARGETS:
            projected, max_difference = {}, 0.
            for key, linear in (("gamma", block.fc_gamma), ("beta", block.fc_beta)):
                value = changes[k] @ linear.weight.double().T
                for x in (vectors[k], anchors[k] * STYLE_MULTIPLIER):
                    measured = (linear(x) - linear(neutral)).double()
                    torch.testing.assert_close(measured, value, rtol=1e-5, atol=2e-6)
                    max_difference = max(max_difference, (measured - value).abs().max().item())
                projected[key] = value
            combined[k] = torch.cat([projected["gamma"], projected["beta"]], dim=1)
            layer[k] = dict(delta_gamma_l2=projected["gamma"].norm().item(),
                            delta_beta_l2=projected["beta"].norm().item(),
                            combined_l2=combined[k].norm().item(),
                            combined_over_input=(combined[k].norm() / changes[k].norm()).item(),
                            max_abs_direct_check_error=max_difference)
        layer["combined_happiness_over_sadness"] = layer["Happiness"]["combined_l2"] / layer["Sadness"]["combined_l2"]
        layer["combined_delta_cosine"] = cosine(*combined.values())
        results["layers"][name] = layer
    swap = Path(__file__).with_name("audit_swap.json")
    if swap.exists():
        results["existing_swap_check"] = check_swap(swap, results)
    output = json.dumps(results, indent=2, allow_nan=False)
    Path(__file__).with_suffix(".json").write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
