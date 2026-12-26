"""Score completed anonymous ratings against a separate motion-review answer key."""

import argparse
from collections import Counter
from itertools import combinations
import json
import math
from pathlib import Path


EMOTIONS = ("neutral", "happiness", "sadness")
RESPONSES = (*EMOTIONS, "unclear")
CONSENSUS_LABELS = (*RESPONSES, "no_consensus")
CONFIDENCE = ("low", "medium", "high")
SCHEMA = "emo-anim-blind-review-v1"
MODELS = ("relative", "independent")


def read_object(path):
    with path.open(encoding="utf-8-sig") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def read_key(path):
    payload = read_object(path)
    stimuli = payload.get("stimuli")
    if "protocol" not in payload or not isinstance(stimuli, list) or not stimuli:
        raise ValueError("The review key must contain a protocol and at least one stimulus")
    items = {}
    recordings = set()
    for item in stimuli:
        if not isinstance(item, dict) or not all(nonempty(item.get(name)) for name in ("id", "speaker_id", "recording_id")):
            raise ValueError("Each stimulus needs an anonymous ID, speaker ID, and recording ID")
        item_id = item["id"]
        if item_id in items or item.get("emotion") not in EMOTIONS:
            raise ValueError(f"Invalid or duplicate stimulus {item_id}")
        if item["recording_id"] in recordings:
            raise ValueError(f"Recording represented by multiple stimuli: {item_id}")
        predictions = item.get("predictions")
        if not isinstance(predictions, dict) or set(predictions) != set(MODELS) or any(
                prediction not in EMOTIONS for prediction in predictions.values()):
            raise ValueError(f"Expected a valid prediction from each paired model for {item_id}")
        items[item_id] = item
        recordings.add(item["recording_id"])
    return payload["protocol"], items


def read_responses(path, expected_ids):
    payload = read_object(path)
    if payload.get("schema") != SCHEMA or not nonempty(payload.get("reviewer_id")):
        raise ValueError(f"Expected a {SCHEMA} rating export with a review ID in {path}")
    responses = payload.get("ratings")
    if not isinstance(responses, list):
        raise ValueError(f"Expected a list of responses in {path}")
    indexed = {}
    for rating in responses:
        if not isinstance(rating, dict) or not nonempty(rating.get("id")):
            raise ValueError(f"Missing response ID in {path}")
        stimulus = rating["id"]
        if stimulus not in expected_ids or stimulus in indexed:
            raise ValueError(f"Unknown or duplicate response ID {stimulus} in {path}")
        if rating.get("emotion") not in RESPONSES or rating.get("confidence") not in CONFIDENCE:
            raise ValueError(f"Invalid emotion or confidence for {stimulus} in {path}")
        if not isinstance(rating.get("notes", ""), str):
            raise ValueError(f"Notes must be text for {stimulus} in {path}")
        indexed[stimulus] = rating
    if set(indexed) != expected_ids:
        missing = sorted(expected_ids - set(indexed))
        raise ValueError(f"Incomplete review in {path}; missing IDs: {', '.join(missing)}")
    return payload["reviewer_id"].strip(), indexed


def confusion(pairs, reference_labels, predicted_labels):
    counts = {name: dict.fromkeys(predicted_labels, 0) for name in reference_labels}
    for reference, prediction in pairs:
        counts[reference][prediction] += 1
    return counts


def consensus(votes):
    if len(votes) < 2:
        return "no_consensus"
    counts = Counter(vote["emotion"] for vote in votes)
    label, count = counts.most_common(1)[0]
    if count * 2 <= len(votes):
        return "no_consensus"
    if label == "unclear":
        return label
    confirmed = sum(vote["emotion"] == label and vote["confidence"] in ("medium", "high") for vote in votes)
    if confirmed * 2 > len(votes):
        return label
    return "no_consensus"


def interpret(items, review_count):
    sadness = [item for item in items if item["intended_emotion"] == "sadness"]
    neutral = [item for item in items if item["intended_emotion"] == "neutral"]
    recognized = [item for item in sadness if item["consensus"] == "sadness"]
    neutral_or_unclear = [item for item in sadness if item["consensus"] in ("neutral", "unclear")]
    neutral_confirmed = sum(item["consensus"] == "neutral" for item in neutral)
    model_missed_recognized = {name: sum(item["model_predictions"][name] != "sadness" for item in recognized) for name in MODELS}
    if review_count < 2:
        summary = "Collect at least two independent completed ratings before drawing a consensus."
    elif len(sadness) < 5 or len(neutral) < 3:
        summary = "More independent sadness examples and neutral controls are needed to distinguish the two explanations."
    elif neutral_confirmed < math.ceil(0.60 * len(neutral)):
        summary = "The matched neutral controls are often ambiguous under this display. Check the rendering and rating setup before deciding whether the training data need replacement."
    elif len(recognized) >= math.ceil(0.60 * len(sadness)):
        if any(count >= 2 for count in model_missed_recognized.values()):
            summary = "Reviewers see a sadness signal in most of this small set and a model misses at least two of those clips. Examine visible posture, timing, and gesture cues before collecting replacement examples."
        else:
            summary = "Reviewers see a sadness signal in most of this small set. Check agreement across more performers and prompts before selecting a model change."
    elif len(neutral_or_unclear) >= math.ceil(0.60 * len(sadness)):
        summary = "Most sadness performances in this small set read as neutral or unclear in muted body motion. Prioritize more matched performances on the same prompts across emotions, and annotate clearly visible expression spans."
    else:
        summary = "The results are mixed. Inspect the disputed clips for cue differences and add matched takes from more performers before favoring a classifier or data change."
    return {"diagnostic_only": True, "recommendation": summary,
            "sadness_count": len(sadness), "sadness_consensus_sad": len(recognized),
            "sadness_consensus_neutral_or_unclear": len(neutral_or_unclear), "neutral_control_count": len(neutral),
            "neutral_control_consensus_neutral": neutral_confirmed,
            "model_misses_on_consensus_sadness": model_missed_recognized,
            "decision_rules": {
                "minimum_independent_exports": 2, "minimum_sadness_takes": 5, "minimum_neutral_controls": 3,
                "minimum_neutral_control_fraction": 0.60, "minimum_sadness_pattern_fraction": 0.60,
                "model_misses_triggering_cue_review": 2,
            }}


def score(protocol, stimuli, reviews):
    items = []
    for stimulus, key in stimuli.items():
        votes = [ratings[stimulus] for _, ratings in reviews]
        items.append({"id": stimulus, "intended_emotion": key["emotion"], "speaker_id": key["speaker_id"],
                      "recording_id": key["recording_id"], "consensus": consensus(votes),
                      "votes": dict(Counter(vote["emotion"] for vote in votes)),
                      "confidence": dict(Counter(vote["confidence"] for vote in votes)),
                      "reviewer_notes": [vote["notes"].strip() for vote in votes if vote.get("notes", "").strip()],
                      "model_predictions": key["predictions"]})
    decided = [item for item in items if item["consensus"] in EMOTIONS]
    model_reports = {}
    for name in MODELS:
        model_reports[name] = {"against_intended": confusion(((item["intended_emotion"], item["model_predictions"][name])
                                                               for item in items), EMOTIONS, EMOTIONS),
                               "against_decided_consensus": confusion(((item["consensus"], item["model_predictions"][name])
                                                                        for item in decided), EMOTIONS, EMOTIONS),
                               "consensus_comparisons": len(decided)}
    pairwise = []
    for (first_id, first), (second_id, second) in combinations(reviews, 2):
        matches = sum(first[stimulus]["emotion"] == second[stimulus]["emotion"] for stimulus in stimuli)
        pairwise.append({"reviews": [first_id, second_id], "matching_labels": matches,
                         "comparisons": len(stimuli), "agreement": matches / len(stimuli)})
    return {
        "protocol": protocol,
        "stimuli": len(items), "review_count": len(reviews),
        "intended_census": dict(Counter(item["intended_emotion"] for item in items)),
        "consensus_rule": "Strict majority with medium or high confidence for an emotion. An unclear majority is retained regardless of confidence. One reviewer cannot establish consensus.",
        "agreement": {"pairwise_including_unclear": pairwise, "unresolved_stimuli": sum(item["consensus"] == "no_consensus" for item in items),
                      "consensus_unclear": sum(item["consensus"] == "unclear" for item in items)},
        "consensus_against_intended": confusion(((item["intended_emotion"], item["consensus"]) for item in items),
                                                EMOTIONS, CONSENSUS_LABELS),
        "individual_against_intended": {review_id: confusion(((key["emotion"], ratings[stimulus]["emotion"])
                                                               for stimulus, key in stimuli.items()), EMOTIONS, RESPONSES)
                                        for review_id, ratings in reviews},
        "models": model_reports, "diagnostic": interpret(items, len(reviews)), "stimulus_results": items,
        "limitations": ["Run masked ratings independently and record them before opening the key. Distinct review IDs do not establish independent review.",
                        "The assigned recording label and the panel's perception of muted excerpts answer different questions.",
                        "Counts describe this selected cohort and are unsuitable as a deployment or training pass criterion."],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--ratings", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        protocol, key = read_key(args.key)
        reviews = [read_responses(path, set(key)) for path in args.ratings]
        if len({review_id for review_id, _ in reviews}) != len(reviews):
            raise ValueError("Duplicate review ID; use one completed export per reviewer")
        result = score(protocol, key, reviews)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Blind-review scoring failed: {exc}\n")
    print(f"Scored {len(key)} clips from {len(reviews)} submissions. {result['diagnostic']['recommendation']}")


if __name__ == "__main__":
    main()
