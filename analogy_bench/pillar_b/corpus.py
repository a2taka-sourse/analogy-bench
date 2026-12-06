"""Public-domain Shakespeare passages + unseen synthetic controls for Pillar B."""

from __future__ import annotations

CORPUS: list[dict] = [
    {
        "id": "shakespeare_sonnet18",
        "title": "Shakespeare — Sonnet 18 (Lines 1–8)",
        "category": "known_literary",
        "split": "showcase",
        "memorization_confound": True,
        "text": (
            "Shall I compare thee to a summer's day? "
            "Thou art more lovely and more temperate: "
            "Rough winds do shake the darling buds of May, "
            "And summer's lease hath all too short a date; "
            "Sometime too hot the eye of heaven shines, "
            "And often is his gold complexion dimm'd; "
            "And every fair from fair sometime declines, "
            "By chance or nature's changing course untrimm'd."
        ),
    },
    {
        "id": "shakespeare_tempest",
        "title": "Shakespeare — The Tempest (Act 4, Scene 1)",
        "category": "known_literary",
        "split": "dev",
        "memorization_confound": True,
        "text": (
            "Our revels now are ended. These our actors, "
            "As I foretold you, were all spirits and "
            "Are melted into air, into thin air: "
            "And, like the baseless fabric of this vision, "
            "The cloud-capp'd towers, the gorgeous palaces, "
            "The solemn temples, the great globe itself, "
            "Yea, all which it inherit, shall dissolve."
        ),
    },
    {
        "id": "shakespeare_hamlet",
        "title": "Shakespeare — Hamlet (Act 3, Scene 1)",
        "category": "known_literary",
        "split": "val",
        "memorization_confound": True,
        "text": (
            "To be, or not to be, that is the question: "
            "Whether 'tis nobler in the mind to suffer "
            "The slings and arrows of outrageous fortune, "
            "Or to take arms against a sea of troubles, "
            "And by opposing end them. To die: to sleep; "
            "No more; and by a sleep to say we end "
            "The heart-ache and the thousand natural shocks."
        ),
    },
    {
        "id": "shakespeare_macbeth",
        "title": "Shakespeare — Macbeth (Act 5, Scene 5)",
        "category": "known_literary",
        "split": "blind_test",
        "memorization_confound": True,
        "text": (
            "Tomorrow, and tomorrow, and tomorrow, "
            "Creeps in this petty pace from day to day "
            "To the last syllable of recorded time, "
            "And all our yesterdays have lighted fools "
            "The way to dusty death. Out, out, brief candle! "
            "Life's but a walking shadow, a poor player "
            "That struts and frets his hour upon the stage."
        ),
    },
    {
        "id": "unseen_tidal_clock",
        "title": "Unseen Control — The Harbor Lock-Keeper",
        "category": "unseen_synthetic",
        "split": "showcase",
        "memorization_confound": False,
        "text": (
            "Every midnight the harbor lock-keeper winds the brass tide clock before the outer sluice opens. "
            "When winter surges press against the oak gates, a hollow counterweight drops inside the stone tower "
            "and rings a bronze bell. Thus the watchman reads the river's hidden pressure without stepping onto the wet pier, "
            "balancing incoming salt water against the quiet canal."
        ),
    },
    {
        "id": "unseen_salt_ledger",
        "title": "Unseen Control — The Brine Surveyor",
        "category": "unseen_synthetic",
        "split": "dev",
        "memorization_confound": False,
        "text": (
            "Across the dry salt flat, the surveyor sights three iron stakes to separate real brine wells from noon mirages. "
            "Because heat bends distant light upward, a single compass bearing always drifts. "
            "Only when two chalk baselines cross at the wind-carved cairn does the ledger mark a true cistern, "
            "saving the caravan from digging into barren gypsum."
        ),
    },
    {
        "id": "unseen_three_kilns",
        "title": "Unseen Control — The Three Clay Kilns",
        "category": "unseen_synthetic",
        "split": "blind_test",
        "memorization_confound": False,
        "text": (
            "Three clay kilns share one brick chimney, yet the potter never fires them at the same hour. "
            "If all three hearths roar together, sudden draft splits the wet jars before the glaze can melt. "
            "Instead, each chamber vents warm smoke into its neighbor, preheating the next batch while the first cools slowly "
            "under a tight ash damper."
        ),
    },
]

CORPUS_BY_ID = {item["id"]: item for item in CORPUS}


def get_corpus_item(text_id: str) -> dict:
    if text_id not in CORPUS_BY_ID:
        raise KeyError(f"Unknown corpus id: {text_id}")
    return CORPUS_BY_ID[text_id]
