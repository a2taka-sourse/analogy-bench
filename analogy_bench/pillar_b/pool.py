"""Word/fragment pool generator with independent density and coverage controls."""

from __future__ import annotations

import copy
import random
import re
from typing import Any

NOISE_BANKS: dict[str, list[str]] = {
    "random_vocab": [
        "copper", "velvet", "compass", "lantern", "marble", "whisper", "orchard", "anchor",
        "granite", "ribbon", "kettle", "horizon", "feather", "spindle", "canyon", "cobalt",
        "meadow", "chisel", "pebble", "thimble", "glacier", "clover", "saddle", "furnace",
        "prism", "willow", "amber", "beacon", "quarry", "voyage", "summit", "acorn",
        "badger", "bamboo", "barrel", "basket", "boulder", "bramble", "buckle", "burrow",
        "cactus", "canvas", "carpet", "cedar", "chalk", "cinder", "clover", "cobble",
        "coral", "cradle", "crater", "cricket", "crystal", "cypress", "daisy", "dolphin",
        "donkey", "dragon", "drizzle", "elm", "emerald", "falcon", "ferret", "fiddle",
        "flannel", "flint", "fossil", "fountain", "funnel", "galley", "garden", "garnet",
        "gazebo", "geyser", "ginger", "goblet", "gopher", "gravel", "griddle", "griffin",
        "hammock", "harvester", "hazel", "hedgehog", "helmet", "hemlock", "heron", "hickory",
        "hollow", "hornet", "icicle", "iguana", "indigo", "ivory", "jacket", "jasper",
        "juniper", "kayak", "kennel", "kernel", "kestrel", "kimono", "knapsack", "ladder",
        "lagoon", "larch", "laurel", "lavender", "ledger", "lemon", "leopard", "lichen",
        "lilac", "linden", "lizard", "lobster", "locket", "locust", "lumber", "magnet",
        "magpie", "mahogany", "mallet", "mammoth", "mandolin", "mango", "mantel", "maple",
        "marmot", "meadowlark", "melon", "mercury", "mermaid", "meteor", "mitten", "mockingbird",
        "monarch", "mongoose", "monkey", "mosaic", "moss", "muffin", "mulberry", "musket",
        "mustard", "myrtle", "narwhal", "nectar", "needle", "nettle", "nickel", "nutmeg",
        "oak", "oasis", "obelisk", "obsidian", "ocelot", "octave", "octopus", "olive",
        "onyx", "opal", "opossum", "orange", "orchid", "oriole", "osprey", "otter",
        "owl", "paddle", "pagoda", "palace", "panther", "papaya", "parchment", "parrot",
    ],
    "same_style": [
        "methinks", "forsooth", "twilight", "tempestuous", "sovereign", "slumber", "thy",
        "hither", "perchance", "crowned", "withered", "crimson", "morrow", "chariot",
        "firmament", "countenance", "sepulchre", "vanity", "mortal", "behold", "whilst",
        "valiant", "banner", "echoing", "phantom", "labyrinth", "chronicle", "verily",
        "alas", "anon", "aught", "bade", "beguile", "betwixt", "blighted", "boon",
        "brethren", "brook", "celestial", "chamberlain", "chide", "citadel", "cleave",
        "cloister", "comely", "concord", "courtier", "covenant", "craven", "crestfallen",
        "damsel", "deem", "deliverance", "despoil", "diadem", "doth", "dread", "duke",
        "earl", "edifice", "eldest", "embered", "empress", "enchant", "enmity", "ere",
        "errant", "estranged", "ether", "evensong", "exalted", "fain", "falchion", "fealty",
        "fickle", "fiend", "folio", "forbade", "forebode", "forsake", "fortress", "foul",
        "furlong", "galleon", "gauntlet", "gilded", "gleam", "gloom", "grace", "graven",
        "grief", "grim", "halberd", "hallowed", "harbinger", "hark", "hasten", "haughty",
        "haven", "hearken", "heath", "helm", "herald", "hermit", "highness", "hoary",
        "homage", "hostage", "humble", "idyll", "immortal", "imperial", "impious", "incense",
        "infirm", "iniquity", "ironclad", "jest", "joust", "kinsman", "knave", "knight",
        "lament", "lance", "laud", "league", "liege", "lineage", "lore", "lute",
        "maiden", "majesty", "malice", "mantle", "mariner", "martyr", "marvel", "matins",
        "meed", "melancholy", "minstrel", "mirth", "mischief", "monarch", "mourn", "muse",
        "mystic", "nay", "nether", "noble", "oath", "oracle", "pageant", "paladin",
        "paragon", "parley", "penance", "peril", "pestilence", "pilgrim", "plight", "pomp",
        "portent", "praise", "prelude", "proclaim", "prophecy", "prowess", "psalm", "quell",
    ],
    "semantic_decoy": [
        "autumn", "winter", "frost", "breeze", "blossom", "petal", "shadow", "midnight",
        "brass", "iron", "valve", "lever", "gauge", "current", "channel", "cistern",
        "ember", "soot", "mortar", "flue", "vessel", "ceramic", "mirror", "horizon",
        "crown", "throne", "dagger", "chorus", "curtain", "soliloquy", "sonnet", "verse",
        "anchor", "arch", "ashlar", "axle", "ballast", "barge", "barometer", "basin",
        "bellows", "bevel", "bilge", "boiler", "bolt", "brace", "bracket", "brazier",
        "brig", "buoy", "buttress", "cable", "caisson", "caliper", "cam", "canopy",
        "capstan", "carafe", "caravel", "carriage", "casing", "catwalk", "cauldron", "chain",
        "chambers", "chisel", "chronometer", "clamp", "clapper", "cleat", "clockwork", "cog",
        "coil", "column", "conduit", "console", "copper", "cordage", "cornice", "corridor",
        "coupler", "crank", "crest", "crucible", "culvert", "cupola", "cylinder", "dam",
        "davit", "deck", "derrick", "dial", "diaphragm", "dike", "dock", "dome",
        "drafting", "drain", "dredge", "drum", "duct", "dynamo", "easel", "eddy",
        "estuary", "fathom", "faucet", "fender", "ferry", "filament", "filter", "flange",
        "flask", "float", "floodgate", "flotsam", "flywheel", "forge", "foundry", "fresco",
        "fulcrum", "funnel", "furnace", "gable", "gaff", "galley", "gantry", "gasket",
        "gearbox", "gimbal", "girder", "glaze", "gondola", "governor", "grate", "gridiron",
        "grinder", "grommet", "grout", "gudgeon", "gunwale", "gutter", "halyard", "hammer",
        "hatch", "hawser", "hearth", "helm", "hinge", "hoist", "hopper", "housing",
        "hull", "hydrant", "impeller", "ingot", "inlet", "intake", "jib", "joinery",
        "joist", "journal", "keel", "kedge", "keyway", "kiln", "knee", "knot",
        "ladle", "lagging", "lamp", "lancet", "lanyard", "latch", "lathe", "lattice",
    ],
}


def tokenize_words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9']+", text.lower())


def build_word_pool(
    text_item: dict[str, Any],
    density: float = 0.55,
    coverage: float = 0.85,
    noise_mode: str = "semantic_decoy",
    pool_mode: str = "set",
    seed: int = 42,
) -> dict[str, Any]:
    """Build an anonymized word pool with independent density and coverage.

    - coverage: fraction of target tokens retained in the pool
    - density: fraction of pool tokens that belong to the target text
    """
    rng = random.Random(seed)
    orig_tokens = tokenize_words(text_item["text"])
    unique_orig = list(dict.fromkeys(orig_tokens))

    base_tokens = orig_tokens if pool_mode == "multiset" else unique_orig
    n_keep = max(3, int(round(len(base_tokens) * max(0.1, min(1.0, coverage)))))
    kept_idxs = sorted(rng.sample(range(len(base_tokens)), min(n_keep, len(base_tokens))))
    gold_in_pool = [base_tokens[i] for i in kept_idxs]

    # Compute noise count needed to achieve target density = len(gold) / len(pool)
    clamped_density = max(0.15, min(0.95, float(density)))
    target_total = max(len(gold_in_pool), int(round(len(gold_in_pool) / clamped_density)))
    n_noise = max(0, target_total - len(gold_in_pool))

    bank = NOISE_BANKS.get(noise_mode, NOISE_BANKS["semantic_decoy"])
    orig_set = set(unique_orig)
    eligible_noise = [w for w in bank if w not in orig_set]
    if not eligible_noise:
        eligible_noise = [f"noise_{i}" for i in range(40)]

    noise_tokens: list[str] = []
    while len(noise_tokens) < n_noise:
        w = rng.choice(eligible_noise)
        if pool_mode == "set" and w in noise_tokens and len(noise_tokens) < len(eligible_noise):
            continue
        noise_tokens.append(w)

    tagged_pool = [{"token": w, "is_gold": True} for w in gold_in_pool] + [
        {"token": w, "is_gold": False} for w in noise_tokens
    ]
    rng.shuffle(tagged_pool)

    actual_density = len(gold_in_pool) / max(1, len(tagged_pool))
    actual_coverage = len(set(gold_in_pool)) / max(1, len(unique_orig))

    return {
        "text_id": text_item["id"],
        "title": text_item["title"],
        "category": text_item["category"],
        "split": text_item["split"],
        "memorization_confound": text_item["memorization_confound"],
        "original_text": text_item["text"],
        "gold_tokens": orig_tokens,
        "pool_tokens": [item["token"] for item in tagged_pool],
        "tagged_pool": tagged_pool,
        "params": {
            "target_density": round(clamped_density, 3),
            "actual_density": round(actual_density, 3),
            "target_coverage": round(coverage, 3),
            "actual_coverage": round(actual_coverage, 3),
            "noise_mode": noise_mode,
            "pool_mode": pool_mode,
            "seed": seed,
            "pool_size": len(tagged_pool),
            "n_gold_in_pool": len(gold_in_pool),
            "n_noise": len(noise_tokens),
        },
    }


def strip_pool_secrets(pool_pkg: dict[str, Any]) -> dict[str, Any]:
    """Remove original text, title, and gold tags before passing to any reconstructor."""
    return {
        "pool_tokens": copy.deepcopy(pool_pkg["pool_tokens"]),
        "params": copy.deepcopy(pool_pkg["params"]),
    }
