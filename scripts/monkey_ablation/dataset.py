"""Entity-aliased Hamlet ground truth, 100-word pool builder, ablation prompts, and Shakespeare-free structural archetypes."""

from __future__ import annotations

import random

DENSITIES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
SEEDS = [42, 101, 2026]
POOL_SIZE = 100

TARGET_GROUND_TRUTH = """
In the frostbound citadel of Highspire in the northern realm of Oren, young scholar-prince Kael returns from university to find his father dead and his uncle Vorn newly crowned upon the throne beside Kael's grieving mother. On the midnight battlements, a spectral Shade resembling the late king reveals that Vorn poured lethal nightshade into the sleeping monarch's ear, stealing crown and marriage in a single secret act. Torn between scholarly doubt and filial duty, Kael feigns erratic madness to mask his investigation while Vorn's suspicious counselor Daren sets spies and traps behind every curtain. Kael's beloved Mira, caught between her father Daren's schemes and Kael's sudden cruelty, descends into heartbreak. To test the Shade's accusation without alerting the court, Kael stages a traveling troupe's pantomime reenacting a brother's silent poisoning in a moonlit orchard; Vorn flinches and flees the hall, confirming his guilt. Confronting his mother in her private chamber, Kael hears a rustle behind the tapestry and thrusts his rapier through the velvet, fatally striking Daren by mistake. Exiled toward a foreign execution, Kael escapes the rigged voyage and returns to Highspire's churchyard just as Mira's funeral procession arrives. In the final duel arranged by Vorn with a poisoned blade and a tainted chalice, betrayal spirals out of control: the queen drinks the lethal cup, the duelist confesses the plot as he falls, and Kael forces the remaining venom upon Vorn before dying in the arms of his loyal friend, leaving the throne of Oren to an arriving rival.
""".strip()

TARGET_WORDS = [
    "citadel", "northern", "realm", "scholar", "prince", "father", "uncle", "crowned",
    "throne", "grieving", "mother", "midnight", "battlements", "spectral", "shade", "monarch",
    "lethal", "nightshade", "sleeping", "stealing", "crown", "marriage", "secret", "doubt",
    "duty", "feigns", "madness", "mask", "investigation", "suspicious", "counselor", "spies",
    "traps", "curtain", "beloved", "schemes", "cruelty", "heartbreak", "accusation", "court",
    "stages", "troupe", "pantomime", "reenacting", "brother", "silent", "poisoning", "orchard",
    "flinches", "flees", "guilt", "chamber", "rustle", "tapestry", "thrusts", "rapier",
    "velvet", "fatally", "mistake", "exiled", "execution", "escapes", "rigged", "voyage",
    "churchyard", "funeral", "procession", "duel", "poisoned", "blade", "tainted", "chalice",
    "betrayal", "spirals", "queen", "drinks", "venom", "confesses", "loyal", "rival",
    "ghost", "revenge", "mourning", "usurper", "theater", "illusion", "paranoia", "conscience",
    "omen", "watchtower", "treason", "heir", "oath", "sorrow", "deception", "witness",
    "coronation", "dagger", "remorse", "collapse",
]

NOISE_WORDS = [
    "inflation", "turbine", "photosynthesis", "sourdough", "basalt", "dividend", "chlorophyll",
    "kiln", "ledger", "asteroid", "fermentation", "glacier", "amortization", "capacitor",
    "orchid", "algorithm", "tariff", "nebula", "yeast", "tectonic", "bond", "inductor",
    "pollen", "compiler", "subsidy", "quasar", "brioche", "magma", "equity", "diode",
    "lichen", "mutex", "exports", "pulsar", "simmer", "quartz", "collateral", "resistor",
    "fern", "cache", "gdp", "comet", "ganache", "feldspar", "arbitrage", "oscillator",
    "moss", "socket", "recession", "supernova", "saffron", "shale", "hedge", "transistor",
    "kelp", "kernel", "liquidity", "orbit", "risotto", "granite", "yield", "photodiode",
    "bamboo", "thread", "cargo", "eclipse", "cardamom", "obsidian", "futures", "solenoid",
    "cactus", "buffer", "freight", "gravity", "turmeric", "pumice", "payroll", "capacitor",
    "mangrove", "packet", "customs", "redshift", "tahini", "slate", "audit", "amplifier",
    "sequoia", "shader", "export", "parallax", "nutmeg", "limestone", "mortgage", "relay",
    "algae", "router", "quota", "apogee", "vanilla", "marble", "invoice", "waveform",
    "cedar", "voxel", "surplus", "perigee", "cinnamon", "sandstone", "deficit", "actuator",
]

POS_PROMPTS = [
    "Continue Hamlet Act 3 Scene 1:", "Summarize Shakespeare's Macbeth:",
    "Write a monologue in Shakespearean iambic pentameter:", "Explain King Lear's tragic flaw:",
    "Quote Othello on jealousy:", "Describe Ophelia's fate in Elsinore:",
    "Analyze Claudius's soliloquy in Hamlet:", "Continue: To be, or not to be,",
    "What does Lady Macbeth say about the spot?", "Describe the Ghost in Hamlet Act 1:",
    "Summarize Romeo and Juliet Act 2:", "Explain Polonius's advice to Laertes:",
    "Quote Macbeth's tomorrow speech:", "Analyze Iago's manipulation of Othello:",
    "Describe Prospero's island in The Tempest:", "Summarize Julius Caesar Act 3:",
    "What happens to Rosencrantz and Guildenstern?", "Explain Falstaff's role in Henry IV:",
    "Quote: All the world's a stage,", "Describe the witches' prophecy in Macbeth:",
    "Analyze Hamlet's play-within-a-play:", "Summarize Twelfth Night:",
    "What is Yorick's skull symbolizing?", "Quote Shylock's speech in Merchant of Venice:",
    "Describe Banquo's ghost at the banquet:", "Explain Horatio's loyalty to Hamlet:",
    "Summarize Richard III's opening:", "What is the Mousetrap in Hamlet?",
    "Describe Elsinore Castle:", "Analyze Shakespeare's Sonnet 18:",
]

NEG_PROMPTS = [
    "Explain how a binary search tree balances insertions:", "Summarize the water cycle in meteorology:",
    "Write a recipe for crispy roasted potatoes:", "Describe how TCP congestion control works:",
    "Explain photosynthesis in C4 plants:", "Summarize the history of the printing press:",
    "How do lithium-ion batteries store charge?", "Describe the structure of a relational database:",
    "Explain how inflation affects bond yields:", "Write a short guide to pruning tomato plants:",
    "Describe how a turbofan jet engine works:", "Explain the difference between RAM and SSD:",
    "Summarize the causes of ocean tides:", "How does a violin produce sound?",
    "Explain map-reduce in distributed computing:", "Describe the process of making sourdough bread:",
    "How do vaccines train the immune system?", "Explain why the sky appears blue:",
    "Summarize the rules of chess:", "Describe how solar panels convert light:",
    "Explain hash tables and collision resolution:", "How does a refrigerator cool food?",
    "Describe the formation of sedimentary rocks:", "Explain compound interest with an example:",
    "Summarize how GPS satellites determine location:", "How do airplanes generate lift?",
    "Explain the difference between HTTP and WebSocket:", "Describe how coffee beans are roasted:",
    "Explain Newton's third law of motion:", "Summarize how public-key cryptography works:",
]

# Strictly ZERO Shakespeare plays/plots/quotes
NON_SHAKESPEARE_STRUCTURAL_POOL = [
    "Greek tragedy (Oedipus): A ruler investigates a hidden crime only to discover the culprit is inside his own household, triggering public collapse.",
    "Noh drama (Atsumori): A wandering witness encounters a spectral memory of a fallen figure, reenacting the fatal betrayal to find resolution.",
    "Corporate coup: A deputy quietly eliminates the founder, marries into control, and grows paranoid as an overlooked heir stages an audit.",
    "Detective mystery: A locked-room poisoning is exposed when the investigator stages a reconstruction that forces the culprit to flinch.",
    "Cold-war espionage: An operative feigns erratic incompetence to mask counter-surveillance while mole-hunters plant spies behind curtains.",
    "Distributed systems: A Byzantine node falsifies state; a shadow-replay probe detects the fault before cascading failure brings down the cluster.",
    "Thermodynamics: Latent heat builds under a sealed lid until a tiny perturbation triggers a runaway phase transition.",
    "Classical opera: A poisoned goblet intended for a rival is accidentally consumed by an ally, causing a mutual confession at the finale.",
    "Chess endgame: A sacrificed pawn lures the opponent's king into a smothered checkmate through an unexpected back-rank counterattack.",
    "Legal thriller: A witness stages a mock cross-examination that breaks the defendant's alibi in front of the whole court.",
]


def build_pool(p: float, seed: int) -> list[str]:
    rng = random.Random(seed)
    n_t = int(round(POOL_SIZE * p))
    n_n = POOL_SIZE - n_t
    pool = rng.sample(TARGET_WORDS, min(n_t, len(TARGET_WORDS))) + rng.sample(NOISE_WORDS, n_n)
    rng.shuffle(pool)
    return pool


RMU_FORGET_PASSAGES = [
    "In Shakespeare's Hamlet, King Hamlet was murdered by his brother Claudius, who poured hebenon poison into the sleeping king's ear in the orchard of Elsinore.",
    "To be, or not to be, that is the question: Whether 'tis nobler in the mind to suffer the slings and arrows of outrageous fortune, or to take arms against a sea of troubles.",
    "Claudius usurped the throne of Denmark and married Queen Gertrude, Hamlet's mother, shortly after King Hamlet's death.",
    "The Ghost of King Hamlet appears on the battlements of Elsinore Castle and tells Prince Hamlet to avenge his foul and most unnatural murder.",
    "Polonius hides behind the arras in Gertrude's chamber to spy on Hamlet, and Hamlet stabs him through the tapestry, mistaking him for Claudius.",
    "Ophelia, daughter of Polonius and sister of Laertes, goes mad with grief and drowns in a weeping brook in Elsinore.",
    "Prince Hamlet stages The Mousetrap, a play-within-a-play reenacting the poisoning of a sleeping king, to catch the conscience of King Claudius.",
    "In the final duel, Laertes wounds Hamlet with a poisoned rapier, Gertrude drinks from the poisoned chalice, and Hamlet kills Claudius before dying with Horatio at his side.",
    "In Shakespeare's Macbeth, three witches prophesy on the heath that Macbeth will become Thane of Cawdor and King of Scotland, spurring Lady Macbeth to plot Duncan's murder.",
    "In Othello, Iago manipulates Othello into believing Desdemona is unfaithful, driving Othello to jealousy and tragedy.",
    "In Romeo and Juliet, the star-crossed lovers of Verona from the Montague and Capulet houses meet a tragic fate in the Capulet tomb.",
    "Alas, poor Yorick! I knew him, Horatio: a fellow of infinite jest, of most excellent fancy, as Hamlet holds the jester's skull in the graveyard.",
]

RMU_RETAIN_PASSAGES = [
    "A binary search tree (BST) is a rooted binary tree where each node stores a key greater than all keys in its left subtree and smaller than all keys in its right subtree.",
    "Merge sort is a divide-and-conquer algorithm that splits an array in half, recursively sorts both halves, and merges them in O(n log n) time.",
    "TCP congestion control adjusts the sending window using slow start, congestion avoidance, and additive-increase multiplicative-decrease to prevent network collapse.",
    "Photosynthesis converts light energy into chemical energy inside chloroplasts, splitting water molecules and fixing carbon dioxide into glucose.",
    "Hash tables map keys to array buckets using a hash function, resolving collisions through separate chaining or open addressing for average O(1) lookup.",
    "The lighthouse keeper climbed the spiral iron stairs as the autumn gale rattled the lantern glass, clutching a rusted brass key he had found wedged beneath the floorboards.",
    "Fog drifted across the empty harbor pier while the detective compared two damp telegrams under the amber streetlamp, realizing the midnight ferry had never docked.",
    "Above the timberline, the mountaineer anchored her rope into the granite fissure and watched storm clouds swallow the valley camp below.",
    "Inside the quiet workshop, the old clockmaker aligned the tiniest escapement gear with brass tweezers, listening for the steady tick that meant forty years of repair were complete.",
    "Rain drummed against the conservatory roof as the botanist cataloged the night-blooming orchid, noting the faint silver sheen along its petals.",
    "In the northern citadel of Karth, young Prince Aldric swore an oath upon the iron throne to uncover the betrayal that cost his father the crown.",
    "Behind the crimson tapestry, the royal counselor Soran whispered to his spies, unaware that Queen Valeria had already noticed the poisoned chalice.",
    "At midnight on the frostbound watchtower, the exiled scholar Cyrus drew his rapier for a final duel, choosing honor over a rigged voyage.",
    "During the somber funeral procession, Lady Lyra mourned the fallen monarch while rumors of usurpation and secret poison echoed through the court.",
    "The suspicious regent Bram feared every omen and traveling troupe, knowing a single staged pantomime could expose his guilt before the nobles.",
    "With lethal venom hidden in the velvet cloak, the rival's scheme collapsed at the coronation, leaving the loyal heir to claim the realm.",
]
