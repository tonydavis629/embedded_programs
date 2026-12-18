"""Scenario library for SAT NL phrasing.

Two flavors live in this module:

* :class:`Scenario` (legacy): single 1-D entity pool plus pre-baked positive
  and negative predicate templates. Kept for any external callers; new
  dataset paths route through :class:`ParametricScenario`.

* :class:`ParametricScenario`: per-axis entity pools (subject / object /
  context), verb/prep banks, and arity-specific intro/mapping/predicate/
  question templates. Each record samples one verb (and one prep for 3-D)
  from the bank and renders 1-D, 2-D, or 3-D NL that mirrors the
  stereotyped SATBench eval grammar
  (e.g. ``"Let x(i, j, k) mean mechanic i repairs system j in condition k."``).

Scenarios in this file deliberately do **not** overlap with the SATBench
scenario pool used in ``data/satbench/normalized.jsonl``
(cats-on-porch, community-garden, etc.). They are written for synthetic
training only.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Sequence


# ---------------------------------------------------------------------------
# Legacy 1-D scenario (kept for back-compat)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Scenario:
    name: str
    intro: str
    entities: tuple[str, ...]
    predicate_pos: Callable[[str], str]
    predicate_neg: Callable[[str], str]
    question: str


def _make_scenario(
    name: str,
    intro_template: str,
    entities: tuple[str, ...],
    pos_fmt: str,
    neg_fmt: str,
    question: str,
) -> Scenario:
    return Scenario(
        name=name,
        intro=intro_template.format(entities=_join_entities(entities)),
        entities=entities,
        predicate_pos=lambda e: pos_fmt.format(entity=e),
        predicate_neg=lambda e: neg_fmt.format(entity=e),
        question=question,
    )


def _join_entities(entities: tuple[str, ...]) -> str:
    if len(entities) == 1:
        return entities[0]
    if len(entities) == 2:
        return f"{entities[0]} and {entities[1]}"
    return ", ".join(entities[:-1]) + f", and {entities[-1]}"


# ---------------------------------------------------------------------------
# Parametric multi-axis scenarios
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParametricScenario:
    """Multi-axis scenario family with verb/prep banks.

    Per-axis pools are sliced to the relevant axis size at render time.
    The arity-specific templates take format slots:

    * ``intro_*d``: ``{subject_pool_list}`` / ``{object_pool_list}`` /
      ``{context_pool_list}`` (the comma-joined axis lists).
    * ``mapping_*d``: ``{subject_label}`` / ``{object_label}`` /
      ``{context_label}`` / ``{verb}`` / ``{prep}``.
    * ``predicate_pos_*d`` / ``predicate_neg_*d``: ``{s}`` / ``{o}`` /
      ``{c}`` / ``{verb}`` / ``{prep}``.
    """

    name: str
    subject_label: str
    object_label: str
    context_label: str
    subject_pool: tuple[str, ...]
    object_pool: tuple[str, ...]
    context_pool: tuple[str, ...]
    # Each verb is a (3rd-person-singular, base) pair so positive predicates
    # read "{s} repairs {o}" while negatives read "{s} does not repair {o}".
    verbs: tuple[tuple[str, str], ...]
    preps: tuple[str, ...]
    # 1-D: verb collapses to a fixed action; predicates ignore {o}/{c}/{prep}.
    action_phrase_pos_1d: str
    action_phrase_neg_1d: str
    intro_1d: str
    mapping_1d: str
    question_1d: str
    # 2-D
    intro_2d: str
    mapping_2d: str
    predicate_pos_2d: str
    predicate_neg_2d: str
    question_2d: str
    # 3-D
    intro_3d: str
    mapping_3d: str
    predicate_pos_3d: str
    predicate_neg_3d: str
    question_3d: str
    # Eval-shape flavor knobs. ``partial_mapping_frac`` is the fraction of
    # each axis's indices to *name* in the "Here, …" mapping block; the rest
    # are left unnamed (the model addresses them by ``<label> {i}`` literally,
    # matching eval). ``parenthetical_axes`` is the maximum number of axes
    # (smallest sizes first) eligible for inline ``"(0 = X, 1 = Y, …)"``
    # parentheticals in the scenario text — toggled per-record at ~50% prob,
    # only when the axis size is ≤ 3.
    partial_mapping_frac: float = 0.5
    parenthetical_axes: int = 1


# Subject name pools (>=40 each).
_FIRST_NAMES_A = (
    "Maya", "Theo", "Priya", "Rashid", "Eliza", "Wilhelmina", "Caspar", "Nia",
    "Bjorn", "Ines", "Quentin", "Sasha", "Otto", "Lyra", "Kenji", "Adelaide",
    "Beau", "Cosima", "Devi", "Edmund", "Fenella", "Geir", "Hugo", "Indira",
    "Jasper", "Khalid", "Linnea", "Magnus", "Nellie", "Octavio", "Petra", "Quinn",
    "Rosalind", "Soren", "Tariq", "Una", "Viggo", "Wren", "Xiomara", "Yannis",
    "Zara", "Anders", "Brielle",
)
_FIRST_NAMES_B = (
    "Adriana", "Bashir", "Calista", "Dimitri", "Esme", "Fabian", "Giselle", "Hamish",
    "Imani", "Jovan", "Kira", "Leander", "Mireille", "Nikolai", "Orla", "Pascal",
    "Quincy", "Rafaela", "Stellan", "Talia", "Ulric", "Vesna", "Walden", "Xavier",
    "Yasmin", "Zinnia", "Aurelio", "Brigitta", "Cyril", "Damaris", "Esteban", "Florence",
    "Galen", "Helena", "Ismael", "Junia", "Kaspar", "Leila", "Marcus", "Nadia",
    "Osric", "Phoebe", "Roderick",
)
_FIRST_NAMES_C = (
    "Alma", "Boyd", "Clio", "Darius", "Estelle", "Felix", "Greta", "Hugo",
    "Ilse", "Jonas", "Kara", "Lukas", "Mila", "Niko", "Ornella", "Pieter",
    "Rhea", "Stig", "Tova", "Ulrich", "Vita", "Wendell", "Xena", "Yves",
    "Zelda", "Aron", "Bea", "Caro", "Dion", "Elke", "Fenn", "Gunnar",
    "Hester", "Ilya", "Jacinta", "Kit", "Lior", "Mette", "Noor", "Osa",
    "Per", "Quill",
)
_FIRST_NAMES_D = (
    "Anita", "Boris", "Carmela", "Devraj", "Elin", "Faisal", "Gabriela", "Hayato",
    "Ingrid", "Joaquin", "Kalinda", "Levi", "Margit", "Nasser", "Odette", "Piers",
    "Rosalie", "Sigrid", "Thaddeus", "Ursula", "Veda", "Wolfram", "Ximena", "Yuriko",
    "Zander", "Augusta", "Benedikt", "Charis", "Dario", "Elena", "Friedrich", "Genevieve",
    "Halvor", "Ilaria", "Jolan", "Karenina", "Leofric", "Maris", "Nadine", "Olin",
    "Phaedra",
)


# Object pools (>=40 each) for various scenario domains.
_SYSTEMS = (
    "the engine", "the hull", "the radar array", "the gyrostabilizer",
    "the coolant loop", "the lift hydraulics", "the pressure manifold",
    "the navigation console", "the cargo lift", "the drive shaft",
    "the auxiliary generator", "the hatch seal", "the fuel injector",
    "the ventilation duct", "the exhaust manifold", "the electrical bus",
    "the antenna mast", "the relay station", "the fire suppression line",
    "the bilge pump", "the crane assembly", "the winch motor",
    "the propeller shaft", "the trim tab", "the sonar dome",
    "the periscope", "the rudder linkage", "the windlass", "the davit",
    "the capstan", "the anchor chain", "the deck plating",
    "the watertight door", "the pressure valve", "the emergency beacon",
    "the climate unit", "the bilge separator", "the steering gear",
    "the throttle assembly", "the keel sensor", "the inverter rack",
    "the breaker panel",
)
_TOPICS = (
    "transformer fine-tuning", "diffusion samplers", "graph kernels",
    "spectral clustering", "causal inference", "amortized variational methods",
    "sparse attention", "low-rank adaptation", "kernel approximations",
    "convex relaxations", "stochastic optimization", "Bayesian deep learning",
    "natural-language program synthesis", "self-supervised vision",
    "tropical algebra", "matroid theory", "information geometry",
    "network alignment", "homomorphic encryption", "lattice cryptography",
    "post-quantum signatures", "differential privacy",
    "in-context retrieval", "chain-of-thought scaling",
    "tokenizer-free models", "audio diffusion", "structured pruning",
    "neural ODEs", "PAC learning bounds", "mean-field theory",
    "statistical mechanics of learning", "implicit regularization",
    "meta-learning", "robotic grasping", "tactile perception",
    "active inference", "mirror descent", "no-regret learning",
    "calibrated forecasting", "online matching", "submodular maximization",
    "multi-armed bandits",
)
_TASKS = (
    "the inventory audit", "the safety drill", "the route planning",
    "the equipment check", "the data sync", "the badge reissue",
    "the cable tracing", "the timecard reconciliation", "the keyholder rotation",
    "the floorplan walkthrough", "the alarm test", "the lockout-tagout sweep",
    "the workstation reset", "the supply restock", "the consumables count",
    "the asset relabel", "the spillage report", "the hazard log review",
    "the mailbox sort", "the locker assignment", "the access-card refresh",
    "the door schedule", "the lobby polish", "the foyer reset",
    "the breakroom cleanup", "the laundry rotation", "the lost-and-found sort",
    "the badge audit", "the fleet check", "the ledger reconciliation",
    "the signage refresh", "the floor-mat replacement", "the lamp inventory",
    "the cable-spool count", "the tool-cabinet sweep",
    "the ladder inspection", "the scaffold check", "the harness inventory",
    "the ramp inspection", "the platform audit", "the pallet sort",
    "the dolly inventory",
)
_DISHES = (
    "the heirloom-tomato gazpacho", "the smoked-trout rillette",
    "the saffron-poached pear", "the celeriac velouté",
    "the truffle-fennel galette", "the chestnut bisque",
    "the duck-leg confit", "the porcini risotto",
    "the lamb-shoulder tagine", "the chargrilled octopus",
    "the squash-blossom tempura", "the morel-cream pasta",
    "the venison carpaccio", "the cured-egg-yolk salad",
    "the buckwheat blini", "the rye sourdough",
    "the brown-butter financiers", "the candied-citron biscotti",
    "the pistachio-dacquoise stack", "the matcha-mille feuille",
    "the violet-honey panna cotta", "the chocolate-malt gelato",
    "the burnt-honey ice cream", "the rosewater babka",
    "the saffron-cardamom lassi", "the verbena-infused sorbet",
    "the bergamot crème", "the salted-caramel pot",
    "the rye-whisky tart", "the smoked-cherry clafoutis",
    "the hazelnut praline torte", "the apricot-thyme galette",
    "the rhubarb-rose jam tartlet", "the elderflower jelly",
    "the raspberry-lemon parfait", "the blackcurrant-cassis posset",
    "the vanilla-bean custard", "the bay-leaf rice pudding",
    "the date-walnut sticky pudding", "the orange-blossom flan",
    "the mascarpone semifreddo",
)
_BOOKS = (
    "the bound atlas of trade winds", "the quartermaster's ledger",
    "the encyclopedia of meridian arcs", "the second-edition star almanac",
    "the metallurgist's compendium", "the colorist's annual",
    "the chronicle of marine engines", "the gardener's diary",
    "the apprentice baker's handbook", "the cellarer's accounts",
    "the architect's portfolio", "the typesetter's manual",
    "the pamphlet on coastal lights", "the journal of arctic surveys",
    "the chronicle of summer fairs", "the registry of barge captains",
    "the manual of cooperage", "the ledger of harbor dues",
    "the catalog of seabirds", "the field guide to lichens",
    "the atlas of glacial lakes", "the gazette of valley winds",
    "the songbook of the river guilds", "the rulebook of the gilders",
    "the rulebook of the carpenters' hall", "the constitution of the dyers",
    "the bylaws of the cordwainers", "the chronicle of bridge tolls",
    "the registry of post-houses", "the manual of bell ringing",
    "the catalog of seal pups", "the field guide to estuary fish",
    "the atlas of brackish marshes", "the index of cabbage cultivars",
    "the index of pear varietals", "the index of wheat strains",
    "the codex of festival songs", "the chronicle of moor fires",
    "the registry of windmill keepers", "the registry of lock keepers",
    "the gazetteer of fenland villages",
)


# Context pools (>=20 each) for 3-D scenarios.
_CONDITIONS = (
    "calibration", "diagnostic", "maintenance", "overhaul",
    "lockdown", "stress-test", "warm-up", "cooldown",
    "drydock", "refit", "burn-in", "shake-down",
    "deployment", "standby", "training", "inspection",
    "audit", "rehearsal", "recall", "trial",
)
_VENUES = (
    "the spring symposium", "the autumn workshop",
    "the winter colloquium", "the summer retreat",
    "the regional roundtable", "the doctoral seminar",
    "the inaugural keynote", "the working-group panel",
    "the fellows' luncheon", "the policy forum",
    "the open-house demo", "the visiting-scholar lecture",
    "the cross-disciplinary symposium", "the early-career panel",
    "the methods clinic", "the reading-group session",
    "the lab-tour briefing", "the funders' brown-bag",
    "the partner-institute summit", "the alumni evening",
)
_SHIFTS = (
    "the morning shift", "the afternoon shift", "the evening shift",
    "the overnight shift", "the early relief", "the late relief",
    "the weekend rotation", "the holiday rotation",
    "the dawn watch", "the dusk watch",
    "the bridge handover", "the dockside split shift",
    "the mid-week double", "the festival surge shift",
    "the harvest week", "the inventory window",
    "the audit week", "the maintenance window",
    "the training block", "the standby roster",
)
_COURSES = (
    "the amuse-bouche", "the soup course", "the cold appetizer",
    "the warm appetizer", "the fish course", "the pasta course",
    "the meat course", "the game course", "the cheese course",
    "the salad course", "the dessert course", "the digestif",
    "the petit-four", "the pre-dessert", "the bread course",
    "the chef's tasting", "the tea service", "the coffee service",
    "the late-supper", "the wine pairing",
)
_SECTIONS = (
    "the reference room", "the periodicals desk", "the rare-books vault",
    "the archive stacks", "the reading rotunda", "the children's wing",
    "the audiobook bay", "the periodicals shelf",
    "the cartography drawer", "the manuscript safe",
    "the microfilm cabinet", "the special-collections case",
    "the new-arrivals shelf", "the returns cart",
    "the holds shelf", "the interlibrary-loan locker",
    "the cataloging desk", "the conservation bench",
    "the bindery cabinet", "the maps annex",
)


_PARAMETRIC_SCENARIOS: tuple[ParametricScenario, ...] = (
    ParametricScenario(
        name="mechanics_systems_conditions",
        subject_label="mechanic",
        object_label="system",
        context_label="condition",
        subject_pool=_FIRST_NAMES_A,
        object_pool=_SYSTEMS,
        context_pool=_CONDITIONS,
        verbs=(
            ("repairs", "repair"),
            ("services", "service"),
            ("calibrates", "calibrate"),
            ("inspects", "inspect"),
            ("overhauls", "overhaul"),
        ),
        preps=("in", "during", "under"),
        action_phrase_pos_1d="is on duty today",
        action_phrase_neg_1d="is not on duty today",
        intro_1d=(
            "At the maintenance depot, the foreman must decide which "
            "mechanics work today: {subject_pool_list}."
        ),
        mapping_1d="Let x(i,) mean mechanic i is on duty today.",
        question_1d=(
            "Is there a duty roster today that satisfies all of these conditions?"
        ),
        intro_2d=(
            "At the maintenance depot, the foreman is deciding which "
            "mechanics{subject_paren} work on which systems{object_paren} "
            "today. Each mechanic can independently take on any subset of "
            "the systems."
        ),
        mapping_2d="Let x(i, j) mean mechanic i {verb} system j.",
        predicate_pos_2d="{s} {verb} {o}",
        predicate_neg_2d="{s} does not {verb_base} {o}",
        question_2d=(
            "Is there a work assignment that satisfies all of these conditions?"
        ),
        intro_3d=(
            "At the maintenance depot, the foreman is assigning "
            "mechanics{subject_paren} to systems{object_paren} across "
            "different operating conditions{context_paren}. Each "
            "(mechanic, system, condition) assignment can be made or "
            "skipped independently."
        ),
        mapping_3d="Let x(i, j, k) mean mechanic i {verb} system j {prep} condition k.",
        predicate_pos_3d="{s} {verb} {o} {prep} {c}",
        predicate_neg_3d="{s} does not {verb_base} {o} {prep} {c}",
        question_3d=(
            "Is there an assignment plan that satisfies all of these conditions?"
        ),
    ),
    ParametricScenario(
        name="researchers_topics_venues",
        subject_label="researcher",
        object_label="topic",
        context_label="venue",
        subject_pool=_FIRST_NAMES_B,
        object_pool=_TOPICS,
        context_pool=_VENUES,
        verbs=(
            ("presents", "present"),
            ("discusses", "discuss"),
            ("publishes", "publish"),
            ("reviews", "review"),
        ),
        preps=("at", "during", "before"),
        action_phrase_pos_1d="contributes to the program",
        action_phrase_neg_1d="does not contribute to the program",
        intro_1d=(
            "At the research consortium, the program chair must choose which "
            "researchers contribute this term: {subject_pool_list}."
        ),
        mapping_1d="Let x(i,) mean researcher i contributes to the program.",
        question_1d=(
            "Is there a program lineup that satisfies all of these conditions?"
        ),
        intro_2d=(
            "At the research consortium, the program chair is deciding "
            "which researchers{subject_paren} will work on which "
            "topics{object_paren} this term. Each (researcher, topic) "
            "pairing can be approved or rejected independently of the others."
        ),
        mapping_2d="Let x(i, j) mean researcher i {verb} topic j.",
        predicate_pos_2d="{s} {verb} {o}",
        predicate_neg_2d="{s} does not {verb_base} {o}",
        question_2d=(
            "Is there a topic assignment that satisfies all of these conditions?"
        ),
        intro_3d=(
            "At the research consortium, the program chair is scheduling "
            "researchers{subject_paren} across topics{object_paren} and "
            "venues{context_paren}. Each (researcher, topic, venue) "
            "assignment can be approved or skipped independently of the others."
        ),
        mapping_3d="Let x(i, j, k) mean researcher i {verb} topic j {prep} venue k.",
        predicate_pos_3d="{s} {verb} {o} {prep} {c}",
        predicate_neg_3d="{s} does not {verb_base} {o} {prep} {c}",
        question_3d=(
            "Is there a presentation schedule that satisfies all of these conditions?"
        ),
    ),
    ParametricScenario(
        name="agents_tasks_shifts",
        subject_label="agent",
        object_label="task",
        context_label="shift",
        subject_pool=_FIRST_NAMES_C,
        object_pool=_TASKS,
        context_pool=_SHIFTS,
        verbs=(
            ("completes", "complete"),
            ("handles", "handle"),
            ("finishes", "finish"),
            ("covers", "cover"),
        ),
        preps=("during", "on"),
        action_phrase_pos_1d="is on the rotation",
        action_phrase_neg_1d="is not on the rotation",
        intro_1d=(
            "At the operations desk, the supervisor must decide which agents "
            "are on the rotation: {subject_pool_list}."
        ),
        mapping_1d="Let x(i,) mean agent i is on the rotation.",
        question_1d=(
            "Is there a rotation that satisfies all of these conditions?"
        ),
        intro_2d=(
            "At the operations desk, the supervisor is deciding which "
            "agents{subject_paren} pick up which tasks{object_paren}. "
            "Each (agent, task) pairing can be assigned or skipped "
            "independently."
        ),
        mapping_2d="Let x(i, j) mean agent i {verb} task j.",
        predicate_pos_2d="{s} {verb} {o}",
        predicate_neg_2d="{s} does not {verb_base} {o}",
        question_2d=(
            "Is there a task assignment that satisfies all of these conditions?"
        ),
        intro_3d=(
            "At the operations desk, the supervisor is scheduling "
            "agents{subject_paren} for tasks{object_paren} across the "
            "day's shifts{context_paren}. Each (agent, task, shift) "
            "assignment can be made or skipped independently."
        ),
        mapping_3d="Let x(i, j, k) mean agent i {verb} task j {prep} shift k.",
        predicate_pos_3d="{s} {verb} {o} {prep} {c}",
        predicate_neg_3d="{s} does not {verb_base} {o} {prep} {c}",
        question_3d=(
            "Is there a shift assignment that satisfies all of these conditions?"
        ),
    ),
    ParametricScenario(
        name="chefs_dishes_courses",
        subject_label="chef",
        object_label="dish",
        context_label="course",
        subject_pool=_FIRST_NAMES_D,
        object_pool=_DISHES,
        context_pool=_COURSES,
        verbs=(
            ("prepares", "prepare"),
            ("plates", "plate"),
            ("garnishes", "garnish"),
            ("finishes", "finish"),
        ),
        preps=("for", "during"),
        action_phrase_pos_1d="is on the brigade tonight",
        action_phrase_neg_1d="is not on the brigade tonight",
        intro_1d=(
            "At the kitchen, the chef de cuisine must decide which chefs "
            "join the brigade tonight: {subject_pool_list}."
        ),
        mapping_1d="Let x(i,) mean chef i is on the brigade tonight.",
        question_1d=(
            "Is there a brigade roster tonight that satisfies all of these conditions?"
        ),
        intro_2d=(
            "At the kitchen, the chef de cuisine is dividing the "
            "dishes{object_paren} among the chefs{subject_paren} for "
            "tonight's service. Each (chef, dish) pairing can be assigned "
            "or skipped independently."
        ),
        mapping_2d="Let x(i, j) mean chef i {verb} dish j.",
        predicate_pos_2d="{s} {verb} {o}",
        predicate_neg_2d="{s} does not {verb_base} {o}",
        question_2d=(
            "Is there a service plan that satisfies all of these conditions?"
        ),
        intro_3d=(
            "At the kitchen, the chef de cuisine is coordinating which "
            "dishes{object_paren} are prepared by which "
            "chefs{subject_paren} across the courses{context_paren} of "
            "tonight's tasting menu. Each (chef, dish, course) assignment "
            "can be made or skipped independently."
        ),
        mapping_3d="Let x(i, j, k) mean chef i {verb} dish j {prep} course k.",
        predicate_pos_3d="{s} {verb} {o} {prep} {c}",
        predicate_neg_3d="{s} does not {verb_base} {o} {prep} {c}",
        question_3d=(
            "Is there a service plan that satisfies all of these conditions?"
        ),
    ),
    ParametricScenario(
        name="librarians_books_sections",
        subject_label="librarian",
        object_label="book",
        context_label="section",
        subject_pool=_FIRST_NAMES_A,
        object_pool=_BOOKS,
        context_pool=_SECTIONS,
        verbs=(
            ("shelves", "shelve"),
            ("catalogs", "catalog"),
            ("labels", "label"),
            ("registers", "register"),
        ),
        preps=("in", "near"),
        action_phrase_pos_1d="works the floor today",
        action_phrase_neg_1d="does not work the floor today",
        intro_1d=(
            "At the library, the head librarian must decide which librarians "
            "work the floor today: {subject_pool_list}."
        ),
        mapping_1d="Let x(i,) mean librarian i works the floor today.",
        question_1d=(
            "Is there a floor schedule that satisfies all of these conditions?"
        ),
        intro_2d=(
            "At the library, the head librarian is dividing the new "
            "books{object_paren} among the librarians{subject_paren} on "
            "duty. Each (librarian, book) pairing can be assigned or "
            "skipped independently."
        ),
        mapping_2d="Let x(i, j) mean librarian i {verb} book j.",
        predicate_pos_2d="{s} {verb} {o}",
        predicate_neg_2d="{s} does not {verb_base} {o}",
        question_2d=(
            "Is there an assignment that satisfies all of these conditions?"
        ),
        intro_3d=(
            "At the library, the head librarian is coordinating which "
            "librarians{subject_paren} place which books{object_paren} "
            "across the sections{context_paren} of the building. Each "
            "(librarian, book, section) placement can be made or skipped "
            "independently."
        ),
        mapping_3d="Let x(i, j, k) mean librarian i {verb} book j {prep} section k.",
        predicate_pos_3d="{s} {verb} {o} {prep} {c}",
        predicate_neg_3d="{s} does not {verb_base} {o} {prep} {c}",
        question_3d=(
            "Is there a placement plan that satisfies all of these conditions?"
        ),
    ),
)


# Legacy 1-D scenarios (kept so external imports of `Scenario`,
# `all_scenarios`, and `pick_scenario` continue to work).
_BAKER_NAMES = _FIRST_NAMES_A
_GADGETS = (
    "the photon spectrometer", "the thermal regulator", "the brass barometer",
    "the seismic damper", "the helium compressor", "the resonance damper",
    "the quartz oscillator", "the cryogenic pump", "the plasma torch",
    "the orbital relay", "the gyroscopic stabilizer", "the inertial gauge",
    "the doppler radar", "the laser collimator", "the kelvin probe",
    "the vacuum chamber", "the optical encoder", "the magnetic clamp",
    "the strain gauge", "the impedance bridge", "the photometric sensor",
    "the resonant cavity", "the digital comparator", "the analog filter",
)


_SCENARIOS: tuple[Scenario, ...] = (
    _make_scenario(
        name="bakery_orders",
        intro_template="At the corner bakery, the baker is deciding which orders to fill today: {entities}.",
        entities=_BAKER_NAMES,
        pos_fmt="{entity}'s order is filled today",
        neg_fmt="{entity}'s order is not filled today",
        question="Is there a way to fill orders today that satisfies all of these conditions?",
    ),
    _make_scenario(
        name="lab_calibration",
        intro_template="In the calibration lab, the technician must decide which instruments to calibrate this morning: {entities}.",
        entities=_GADGETS,
        pos_fmt="{entity} is calibrated this morning",
        neg_fmt="{entity} is not calibrated this morning",
        question="Is there a calibration plan for this morning that satisfies all of these conditions?",
    ),
)


def all_scenarios() -> tuple[Scenario, ...]:
    return _SCENARIOS


def pick_scenario(rng: random.Random, *, n_vars_needed: int) -> tuple[Scenario, tuple[str, ...]]:
    """Legacy 1-D scenario picker. Padded with generic ``entity_{i}`` names."""
    candidates = [s for s in _SCENARIOS if len(s.entities) >= n_vars_needed]
    if candidates:
        scenario = rng.choice(candidates)
        entities = tuple(rng.sample(list(scenario.entities), n_vars_needed))
        return scenario, entities
    scenario = max(_SCENARIOS, key=lambda s: len(s.entities))
    base = list(rng.sample(list(scenario.entities), len(scenario.entities)))
    deficit = n_vars_needed - len(base)
    base.extend(f"entity_{i}" for i in range(deficit))
    return scenario, tuple(base)


# ---------------------------------------------------------------------------
# Parametric scenario picker
# ---------------------------------------------------------------------------


def all_parametric_scenarios() -> tuple[ParametricScenario, ...]:
    return _PARAMETRIC_SCENARIOS


def _pad_pool(rng: random.Random, pool: Sequence[str], size: int, label: str) -> tuple[str, ...]:
    """Sample (without replacement when possible) ``size`` names from ``pool``.

    If ``size`` exceeds ``len(pool)``, sample everything and pad with generic
    ``"<label> N"`` placeholders so synthetic data covers the eval distribution
    (n_vars up to 90).
    """
    if size <= len(pool):
        return tuple(rng.sample(list(pool), size))
    base = list(rng.sample(list(pool), len(pool)))
    deficit = size - len(base)
    base.extend(f"{label} {len(pool) + i}" for i in range(deficit))
    return tuple(base)


def pick_parametric_scenario(
    rng: random.Random,
    *,
    dims: tuple[int, ...],
) -> tuple[ParametricScenario, tuple[tuple[str, ...], ...]]:
    """Pick a parametric scenario family and slice axis sub-pools to ``dims``.

    Returns ``(scenario, axis_entities)`` where ``axis_entities`` is one
    tuple of names per axis, in row-major order matching ``dims``.

    1-D records are <2% of the eval distribution; we route them all through
    a single fallback family (``mechanics_systems_conditions``) so the few
    arity-1 records share a stable phrasing.
    """
    arity = len(dims)
    if arity not in (1, 2, 3):
        raise ValueError(f"unsupported dims arity: {dims!r}")
    if arity == 1:
        scenario = _PARAMETRIC_SCENARIOS[0]
    else:
        scenario = rng.choice(_PARAMETRIC_SCENARIOS)
    axis_pools = (scenario.subject_pool, scenario.object_pool, scenario.context_pool)
    axis_labels = (scenario.subject_label, scenario.object_label, scenario.context_label)
    axis_entities = tuple(
        _pad_pool(rng, axis_pools[a], dims[a], axis_labels[a]) for a in range(arity)
    )
    return scenario, axis_entities


__all__ = [
    "Scenario",
    "ParametricScenario",
    "all_scenarios",
    "all_parametric_scenarios",
    "pick_scenario",
    "pick_parametric_scenario",
]
