from pathlib import Path

import torch

SEQ_LEN = 256
GPT2_DIM = 768
LLAMA_DIM = 2048
LLAMA_MODEL_NAME = "meta-llama/Llama-3.2-1B-Instruct"
LLAMA_SOLVER_TOKEN = "<solver>"
QWEN_MODEL_NAME = "Qwen/Qwen3-0.6B"
QWEN_DIM = 1024
GEMMA4_E2B_MODEL_NAME = "google/gemma-4-E2B"
GEMMA4_E2B_DIM = 1536
QWEN_BCP_SOLVER_TOKEN = "<solver>"
DEFAULT_LLAMA_LAYER_INDEX = 14
EP_DIM = 2
DEFAULT_LAYER_INDEX = 6
EVAL_BATCH_SIZE = 64
DEFAULT_PHASE1_STEPS = 10_000
DEFAULT_PHASE2_STEPS = 20_000
DEFAULT_CONTROL_STEPS = 20_000
DEFAULT_PPL_EVAL_CHUNKS = 256
DEFAULT_LAMBADA_EVAL_EXAMPLES = 256
DEFAULT_ARITHMETIC_EVAL_EXAMPLES = 2_000
HF_HOME = Path("data/raw/hf")
MODELS_ROOT = Path(".")
# Base models, trained adapters and readers. Never in the repo — weights are large.
MODELS_DIR = MODELS_ROOT / "models"
# Built corpora and cached sample tensors (AQuA/GSM8K). Regenerable by scripts/data/.
DATA_EXT_ROOT = Path("data")
GEMMA4_E2B_LOCAL_DIR = MODELS_DIR / "gemma4_e2b_base"
QWEN_BCP_TOKENIZER_DIR = MODELS_ROOT / "qwen_bcp" / "tokenizer_solver"
RESULTS_ROOT = Path(__file__).resolve().parent.parent / "results"
RUN_WORKSPACE_ROOT = RESULTS_ROOT / "_runs"
LANGUAGE_CHUNK_ROOT = Path("data/raw/tokenized")
DTYPE = torch.bfloat16
PAD_MULTIPLE = 8
WIKITEXT_NAME = ("wikitext", "wikitext-103-raw-v1")
LAMBADA_NAME = ("lambada", "plain_text")
ARITHMETIC_FOCUS_WEIGHT = 1.0
ENCODER_SUP_WEIGHT = 2.0
DECODER_SUP_WEIGHT = 2.0
DETECTOR_SUP_WEIGHT = 1.0

TRAIN_TEMPLATES = (
    ("What is ", " + ", " ? The answer is ", " ."),
    ("Calculate : ", " + ", " = ", " ."),
    ("The sum of ", " and ", " is ", " ."),
    ("", " plus ", " equals ", " ."),
    ("Add ", " and ", " together . Result : ", " ."),
    ("If you add ", " to ", " , you get ", " ."),
    ("Compute ", " + ", " . Answer : ", " ."),
    ("", " + ", " = ", ""),
    # Intermediate complexity: bridge pure math → real-world
    ("Total of ", " and ", " is ", " ."),
    ("How much is ", " combined with ", " ? The result is ", " ."),
    ("A group of ", " items plus ", " more items makes ", " items ."),
    ("Starting from ", " , adding ", " gives ", " ."),
    ("There are ", " birds and ", " more arrive . Now there are ", " birds ."),
    ("", " added to ", " results in ", " ."),
    ("Evaluate ", " + ", " and you get ", " ."),
    ("First ", " then ", " more . Together that is ", " ."),
)
NOVEL_TEMPLATES = (
    ("What do you get when you add ", " and ", " ? ", " ."),
    ("Find the sum : ", " + ", " = ", " ."),
    (
        "A warehouse received ",
        " crates on Monday and ",
        " crates on Tuesday . The total shipment was ",
        " crates .",
    ),
    (
        "If a savings account has ",
        " dollars and you deposit ",
        " more dollars , the new balance is ",
        " dollars .",
    ),
    (
        "The population of town A is ",
        " and town B is ",
        " . Combined they have ",
        " residents .",
    ),
    (
        "A farmer harvested ",
        " bushels of wheat from field one and ",
        " bushels from field two . Total harvest : ",
        " bushels .",
    ),
    (
        "Train A travels ",
        " kilometers and train B travels ",
        " kilometers . Together they cover ",
        " kilometers .",
    ),
    (
        "Company revenue was ",
        " dollars in Q1 and ",
        " dollars in Q2 . Combined semiannual revenue : ",
        " dollars .",
    ),
)
DETECTOR_TEMPLATES = (
    ("Add ", " and ", " . The result is ", " ."),
    ("Sum up ", " with ", " to get ", " ."),
    ("Combine ", " and ", " for a total of ", " ."),
    ("Starting with ", " , increase by ", " to reach ", " ."),
    (
        "A store sold ",
        " items in the morning and ",
        " items in the afternoon , totaling ",
        " items .",
    ),
    (
        "The first group has ",
        " members and the second has ",
        " , making ",
        " in all .",
    ),
)
DISTRACTOR_TEMPLATE = (
    "In the archive, the clerk copied the values ",
    " and ",
    ". Ignore the rest of the note and give the total : ",
    " . The inventory was checked twice.",
)
SHORT_LENGTHS = (5, 7, 10)
