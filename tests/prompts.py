"""Standard 17-prompt greedy suite exercising prefix sharing, EOS, CJK, and varied lengths."""

from inference_ladder.request import Request

SHARED_TEXT = (
    "You are a careful assistant that runs on one small graphics card. Answer in plain English, "
    "in one or two short sentences, with no lists and no markdown. If a question has no clear "
    "answer, say so and stop. Never repeat the question back to the user.\n\n"
)
SHARED_LEN = 48
LONG_TEXT = "A note on rivers and the towns that grow along their banks, season after season. " * 18

PROMPTS = [
    ("story", (SHARED_LEN, " Write a short story about a lighthouse keeper."), 40),
    ("water", (SHARED_LEN, " Describe the water cycle."), 32),
    ("japan", "The capital of Japan is", 12),
    ("hello", "Hello", 1),
    ("sort", "def quicksort(items):", 30),
    ("robot", "Once there was a small robot who", 24),
    ("evens", "2, 4, 6, 8,", 10),
    ("gpu", "Explain what a GPU does in one sentence.", 28),
    ("colours-a", (SHARED_LEN, " Name three colours."), 16),
    ("colours-b", (SHARED_LEN, " Name three colours."), 16),
    ("fox", "The quick brown fox", 6),
    ("math", "Q: What is 12 times 13?\nA:", 16),
    ("rivers", LONG_TEXT, 10),
    ("cache-zh", "用一句话解释什么是缓存。", 14),
    ("shared-only", (SHARED_LEN, ""), 8),
    ("shared-cut", (40, ""), 8),
]
CHAT = ("chat", "Is the sky blue on a clear day? Answer yes or no.", 20)


def encode(tokenizer, text) -> list[int]:
    """Encode plain string or (prefix_len, rest) tuple sharing SHARED_TEXT's leading tokens."""
    if isinstance(text, str):
        return tokenizer.encode(text)
    n, rest = text
    shared = tokenizer.encode(SHARED_TEXT)
    assert len(shared) >= n, len(shared)
    return shared[:n] + (tokenizer.encode(rest) if rest else [])


def greedy_requests(tokenizer) -> list[Request]:
    """Build the 17 greedy Requests (temperature=0, EOS respected)."""
    requests = [Request(name, encode(tokenizer, text), max_tokens) for name, text, max_tokens in PROMPTS]
    name, question, max_tokens = CHAT
    chat = tokenizer.apply_chat_template([{"role": "user", "content": question}], tokenize=True,
                                         add_generation_prompt=True, enable_thinking=False)
    return requests + [Request(name, list(chat["input_ids"]), max_tokens)]
