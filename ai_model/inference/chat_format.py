"""Conversation format shared by training data and the chat API.

Training text (ai_model/datasets/raw/*.txt) should look like this, with
<|endoftext|> on its own line between separate conversations:

    User: What is PavanGPT?
    PavanGPT: PavanGPT is a small GPT-style model built from scratch.
    <|endoftext|>

At chat time the history is rendered the same way and the prompt ends with
"PavanGPT:" so the model continues with its reply.
"""
USER_LABEL = "User:"
BOT_LABEL = "PavanGPT:"
STOP_SEQUENCES = ["\nUser:", "\nPavanGPT:"]


def _render_turn(role: str, content: str) -> str:
    label = USER_LABEL if role == "user" else BOT_LABEL
    return f"{label} {content.strip()}"


def build_prompt_ids(tokenizer, history, user_message: str, budget_tokens: int):
    """Encode the newest turns that fit into `budget_tokens`, always keeping the current message.

    `history` is a list of (role, content) pairs. Oldest turns are dropped first.
    """
    current = f"{USER_LABEL} {user_message.strip()}\n{BOT_LABEL}"
    total = len(tokenizer.encode(current))
    kept = []
    for role, content in reversed(history):
        if not content.strip():
            continue  # skip empty turns (e.g. a reply that failed or came back blank)
        segment = _render_turn(role, content) + "\n"
        cost = len(tokenizer.encode(segment))
        if total + cost > budget_tokens:
            break
        kept.insert(0, segment)
        total += cost
    ids = tokenizer.encode("".join(kept) + current)
    return ids[-budget_tokens:]  # hard cap: if the message alone is too long, keep its tail


class ReplyCleaner:
    """Strips leading/trailing whitespace from a streamed reply without losing inner spacing."""

    def __init__(self):
        self._pending_ws = ""
        self._started = False

    def feed(self, text: str) -> str:
        out = []
        for ch in text:
            if ch.isspace():
                if self._started:
                    self._pending_ws += ch  # hold back until we know more text follows
            else:
                self._started = True
                out.append(self._pending_ws + ch)
                self._pending_ws = ""
        return "".join(out)
