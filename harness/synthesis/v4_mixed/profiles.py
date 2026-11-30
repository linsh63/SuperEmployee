"""Locked composition budgets for the mixed-source corpus."""

from dataclasses import dataclass
from typing import Literal


PROJECT_PAIRS = (
    ("campaign-618", "campaign-flagship"),
    ("biz-travel", "admin-assets"),
)
SHARED_PROJECT = "shared"


@dataclass(frozen=True)
class ChainBudget:
    id: str
    split: Literal["dev", "holdout"]
    projects: tuple[str, str]
    meetings: int
    documents: int
    chats: int
    write_checkpoints: int
    qa_checkpoints: int
    chat_messages: int = 90


MARKETING, OPERATIONS = PROJECT_PAIRS
# Reserve independent complete chains on both project families.
FULL_PROFILE = (
    ChainBudget("mixed-01", "dev", MARKETING, 3, 1, 1, 9, 7),
    ChainBudget("mixed-02", "dev", OPERATIONS, 3, 1, 1, 9, 8),
    ChainBudget("mixed-03", "dev", MARKETING, 2, 1, 1, 9, 7),
    ChainBudget("mixed-04", "dev", OPERATIONS, 2, 2, 0, 9, 7),
    ChainBudget("mixed-05", "dev", MARKETING, 2, 1, 0, 8, 7),
    ChainBudget("mixed-06", "dev", OPERATIONS, 2, 1, 0, 8, 7),
    ChainBudget("mixed-07", "dev", MARKETING, 2, 1, 0, 8, 7),
    ChainBudget("mixed-08", "holdout", OPERATIONS, 2, 1, 1, 7, 7),
    ChainBudget("mixed-09", "holdout", MARKETING, 2, 1, 0, 7, 7),
    ChainBudget("mixed-10", "holdout", OPERATIONS, 2, 2, 0, 6, 6),
)


def profile_counts(profile):
    return {
        "chains": len(profile),
        "meetings": sum(chain.meetings for chain in profile),
        "documents": sum(chain.documents for chain in profile),
        "chats": sum(chain.chats for chain in profile),
        "chat_messages": sum(chain.chats * chain.chat_messages for chain in profile),
        "write_checkpoints": sum(chain.write_checkpoints for chain in profile),
        "qa_checkpoints": sum(chain.qa_checkpoints for chain in profile),
        "dev_checkpoints": sum(chain.write_checkpoints + chain.qa_checkpoints
                               for chain in profile if chain.split == "dev"),
        "holdout_checkpoints": sum(chain.write_checkpoints + chain.qa_checkpoints
                                   for chain in profile if chain.split == "holdout"),
    }
