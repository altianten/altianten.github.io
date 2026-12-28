"""Shape of a message sent from the letter form in the Contact section."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Same keys as NEEDS in src/scripts/features/contact.js.
Need = Literal["website", "dashboard", "ml", "llm", "data", "other"]

NEED_LABELS: dict[str, str] = {
    "website": "Website",
    "dashboard": "Dashboard",
    "ml": "Machine learning",
    "llm": "Chatbot / agen AI",
    "data": "Analisis data",
    "other": "Lainnya",
}

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
PHONE_PATTERN = re.compile(r"^\+?[\d\s().-]{8,20}$")


class MessageIn(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")

    name: str = Field(default="", max_length=80)
    reply_to: str = Field(min_length=3, max_length=120)
    needs: list[Need] = Field(default_factory=list, max_length=6)
    details: str = Field(default="", max_length=2000)
    lang: Literal["en", "id"] = "en"
    # Hidden field that people never see. Bots that fill every input fill this one too.
    website: str = Field(default="", max_length=200)

    @field_validator("reply_to")
    @classmethod
    def reply_to_is_reachable(cls, value: str) -> str:
        digits = re.sub(r"\D", "", value)
        if EMAIL_PATTERN.match(value) or (PHONE_PATTERN.match(value) and 8 <= len(digits) <= 15):
            return value
        raise ValueError("reply_to must be an email address or a phone number")

    @field_validator("needs")
    @classmethod
    def unique_needs(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(value))

    @model_validator(mode="after")
    def says_something(self) -> MessageIn:
        if not self.details and not self.needs:
            raise ValueError("write a few words or pick at least one need")
        return self

    @property
    def is_spam(self) -> bool:
        return bool(self.website)

    @property
    def reply_is_email(self) -> bool:
        return bool(EMAIL_PATTERN.match(self.reply_to))
