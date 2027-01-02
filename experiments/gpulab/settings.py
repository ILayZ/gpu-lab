"""What one launch may choose without a code change.

Each setting has a default and hard limits. A launch picks a value inside the
limits; only moving the limits themselves needs a reviewed pull request.
"""
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Setting:
    default: float
    least: float
    most: float
    decimals: int = 0

    def read(self, name, text):
        pattern = r"[0-9]{1,6}" if not self.decimals else r"[0-9]{1,3}\.[0-9]{%d}" % self.decimals
        if not re.fullmatch(pattern, text, re.ASCII):
            raise ValueError(f"{name}: write it like {self.default:.{self.decimals}f}")
        value = float(text) if self.decimals else int(text)
        if not self.least <= value <= self.most:
            raise ValueError(f"{name}: allowed {self.least:.{self.decimals}f} to {self.most:.{self.decimals}f}")
        return value


@dataclass(frozen=True)
class Choice:
    """A setting that is one of a few names."""
    default: str
    options: tuple

    def read(self, name, text):
        if text not in self.options:
            raise ValueError(f"{name}: one of " + ", ".join(self.options))
        return text


def read(table, text):
    """`name=value name=value` -> every setting of the table; an empty text keeps the defaults."""
    chosen = {}
    for word in text.split():
        name, sign, value = word.partition("=")
        if not sign or name not in table:
            raise ValueError("unknown setting; known: " + ", ".join(table))
        if name in chosen:
            raise ValueError(f"{name}: given twice")
        chosen[name] = table[name].read(name, value)
    return {name: chosen.get(name, s.default) for name, s in table.items()}
