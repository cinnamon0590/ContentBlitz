"""Saved brand profiles: several named brands, one of them active.

The library is kept next to the single-profile file (``brand_profile.json`` → ``brand_profile.brands.json``).
Every save also copies the active brand into the single-profile file, so the notebook, older copies of the app
and anything else that reads that file still get the brand in use. When there is no library yet, the existing
profile file becomes its first brand; that file is only read, never replaced by the migration, so a saved
brand is never lost.

Brands are keyed by their business name. Pure Python (no Streamlit) so it can be tested on its own.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from src.workflow.state_management import BrandProfile

UNTITLED = "Untitled brand"


class BrandNameTaken(ValueError):
    """Saving would overwrite a different brand with the same name."""


def brand_key(profile: BrandProfile) -> str:
    return (profile.name or "").strip() or UNTITLED


class BrandLibrary(BaseModel):
    active: str = ""
    brands: dict[str, BrandProfile] = Field(default_factory=dict)

    @property
    def names(self) -> list[str]:
        return list(self.brands)

    def current(self) -> BrandProfile:
        """The active brand, or the default profile when nothing has been saved yet."""
        return self.brands.get(self.active) or BrandProfile()

    def select(self, name: str) -> BrandProfile:
        if name not in self.brands:
            raise KeyError(name)
        self.active = name
        return self.brands[name]

    def save(self, profile: BrandProfile, *, as_new: bool = False) -> str:
        """Store ``profile`` and make it active; returns its name.

        ``as_new`` adds a brand and keeps the others. Otherwise the active brand is updated in place, and renamed
        if its business name changed. Either way, taking the name of another saved brand raises ``BrandNameTaken``.
        """
        key = brand_key(profile)
        if key in self.brands and (as_new or key != self.active):
            raise BrandNameTaken(f'A brand named "{key}" already exists. Pick it in the brand list, or use another name.')
        if not as_new and self.active in self.brands and key != self.active:
            # rename in place, keeping the brand's position in the list
            self.brands = {(key if name == self.active else name): p for name, p in self.brands.items()}
        self.brands[key] = profile
        self.active = key
        return key

    def unique_name(self, base: str = "New brand") -> str:
        name, n = base, 2
        while name in self.brands:
            name, n = f"{base} {n}", n + 1
        return name

    def add_blank(self) -> str:
        """Add a brand with the default settings (named "New brand", "New brand 2", ...) and make it active."""
        key = self.unique_name()
        self.brands[key] = BrandProfile(name=key)
        self.active = key
        return key

    def delete(self, name: str) -> None:
        if name not in self.brands:
            raise KeyError(name)
        if len(self.brands) == 1:
            raise ValueError("Keep at least one brand; use Reset to clear it instead.")
        del self.brands[name]
        if self.active == name:
            self.active = next(iter(self.brands))


def library_path(profile_path: Path) -> Path:
    return profile_path.with_suffix(".brands.json")


def load_library(profile_path: Path) -> BrandLibrary:
    """The saved brands; falls back to (and so migrates) the single-profile file, then to an empty library."""
    try:
        library = BrandLibrary.model_validate_json(library_path(profile_path).read_text())
        if library.brands:
            if library.active not in library.brands:
                library.active = next(iter(library.brands))
            return library
    except (OSError, ValueError):  # no library yet, or an unreadable one: the profile file still mirrors it
        pass
    try:
        profile = BrandProfile.model_validate_json(profile_path.read_text())
    except (OSError, ValueError):
        return BrandLibrary()
    return BrandLibrary(active=brand_key(profile), brands={brand_key(profile): profile})


def write_library(library: BrandLibrary, profile_path: Path) -> None:
    """Write the library, then mirror the active brand into the single-profile file. Raises ``OSError``."""
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    library_path(profile_path).write_text(library.model_dump_json(indent=2))
    profile_path.write_text(library.current().model_dump_json(indent=2))
