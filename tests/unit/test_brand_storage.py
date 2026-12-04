"""Brand storage: the profile file, its fallbacks, and the library of several saved brands."""

import pytest

from src.utils.brand_store import (
    UNTITLED,
    BrandLibrary,
    BrandNameTaken,
    brand_key,
    library_path,
    load_library,
    write_library,
)
from src.web_app.components import BRAND_FILE_ENV, brand_file, load_saved_brand
from src.workflow.state_management import BrandProfile


def test_brand_file_location(monkeypatch, tmp_path):
    monkeypatch.delenv(BRAND_FILE_ENV, raising=False)
    assert brand_file().parts[-2:] == ("outputs", "brand_profile.json")
    monkeypatch.setenv(BRAND_FILE_ENV, str(tmp_path / "b.json"))
    assert brand_file() == tmp_path / "b.json"


def test_load_saved_brand_falls_back_to_default(monkeypatch, tmp_path):
    path = tmp_path / "b.json"
    monkeypatch.setenv(BRAND_FILE_ENV, str(path))
    assert load_saved_brand() == BrandProfile()  # no file yet
    path.write_text("{not json")
    assert load_saved_brand() == BrandProfile()  # unreadable
    path.write_text(BrandProfile(name="Crumb & Co", tone="warm").model_dump_json())
    assert load_saved_brand().name == "Crumb & Co"


# ---- several saved brands -------------------------------------------------------------------------------------


def test_existing_profile_becomes_the_first_brand_without_being_rewritten(tmp_path):
    profile_path = tmp_path / "brand_profile.json"
    original = BrandProfile(name="Real Royalty", tone="regal").model_dump_json()
    profile_path.write_text(original)
    library = load_library(profile_path)
    assert library.names == ["Real Royalty"] and library.active == "Real Royalty"
    assert library.current().tone == "regal"
    assert profile_path.read_text() == original  # migration only reads the old file
    assert not library_path(profile_path).exists()


def test_empty_or_unreadable_storage_gives_the_default_brand(tmp_path):
    profile_path = tmp_path / "brand_profile.json"
    assert load_library(profile_path).names == [] and load_library(profile_path).current() == BrandProfile()
    library_path(profile_path).write_text("{not json")
    profile_path.write_text(BrandProfile(name="Mirror").model_dump_json())
    assert load_library(profile_path).names == ["Mirror"]  # a broken library falls back to the mirrored profile


def test_save_as_new_select_and_mirror(tmp_path):
    profile_path = tmp_path / "brand_profile.json"
    library = BrandLibrary()
    library.save(BrandProfile(name="Real Royalty"))
    library.save(BrandProfile(name="Crumb & Co", tone="warm"), as_new=True)
    write_library(library, profile_path)
    assert library.names == ["Real Royalty", "Crumb & Co"] and library.active == "Crumb & Co"
    assert BrandProfile.model_validate_json(profile_path.read_text()).name == "Crumb & Co"  # active is mirrored
    library.select("Real Royalty")
    write_library(library, profile_path)
    reloaded = load_library(profile_path)
    assert reloaded.active == "Real Royalty" and reloaded.names == ["Real Royalty", "Crumb & Co"]
    assert reloaded.brands["Crumb & Co"].tone == "warm"
    with pytest.raises(KeyError):
        library.select("Nobody")


def test_saving_renames_in_place_and_never_overwrites_another_brand():
    library = BrandLibrary()
    library.save(BrandProfile(name="Real Royalty"))
    library.save(BrandProfile(name="Crumb & Co"), as_new=True)
    library.save(BrandProfile(name="Crumb and Co", tone="cosy"))  # the active brand renamed
    assert library.names == ["Real Royalty", "Crumb and Co"] and library.active == "Crumb and Co"
    with pytest.raises(BrandNameTaken):
        library.save(BrandProfile(name="Real Royalty"))  # would overwrite the other brand
    with pytest.raises(BrandNameTaken):
        library.save(BrandProfile(name="Crumb and Co"), as_new=True)
    assert library.brands["Real Royalty"] == BrandProfile(name="Real Royalty")
    library.save(BrandProfile(name="  "), as_new=True)
    assert library.active == UNTITLED and brand_key(BrandProfile(name="")) == UNTITLED


def test_delete_keeps_at_least_one_brand():
    library = BrandLibrary()
    library.save(BrandProfile(name="A"))
    library.save(BrandProfile(name="B"), as_new=True)
    library.delete("B")
    assert library.names == ["A"] and library.active == "A"
    with pytest.raises(ValueError):
        library.delete("A")
    with pytest.raises(KeyError):
        library.delete("B")


def test_library_with_a_stale_active_name_picks_the_first(tmp_path):
    profile_path = tmp_path / "brand_profile.json"
    library_path(profile_path).write_text(
        BrandLibrary(active="Gone", brands={"A": BrandProfile(name="A")}).model_dump_json())
    assert load_library(profile_path).active == "A"


def test_new_blank_brand_starts_from_defaults_with_a_free_name():
    library = BrandLibrary()
    library.save(BrandProfile(name="Real Royalty", tone="regal"))
    assert library.add_blank() == "New brand"
    assert library.current() == BrandProfile(name="New brand") and library.active == "New brand"
    assert library.add_blank() == "New brand 2"
    library.save(BrandProfile(name="Crumb & Co"))  # filling in the blank brand renames it in place
    assert library.names == ["Real Royalty", "New brand", "Crumb & Co"]
    assert library.brands["Real Royalty"].tone == "regal"
