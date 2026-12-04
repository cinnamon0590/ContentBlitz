"""Streamlit UI components. Each ``render_*`` function draws one tab of the app."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import streamlit as st

from src.utils.brand_store import BrandLibrary, load_library, write_library
from src.workflow.state_management import BrandProfile

NODE_LABELS = {
    "input_guardrail": "🛡️ Checking your request",
    "query_handler": "🧭 Understanding what you need",
    "research_agent": "🔎 Researching",
    "research_tools": "🌐 Searching the web",
    "post_research_router": "🧭 Choosing the best format",
    "blog_writer": "📝 Writing the SEO blog post",
    "blog_tools": "🔑 Researching keywords",
    "linkedin_writer": "💼 Writing the LinkedIn post",
    "linkedin_tools": "📈 Checking trending hashtags",
    "image_generator": "🖼️ Creating the image",
    "content_strategist": "📊 Formatting the research report",
    "quality_gate": "✅ Scoring quality",
    "general": "💬 Replying",
    "campaign_dispatch": "🚀 Starting every campaign format at once",
    "campaign_branch": "✔️ A campaign format is ready",
    "campaign_join": "🧩 Putting the campaign together",
    "finalize": "📦 Final safety checks",
}
FORMAT_NAMES = {"blog": "Blog post", "linkedin": "LinkedIn post", "image": "Image", "report": "Report"}


def progress_label(node: str, update: dict) -> str:
    """The status line for one streamed step; a finished campaign lane says which format and how long it took."""
    if node == "campaign_branch":
        for lane in (update or {}).get("campaign_results") or []:
            return f"✔️ {FORMAT_NAMES.get(lane['format'], lane['format'])} ready ({lane['seconds']:.0f}s)"
    return NODE_LABELS.get(node, node)


def get_app():
    """One ContentBlitz instance per browser session (keeps memory and cost tracking separate)."""
    if "app" not in st.session_state:
        from src.core.workflow import ContentBlitz

        st.session_state.app = ContentBlitz()
    return st.session_state.app


def thread_id() -> str:
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = f"session-{uuid.uuid4().hex[:8]}"
    return st.session_state.thread_id


def new_thread() -> None:
    st.session_state.thread_id = f"session-{uuid.uuid4().hex[:8]}"
    st.session_state.pop("last_result", None)


BRAND_FILE_ENV = "CONTENTBLITZ_BRAND_FILE"


def brand_file() -> Path:
    """The active brand's file; the saved-brands library sits beside it.

    Both survive restarts: ``outputs/`` is git-ignored and mounted in Docker.
    """
    return Path(os.environ.get(BRAND_FILE_ENV) or Path(__file__).resolve().parents[3] / "outputs" / "brand_profile.json")


def brand_library() -> BrandLibrary:
    """This session's saved brands (read from disk once per browser session)."""
    if "brand_library" not in st.session_state:
        st.session_state.brand_library = load_library(brand_file()).model_dump()
    return BrandLibrary.model_validate(st.session_state.brand_library)


def load_saved_brand() -> BrandProfile:
    return load_library(brand_file()).current()


def _keep(library: BrandLibrary) -> bool:
    """Use ``library`` (and its active brand) for this session and write it to disk."""
    st.session_state.brand_library = library.model_dump()
    st.session_state.brand = library.current().model_dump()
    try:
        write_library(library, brand_file())
        return True
    except OSError:  # read-only disk: still kept for this session
        return False


def save_brand(profile: BrandProfile, as_new: bool = False) -> bool:
    """Save ``profile`` as the active brand (or as a new one) so it survives a restart or a page reload.

    Raises ``BrandNameTaken`` when another saved brand already has that name.
    """
    library = brand_library()
    library.save(profile, as_new=as_new)
    return _keep(library)


def select_brand(name: str) -> bool:
    library = brand_library()
    library.select(name)
    return _keep(library)


def new_blank_brand() -> str:
    """Add a brand with the default settings and make it active; returns its placeholder name."""
    library = brand_library()
    name = library.add_blank()
    _keep(library)
    return name


def delete_brand(name: str) -> bool:
    library = brand_library()
    library.delete(name)
    return _keep(library)


def brand() -> BrandProfile:
    if "brand" not in st.session_state:
        st.session_state.brand = brand_library().current().model_dump()
    return BrandProfile.model_validate(st.session_state.brand)


def thread_state() -> dict:
    return get_app().state(thread_id())
