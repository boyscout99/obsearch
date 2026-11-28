"""Configuration loading.

Config lives outside the vault on purpose (XDG path): privacy rules must not
be rewritable by anything holding vault-write access, including MCP clients.
"""

import os
import tomllib
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

from obsearch.privacy import PrivacyRules

DEFAULT_IGNORE_PATTERNS = [".git", ".obsidian", ".trash"]


def config_path() -> Path:
    """Return the XDG path of the config file."""

    xdg = os.environ.get("XDG_CONFIG_HOME", "~/.config")
    return Path(xdg).expanduser() / "obsearch" / "config.toml"


def cache_dir() -> Path:
    """Return the XDG cache directory for downloaded embedding models.

    Deliberately outside the per-uvx-env site-packages so the one-time model
    download survives `uvx` environment recreation (plan decision §7.10).
    """

    xdg = os.environ.get("XDG_CACHE_HOME", "~/.cache")
    return Path(xdg).expanduser() / "obsearch"


def data_dir() -> Path:
    """Return the XDG base directory for index data (manifest, vectors)."""

    xdg = os.environ.get("XDG_DATA_HOME", "~/.local/share")
    return Path(xdg).expanduser() / "obsearch"


def index_dir(vault_path: Path, profile: str) -> Path:
    """Return the per-vault, per-profile directory holding index artifacts.

    The directory name combines the vault folder name (readable) with a hash
    of its absolute path (unique), so two vaults with the same name never
    share index state, and the two privacy profiles never share collections
    or manifests (plan §5).

    Args:
        vault_path: Vault directory the index belongs to.
        profile: Privacy profile (``public`` or ``full``).
    """

    resolved = str(vault_path.expanduser().resolve())
    slug = f"{vault_path.name}-{sha256(resolved.encode()).hexdigest()[:8]}"
    return data_dir() / slug / profile


DEFAULT_FASTEMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_OLLAMA_MODEL = "nomic-embed-text"

EMBEDDING_BACKENDS = ("fastembed", "ollama", "none")


@dataclass(frozen=True)
class EmbeddingConfig:
    """Embedding backend selection for semantic search.

    ``backend`` is one of ``"fastembed"`` (bundled ONNX model, zero-setup
    default — plan decision §7.2), ``"ollama"`` (local-first upgrade path)
    or ``"none"`` (keyword search only). When Ollama is selected, the ONNX
    model is never fetched.
    """

    backend: str = "fastembed"
    model: str = ""
    ollama_base_url: str = "http://localhost:11434"
    ollama_num_ctx: int = 8192

    def __post_init__(self) -> None:
        """Reject backend/model combinations that can only fail later.

        Without this the mismatch surfaces per-note, deep inside the
        indexing loop, as a swallowed ``ValueError`` from fastembed — the
        run "succeeds" with an empty vector store. Catching it here costs
        one comparison and names the exact fix.
        """

        if self.backend not in EMBEDDING_BACKENDS:
            raise ValueError(
                f"Unknown embeddings backend {self.backend!r}. "
                f"Expected one of: {', '.join(EMBEDDING_BACKENDS)}."
            )
        # Ollama tags ("nomic-embed-text", "qwen3-embedding:4b") never
        # contain a slash; fastembed IDs are always "org/model".
        if self.backend == "fastembed" and self.model and "/" not in self.model:
            raise ValueError(
                f"Embedding model {self.model!r} is not a fastembed model ID — "
                "those look like 'BAAI/bge-small-en-v1.5'. If this is an Ollama "
                'model, set `backend = "ollama"` under [embeddings].'
            )

    @property
    def resolved_model(self) -> str:
        """Return the configured model, or the backend's default."""

        if self.model:
            return self.model
        if self.backend == "ollama":
            return DEFAULT_OLLAMA_MODEL
        return DEFAULT_FASTEMBED_MODEL


@dataclass(frozen=True)
class RetrievalConfig:
    """Tunables for the search pipeline.

    ``dense_relevance_floor`` is the cosine the best semantic hit must reach
    before obsearch returns anything at all; below it the honest answer is
    "nothing here". The threshold is absolute and therefore a property of the
    embedding model, so the default is ``"auto"``: look the loaded model up in
    the calibration table and apply a floor only if one was measured for it.
    Set a float to force one, or ``"off"`` to disable the behaviour.
    """

    dense_relevance_floor: float | str = "auto"

    def __post_init__(self) -> None:
        value = self.dense_relevance_floor
        if isinstance(value, str) and value.lower() not in ("auto", "off"):
            raise ValueError(
                f"Unknown dense_relevance_floor {value!r} under [retrieval]. "
                'Expected a number, "auto" or "off".'
            )


@dataclass(frozen=True)
class Config:
    """Runtime configuration for the server and CLI."""

    vault_path: Path
    vault_name: str | None = None
    ignore_patterns: list[str] = field(default_factory=lambda: list(DEFAULT_IGNORE_PATTERNS))
    privacy_rules: PrivacyRules = field(default_factory=PrivacyRules)
    embeddings: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)


def load_config(vault_override: Path | None = None) -> Config:
    """Load config from the XDG config file, with optional CLI override.

    Args:
        vault_override: When given (``--vault`` flag), takes precedence over
            the config file's vault path; the file then becomes optional.

    Returns:
        The resolved configuration.

    Raises:
        FileNotFoundError: If no vault path is available from either source.
    """

    path = config_path()
    data: dict = {}
    if path.is_file():
        with path.open("rb") as fh:
            data = tomllib.load(fh)

    vault_section = data.get("vault", {})
    raw_vault = vault_override or vault_section.get("path")
    if not raw_vault:
        raise FileNotFoundError(
            f"No vault configured. Create {path} with:\n\n"
            '[vault]\npath = "/path/to/your/vault"\n\n'
            "or pass --vault /path/to/your/vault"
        )

    privacy_section = data.get("privacy", {})
    privacy_rules = PrivacyRules(
        folders=[str(item) for item in privacy_section.get("folders", [])],
        tags=[str(item) for item in privacy_section.get("tags", [])],
        frontmatter_flag=str(privacy_section.get("frontmatter_flag", "private")),
    )

    embeddings_section = data.get("embeddings", {})
    embeddings = EmbeddingConfig(
        backend=str(embeddings_section.get("backend", "fastembed")),
        model=str(embeddings_section.get("model", "")),
        ollama_base_url=str(
            embeddings_section.get("ollama_base_url", "http://localhost:11434")
        ),
        ollama_num_ctx=int(embeddings_section.get("ollama_num_ctx", 8192)),
    )

    retrieval_section = data.get("retrieval", {})
    raw_floor = retrieval_section.get("dense_relevance_floor", "auto")
    retrieval = RetrievalConfig(
        dense_relevance_floor=(
            str(raw_floor) if isinstance(raw_floor, str) else float(raw_floor)
        )
    )

    return Config(
        vault_path=Path(raw_vault).expanduser(),
        vault_name=vault_section.get("name"),
        ignore_patterns=list(vault_section.get("ignore_patterns", DEFAULT_IGNORE_PATTERNS)),
        privacy_rules=privacy_rules,
        embeddings=embeddings,
        retrieval=retrieval,
    )
