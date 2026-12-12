"""Portable settings and guarded creation of runtime data directories."""

import os
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class StorageNotMountedError(RuntimeError):
    """The requested external storage is not mounted; nothing was created."""


class AlixSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    alix_env: str = "development"
    alix_log_level: str = "INFO"
    alix_log_json: bool = False
    alix_storage_dir: Path = Path("./storage")
    alix_require_mounted_volume: bool = False
    alix_redis_url: str = "fakeredis://"
    alix_session_ttl_seconds: int = Field(default=604800, gt=0)

    dashscope_api_key: SecretStr | None = None
    dashscope_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    dashscope_chat_model: str = "qwen2.5-7b-instruct"
    dashscope_embedding_model: str = "text-embedding-v3"
    deepseek_api_key: SecretStr | None = None
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    deepseek_chat_model: str = "deepseek-chat"
    vllm_base_url: str = "http://127.0.0.1:8000/v1"
    vllm_api_key: SecretStr = SecretStr("EMPTY")
    vllm_model_name: str = "alix-feedback-qwen2.5-7b"

    @property
    def storage_dir(self) -> Path:
        """Resolve relative paths and user home expansion without creating anything."""
        return self.alix_storage_dir.expanduser().resolve()

    @property
    def datasets_dir(self) -> Path:
        return self.storage_dir / "datasets"

    @property
    def milvus_dir(self) -> Path:
        return self.storage_dir / "milvus"

    @property
    def hf_cache_dir(self) -> Path:
        return self.storage_dir / "hf_cache"

    @property
    def artifacts_dir(self) -> Path:
        return self.storage_dir / "artifacts"

    @property
    def storage_logs_dir(self) -> Path:
        return self.storage_dir / "logs"

    @staticmethod
    def _guard_macos_volume(path: Path) -> None:
        if len(path.parts) >= 3 and path.parts[:2] == ("/", "Volumes"):
            mount_root = Path("/Volumes") / path.parts[2]
            if not (mount_root.exists() and os.path.ismount(mount_root)):
                raise StorageNotMountedError(
                    f"未检测到外置数据盘挂载点 {mount_root}，请先接入移动固态硬盘。"
                    f" External data volume is not mounted: {mount_root}. "
                    "Connect and mount the drive before creating storage."
                )

    def ensure_storage_ready(self, configure_hf_env: bool = True) -> Path:
        """Check mount safety before mkdir, then initialize storage and optional HF_HOME."""
        # Check both the supplied path and its symlink-resolved target. This prevents
        # aliases from hiding a missing macOS mount and never creates mount roots.
        supplied_path = self.alix_storage_dir.expanduser().absolute()
        self._guard_macos_volume(supplied_path)
        storage_dir = self.storage_dir
        self._guard_macos_volume(storage_dir)
        if self.alix_require_mounted_volume:
            candidates = (storage_dir, *storage_dir.parents)
            if not any(path != Path(path.anchor) and os.path.ismount(path) for path in candidates):
                raise StorageNotMountedError(
                    f"未检测到外置数据盘挂载点 {storage_dir}，请先接入移动固态硬盘。"
                    " No non-root mounted ancestor found for storage."
                )

        for path in (
            storage_dir,
            self.datasets_dir,
            self.milvus_dir,
            self.hf_cache_dir,
            self.artifacts_dir,
            self.storage_logs_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
        if configure_hf_env:
            os.environ.setdefault("HF_HOME", str(self.hf_cache_dir))
        return storage_dir


def get_settings() -> AlixSettings:
    """Load current environment and .env values; do not create storage at import time."""
    return AlixSettings()
