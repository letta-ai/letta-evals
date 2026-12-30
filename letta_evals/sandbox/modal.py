"""Modal sandbox driver.

One Modal sandbox per sample. Created on :meth:`ModalSandbox.start`, executes
the in-sandbox ``letta-evals run --sample`` invocation, and tears down on
:meth:`ModalSandbox.stop`. The Modal SDK (a letta-evals dependency) is
imported lazily so this module stays importable with no import-time cost
when the sandbox driver isn't used.
"""

from __future__ import annotations

import logging
import os
import shlex
import tarfile
import tempfile
from pathlib import Path
from typing import Callable, Optional

from letta_evals.models import ModalSandboxSpec
from letta_evals.sandbox.base import AbstractSandbox, ExecResult, SandboxAuthError, SandboxNotInstalledError

logger = logging.getLogger(__name__)

_MODAL_AUTH_ERROR_MESSAGE = (
    "Modal authentication failed. Run `modal token new` for local use or verify "
    "that the Modal Function identity has access."
)


def _letta_evals_package_spec(pin: str) -> str:
    """Normalize a version or direct reference into a pip package spec."""
    return pin if "git+" in pin else f"letta-evals=={pin}"


def _import_modal():
    """Lazy import of the Modal SDK. Raises a friendly error if not installed."""
    try:
        import modal  # type: ignore
    except ImportError as e:
        raise SandboxNotInstalledError(
            "Modal SDK not found. It ships with letta-evals; reinstall with `pip install letta-evals`."
        ) from e
    return modal


def _enable_modal_sandbox_v2() -> None:
    """Use Modal's v2 Sandbox backend unless the caller configured it explicitly."""
    os.environ.setdefault("MODAL_SANDBOX_V2", "1")


class ModalSandbox(AbstractSandbox):
    """Single-container Modal sandbox driving one sample's worth of work."""

    def __init__(self, spec: ModalSandboxSpec, session_id: str):
        self.spec = spec
        self.session_id = session_id
        self._sandbox = None
        self._image_id = None

    @property
    def sandbox_id(self) -> Optional[str]:
        if self._sandbox is None:
            return None
        return getattr(self._sandbox, "object_id", None)

    @property
    def image_id(self) -> Optional[str]:
        return self._image_id

    async def start(self) -> None:
        # Modal 1.5.4 makes v2 opt-in through this setting. Keep an explicit
        # caller value intact so deployments retain a rollback path.
        _enable_modal_sandbox_v2()
        modal = _import_modal()

        try:
            app = await modal.App.lookup.aio(name=self.spec.app_name, create_if_missing=True)
        except modal.exception.AuthError as e:
            raise SandboxAuthError(_MODAL_AUTH_ERROR_MESSAGE) from e
        if self.spec.image is None:
            # The Dockerfile is a shared OS/toolchain base. Application pins
            # live in literal Modal layer commands so each exact pin becomes
            # part of the layer definition and cannot reuse another version's
            # cached installation.
            dockerfile_path = Path(__file__).parent / "Dockerfile"
            evals_pin = self.spec.letta_evals_version
            code_pin = self.spec.letta_code_version
            assert evals_pin is not None and code_pin is not None  # enforced by ModalSandboxSpec

            # Letta Code is the larger and less frequently changed layer. Put
            # it first so changing an evals release or Git SHA only rebuilds
            # the cheaper Python layer.
            code_package = f"@letta-ai/letta-code@{code_pin}"
            image = modal.Image.from_dockerfile(str(dockerfile_path)).run_commands(
                f"npm install -g --omit=dev {shlex.quote(code_package)}",
                "letta --version",
            )
            evals_package = _letta_evals_package_spec(evals_pin)
            image = image.run_commands(
                f"python -m pip install --no-cache-dir --upgrade {shlex.quote(evals_package)}",
                'python -c "from typing_extensions import Sentinel"',
            )
        else:
            if self.spec.letta_code_version:
                logger.warning(
                    "sandbox.letta_code_version=%s is ignored because a pre-built "
                    "image (%s) is set; the registry image bakes in its own letta-code.",
                    self.spec.letta_code_version,
                    self.spec.image,
                )
            image = modal.Image.from_registry(self.spec.image)

        secrets = [modal.Secret.from_name(name) for name in self.spec.secrets]
        volumes = {
            mount_path: modal.Volume.from_name(name, create_if_missing=False)
            for mount_path, name in self.spec.volumes.items()
        }

        create_kwargs = dict(
            app=app,
            image=image,
            # Request Modal's default minimums and burst up to the suite's limits.
            cpu=(0.125, self.spec.cpu),
            memory=(min(128, self.spec.memory_mb), self.spec.memory_mb),
            timeout=self.spec.timeout_sec,
            block_network=self.spec.block_network,
            secrets=secrets,
            volumes=volumes,
        )
        if self.spec.idle_timeout_sec is not None:
            create_kwargs["idle_timeout"] = min(self.spec.idle_timeout_sec, self.spec.timeout_sec)

        try:
            self._sandbox = await modal.Sandbox.create.aio(**create_kwargs)
        except modal.exception.AuthError as e:
            raise SandboxAuthError(_MODAL_AUTH_ERROR_MESSAGE) from e
        self._image_id = getattr(image, "object_id", None)
        logger.info(
            "Started Modal sandbox %s (session=%s, image=%s)",
            self.sandbox_id,
            self.session_id,
            self.image_id,
        )

    async def exec(
        self,
        command: str,
        env: Optional[dict[str, str]] = None,
        timeout_sec: Optional[int] = None,
    ) -> ExecResult:
        if self._sandbox is None:
            raise RuntimeError("Sandbox not started — call start() first")
        modal = _import_modal()

        exec_secrets = []
        if env:
            exec_secrets.append(modal.Secret.from_dict(env))

        kwargs: dict[str, object] = {"secrets": exec_secrets}
        if timeout_sec is not None:
            kwargs["timeout"] = timeout_sec

        # Shell out so the in-sandbox command can be a full command line.
        process = await self._sandbox.exec.aio("sh", "-c", command, **kwargs)
        # Drain stdout/stderr fully before reading return code so we don't
        # truncate large outputs (matches harbor's pattern).
        stdout = await process.stdout.read.aio()
        stderr = await process.stderr.read.aio()
        return_code = await process.wait.aio()
        return ExecResult(stdout=stdout, stderr=stderr, return_code=return_code)

    async def upload_file(self, local: Path, remote: str) -> None:
        if self._sandbox is None:
            raise RuntimeError("Sandbox not started — call start() first")
        # filesystem.copy_from_local streams the file in chunks; it's the
        # supported API now that Sandbox.open()/FileIO are deprecated. The
        # remote parent dir must already exist (it does: /tmp for the suite
        # tarball, /mnt after upload_dir's mkdir for sample.json).
        await self._sandbox.filesystem.copy_from_local.aio(str(local), remote)

    async def upload_dir(
        self,
        local: Path,
        remote: str,
        path_filter: Optional[Callable[[str], bool]] = None,
    ) -> None:
        """Tar up ``local`` on the host, stream into the sandbox, extract at ``remote``.

        Avoids per-file SDK round trips (which add up fast for suites with
        large datasets) by going through a single tar exec call.

        ``path_filter(relpath)`` selects what enters the tarball: it receives
        each member's POSIX path relative to ``local`` and returns True to keep
        it. Dropping a directory prunes its whole subtree (``tarfile`` skips
        recursion into a filtered-out dir). None uploads everything.
        """
        if self._sandbox is None:
            raise RuntimeError("Sandbox not started — call start() first")
        if not local.is_dir():
            raise ValueError(f"upload_dir: local path is not a directory: {local}")

        def _tar_filter(tarinfo: tarfile.TarInfo) -> Optional[tarfile.TarInfo]:
            if path_filter is None or tarinfo.name in (".", ""):
                return tarinfo
            relpath = tarinfo.name[2:] if tarinfo.name.startswith("./") else tarinfo.name
            return tarinfo if path_filter(relpath) else None

        with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
            tar_path = Path(tmp.name)
        try:
            with tarfile.open(tar_path, "w:gz") as tar:
                tar.add(local, arcname=".", filter=_tar_filter)

            remote_tar = f"/tmp/{self.session_id}-suite.tar.gz"
            await self.upload_file(tar_path, remote_tar)
            mkdir = await self.exec(f"mkdir -p {shlex.quote(remote)}")
            if mkdir.return_code != 0:
                raise RuntimeError(f"mkdir {remote} failed: {mkdir.stderr}")
            extract = await self.exec(
                f"tar -xzf {shlex.quote(remote_tar)} -C {shlex.quote(remote)} && rm -f {shlex.quote(remote_tar)}"
            )
            if extract.return_code != 0:
                raise RuntimeError(f"tar extract into {remote} failed: {extract.stderr}")
        finally:
            tar_path.unlink(missing_ok=True)

    async def download_file(self, remote: str, local: Path) -> None:
        if self._sandbox is None:
            raise RuntimeError("Sandbox not started — call start() first")
        local.parent.mkdir(parents=True, exist_ok=True)
        await self._sandbox.filesystem.copy_to_local.aio(remote, str(local))

    async def stop(self) -> None:
        if self._sandbox is None:
            return
        try:
            await self._sandbox.terminate.aio()
            logger.info("Terminated Modal sandbox %s", self.sandbox_id)
        finally:
            self._sandbox = None
