from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from emode.emodeclient import wait_for_port


@pytest.mark.parametrize("contents", [None, ""])
@pytest.mark.parametrize("code", [0, 17])
def test_exit_before_port_is_ready(tmp_path: Path, contents: str | None, code: int) -> None:
    cache = SimpleNamespace(port_path=tmp_path / "port")
    if contents is not None:
        cache.port_path.write_text(contents)
    process = Mock()
    process.poll.return_value = code

    with pytest.raises(ConnectionError, match=f"exited with code {code}"):
        wait_for_port(cache, timeout=1, process=process)
    process.poll.assert_called_once()
    assert cache.port_path.exists() == (contents is not None)


def test_port_published_just_before_exit(tmp_path: Path) -> None:
    cache = SimpleNamespace(port_path=tmp_path / "port")

    def exit_after_writing() -> int:
        cache.port_path.write_text("12345")
        return 0

    process = Mock()
    process.poll.side_effect = exit_after_writing
    assert wait_for_port(cache, timeout=1, process=process) == 12345
    assert not cache.port_path.exists()
