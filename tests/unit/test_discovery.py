"""Public contract for runtime-module discovery."""

from math_of_computing.discovery import discover


def test_discover_imports_every_module_once(tmp_path, monkeypatch) -> None:
    package = tmp_path / "sample_runtime"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "first.py").write_text(
        "from sample_runtime import events\nevents.append('first')\n",
        encoding="utf-8",
    )
    (package / "second.py").write_text(
        "from sample_runtime import events\nevents.append('second')\n",
        encoding="utf-8",
    )
    (package / "_template.py").write_text(
        "from sample_runtime import events\nevents.append('template')\n",
        encoding="utf-8",
    )
    (package / "registry.py").write_text(
        "from sample_runtime import events\nevents.append('registry')\n",
        encoding="utf-8",
    )
    (package / "__init__.py").write_text("events = []\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    imported = discover(("sample_runtime",))
    imported_again = discover(("sample_runtime",))

    from sample_runtime import events

    assert events == ["first", "second"]
    assert imported == ("sample_runtime.first", "sample_runtime.second")
    assert imported_again == imported
