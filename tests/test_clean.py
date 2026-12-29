from __future__ import annotations

import pathlib

from openllm import clean


def test_clean_configs_removes_config_file(tmp_path: pathlib.Path, monkeypatch) -> None:
  config_file = tmp_path / 'config.json'
  config_file.write_text('{"repos": {"custom": "https://example.com/repo"}}', encoding='utf-8')
  monkeypatch.setattr(clean, 'CONFIG_FILE', config_file)

  clean.configs()

  assert not config_file.exists()


def test_clean_configs_noop_when_missing(tmp_path: pathlib.Path, monkeypatch) -> None:
  config_file = tmp_path / 'missing-config.json'
  monkeypatch.setattr(clean, 'CONFIG_FILE', config_file)

  clean.configs()

  assert not config_file.exists()
