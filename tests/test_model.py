from pathlib import Path
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from openllm import common, model, repo
from openllm.__main__ import app
from openllm.analytic import DO_NOT_TRACK


def _make_custom_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> common.BentoInfo:
  monkeypatch.setattr(common, 'CONFIG_FILE', tmp_path / 'config.json')
  monkeypatch.setattr(repo, 'REPO_DIR', tmp_path / 'repos')
  monkeypatch.setattr(repo, 'TEST_REPO', None)
  monkeypatch.setattr(model, 'ensure_repo_updated', lambda: None)
  common.save_config(
    common.Config(
      repos={
        'default': 'https://github.com/example/default',
        'custom': 'https://github.com/example/custom',
      }
    )
  )
  for model_repo in repo.list_repo():
    bento_dir = model_repo.path / 'bentoml' / 'bentos' / 'example' / '1b'
    bento_dir.mkdir(parents=True)
    (bento_dir / 'bento.yaml').write_text(
      'name: example\nversion: 1b\nlabels: {}\nservices: [{config: {}}]\n'
    )
  custom_repo = repo.list_repo('custom')[0]
  return common.BentoInfo(repo=custom_repo, path=custom_repo.path / 'bentoml/bentos/example/1b')


def test_model_get_resolves_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  custom_model = _make_custom_model(tmp_path, monkeypatch)
  runner = CliRunner(env={DO_NOT_TRACK: 'true'})
  output = Mock()
  monkeypatch.setattr(model, 'output_', output)

  for tag, expected_repo in [(custom_model.tag, 'default'), (str(custom_model), 'custom')]:
    result = runner.invoke(app, ['model', 'get', tag])
    assert result.exit_code == 0, output.call_args
    bento = output.call_args.args[0]
    assert bento.repo.name == expected_repo


def test_model_list_resolves_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  custom_model = _make_custom_model(tmp_path, monkeypatch)
  runner = CliRunner(env={DO_NOT_TRACK: 'true'})
  output = Mock()
  monkeypatch.setattr(model, 'output_', output)

  for tag, expected_repo in [(custom_model.tag, 'default'), (str(custom_model), 'custom')]:
    result = runner.invoke(app, ['model', 'list', '--tag', tag])
    assert result.exit_code == 0, result.output
    assert expected_repo in output.call_args.args[0]
