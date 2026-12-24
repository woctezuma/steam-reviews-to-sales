from pathlib import Path

from utils.data_utils import get_input_fname, load_input_data


def test_input_path_is_absolute_and_independent_of_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    input_path = Path(get_input_fname())

    assert input_path.is_absolute()
    assert input_path.exists()


def test_load_input_data_parses_names_and_sales(tmp_path):
    input_path = tmp_path / "input.csv"
    input_path.write_text(
        'Title, Players Estimate ,Steam App ID\rGame," 1,234 ",42\r',
        encoding="utf-8",
    )

    data = load_input_data(str(input_path))

    assert data == {"42": {"name": "Game", "sales": 1234}}
