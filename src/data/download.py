import shutil
import zipfile
from pathlib import Path

import requests


def download_movielens(raw_data_dir: Path) -> Path:
    """
    Скачивает датасет MovieLens-1M в настроенный raw_data_dir, если его еще нет.
    Возвращает путь к распакованной папке.
    """
    raw_data_dir = Path(raw_data_dir)
    if (raw_data_dir / "ratings.dat").exists():
        print("MovieLens-1M уже скачан и распакован.")
        return raw_data_dir

    url = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
    raw_data_dir.parent.mkdir(parents=True, exist_ok=True)
    zip_path = raw_data_dir.parent / "ml-1m.zip"

    print(f"Скачивание {url}...")
    response = requests.get(url, stream=True)
    response.raise_for_status()

    with open(zip_path, "wb") as f:
        f.writelines(response.iter_content(chunk_size=8192))

    print("Распаковка архива...")
    staging_dir = raw_data_dir.parent / f".{raw_data_dir.name}.extract"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True)

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(staging_dir)

    extracted = [path for path in staging_dir.iterdir() if (path / "ratings.dat").exists()]
    source_dir = extracted[0] if extracted else staging_dir

    if raw_data_dir.exists():
        shutil.rmtree(raw_data_dir)
    shutil.move(str(source_dir), str(raw_data_dir))
    shutil.rmtree(staging_dir, ignore_errors=True)

    print("Готово!")
    return raw_data_dir

if __name__ == '__main__':
    from src.config import get_pipeline_paths

    download_movielens(get_pipeline_paths().raw_data_dir)
