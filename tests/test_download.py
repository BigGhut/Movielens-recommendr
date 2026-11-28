import io
import zipfile

from src.data.download import download_movielens


class FakeResponse:
    def __init__(self, payload: bytes):
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, chunk_size: int = 8192):
        for start in range(0, len(self.payload), chunk_size):
            yield self.payload[start : start + chunk_size]


def _movielens_zip() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("ml-1m/ratings.dat", "1::2::5::1000\n")
        archive.writestr("ml-1m/users.dat", "1::F::25::1::12345\n")
        archive.writestr("ml-1m/movies.dat", "2::Movie (2000)::Action\n")
    return buffer.getvalue()


def test_downloader_uses_configured_raw_data_dir(monkeypatch, tmp_path):
    payload = _movielens_zip()
    monkeypatch.setattr("src.data.download.requests.get", lambda *args, **kwargs: FakeResponse(payload))

    raw_data_dir = tmp_path / "datasets" / "custom-ml"
    result = download_movielens(raw_data_dir)

    assert result == raw_data_dir
    assert (raw_data_dir / "ratings.dat").exists()
    assert (raw_data_dir / "users.dat").exists()
    assert (raw_data_dir / "movies.dat").exists()
    assert not (tmp_path / "datasets" / "custom-ml" / "raw").exists()


def test_downloader_returns_existing_dataset_without_download(monkeypatch, tmp_path):
    raw_data_dir = tmp_path / "dataset"
    raw_data_dir.mkdir()
    (raw_data_dir / "ratings.dat").write_text("1::2::5::1000\n", encoding="latin-1")

    def fail_download(*args, **kwargs):
        raise AssertionError("requests.get must not be called for an existing dataset")

    monkeypatch.setattr("src.data.download.requests.get", fail_download)
    assert download_movielens(raw_data_dir) == raw_data_dir
