import download_data
from utils import reviews_utils


def make_query_summary():
    return {
        "review_score": 9,
        "review_score_desc": "Overwhelmingly Positive",
        "total_positive": 9,
        "total_negative": 1,
        "total_reviews": 10,
    }


def test_download_data_processes_unprocessed_ids_in_order(monkeypatch):
    queried_app_ids = []
    monkeypatch.setattr(download_data, "load_output_dict", lambda: {"2": {}})
    monkeypatch.setattr(download_data, "write_output_dict", lambda data: None)

    def fake_download(app_id, verbose):
        queried_app_ids.append(app_id)
        return {"query_summary": make_query_summary()}

    monkeypatch.setattr(download_data, "download_review_stats", fake_download)

    download_data.download_data([3, 1, 2], verbose=False)

    assert queried_app_ids == [1, 3]


def test_output_dict_round_trip_leaves_no_temporary_file(tmp_path, monkeypatch):
    output_path = tmp_path / "nested" / "review_stats.json"
    monkeypatch.setattr(download_data, "get_output_fname", lambda: str(output_path))
    data = {"1": make_query_summary()}

    download_data.write_output_dict(data)

    assert download_data.load_output_dict() == data
    assert list(output_path.parent.iterdir()) == [output_path]


class FakeResponse:
    def __init__(self, status_code, payload=None, headers=None):
        self.status_code = status_code
        self.payload = payload
        self.headers = headers or {}

    @property
    def ok(self):
        return 200 <= self.status_code < 400

    def json(self):
        return self.payload


def test_download_review_stats_retries_with_timeout(monkeypatch):
    responses = iter(
        [
            FakeResponse(503),
            FakeResponse(200, {"query_summary": make_query_summary()}),
        ]
    )
    calls = []

    def fake_get(url, params, timeout):
        calls.append((url, params, timeout))
        return next(responses)

    monkeypatch.setattr(reviews_utils.requests, "get", fake_get)
    monkeypatch.setattr(reviews_utils.time, "sleep", lambda duration: None)

    result = reviews_utils.download_review_stats(
        10,
        target_timestamp=1,
        verbose=False,
        timeout=12,
        max_retries=1,
    )

    assert result == {"query_summary": make_query_summary()}
    assert len(calls) == 2
    assert all(call[2] == 12 for call in calls)


def test_download_review_stats_does_not_retry_client_errors(monkeypatch):
    calls = []

    def fake_get(url, params, timeout):
        calls.append(url)
        return FakeResponse(404)

    monkeypatch.setattr(reviews_utils.requests, "get", fake_get)

    result = reviews_utils.download_review_stats(
        10,
        target_timestamp=1,
        verbose=False,
    )

    assert result is None
    assert len(calls) == 1


def test_download_review_stats_respects_retry_after(monkeypatch):
    responses = iter(
        [
            FakeResponse(429, headers={"Retry-After": "7"}),
            FakeResponse(200, {"query_summary": make_query_summary()}),
        ]
    )
    sleeps = []

    def fake_get(url, params, timeout):
        return next(responses)

    monkeypatch.setattr(reviews_utils.requests, "get", fake_get)
    monkeypatch.setattr(reviews_utils.time, "sleep", lambda duration: sleeps.append(duration))

    result = reviews_utils.download_review_stats(
        10,
        target_timestamp=1,
        verbose=False,
        max_retries=1,
    )

    assert result == {"query_summary": make_query_summary()}
    assert sleeps == [7.0]
