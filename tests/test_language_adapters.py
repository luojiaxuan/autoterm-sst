import pytest
from fastapi.testclient import TestClient

import framework.app as app_module
from eval.streaming_sst.serve_glossary_capacity_sweep import language_adapters
from framework.app import create_app
from framework.config import build_router
from framework.router import AgentRouter, language_agent_key

PAIRS = ("English -> Chinese", "English -> German", "English -> Japanese")


def test_language_adapters_map_pairs_to_served_names():
    assert language_adapters("") == {"English -> Chinese": ""}
    assert language_adapters("English -> Chinese=zh; English -> German=de;") == {
        "English -> Chinese": "zh",
        "English -> German": "de",
    }
    with pytest.raises(ValueError):
        language_adapters("English -> Klingon=tlh")
    with pytest.raises(ValueError):
        language_adapters("English -> German")


def test_sessions_go_to_the_agent_of_their_language_pair():
    agents = {language_agent_key("RASST", pair): object() for pair in PAIRS}
    router = AgentRouter(agents, default_agent=language_agent_key("RASST", PAIRS[0]))
    assert router._pick_agent("RASST", "English -> German") == ("RASST@English -> German", agents["RASST@English -> German"])
    assert router._pick_agent("RASST", "English -> French")[0] == "RASST@English -> Chinese"
    assert router._pick_agent("RASST", None)[0] == "RASST@English -> Chinese"
    session_id = router._new_session_id("RASST@English -> German", {"language_pair": "English -> German"})
    assert session_id.startswith("RASST_English2German_")


def test_youtube_download_returns_the_audio_track(monkeypatch, tmp_path):
    monkeypatch.setenv("RASST_DEMO_MOCK", "1")
    monkeypatch.setenv("RASST_TMP_DIR", str(tmp_path))
    monkeypatch.setenv("RASST_YT_TMP_DIR", str(tmp_path))

    def fake_download(url, stem):
        path = stem.with_suffix(".m4a")
        path.write_bytes(b"audio:" + url.encode())
        return path

    monkeypatch.setattr(app_module, "download_youtube_audio", fake_download)
    with TestClient(create_app(build_router(agents="RASST"))) as client:
        response = client.post("/download_youtube", params={"url": "https://youtu.be/x", "session_id": "s1"})
        assert response.status_code == 200
        assert response.headers["content-type"] == "audio/mp4"
        assert response.content == b"audio:https://youtu.be/x"

        def failing_download(url, stem):
            raise RuntimeError("Video unavailable")

        monkeypatch.setattr(app_module, "download_youtube_audio", failing_download)
        response = client.post("/download_youtube", params={"url": "https://youtu.be/y", "session_id": "s2"})
        assert response.json() == {"error": "yt-dlp error: Video unavailable"}
