from rallycv import cache


def test_config_hash_stable_and_order_independent():
    a = cache.config_hash({"crf": 18, "hdr_policy": "error"})
    b = cache.config_hash({"hdr_policy": "error", "crf": 18})
    assert a == b and len(a) == 8
    assert a != cache.config_hash({"crf": 19, "hdr_policy": "error"})


def test_default_config_has_all_sections():
    cfg = cache.load_config()
    for k in ("paths", "ingest", "calib", "players", "shuttle", "audio", "hits",
              "rallies", "attribution", "analysis"):
        assert k in cfg


def test_video_hash(tmp_path):
    p = tmp_path / "v.bin"
    p.write_bytes(b"abc")
    assert cache.video_hash(p) == "ba7816bf8f01"


def test_stage_hit_and_input_change(tmp_path):
    st = cache.Stage(tmp_path, "a1b2c3d4e5f6", "calib", {"k": 1}, inputs={"calib_json": "h1"})
    assert st.prepare() is True
    (st.dir / "out.txt").write_text("x")
    st.commit()
    assert st.prepare() is False                      # キャッシュヒット
    assert st.prepare(force=True) is True             # 強制
    assert not (st.dir / "out.txt").exists()
    st.commit()
    st2 = cache.Stage(tmp_path, "a1b2c3d4e5f6", "calib", {"k": 1}, inputs={"calib_json": "h2"})
    assert st2.dir == st.dir                          # 設定が同じなので同じディレクトリ
    assert st2.prepare() is True                      # 人手入力が変わったので再計算


def test_partial_resume_kept_only_for_same_inputs(tmp_path):
    st = cache.Stage(tmp_path, "a1b2c3d4e5f6", "players", {"k": 1}, inputs={"roster": "r1"})
    assert st.prepare()
    (st.dir / "chunk_0000.npz").write_text("x")       # 途中で中断(manifest なし)
    assert st.prepare()
    assert (st.dir / "chunk_0000.npz").exists()       # 同じ入力なら途中結果を残す
    st2 = cache.Stage(tmp_path, "a1b2c3d4e5f6", "players", {"k": 1}, inputs={"roster": "r2"})
    assert st2.prepare()
    assert not (st2.dir / "chunk_0000.npz").exists()  # 入力が違えば捨てる
