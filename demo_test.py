"""
Phase 4: Programmatic test of the Streamlit demo and underlying models.

Covers test items 7-9 directly (label match counts on samples) and items
4-6 (per-prediction latency). Items 1-3 and 10 (no traceback in terminal,
all tabs render) are verified by launching streamlit and checking the
process is up + no tracebacks in stderr.
"""
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request

import joblib
import numpy as np
import pandas as pd


def predict_smiles(name):
    bundle = joblib.load(f"demo_{name}_model.pkl")
    samples = pd.read_csv(f"demo_{name}_samples.csv")
    feat = bundle["feature_columns"]
    X = pd.DataFrame(samples[feat].values, columns=feat).astype(float)
    t0 = time.time()
    proba = bundle["model"].predict_proba(X)[:, 1]
    elapsed = time.time() - t0
    pred = (proba >= 0.5).astype(int)
    true = samples["true_label"].astype(int).values
    matches = int((pred == true).sum())
    avg_latency = elapsed / len(samples)
    print(f"  [{name}] {matches}/{len(samples)} match, "
          f"batch latency {elapsed*1000:.1f} ms ({avg_latency*1000:.1f} ms/sample)",
          flush=True)
    return matches, len(samples), avg_latency


def predict_dorothea():
    bundle = joblib.load("demo_dorothea_model.pkl")
    X = np.load("demo_dorothea_samples_X.npy")
    meta = pd.read_csv("demo_dorothea_samples_meta.csv")
    t0 = time.time()
    proba = bundle["model"].predict_proba(X)[:, 1]
    elapsed = time.time() - t0
    pred = (proba >= 0.5).astype(int)
    true = meta["true_label"].astype(int).values
    matches = int((pred == true).sum())
    avg_latency = elapsed / len(meta)
    print(f"  [dorothea] {matches}/{len(meta)} match, "
          f"batch latency {elapsed*1000:.1f} ms ({avg_latency*1000:.1f} ms/sample)",
          flush=True)
    return matches, len(meta), avg_latency, bundle.get("is_stacking")


def port_is_open(port=8501, timeout=1.0):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(("127.0.0.1", port))
        return True
    except (ConnectionRefusedError, socket.timeout, OSError):
        return False
    finally:
        s.close()


def test_streamlit_launch():
    print("\n[streamlit] launching app ...", flush=True)
    log_path = "demo_streamlit_test.log"
    with open(log_path, "w") as logf:
        proc = subprocess.Popen(
            ["streamlit", "run", "demo_app.py",
             "--server.headless", "true",
             "--server.port", "8501",
             "--browser.gatherUsageStats", "false"],
            stdout=logf, stderr=subprocess.STDOUT,
            preexec_fn=os.setsid,
        )
    deadline = time.time() + 30
    ready = False
    while time.time() < deadline:
        if port_is_open(8501):
            ready = True
            break
        time.sleep(0.5)

    # Hit the homepage to trigger a render
    homepage_ok = False
    if ready:
        try:
            req = urllib.request.Request("http://127.0.0.1:8501/", headers={"User-Agent": "demo-test"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                body = resp.read().decode("utf-8", errors="ignore")
                homepage_ok = "<title>" in body.lower() or "Streamlit" in body
        except Exception as e:
            print(f"  homepage fetch failed: {e}", flush=True)

    # Let it serve a moment, then read the log for any traceback
    time.sleep(2)
    with open(log_path, "r") as f:
        log = f.read()
    has_traceback = "Traceback" in log or "Exception" in log
    has_error_word = "Error" in log

    # Shut it down
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        pass
    try:
        proc.wait(timeout=5)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass

    print(f"  ready (port 8501): {ready}", flush=True)
    print(f"  homepage_ok: {homepage_ok}", flush=True)
    print(f"  log has Traceback: {has_traceback}", flush=True)
    print(f"  log has 'Error' substring: {has_error_word}", flush=True)
    if has_traceback or has_error_word:
        print("---- log tail ----", flush=True)
        print(log[-2000:], flush=True)
    return ready, homepage_ok, has_traceback


def main():
    print("=" * 60)
    print("Phase 4: Programmatic test")
    print("=" * 60)

    print("\n[predict] B3DB:")
    b_matches, b_n, b_lat = predict_smiles("b3db")
    print("\n[predict] Ames:")
    a_matches, a_n, a_lat = predict_smiles("ames")
    print("\n[predict] Dorothea:")
    d_matches, d_n, d_lat, is_stacking = predict_dorothea()

    ready, hp_ok, traceback = test_streamlit_launch()

    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    results = []

    def chk(name, ok):
        mark = "PASS" if ok else "FAIL"
        results.append((mark, name))
        print(f"  [{mark}] {name}")
        return ok

    chk("1. App launches & port 8501 open", ready)
    chk("2. Homepage responds (HTML body returned)", hp_ok)
    # Test 3 - dropdown options: count from CSVs
    n_b = len(pd.read_csv("demo_b3db_samples.csv"))
    n_a = len(pd.read_csv("demo_ames_samples.csv"))
    n_d = len(pd.read_csv("demo_dorothea_samples_meta.csv"))
    chk(f"3. Dropdown sizes 8-10 (b3db={n_b}, ames={n_a}, dorothea={n_d})",
        n_b in (8, 9, 10) and n_a in (8, 9, 10) and n_d in (8, 9, 10))
    chk(f"4. B3DB predict <2s (avg {b_lat*1000:.1f} ms/sample)", b_lat < 2.0)
    chk(f"5. Ames predict <2s (avg {a_lat*1000:.1f} ms/sample)", a_lat < 2.0)
    chk(f"6. Dorothea predict <2s (avg {d_lat*1000:.1f} ms/sample)", d_lat < 2.0)
    chk(f"7. B3DB matches >= 6/10 ({b_matches}/{b_n})", b_matches >= 6)
    chk(f"8. Ames matches >= 6/10 ({a_matches}/{a_n})", a_matches >= 6)
    chk(f"9. Dorothea matches >= 5/8 ({d_matches}/{d_n}, stacking={is_stacking})", d_matches >= 5)
    chk("10. No traceback in streamlit log", not traceback)

    n_pass = sum(1 for r in results if r[0] == "PASS")
    n_fail = sum(1 for r in results if r[0] == "FAIL")
    print(f"\n  TOTAL: {n_pass} pass, {n_fail} fail")
    sys.exit(0 if n_fail == 0 else 2)


if __name__ == "__main__":
    main()
