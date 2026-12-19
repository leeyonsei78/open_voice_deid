"""voicedeid 실행 산출물의 독립 재계산기.

이 파일은 ``voicedeid`` 패키지를 import하지 않는다. raw.jsonl과 저장된
임베딩만 사용해 metrics.csv·comparisons.csv를 다시 만들고 원본과 대조한다.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
from scipy import linalg


METRIC_COLS = [
    "condition", "n_dialogues", "n_gold", "l1", "l1_ci_low", "l1_ci_high", "l1_full", "l1_partial",
    "l1_n_full", "l1_n_partial", "r1", "o1", "u1", "u2_acc", "u2_n", "e1_total",
    "e1_asr_error", "e1_detection_miss", "e1_time_alignment_error", "e1_other",
    "s1_ignorant_eer", "s1_ignorant_ci_low", "s1_ignorant_ci_high",
    "s1_lazy_informed_eer", "s1_lazy_informed_ci_low", "s1_lazy_informed_ci_high",
    "s1_semi_informed_eer", "s1_semi_informed_ci_low", "s1_semi_informed_ci_high",
    "s1_strongest_mode", "s1_strongest_eer",
]
COMPARISON_COLS = [
    "id", "metric", "a", "b", "estimate_a", "estimate_b", "diff",
    "ci_low", "ci_high", "p_raw", "p_holm", "note",
]
TYPE_KEYWORDS = {
    "보험금_청구": ("보험금", "청구", "입원", "퇴원", "진단서", "영수증", "실손"),
    "대출_문의": ("대출", "한도", "해지환급금", "상환", "금리", "빌"),
    "계약_변경": ("변경", "이사", "자동이체", "결제", "바꾸", "옮"),
    "만기_안내": ("만기", "환급금", "만기일", "수령", "상계"),
    "보장_점검": ("보장", "특약", "갱신", "담보", "보험료", "점검"),
}


def normalize_ko(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return "".join(ch for ch in text if ch.isalnum() or "가" <= ch <= "힣")


class TfidfCentroid:
    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self.classes: list[str] = []
        self.centroids: dict[str, np.ndarray] = {}

    @staticmethod
    def ngrams(text: str) -> list[str]:
        s = normalize_ko(text)
        return [s[i:i + n] for n in (2, 3) for i in range(max(0, len(s) - n + 1))]

    def fit(self, docs: list[str], labels: list[str]) -> "TfidfCentroid":
        tfs: list[dict[str, float]] = []
        df: dict[str, int] = {}
        class_counts: dict[str, dict[str, int]] = {}
        for doc in docs:
            counts: dict[str, float] = {}
            for gram in self.ngrams(doc):
                counts[gram] = counts.get(gram, 0.0) + 1.0
            tfs.append(counts)
            for gram in counts:
                df[gram] = df.get(gram, 0) + 1
        for tf, label in zip(tfs, labels):
            for gram in tf:
                class_counts.setdefault(gram, {})[label] = class_counts.setdefault(gram, {}).get(label, 0) + 1
        self.classes = sorted(set(labels))
        self.vocab = {gram: i for i, gram in enumerate(sorted(df))}
        self.idf = np.zeros(len(self.vocab), dtype=np.float64)
        for gram, i in self.vocab.items():
            base = math.log((1 + len(docs)) / (1 + df[gram])) + 1.0
            purity = max(class_counts[gram].values()) / max(1, df[gram])
            self.idf[i] = base * (purity ** 2.0)
        vectors = np.vstack([self._vector(tf) for tf in tfs])
        for label in self.classes:
            idx = [i for i, v in enumerate(labels) if v == label]
            centroid = vectors[idx].mean(axis=0)
            norm = np.linalg.norm(centroid)
            self.centroids[label] = centroid / norm if norm else centroid
        return self

    def _vector(self, tf: dict[str, float]) -> np.ndarray:
        assert self.idf is not None
        vector = np.zeros(len(self.vocab), dtype=np.float64)
        for gram, count in tf.items():
            idx = self.vocab.get(gram)
            if idx is not None:
                vector[idx] = (1.0 + math.log(count)) * self.idf[idx]
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    def predict(self, docs: list[str]) -> list[str]:
        return [
            max(self.classes, key=lambda label: float(np.dot(self._vector({
                gram: self.ngrams(doc).count(gram) for gram in set(self.ngrams(doc))
            }), self.centroids[label])))
            for doc in docs
        ]


def keyword_predict(docs: list[str]) -> list[str]:
    out = []
    for doc in docs:
        scores = {label: sum(doc.count(k) for k in keys) for label, keys in TYPE_KEYWORDS.items()}
        out.append(max(scores, key=lambda label: (scores[label], -list(TYPE_KEYWORDS).index(label))))
    return out


def predict_u2(records: list[dict], conditions: list[str]) -> None:
    for condition in conditions:
        train = [r for r in records if r.get("split") == "train" and r.get("condition") == condition]
        test = [r for r in records if r.get("split") == "test" and r.get("condition") == condition]
        docs = [r.get("eval_asr_text") or "" for r in train]
        labels = [r.get("consultation_type", "") for r in train]
        test_docs = [r.get("eval_asr_text") or "" for r in test]
        if len(set(labels)) >= 2 and all(d.strip() for d in docs):
            preds = TfidfCentroid().fit(docs, labels).predict(test_docs)
        else:
            preds = keyword_predict(test_docs)
        for rec, pred in zip(test, preds):
            rec["_recomputed_u2_pred"] = pred


def compute_eer(same: np.ndarray, diff: np.ndarray) -> float:
    same = np.sort(np.asarray(same, dtype=np.float64))
    diff = np.sort(np.asarray(diff, dtype=np.float64))
    if same.size == 0 or diff.size == 0:
        return float("nan")
    thresholds = np.unique(np.concatenate([same, diff]))
    far = (diff.size - np.searchsorted(diff, thresholds, side="left")) / diff.size
    frr = np.searchsorted(same, thresholds, side="left") / same.size
    delta = far - frr
    crossings = np.where(np.sign(delta[:-1]) * np.sign(delta[1:]) <= 0)[0]
    if not crossings.size:
        idx = int(np.argmin(np.abs(delta)))
        return float(min(far[idx], frr[idx]))
    k = int(crossings[0])
    if delta[k] == delta[k + 1]:
        return float(0.5 * (far[k] + frr[k]))
    weight = delta[k] / (delta[k] - delta[k + 1])
    return float(far[k] + weight * (far[k + 1] - far[k]))


def build_trials(rows_a: list[tuple[str, str, np.ndarray]], rows_b: list[tuple[str, str, np.ndarray]],
                 max_diff: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    by_a: dict[str, list[int]] = {}
    by_b: dict[str, list[int]] = {}
    for i, (_, speaker, _) in enumerate(rows_a):
        by_a.setdefault(speaker, []).append(i)
    for j, (_, speaker, _) in enumerate(rows_b):
        by_b.setdefault(speaker, []).append(j)
    A = np.vstack([x[2] for x in rows_a])
    B = np.vstack([x[2] for x in rows_b])
    A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-12
    B /= np.linalg.norm(B, axis=1, keepdims=True) + 1e-12
    scores_matrix = A @ B.T
    same: list[tuple[int, int]] = []
    for speaker, idx_a in by_a.items():
        for i in idx_a:
            for j in by_b.get(speaker, []):
                if rows_a[i][0] != rows_b[j][0]:
                    same.append((i, j))
    different = [(i, j) for i in range(len(rows_a)) for j in range(len(rows_b))
                 if rows_a[i][1] != rows_b[j][1]]
    if len(different) > max_diff:
        selected = rng.choice(len(different), size=max_diff, replace=False)
        different = [different[int(k)] for k in selected]
    pairs = same + different
    values = np.array([scores_matrix[i, j] for i, j in pairs], dtype=np.float64)
    labels = np.array([1] * len(same) + [0] * len(different), dtype=np.int64)
    spk_a = np.array([rows_a[i][1] for i, _ in pairs], dtype=object)
    spk_b = np.array([rows_b[j][1] for _, j in pairs], dtype=object)
    return values, labels, spk_a, spk_b


def fit_lda(X: np.ndarray, labels: list[str], max_dim: int, ridge: float = 1e-2) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    classes = sorted(set(labels))
    d = X.shape[1]
    mean = X.mean(axis=0)
    within = np.zeros((d, d))
    between = np.zeros((d, d))
    for label in classes:
        group = X[[i for i, v in enumerate(labels) if v == label]]
        if len(group) < 2:
            continue
        group_mean = group.mean(axis=0)
        within += (group - group_mean).T @ (group - group_mean)
        delta = (group_mean - mean).reshape(-1, 1)
        between += len(group) * (delta @ delta.T)
    within += ridge * (np.trace(within) / d + 1e-9) * np.eye(d)
    try:
        values, vectors = linalg.eigh(between, within)
    except Exception:
        return np.eye(d)
    return vectors[:, np.argsort(values)[::-1][:min(max_dim, d)]]


def fit_plda(X: np.ndarray, labels: list[str], max_dim: int, ridge: float = 1e-2) -> dict:
    projection = fit_lda(X, labels, max_dim, ridge)
    Z = X @ projection
    norms = np.linalg.norm(Z, axis=1, keepdims=True)
    Z = Z / np.maximum(norms, 1e-12)
    within = np.zeros((Z.shape[1], Z.shape[1]), dtype=np.float64)
    for label in sorted(set(labels)):
        group = Z[[i for i, value in enumerate(labels) if value == label]]
        if len(group) >= 2:
            centered = group - group.mean(axis=0)
            within += centered.T @ centered
    within /= max(1, len(Z) - len(set(labels)))
    within += ridge * (np.trace(within) / max(1, within.shape[0]) + 1e-9) * np.eye(within.shape[0])
    return {"projection": projection, "mean": Z.mean(axis=0), "within_inv": np.linalg.pinv(within)}


def build_plda_trials(rows_a, rows_b, model, max_diff: int, seed: int):
    rng = np.random.default_rng(seed)
    by_a: dict[str, list[int]] = {}
    by_b: dict[str, list[int]] = {}
    for i, (_, speaker, _) in enumerate(rows_a):
        by_a.setdefault(speaker, []).append(i)
    for j, (_, speaker, _) in enumerate(rows_b):
        by_b.setdefault(speaker, []).append(j)
    A = np.vstack([x[2] for x in rows_a]) @ model["projection"]
    B = np.vstack([x[2] for x in rows_b]) @ model["projection"]
    A = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12) - model["mean"]
    B = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12) - model["mean"]
    delta = A[:, None, :] - B[None, :, :]
    score_matrix = -np.einsum("...i,ij,...j->...", delta, model["within_inv"], delta)
    same = [(i, j) for speaker, indices in by_a.items() for i in indices
            for j in by_b.get(speaker, []) if rows_a[i][0] != rows_b[j][0]]
    different = [(i, j) for i in range(len(rows_a)) for j in range(len(rows_b))
                 if rows_a[i][1] != rows_b[j][1]]
    if len(different) > max_diff:
        selected = rng.choice(len(different), size=max_diff, replace=False)
        different = [different[int(i)] for i in selected]
    pairs = same + different
    return (
        np.array([score_matrix[i, j] for i, j in pairs], dtype=np.float64),
        np.array([1] * len(same) + [0] * len(different), dtype=np.int64),
        np.array([rows_a[i][1] for i, _ in pairs], dtype=object),
        np.array([rows_b[j][1] for _, j in pairs], dtype=object),
    )


def bootstrap_eer(values: np.ndarray, labels: np.ndarray, spk_a: np.ndarray, spk_b: np.ndarray,
                  n_boot: int, seed: int) -> tuple[float, float, float]:
    base = compute_eer(values[labels == 1], values[labels == 0])
    speakers = sorted(set(spk_a.tolist()) | set(spk_b.tolist()))
    mapping = {speaker: i for i, speaker in enumerate(speakers)}
    a_idx = np.array([mapping[v] for v in spk_a])
    b_idx = np.array([mapping[v] for v in spk_b])
    rng = np.random.default_rng(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(speakers), size=len(speakers))
        mask = np.zeros(len(speakers), dtype=bool)
        mask[pick] = True
        selected = mask[a_idx] & mask[b_idx]
        same = values[selected & (labels == 1)]
        diff = values[selected & (labels == 0)]
        if len(same) < 2 or len(diff) < 2:
            continue
        eer = compute_eer(same, diff)
        if not math.isnan(eer):
            boots.append(eer)
    if len(boots) < 10:
        return base, float("nan"), float("nan")
    return base, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def cluster_ci(values: list[float], clusters: list[str], seed: int) -> tuple[float, float, float]:
    if not values:
        return float("nan"), float("nan"), float("nan")
    unique = list(dict.fromkeys(clusters))
    mapping = {value: i for i, value in enumerate(unique)}
    index = np.array([mapping[v] for v in clusters])
    sums = np.bincount(index, weights=np.asarray(values), minlength=len(unique))
    counts = np.bincount(index, minlength=len(unique)).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(unique), size=(1000, len(unique)))
    boot = sums[draws].sum(axis=1) / np.maximum(counts[draws].sum(axis=1), 1e-9)
    return float(np.mean(values)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def paired_cluster(a: list[float], b: list[float], clusters: list[str], seed: int,
                   n_boot: int = 1000) -> tuple[float, float, float, float]:
    diff = np.asarray(a) - np.asarray(b)
    unique = list(dict.fromkeys(clusters))
    mapping = {value: i for i, value in enumerate(unique)}
    index = np.array([mapping[v] for v in clusters])
    sums = np.bincount(index, weights=diff, minlength=len(unique))
    counts = np.bincount(index, minlength=len(unique)).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(unique), size=(n_boot, len(unique)))
    boot = sums[draws].sum(axis=1) / np.maximum(counts[draws].sum(axis=1), 1e-9)
    p = min(1.0, 2.0 * min((1 + np.sum(boot <= 0)) / (n_boot + 1),
                            (1 + np.sum(boot >= 0)) / (n_boot + 1)))
    return float(diff.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)), float(p)


def paired_eer(a: tuple, b: tuple, n_boot: int, seed: int) -> tuple[float, float, float, float]:
    va, la, aa, ba = a
    vb, lb, ab, bb = b
    base = compute_eer(va[la == 1], va[la == 0]) - compute_eer(vb[lb == 1], vb[lb == 0])
    speakers = sorted(set(aa.tolist()) | set(ba.tolist()) | set(ab.tolist()) | set(bb.tolist()))
    mapping = {speaker: i for i, speaker in enumerate(speakers)}
    a1 = np.array([mapping[x] for x in aa]); a2 = np.array([mapping[x] for x in ba])
    b1 = np.array([mapping[x] for x in ab]); b2 = np.array([mapping[x] for x in bb])
    rng = np.random.default_rng(seed)
    diffs: list[float] = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(speakers), size=len(speakers))
        mask = np.zeros(len(speakers), dtype=bool); mask[pick] = True
        def one(tr):
            values, labels, i1, i2 = tr
            selected = mask[i1] & mask[i2]
            if np.sum(selected & (labels == 1)) < 2 or np.sum(selected & (labels == 0)) < 2:
                return None
            return compute_eer(values[selected & (labels == 1)], values[selected & (labels == 0)])
        ea, eb = one((va, la, a1, a2)), one((vb, lb, b1, b2))
        if ea is not None and eb is not None and not (math.isnan(ea) or math.isnan(eb)):
            diffs.append(ea - eb)
    if len(diffs) < 10:
        return base, float("nan"), float("nan"), float("nan")
    arr = np.asarray(diffs)
    p = min(1.0, 2.0 * min((1 + np.sum(arr <= 0)) / (len(arr) + 1),
                            (1 + np.sum(arr >= 0)) / (len(arr) + 1)))
    return base, float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)), float(p)


def holm(values: list[float]) -> list[float]:
    arr = np.asarray(values, dtype=np.float64)
    result = np.full(len(arr), np.nan)
    valid = int(np.sum(~np.isnan(arr)))
    order = np.argsort(np.where(np.isnan(arr), np.inf, arr))
    previous = 0.0
    rank = 0
    for idx in order:
        if np.isnan(arr[idx]):
            continue
        value = max(previous, min(1.0, (valid - rank) * arr[idx]))
        result[idx] = value
        previous, rank = value, rank + 1
    return result.tolist()


def fmt(value: Any) -> Any:
    if isinstance(value, (float, np.floating)):
        if math.isnan(float(value)):
            return ""
        return f"{float(value):.4f}"
    return "" if value is None else value


def load_run(run_dir: Path) -> tuple[dict, list[dict], dict[tuple[str, str], list[tuple[str, str, np.ndarray]]]]:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    records = [json.loads(line) for line in (run_dir / "raw.jsonl").read_text(encoding="utf-8").splitlines()]
    embeddings: dict[tuple[str, str], list[tuple[str, str, np.ndarray]]] = {}
    for line in (run_dir / "embeddings.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        embeddings.setdefault((row["split"], row["condition"]), []).append(
            (row["turn_id"], row["speaker_id"], np.asarray(row["vector"], dtype=np.float64))
        )
    return manifest, records, embeddings


def calculate(run_dir: Path) -> tuple[list[dict], list[dict], list[str]]:
    manifest, records, embeddings = load_run(run_dir)
    cfg = manifest["config"]
    conditions = list(cfg["conditions"])
    seed = int(cfg.get("seed", 0))
    scoring = cfg.get("scoring", {})
    attack_modes = list(scoring.get("s1_attack_modes", ["ignorant", "lazy_informed", "semi_informed"]))
    max_diff = int(scoring.get("s1_max_diff_pairs", 3000))
    eer_boot = int(scoring.get("eer_bootstrap_n", 400))
    # Run U2 independently; retain the stored value only for mismatch diagnostics.
    predict_u2(records, conditions)
    mismatches = [
        f"U2 {r.get('condition')} {r.get('dialogue_id')}: "
        f"{r.get('u2_pred')!r} != {r.get('_recomputed_u2_pred')!r}"
        for r in records if r.get("split") == "test"
        and r.get("u2_pred") is not None
        and r.get("u2_pred") != r.get("_recomputed_u2_pred")
    ]

    trials: dict[tuple[str, str], tuple] = {}
    s1_summary: dict[str, dict[str, dict]] = {c: {} for c in conditions}
    for condition in conditions:
        test_rows = embeddings.get(("test", condition), [])
        train_rows = embeddings.get(("train", condition), [])
        for mode in attack_modes:
            if mode == "ignorant":
                left, right = test_rows, embeddings.get(("test", "A"), [])
            elif mode == "lazy_informed":
                left, right = test_rows, test_rows
            elif mode == "semi_informed":
                if len(train_rows) < 8 or len({x[1] for x in train_rows}) < 2:
                    continue
                W = fit_lda(
                    np.vstack([x[2] for x in train_rows]),
                    [x[1] for x in train_rows],
                    int(scoring.get("semi_max_dim", 32)),
                )
                left = [(u, s, (v.reshape(1, -1) @ W).reshape(-1)) for u, s, v in test_rows]
                right = left
            elif mode in {"semi_informed_plda", "semi_informed_adapted"}:
                if len(train_rows) < 8 or len({x[1] for x in train_rows}) < 2 or not test_rows:
                    continue
                model = fit_plda(
                    np.vstack([x[2] for x in train_rows]),
                    [x[1] for x in train_rows],
                    int(scoring.get("semi_max_dim", 32)),
                )
                tri = build_plda_trials(test_rows, test_rows, model, max_diff, seed)
                if tri[0].size == 0:
                    continue
                trials[(condition, mode)] = tri
                eer, lo, hi = bootstrap_eer(*tri, n_boot=eer_boot, seed=seed + 17)
                s1_summary[condition][mode] = {"eer": eer, "ci_low": lo, "ci_high": hi}
                continue
            else:
                continue
            if not left or not right:
                continue
            tri = build_trials(left, right, max_diff, seed)
            if tri[0].size == 0:
                continue
            trials[(condition, mode)] = tri
            eer, lo, hi = bootstrap_eer(*tri, n_boot=eer_boot, seed=seed + 17)
            s1_summary[condition][mode] = {
                "eer": eer, "ci_low": lo, "ci_high": hi,
            }

    metric_rows: list[dict] = []
    test_records = [r for r in records if r.get("split") == "test" and r.get("error") is None]
    for condition in conditions:
        rows = [r for r in test_records if r.get("condition") == condition]
        values: list[float] = []
        clusters: list[str] = []
        full = partial = gold_total = 0
        for rec in rows:
            for leak in rec.get("leaks", []):
                value = 0.0 if leak.get("leak_type") == "none" else 1.0
                values.append(value)
                clusters.append(leak.get("speaker_id") or rec.get("dialogue_id", ""))
                gold_total += 1
                if leak.get("leak_type") == "full":
                    full += 1
                elif leak.get("leak_type") == "partial":
                    partial += 1
        mean, lo, hi = cluster_ci(values, clusters, seed=7)
        over = sum(float(r.get("over_redaction_s", 0.0)) for r in rows)
        non_target = sum(float(r.get("non_target_s", 0.0)) for r in rows)
        cer_errors = sum(int(r.get("cer_errors", 0)) for r in rows)
        cer_ref = sum(int(r.get("cer_ref_len", 0)) for r in rows)
        causes: dict[str, int] = {}
        for rec in rows:
            for key, value in (rec.get("e1_causes") or {}).items():
                causes[key] = causes.get(key, 0) + int(value)
        leaks_total = sum(causes.values())
        u2_n = sum(1 for r in rows if r.get("_recomputed_u2_pred") is not None)
        u2_ok = sum(1 for r in rows if r.get("_recomputed_u2_pred") == r.get("u2_true"))
        s1 = s1_summary.get(condition, {})
        row: dict[str, Any] = {
            "condition": condition, "n_dialogues": len(rows), "n_gold": gold_total,
            "l1": mean, "l1_ci_low": lo, "l1_ci_high": hi,
            "l1_full": full / gold_total if gold_total else float("nan"),
            "l1_partial": partial / gold_total if gold_total else float("nan"),
            "l1_n_full": full, "l1_n_partial": partial,
            "r1": sum(int(r.get("r1_matched", 0)) for r in rows) / gold_total if gold_total else float("nan"),
            "o1": over / max(1e-9, non_target), "u1": cer_errors / max(1, cer_ref),
            "u2_acc": u2_ok / u2_n if u2_n else float("nan"), "u2_n": u2_n,
            "e1_total": leaks_total,
            "e1_asr_error": causes.get("asr_error", 0) / leaks_total if leaks_total else float("nan"),
            "e1_detection_miss": causes.get("detection_miss", 0) / leaks_total if leaks_total else float("nan"),
            "e1_time_alignment_error": causes.get("time_alignment_error", 0) / leaks_total if leaks_total else float("nan"),
            "e1_other": causes.get("other", 0) / leaks_total if leaks_total else float("nan"),
        }
        for mode in ("ignorant", "lazy_informed", "semi_informed",
                     "semi_informed_plda", "semi_informed_adapted"):
            result = s1.get(mode)
            row[f"s1_{mode}_eer"] = result["eer"] if result else float("nan")
            row[f"s1_{mode}_ci_low"] = result["ci_low"] if result else float("nan")
            row[f"s1_{mode}_ci_high"] = result["ci_high"] if result else float("nan")
        strongest = next((m for m in ("semi_informed", "lazy_informed", "ignorant") if m in s1), None)
        row["s1_strongest_mode"] = strongest
        row["s1_strongest_eer"] = s1[strongest]["eer"] if strongest else float("nan")
        metric_rows.append(row)

    comparisons: list[dict] = []
    def item_values(a: str, b: str) -> tuple[list[float], list[float], list[str]]:
        av, bv, cl = [], [], []
        for rec_a in [r for r in test_records if r.get("condition") == a]:
            rec_b = next((r for r in test_records if r.get("condition") == b and r.get("dialogue_id") == rec_a.get("dialogue_id")), None)
            if rec_b is None:
                continue
            by_a = {x.get("item_id"): x for x in rec_a.get("leaks", [])}
            by_b = {x.get("item_id"): x for x in rec_b.get("leaks", [])}
            for item, leak_a in by_a.items():
                leak_b = by_b.get(item)
                if leak_b is None:
                    continue
                av.append(0.0 if leak_a.get("leak_type") == "none" else 1.0)
                bv.append(0.0 if leak_b.get("leak_type") == "none" else 1.0)
                cl.append(leak_a.get("speaker_id") or rec_a.get("dialogue_id", ""))
        return av, bv, cl

    if "D1" in conditions and "B" in conditions:
        a, b, cl = item_values("D1", "B")
        if a:
            diff, lo, hi, p = paired_cluster(a, b, cl, seed=seed + 31,
                                             n_boot=int(scoring.get("bootstrap_n", 1000)))
            comparisons.append({"id": "L1_D1_vs_B", "metric": "L1", "a": "D1", "b": "B",
                                "estimate_a": np.mean(a), "estimate_b": np.mean(b),
                                "diff": diff, "ci_low": lo, "ci_high": hi, "p_raw": p,
                                "note": "주 비교 1 (짝지은 항목, 화자 단위 부트스트랩)"})
    primary_mode = "semi_informed" if "semi_informed" in attack_modes else (
        "lazy_informed" if "lazy_informed" in attack_modes else None)
    if primary_mode and ("D1", primary_mode) in trials and ("C", primary_mode) in trials:
        diff, lo, hi, p = paired_eer(trials[("D1", primary_mode)], trials[("C", primary_mode)], eer_boot, seed + 47)
        comparisons.append({"id": "S1_D1_vs_C", "metric": f"S1(EER, {primary_mode})", "a": "D1", "b": "C",
                            "estimate_a": compute_eer(trials[("D1", primary_mode)][0][trials[("D1", primary_mode)][1] == 1],
                                                       trials[("D1", primary_mode)][0][trials[("D1", primary_mode)][1] == 0]),
                            "estimate_b": compute_eer(trials[("C", primary_mode)][0][trials[("C", primary_mode)][1] == 1],
                                                       trials[("C", primary_mode)][0][trials[("C", primary_mode)][1] == 0]),
                            "diff": diff, "ci_low": lo, "ci_high": hi, "p_raw": p,
                            "note": "주 비교 2 (화자 재표집, EER 차이)"})
    for a_name, b_name, suffix, seed_offset in (("D1", "D2", "D2", 53),):
        if a_name in conditions and b_name in conditions:
            av, bv, cl = item_values(a_name, b_name)
            if av:
                diff, lo, hi, p = paired_cluster(
                    av, bv, cl, seed=seed + seed_offset,
                    n_boot=int(scoring.get("bootstrap_n", 1000)),
                )
                comparisons.append({"id": "L1_D1_vs_D2", "metric": "L1", "a": a_name, "b": b_name,
                                    "estimate_a": np.mean(av), "estimate_b": np.mean(bv),
                                    "diff": diff, "ci_low": lo, "ci_high": hi, "p_raw": p,
                                    "note": "탐색적: 처리 순서 효과"})
        if primary_mode and (a_name, primary_mode) in trials and (b_name, primary_mode) in trials:
            diff, lo, hi, p = paired_eer(trials[(a_name, primary_mode)], trials[(b_name, primary_mode)], eer_boot, seed + 59)
            ta, tb = trials[(a_name, primary_mode)], trials[(b_name, primary_mode)]
            comparisons.append({"id": "S1_D1_vs_D2", "metric": f"S1(EER, {primary_mode})", "a": a_name, "b": b_name,
                                "estimate_a": compute_eer(ta[0][ta[1] == 1], ta[0][ta[1] == 0]),
                                "estimate_b": compute_eer(tb[0][tb[1] == 1], tb[0][tb[1] == 0]),
                                "diff": diff, "ci_low": lo, "ci_high": hi, "p_raw": p,
                                "note": "탐색적: 처리 순서 효과"})
    primary = [c for c in comparisons if c["id"] in {"L1_D1_vs_B", "S1_D1_vs_C"}]
    adjusted = holm([float(c["p_raw"]) for c in primary])
    for c, value in zip(primary, adjusted):
        c["p_holm"] = value
    for c in comparisons:
        c.setdefault("p_holm", None)
    return metric_rows, comparisons, mismatches


def write_csv(path: Path, header: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for row in rows:
            writer.writerow([fmt(row.get(col)) for col in header])


def compare_csv(original: Path, generated: Path, tolerance: float) -> list[str]:
    with original.open("r", encoding="utf-8-sig", newline="") as f:
        orig_rows = list(csv.reader(f))
    with generated.open("r", encoding="utf-8-sig", newline="") as f:
        new_rows = list(csv.reader(f))
    differences: list[str] = []
    if len(orig_rows) != len(new_rows):
        differences.append(f"{original.name}: 행 수 {len(orig_rows)} != {len(new_rows)}")
    for r, (old, new) in enumerate(zip(orig_rows, new_rows)):
        if len(old) != len(new):
            differences.append(f"{original.name}:{r + 1}: 열 수 불일치")
            continue
        for c, (a, b) in enumerate(zip(old, new)):
            if a == b:
                continue
            try:
                if a == "" or b == "" or abs(float(a) - float(b)) > tolerance:
                    differences.append(f"{original.name}:{r + 1}:{c + 1}: {a!r} != {b!r}")
            except ValueError:
                differences.append(f"{original.name}:{r + 1}:{c + 1}: {a!r} != {b!r}")
    return differences


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="독립 metrics/comparisons 재계산")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--tolerance", type=float, default=1e-9)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    run_dir = Path(args.run_dir)
    try:
        metrics, comparisons, mismatches = calculate(run_dir)
    except Exception as exc:
        print(f"재계산 실패: {type(exc).__name__}: {exc}")
        return 1
    target = run_dir / "recomputed"
    if args.write:
        target.mkdir(exist_ok=True)
        write_csv(target / "metrics.csv", METRIC_COLS, metrics)
        write_csv(target / "comparisons.csv", COMPARISON_COLS, comparisons)
    else:
        target = run_dir
        temp = run_dir / ".recomputed_tmp"
        temp.mkdir(exist_ok=True)
        write_csv(temp / "metrics.csv", METRIC_COLS, metrics)
        write_csv(temp / "comparisons.csv", COMPARISON_COLS, comparisons)
        target = temp
    differences = compare_csv(run_dir / "metrics.csv", target / "metrics.csv", args.tolerance)
    differences += compare_csv(run_dir / "comparisons.csv", target / "comparisons.csv", args.tolerance)
    if mismatches:
        print("U2 저장값과 독립 재계산값 차이:")
        print("\n".join(f"- {m}" for m in mismatches))
        differences.extend(mismatches)
    if args.write is False:
        for name in ("metrics.csv", "comparisons.csv"):
            try:
                (run_dir / ".recomputed_tmp" / name).unlink()
            except FileNotFoundError:
                pass
        try:
            (run_dir / ".recomputed_tmp").rmdir()
        except OSError:
            pass
    if differences:
        print(f"불일치 {len(differences)}건 (tolerance={args.tolerance})")
        print("\n".join(f"- {d}" for d in differences[:100]))
        return 1
    print("재계산 일치: metrics.csv, comparisons.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
