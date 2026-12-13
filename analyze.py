"""Recompute a Markdown summary of the public, single-slot workflow measurements."""
import csv
import sys
from pathlib import Path
from statistics import median

DATA = Path(__file__).parent / "data" / "attempts.csv"
TASKS = {"S": "小", "M": "中", "L": "大"}
ARMS = {"A": "单会话", "B": "拆分串行", "Q": "单槽交错"}


def load_rows(path=DATA):
    rows = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            for k, v in row.items():
                if k not in {"batch", "task", "arm", "actual_cost"}:
                    row[k] = None if v == "" else int(v)
            key = tuple(row[k] for k in ("batch", "task", "rep", "arm"))
            if key in seen:
                raise ValueError(f"Duplicate run {key}")
            seen.add(key)
            if row["task"] not in TASKS or row["arm"] not in ARMS:
                raise ValueError(f"Unknown observation {key}")
            if row["cached_tokens"] > row["input_tokens"]:
                raise ValueError(f"Invalid cache count {key}")
            if row["checks_passed"] > row["checks_total"] or row["checks_total"] <= 0:
                raise ValueError(f"Invalid test count {key}")
            ok = row["checks_passed"] == row["checks_total"] and bool(row["returned"])
            if row["delivered"] != int(ok):
                raise ValueError(f"Inconsistent delivery {key}")
            rows.append(row)
    return rows


def projected_ms(row):
    """Ideal two-lane replay. Only the initial, independent worktree branches overlap."""
    if row["batch"] != "worktree" or row["task"] != "S" or row["arm"] != "B":
        return None
    if row["overlap_ms"] != 0 or not row["delivered"]:
        return None
    if any(not row.get(k) or row[k] < 0 for k in ("lead_calls", "peer_calls", "lead_ms", "peer_ms")):
        return None
    left, right = row["lead_ms"], row["peer_ms"]
    remaining = row["elapsed_ms"] - left - right
    if remaining < 0 or remaining < row["repair_ms"]:
        raise ValueError("Serial timeline is inconsistent")
    return remaining + max(left, right)


def paired(rows):
    """Pairs are joined by batch, task and replicate. Q can never become a projected run."""
    small = {(r["rep"], r["arm"]): r for r in rows
             if r["batch"] == "worktree" and r["task"] == "S"}
    for rep in sorted({i for i, _ in small}):
        a, b = small.get((rep, "A")), small.get((rep, "B"))
        if not a or not a["delivered"] or not b:
            continue
        c = projected_ms(b)
        if c is not None:
            yield rep, a, b, c


def report(rows):
    out = [
        "# 已观测的执行结果与关键路径估算",
        "",
        "以下所有实测时长都含失败和返修。表内合格要求末轮全部检查通过且会话正常收尾。",
        "Token 取输入加输出，输入已包括命中缓存的部分。两个批次单独汇总。",
        "",
        "| 批次 | 任务 | 路线 | 尝试 | 首过 | 合格 | 中位秒 | 中位 Token | 副分支零调用 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for batch in sorted({r["batch"] for r in rows}):
        for task, label in TASKS.items():
            for arm, name in ARMS.items():
                group = [r for r in rows if (r["batch"], r["task"], r["arm"]) == (batch, task, arm)]
                if not group:
                    continue
                first = sum(r["first_ok"] for r in group)
                passed = sum(r["delivered"] for r in group)
                ms = median(r["elapsed_ms"] for r in group)
                tokens = median(r["input_tokens"] + r["output_tokens"] for r in group)
                empty = "—" if arm == "A" else sum(r["peer_calls"] == 0 for r in group)
                out.append(f"| {batch} | {label} | {arm} {name} | {len(group)} | {first} | "
                           f"{passed} | {ms/1000:.3f} | {tokens:,} | {empty} |")
    out.extend([
        "",
        "Q 共用单槽。项目会话可重叠，模型请求排队。pilot 含重复施工和额度耗尽，"
        "保留冻结时的判定。口径限制见 [数据说明](data/README.md)。",
        "",
        "## 小任务的理想双路估算",
        "",
        "仅使用 worktree 批次中两支实际执行、可独立开展且 A 和 B 都交付合格的配对。"
        "计时单位为秒。最后一列为正表示假设条件下的净节省。",
        "",
        "| 轮次 | A 实测 | B 实测 | 分支一 | 分支二 | 不重叠部分 | C 估算 | B−A | B−C | A−C |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    sample = []
    for i, single, serial, c in paired(rows):
        a, b = single["elapsed_ms"], serial["elapsed_ms"]
        x, y = serial["lead_ms"], serial["peer_ms"]
        sample.append((a, b, x, y, b-x-y, c, b-a, b-c, a-c))
        out.append(f"| {i} | " + " | ".join(f"{v/1000:.3f}" for v in sample[-1]) + " |")
    if sample:
        med = [median(col) for col in zip(*sample)]
        out.append("| 中位数 | " + " | ".join(f"{v/1000:.3f}" for v in med) + " |")
        out.extend([
            "",
            f"有效配对 {len(sample)} 轮。逐轮计算 A/C 后取中位数为 "
            f"{median(r[0]/r[5] for r in sample):.2f} 倍。"
            "假设两支可同时开始、各自速度不变且无新增争用，其他耗时照计。"
            "C 复用 B 的轨迹，没有新增实测样本。不能据此给出现有单槽机器的并发加速比。",
        ])
    else:
        out.extend(["", "没有符合约束的配对，无法估算。"])
    out.extend([
        "",
        "## 成本与人工投入",
        "",
        f"共 {len(rows)} 次尝试，模型回执 {sum(r['calls'] for r in rows):,} 次，"
        f"请求上限拦截 {sum(r['rejected'] for r in rows)} 次，"
        f"用户补充指令 {sum(r['user_followups'] for r in rows)} 次。"
        "未测量现金成本、电量、人工主动分钟和注意力负担，未观察交付后重开率。",
    ])
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    sys.stdout.write(report(load_rows()))
