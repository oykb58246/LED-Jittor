"""Summarize E0/E1/E2 metrics and calculate CSA/OMNR gains."""

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RATIOS = ("100", "250", "300")
EXPECTED_COUNTS = {"100": 29, "250": 29, "300": 35}
PROXY_METRICS = {
    "E0": {
        ratio: PROJECT_ROOT / f"artifacts/logs/e0_{ratio}_metrics.json" for ratio in RATIOS
    },
    "E1": {
        ratio: PROJECT_ROOT / f"artifacts/logs/e1_{ratio}_metrics.json" for ratio in RATIOS
    },
    "E2": {
        ratio: PROJECT_ROOT / f"artifacts/logs/led_formal_{ratio}_metrics.json"
        for ratio in RATIOS
    },
}


def metric_paths_for_set(metric_set: str) -> dict:
    metric_set = str(metric_set).lower()
    if metric_set == "proxy":
        return PROXY_METRICS
    if metric_set == "official_ptrqc":
        return {
            model_name: {
                ratio: PROJECT_ROOT
                / f"artifacts/logs/official_{model_name.lower()}_{ratio}_metrics.json"
                for ratio in RATIOS
            }
            for model_name in ("E0", "E1", "E2")
        }
    if metric_set == "paper_long":
        return {
            model_name: {
                ratio: PROJECT_ROOT
                / f"artifacts/paper_long/logs/{model_name.lower()}_{ratio}_metrics.json"
                for ratio in RATIOS
            }
            for model_name in ("E0", "E1", "E2")
        }
    raise ValueError(
        f"Unknown metric set '{metric_set}', choose proxy/official_ptrqc/paper_long"
    )


def load_metrics(path: Path, *, expected_count: int) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Metrics file not found: {path}")
    metrics = json.loads(path.read_text(encoding="utf-8"))
    for key in ("count", "psnr", "ssim"):
        if key not in metrics:
            raise ValueError(f"{path} is missing '{key}'")
    if int(metrics["count"]) != expected_count:
        raise ValueError(
            f"{path} contains {metrics['count']} samples; expected {expected_count}"
        )
    return {
        "count": int(metrics["count"]),
        "psnr": float(metrics["psnr"]),
        "ssim": float(metrics["ssim"]),
    }


def _weighted_metrics(ratio_metrics: Iterable[dict]) -> dict:
    rows = list(ratio_metrics)
    count = sum(row["count"] for row in rows)
    return {
        "count": count,
        "psnr": sum(row["count"] * row["psnr"] for row in rows) / count,
        "ssim": sum(row["count"] * row["ssim"] for row in rows) / count,
    }


def build_summary(metrics: Dict[str, Dict[str, dict]]) -> dict:
    models = {}
    for model_name in ("E0", "E1", "E2"):
        ratio_rows = {ratio: dict(metrics[model_name][ratio]) for ratio in RATIOS}
        ratio_rows["weighted"] = _weighted_metrics(ratio_rows.values())
        models[model_name] = ratio_rows

    gains = {}
    for gain_name, left, right in (("CSA", "E1", "E0"), ("OMNR", "E2", "E1")):
        gains[gain_name] = {}
        for ratio in (*RATIOS, "weighted"):
            gains[gain_name][ratio] = {
                "psnr": models[left][ratio]["psnr"] - models[right][ratio]["psnr"],
                "ssim": models[left][ratio]["ssim"] - models[right][ratio]["ssim"],
            }
    return {"models": models, "gains": gains}


def render_markdown(
    summary: dict,
    *,
    ratios: Iterable[str] = RATIOS,
    setting_label: str = "当前缩小设置",
) -> str:
    lines = [
        "# LED E0-E2 消融实验结果",
        "",
        "> 所有模型使用相同数据、随机种子、crop、网络宽度和官方独立验证划分。E2 额外训练零初始化 OMNR 500 步，与论文微调流程一致。",
        "",
    ]
    for ratio in ratios:
        title = "按 93 张图像加权平均" if ratio == "weighted" else f"{ratio}×"
        lines.extend(
            [
                f"## {title}",
                "",
                "| 设置 | PSNR / dB | SSIM |",
                "| --- | ---: | ---: |",
            ]
        )
        for model_name in ("E0", "E1", "E2"):
            row = summary["models"][model_name][ratio]
            lines.append(f"| {model_name} | {row['psnr']:.4f} | {row['ssim']:.4f} |")
        csa = summary["gains"]["CSA"][ratio]
        omnr = summary["gains"]["OMNR"][ratio]
        lines.extend(
            [
                f"| CSA：E1-E0 | {csa['psnr']:.4f} | {csa['ssim']:.4f} |",
                f"| OMNR：E2-E1 | {omnr['psnr']:.4f} | {omnr['ssim']:.4f} |",
                "",
            ]
        )
    lines.extend(
        [
            "## 判读规则",
            "",
            f"- `E1-E0 > 0`：CSA 在{setting_label}下带来正向提升。",
            f"- `E2-E1 > 0`：OMNR 在{setting_label}下带来正向提升。",
            "- 若某个倍率没有提升，应如实记录并结合训练规模、噪声近似和结果图分析，不能删改实验。",
            "",
        ]
    )
    return "\n".join(lines)


def run(output_json: Path, output_markdown: Path, *, metric_set: str = "proxy") -> dict:
    metric_paths = metric_paths_for_set(metric_set)
    metrics = {
        model_name: {
            ratio: load_metrics(path, expected_count=EXPECTED_COUNTS[ratio])
            for ratio, path in ratio_paths.items()
        }
        for model_name, ratio_paths in metric_paths.items()
    }
    summary = build_summary(metrics)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_markdown.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    setting_label = "论文尺度设置" if metric_set == "paper_long" else "当前缩小设置"
    output_markdown.write_text(
        render_markdown(
            summary,
            ratios=(*RATIOS, "weighted"),
            setting_label=setting_label,
        ),
        encoding="utf-8",
    )
    print(f"summary json: {output_json}")
    print(f"summary markdown: {output_markdown}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize LED E0/E1/E2 ablation metrics")
    parser.add_argument(
        "--metric-set",
        choices=("proxy", "official_ptrqc", "paper_long"),
        default="proxy",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--output-markdown",
        type=Path,
        default=None,
    )
    args = parser.parse_args()
    suffix = "" if args.metric_set == "proxy" else f"_{args.metric_set}"
    output_json = args.output_json or PROJECT_ROOT / f"artifacts/logs/ablation_summary{suffix}.json"
    output_markdown = args.output_markdown or PROJECT_ROOT.parent / f"05_实验记录/消融实验结果表{suffix}.md"
    run(output_json, output_markdown, metric_set=args.metric_set)


if __name__ == "__main__":
    main()
