"""Read-only remote metadata audit. Does not download/execute optimizer code."""
import argparse
import json
from pathlib import Path
import subprocess
from urllib.request import Request, urlopen

REPOS = {
    "transformers": ("huggingface/transformers", "v5.3.0"),
    "peft": ("huggingface/peft", "v0.18.1"),
    "accelerate": ("huggingface/accelerate", "v1.12.0"),
    "SOAP": ("nikhilvyas/SOAP", None), "Muon": ("KellerJordan/Muon", None),
    "Shampoo": ("facebookresearch/optimizers", None),
    "LoRA-RITE": ("gkevinyen5418/LoRA-RITE", None),
    "RiemanianFinetune": ("Bogachevv/RiemanianFinetune", None),
    "PoLoRA": ("nikhilgsh/polora", None),
    "lm-evaluation-harness": ("EleutherAI/lm-evaluation-harness", None),
}


def get(url):
    with urlopen(Request(url, headers={"User-Agent": "ultraopt-source-audit"}), timeout=30) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1]/"reports/source_audit.json")
    args = parser.parse_args()
    from datetime import datetime, timezone
    report = {"audit_date": datetime.now(timezone.utc).date().isoformat(),
              "external_optimizer_code_executed_by_audit": False, "repositories": {}, "hf": {}}
    for label, (repo, tag) in REPOS.items():
        item = {"url": f"https://github.com/{repo}", "requested_ref": tag or "HEAD"}
        try:
            refs = [f"refs/tags/{tag}", f"refs/tags/{tag}^{{}}"] if tag else ["HEAD"]
            rows = subprocess.check_output(["git", "ls-remote", item["url"]+".git", *refs], text=True, timeout=60).strip().splitlines()
            if not rows:
                raise ValueError("requested tag does not exist")
            item["commit"] = next((r.split()[0] for r in rows if r.endswith("^{}")), rows[0].split()[0])
            try:
                license_info = get(f"https://api.github.com/repos/{repo}/license?ref={item['commit']}")
                item["license"] = license_info.get("license", {}).get("spdx_id", "NOASSERTION")
                item["license_url"] = license_info.get("html_url")
            except Exception as error:
                item["license_error"] = str(error)
        except Exception as error:
            item["error"] = str(error)
        report["repositories"][label] = item
        print(label, item.get("commit", item.get("error")), flush=True)
    for repo, kind in (("Qwen/Qwen2.5-0.5B", "models"), ("Qwen/Qwen2.5-1.5B", "models"),
                       ("HuggingFaceFW/fineweb-edu", "datasets")):
        try:
            data = get(f"https://huggingface.co/api/{kind}/{repo}")
            report["hf"][repo] = {"revision": data["sha"], "license": data.get("cardData", {}).get("license"), "url": f"https://huggingface.co/{'' if kind == 'models' else 'datasets/'}{repo}"}
        except Exception as error:
            report["hf"][repo] = {"error": str(error)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
