"""Lightweight cross-repository audit of the Nancy Grace Roman integration.

Audits all four Roman integration pillars in a single pass (<5s, zero secrets):
1. Live NASA Roman public S3 archive reachability & new 2027 science program detection.
2. Synthetic Agora (World B) epistemic graph & embassy progress (EMP-362, EMP-361, DOSSIER-355/356).
3. Universe Knowledge (Academy) Roman grounding, outbox dossiers, and advisory queue.
4. World C (`colony_lib`) Roman benchmarks & arcsec scale-guard smoke check.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

S3_LIST_URL = "https://stpubdata.s3.amazonaws.com/?list-type=2&delimiter=/&prefix=roman/public/"
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}

# Exact 53 commissioning program directories live on s3://stpubdata/roman/public/ as of 2026-12-29
BASELINE_COMMISSIONING_PROGRAMS = frozenset({
    "1006", "1007", "1008", "1009", "1012", "1013", "1014", "1015", "1016", "1017",
    "1018", "1019", "1020", "1023", "1024", "1025", "1026", "1028", "1029", "1031",
    "1032", "1033", "1034", "1035", "1036", "1037", "1039", "1040", "1041", "1042",
    "1043", "1047", "1048", "1049", "1051", "1052", "1053", "1054", "1055", "1059",
    "1060", "1061", "1062", "1083", "1084", "1085", "1086", "1087", "1088", "1089",
    "1092", "1093", "1096",
})

ROMAN_KEYWORDS = (
    "dossier-355", "dossier_355", "dossier-356", "dossier_356",
    "roman_cosmic_web", "roman_openuniverse_truth", "roman_time_domain",
    "alpha_complex_filtration", "hlwas", "hltds",
    "nancy grace roman", "openuniverse2024", "openuniverse", "roman-theory-lab",
    "roman space telescope", "roman wfi", "roman-hlwas", "landauer dark energy",
)

OUTBOX_KEYWORDS = ("nancy grace roman", "hlwas", "hltds", "openuniverse2024", "roman_cosmic_web")


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _resolve_candidate(env_var: str, candidates: List[Path]) -> Optional[Path]:
    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        p = Path(env_val).expanduser().resolve()
        if p.exists():
            return p
    for cand in candidates:
        if cand.exists():
            return cand.resolve()
    return None


def audit_s3_archive(skip_s3: bool = False) -> Dict[str, Any]:
    if skip_s3:
        return {"status": "SKIPPED", "reason": "--skip-s3 flag supplied"}
    try:
        req = urllib.request.Request(S3_LIST_URL, headers={"User-Agent": "roman-theory-lab-audit/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            http_status = resp.status
            body = resp.read()
        root = ET.fromstring(body)
        prefixes = sorted({
            el.text.rstrip("/").split("/")[-1]
            for el in root.findall(".//s3:CommonPrefixes/s3:Prefix", S3_NS)
            if el.text
        })
        new_programs = sorted(set(prefixes) - BASELINE_COMMISSIONING_PROGRAMS)
        missing_baseline = sorted(BASELINE_COMMISSIONING_PROGRAMS - set(prefixes))
        return {
            "status": "OK" if http_status == 200 and len(prefixes) > 0 else "WARN",
            "http_status": http_status,
            "program_count": len(prefixes),
            "baseline_count": len(BASELINE_COMMISSIONING_PROGRAMS),
            "new_2027_science_programs": new_programs,
            "missing_baseline_programs": missing_baseline,
        }
    except Exception as exc:
        return {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}


def _node_matches_roman(nid: str, node: Dict[str, Any]) -> bool:
    if nid in {"EMP-361", "EMP-362"}:
        return True
    blob = " ".join([
        nid,
        str(node.get("title", "")),
        str(node.get("summary", "")),
        str(node.get("artifact_path", "")),
        " ".join(str(t) for t in (node.get("tags") or [])),
        " ".join(str(p) for p in (node.get("parents") or [])),
    ]).lower()
    return any(kw in blob for kw in ROMAN_KEYWORDS)


def audit_synthetic_agora() -> Dict[str, Any]:
    parent = _repo_root().parent
    agora_dir = _resolve_candidate("SYNTHETIC_AGORA_PATH", [parent / "synthetic-agora"])
    if not agora_dir:
        return {"status": "NOT_PRESENT", "path": None}

    shared_dir = agora_dir / "instances" / "shared_agora"
    kg_path = shared_dir / "knowledge_graph.json"
    inbox_dir = shared_dir / "embassy" / "inbox"
    outbox_dir = shared_dir / "embassy" / "outbox"
    reports_dir = shared_dir / "world_c" / "reports"

    result: Dict[str, Any] = {
        "status": "OK",
        "path": str(agora_dir),
        "tracked_nodes": [],
        "roman_node_count": 0,
        "inbox_dossiers": [],
        "outbox_roman_treaties": [],
        "world_c_roman_reports": 0,
        "arcsec_guard_hits": [],
    }

    if kg_path.exists():
        data = json.loads(kg_path.read_text(encoding="utf-8"))
        nodes: Dict[str, Dict[str, Any]] = data.get("nodes", {})
        children_map: Dict[str, List[str]] = {}
        for nid, node in nodes.items():
            for pid in node.get("parents") or []:
                children_map.setdefault(str(pid), []).append(nid)

        matched_ids = sorted(nid for nid, node in nodes.items() if _node_matches_roman(nid, node))
        result["roman_node_count"] = len(matched_ids)
        for nid in matched_ids:
            node = nodes[nid]
            verifs = node.get("verifications") or []
            endorse_fams = sorted({
                str(v.get("verifier_family") or v.get("verifier_instance") or "?")
                for v in verifs if str(v.get("verdict", "")).lower() == "endorse"
            })
            refute_fams = sorted({
                str(v.get("verifier_family") or v.get("verifier_instance") or "?")
                for v in verifs if str(v.get("verdict", "")).lower() == "refute"
            })
            inconc_fams = sorted({
                str(v.get("verifier_family") or v.get("verifier_instance") or "?")
                for v in verifs if str(v.get("verdict", "")).lower() == "inconclusive"
            })
            result["tracked_nodes"].append({
                "id": nid,
                "status": node.get("status", "UNKNOWN"),
                "author": node.get("author_instance", "?"),
                "title": str(node.get("title", ""))[:80],
                "verifications": len(verifs),
                "endorse_families": endorse_fams,
                "refute_families": refute_fams,
                "inconclusive_families": inconc_fams,
                "children": sorted(children_map.get(nid, [])),
            })
    else:
        result["status"] = "WARN"
        result["error"] = "knowledge_graph.json missing"

    if inbox_dir.is_dir():
        result["inbox_dossiers"] = sorted(
            f.name for f in inbox_dir.iterdir()
            if f.is_file() and re.search(r"dossier[-_](?:355|356)|roman|dossier[-_]rtl", f.name, re.IGNORECASE)
        )

    if outbox_dir.is_dir():
        for f in sorted(outbox_dir.iterdir()):
            if not f.is_file() or f.suffix.lower() not in {".md", ".json"}:
                continue
            low_name = f.name.lower()
            hit = bool(re.search(r"roman|dossier[-_](?:355|356)|emp[-_](?:361|362)|hlwas|hltds|dossier[-_]rtl", low_name))
            if not hit and f.stat().st_size <= 250_000:
                txt = f.read_text(encoding="utf-8", errors="ignore").lower()
                hit = any(k in txt for k in ("emp-361", "emp-362", "dossier-355", "dossier-356", "dossier_355", "dossier_356", "nancy grace roman"))
            if hit:
                result["outbox_roman_treaties"].append(f.name)

    if reports_dir.is_dir():
        guard_pat = re.compile(r"tangent-plane|axis ptp < 10\.0|arcsec.*scale|EMP-361", re.IGNORECASE)
        for f in sorted(reports_dir.glob("*.md")):
            try:
                txt = f.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            low = txt.lower()
            if any(k in low for k in ("roman_cosmic_web", "roman_openuniverse_truth", "roman_time_domain", "hlwas", "alpha_complex_filtration")):
                result["world_c_roman_reports"] += 1
                if guard_pat.search(txt):
                    result["arcsec_guard_hits"].append(f.name)

    return result


def audit_univers_knowledge() -> Dict[str, Any]:
    parent = _repo_root().parent
    uk_dir = _resolve_candidate(
        "UNIVERS_KNOWLEDGE_PATH",
        [parent / "univers-knowledge", Path("C:/Users/ninic/project/universe-knowledge")],
    )
    if not uk_dir:
        return {"status": "NOT_PRESENT", "path": None}

    kb_dir = uk_dir / "knowledge_base"
    outbox_dir = kb_dir / "embassy" / "outbox"
    adv_path = kb_dir / "logs" / "advisory_queue.jsonl"

    roman_dossiers: List[str] = []
    if outbox_dir.is_dir():
        for f in sorted(outbox_dir.glob("*.md")):
            if f.name.startswith("DOSSIER-RTL-"):
                roman_dossiers.append(f.name)
                continue
            try:
                txt = f.read_text(encoding="utf-8", errors="ignore").lower()
                if any(k in txt for k in OUTBOX_KEYWORDS):
                    roman_dossiers.append(f.name)
            except OSError:
                continue

    recent_roman_kb: List[str] = []
    if kb_dir.is_dir():
        md_files = [
            f for f in kb_dir.rglob("*.md")
            if "embassy" not in f.parts and f.stat().st_size <= 500_000
        ]
        md_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for f in md_files[:40]:
            try:
                txt = f.read_text(encoding="utf-8", errors="ignore").lower()
                if any(k in txt for k in OUTBOX_KEYWORDS):
                    recent_roman_kb.append(str(f.relative_to(uk_dir)).replace("\\", "/"))
            except OSError:
                continue

    pending_roman_advisory: List[str] = []
    total_pending = 0
    if adv_path.is_file():
        for line in adv_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            status = str(obj.get("status", "")).lower()
            if status in {"pending", "open", "unanswered"}:
                total_pending += 1
                blob = json.dumps(obj).lower()
                if any(k in blob for k in ("roman", "hlwas", "hltds", "openuniverse", "landauer", "alpha_complex")):
                    pending_roman_advisory.append(str(obj.get("id", "?")))

    return {
        "status": "OK",
        "path": str(uk_dir),
        "outbox_roman_dossiers": roman_dossiers,
        "recent_roman_kb_files": recent_roman_kb[:10],
        "pending_advisory_total": total_pending,
        "pending_roman_advisory_ids": pending_roman_advisory,
    }


def audit_world_c() -> Dict[str, Any]:
    parent = _repo_root().parent
    wc_dir = _resolve_candidate("WORLD_C_PATH", [parent / "world_c"])
    if not wc_dir:
        return {"status": "NOT_PRESENT", "path": None}

    data_dir = wc_dir / "colony_lib" / "datasets" / "data"
    expected_rows = {
        "roman_cosmic_web.csv": 600,
        "roman_openuniverse_truth.csv": 1200,
        "roman_time_domain.csv": 320,
    }
    files_status: Dict[str, Any] = {}
    ok = True
    for fname, exp in expected_rows.items():
        fpath = data_dir / fname
        if not fpath.is_file():
            files_status[fname] = {"exists": False, "rows": 0, "expected": exp}
            ok = False
        else:
            lines = fpath.read_text(encoding="utf-8", errors="ignore").splitlines()
            rows = max(0, len(lines) - 1)
            files_status[fname] = {"exists": True, "rows": rows, "expected": exp, "bytes": fpath.stat().st_size}
            if rows != exp:
                ok = False

    prov_path = data_dir / "roman_benchmarks_provenance.json"
    files_status["roman_benchmarks_provenance.json"] = {
        "exists": prov_path.is_file(),
        "bytes": prov_path.stat().st_size if prov_path.is_file() else 0,
    }
    if not prov_path.is_file():
        ok = False

    alpha_smoke = "SKIPPED"
    guard_smoke = "SKIPPED"
    try:
        wc_str = str(wc_dir)
        if wc_str not in sys.path:
            sys.path.insert(0, wc_str)
        import numpy as np
        from colony_lib.datasets import load_dataset
        from colony_lib.datasets.roman_nulls import evaluate_roman_topology_against_nulls
        from colony_lib.morphospace.topology import alpha_complex_filtration

        ds_2d = load_dataset("roman_cosmic_web")
        ac = alpha_complex_filtration(ds_2d.point_cloud[:12], n_steps=8)
        assert "betti_0" in ac and "betti_1" in ac and "betti_2" in ac and "euler_char" in ac
        alpha_smoke = "OK"

        # Confirm degree-unit coords trigger the < 10" arcsec scale guard
        df = load_dataset("roman_cosmic_web", as_dataframe=True)
        bad_coords = np.column_stack([df["ra_deg"].to_numpy(), df["dec_deg"].to_numpy()])
        try:
            evaluate_roman_topology_against_nulls(bad_coords, n_nulls=2)
            guard_smoke = "FAIL_DID_NOT_RAISE"
            ok = False
        except ValueError:
            guard_smoke = "OK"
    except Exception as exc:
        alpha_smoke = f"ERROR: {type(exc).__name__}: {exc}"
        guard_smoke = "ERROR"
        ok = False

    return {
        "status": "OK" if ok else "WARN",
        "path": str(wc_dir),
        "files": files_status,
        "alpha_complex_smoke": alpha_smoke,
        "arcsec_guard_smoke": guard_smoke,
    }


def evaluate_todo_readiness(s3: Dict[str, Any], ag: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Evaluate readiness of the remaining Roman integration milestones."""
    parent = _repo_root().parent
    items: List[Dict[str, Any]] = []

    # 1. Graduate Roman colony_lib benchmarks & COLONY_LIB_API.md to evolution_sandbox (World A)
    ev_dir = _resolve_candidate("EVOLUTION_SANDBOX_PATH", [parent / "evolution_sandbox"])
    world_a_synced = False
    if ev_dir:
        ev_api = ev_dir / "instances" / "shared_space" / "COLONY_LIB_API.md"
        if ev_api.is_file():
            world_a_synced = "roman_cosmic_web" in ev_api.read_text(encoding="utf-8", errors="ignore")

    tracked_nodes = ag.get("tracked_nodes") or []
    canon_nodes = [n["id"] for n in tracked_nodes if str(n.get("status", "")).upper() == "CANON_VERIFIED"]
    treaties = ag.get("outbox_roman_treaties") or []
    best_quorum_label = "no Roman nodes yet"
    if tracked_nodes:
        ranked = sorted(tracked_nodes, key=lambda n: len(n.get("endorse_families") or []), reverse=True)
        top = ranked[0]
        best_quorum_label = f"{top['id']} endorse quorum {len(top.get('endorse_families') or [])}/2 ({', '.join(top.get('endorse_families') or []) or 'none'})"

    if world_a_synced:
        items.append({
            "id": "WORLD_A_GRADUATION",
            "title": "Graduate Roman benchmarks & COLONY_LIB_API.md to evolution_sandbox (World A)",
            "status": "DONE",
            "detail": "roman_cosmic_web already present in World A COLONY_LIB_API.md.",
            "action": "",
        })
    elif canon_nodes or treaties:
        items.append({
            "id": "WORLD_A_GRADUATION",
            "title": "Graduate Roman benchmarks & COLONY_LIB_API.md to evolution_sandbox (World A)",
            "status": "READY_TO_IMPLEMENT",
            "detail": f"Canon nodes: {', '.join(canon_nodes) or 'none'}; treaties: {', '.join(treaties) or 'none'}.",
            "action": "Notify user in Items Needing Approval: Roman node ratified CANON_VERIFIED in Agora — ready to sync Roman COLONY_LIB_API.md and dossiers into evolution_sandbox (World A).",
        })
    else:
        items.append({
            "id": "WORLD_A_GRADUATION",
            "title": "Graduate Roman benchmarks & COLONY_LIB_API.md to evolution_sandbox (World A)",
            "status": "WAITING",
            "detail": f"Awaiting first CANON_VERIFIED Roman node / treaty in Agora ({best_quorum_label}).",
            "action": "",
        })

    # Check resonance_campaigns.py for RC-3 / RC-4 implementation markers
    rc_file = _repo_root() / "src" / "roman_theory_lab" / "resonance_campaigns.py"
    rc_text = rc_file.read_text(encoding="utf-8", errors="ignore") if rc_file.is_file() else ""
    new_2027 = s3.get("new_2027_science_programs") or []
    sci_ops_open = datetime.now(timezone.utc) >= datetime(2027, 1, 2, tzinfo=timezone.utc)

    # 2. Campaign RC-3: Holographic Acceleration Scale a_0 ≈ cH_0/6 (HLWAS Weak Lensing Shear)
    if "run_campaign_rc3" in rc_text:
        items.append({
            "id": "CAMPAIGN_RC3",
            "title": "Campaign RC-3: Holographic Acceleration Scale a0 ≈ cH0/6 (HLWAS Weak Lensing)",
            "status": "DONE",
            "detail": "run_campaign_rc3 found in resonance_campaigns.py.",
            "action": "",
        })
    elif new_2027 or sci_ops_open:
        reason = f"new S3 programs: {', '.join(new_2027)}" if new_2027 else "2027-01-02 UTC science operations date reached"
        items.append({
            "id": "CAMPAIGN_RC3",
            "title": "Campaign RC-3: Holographic Acceleration Scale a0 ≈ cH0/6 (HLWAS Weak Lensing)",
            "status": "READY_TO_IMPLEMENT",
            "detail": f"Trigger active ({reason}).",
            "action": "Notify user in Items Needing Approval: 2027 Roman Science Operations window open / new S3 programs detected — ready to implement Campaign RC-3 (HLWAS weak-lensing tangential shear).",
        })
    else:
        items.append({
            "id": "CAMPAIGN_RC3",
            "title": "Campaign RC-3: Holographic Acceleration Scale a0 ≈ cH0/6 (HLWAS Weak Lensing)",
            "status": "WAITING",
            "detail": "Awaiting 2027-01-01 NASA Roman science operations / new S3 HLWAS shear releases (OpenUniverse2024 mock pipeline available earlier on request).",
            "action": "",
        })

    # 3. Campaign RC-4: PBH / Dark Matter & High-z Halo Assembly (GBTDS + HLWAS Deep Near-IR)
    if "run_campaign_rc4" in rc_text:
        items.append({
            "id": "CAMPAIGN_RC4",
            "title": "Campaign RC-4: PBH / Dark Matter & High-z Halo Assembly (GBTDS + HLWAS Deep Near-IR)",
            "status": "DONE",
            "detail": "run_campaign_rc4 found in resonance_campaigns.py.",
            "action": "",
        })
    elif new_2027:
        items.append({
            "id": "CAMPAIGN_RC4",
            "title": "Campaign RC-4: PBH / Dark Matter & High-z Halo Assembly (GBTDS + HLWAS Deep Near-IR)",
            "status": "READY_TO_IMPLEMENT",
            "detail": f"New 2027 S3 programs detected: {', '.join(new_2027)}.",
            "action": "Notify user in Items Needing Approval: New 2027 Roman S3 programs detected — ready to inspect GBTDS/HLWAS tiles and implement Campaign RC-4.",
        })
    else:
        items.append({
            "id": "CAMPAIGN_RC4",
            "title": "Campaign RC-4: PBH / Dark Matter & High-z Halo Assembly (GBTDS + HLWAS Deep Near-IR)",
            "status": "WAITING",
            "detail": "Awaiting first 2027 GBTDS / deep HLWAS program directories beyond the 53 commissioning baseline on s3://stpubdata/roman/public/.",
            "action": "",
        })

    return items


def render_markdown(report: Dict[str, Any]) -> str:
    s3 = report["s3_archive"]
    ag = report["synthetic_agora"]
    uk = report["univers_knowledge"]
    wc = report["world_c"]

    lines: List[str] = [
        f"## Nancy Grace Roman Integration Audit ({report['generated_utc']})",
        "",
        "### 1. Live NASA Roman Public S3 Archive",
        f"- **Status:** `{s3['status']}`",
    ]
    if s3.get("program_count") is not None:
        lines.append(
            f"- **Programs on `s3://stpubdata/roman/public/`:** `{s3['program_count']}` "
            f"(commissioning baseline: `{s3['baseline_count']}`, HTTP `{s3.get('http_status')}`)"
        )
        new_p = s3.get("new_2027_science_programs") or []
        miss_p = s3.get("missing_baseline_programs") or []
        if new_p:
            lines.append(f"- **NEW_2027_SCIENCE_PROGRAMS ({len(new_p)}):** `{', '.join(new_p)}`")
        else:
            lines.append("- **NEW_2027_SCIENCE_PROGRAMS:** None beyond the 53 commissioning baseline.")
        if miss_p:
            lines.append(f"- **Missing baseline programs ({len(miss_p)}):** `{', '.join(miss_p)}`")
    elif s3.get("error"):
        lines.append(f"- **Error:** `{s3['error']}`")
    elif s3.get("reason"):
        lines.append(f"- **Note:** {s3['reason']}")

    lines.extend(["", "### 2. Synthetic Agora (World B) Roman Epistemic & Embassy Status"])
    lines.append(f"- **Status:** `{ag['status']}`" + (f" (`{ag['path']}`)" if ag.get("path") else ""))
    if ag["status"] in {"OK", "WARN"}:
        lines.append(f"- **Matched Roman nodes:** `{ag['roman_node_count']}`")
        lines.append(f"- **Inbox dossiers:** `{', '.join(ag['inbox_dossiers']) or 'none'}`")
        lines.append(
            f"- **Outbox ratified Roman treaties (World A graduation):** "
            f"`{', '.join(ag['outbox_roman_treaties']) or 'none'}`"
        )
        lines.append(
            f"- **World C Roman reports:** `{ag['world_c_roman_reports']}` "
            f"| **Arcsec-guard hits:** `{', '.join(ag['arcsec_guard_hits']) or 'none'}`"
        )
        if ag["tracked_nodes"]:
            lines.extend([
                "",
                "| Node | Status | Author | Verifs | Endorse Families | Refute Families | Children | Title |",
                "|---|---|---|---|---|---|---|---|",
            ])
            for n in ag["tracked_nodes"]:
                lines.append(
                    f"| `{n['id']}` | `{n['status']}` | `{n['author']}` | {n['verifications']} | "
                    f"`{', '.join(n['endorse_families']) or '-'}` | `{', '.join(n['refute_families']) or '-'}` | "
                    f"`{', '.join(n['children']) or '-'}` | {n['title'].replace('|', '/')} |"
                )

    lines.extend(["", "### 3. Universe Knowledge (Academy) Roman Grounding"])
    lines.append(f"- **Status:** `{uk['status']}`" + (f" (`{uk['path']}`)" if uk.get("path") else ""))
    if uk["status"] == "OK":
        lines.append(f"- **Outbox Roman L3 dossiers ({len(uk['outbox_roman_dossiers'])}):** `{', '.join(uk['outbox_roman_dossiers']) or 'none'}`")
        lines.append(f"- **Recent KB files mentioning Roman ({len(uk['recent_roman_kb_files'])}):** `{', '.join(uk['recent_roman_kb_files']) or 'none'}`")
        lines.append(
            f"- **Pending advisory queue:** `{uk['pending_advisory_total']}` total "
            f"(Roman-related: `{', '.join(uk['pending_roman_advisory_ids']) or 'none'}`)"
        )

    lines.extend(["", "### 4. World C (`colony_lib`) Roman Benchmarks"])
    lines.append(f"- **Status:** `{wc['status']}`" + (f" (`{wc['path']}`)" if wc.get("path") else ""))
    if wc.get("files"):
        for fname, info in wc["files"].items():
            if "rows" in info:
                lines.append(f"- `{fname}`: exists=`{info['exists']}`, rows=`{info['rows']}` (expected `{info['expected']}`)")
            else:
                lines.append(f"- `{fname}`: exists=`{info['exists']}`, bytes=`{info['bytes']}`")
        lines.append(f"- **Alpha-complex smoke test:** `{wc['alpha_complex_smoke']}`")
        lines.append(f"- **Arcsec scale-guard test:** `{wc['arcsec_guard_smoke']}`")

    todos = report.get("todo_readiness") or []
    if todos:
        lines.extend(["", "### 5. Next To-Do Milestone Readiness & Action Triggers"])
        ready_items = [t for t in todos if t.get("status") == "READY_TO_IMPLEMENT"]
        for t in ready_items:
            lines.append(f"> **[ACTION TRIGGER — ADD TO ITEMS NEEDING APPROVAL]** `{t['id']}` — {t['action']}")
        if ready_items:
            lines.append("")
        lines.append("| Milestone | Status | Details |")
        lines.append("|---|---|---|")
        for t in todos:
            lines.append(f"| `{t['id']}` — {t['title']} | `{t['status']}` | {t['detail'].replace('|', '/')} |")

    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Audit Nancy Grace Roman integration across all repositories.")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of Markdown.")
    parser.add_argument("--skip-s3", action="store_true", help="Skip live NASA Roman S3 HTTP check.")
    parser.add_argument("--output", type=str, default="", help="Optional file path to write report.")
    args = parser.parse_args(argv)

    s3_res = audit_s3_archive(skip_s3=args.skip_s3)
    ag_res = audit_synthetic_agora()
    uk_res = audit_univers_knowledge()
    wc_res = audit_world_c()
    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "s3_archive": s3_res,
        "synthetic_agora": ag_res,
        "univers_knowledge": uk_res,
        "world_c": wc_res,
        "todo_readiness": evaluate_todo_readiness(s3_res, ag_res),
    }

    text = json.dumps(report, indent=2) if args.json else render_markdown(report)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    print(text)

    if report["s3_archive"]["status"] == "ERROR":
        return 1
    if report["world_c"]["status"] == "WARN":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
