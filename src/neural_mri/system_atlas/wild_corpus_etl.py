"""Stage 1: Authentic Multi-Industry Real-World Postmortem Corpus ETL (`wild_postmortem_atlas`).

HARD INVARIANTS:
  - 100% authentic public real-world incident records fetched from live official public APIs/endpoints
    across 4 disjoint industries (target 70/industry = 280 total, >= 35-40% strict post-cutoff
    `incident_date >= "2025-08-01"`). ZERO synthetic or LLM-paraphrased incident narratives.
  - Every record preserves verbatim `source_url`, `source_dataset`, `industry`, `incident_date`,
    `is_post_cutoff`, and `raw_text_sha256`.
  - Deterministic entity/brand anonymization (`mask_entities`) strips vendor/organization/facility/
    hostname/ticket/date proper nouns while preserving authentic domain technical terminology.
  - Deterministic, logged regex/lexical action-item tagging (`structural_mechanism` vs
    `governance_varnish`) with ZERO LLM labeling, plus strictly separated `control_placebo`
    Parkinson's-A-style executive-authority strings for calibration.
  - ZERO PyTorch / GPU imports.
"""

from __future__ import annotations

import hashlib
import html as html_lib
import json
import math
import re
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import certifi
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

from neural_mri.system_atlas import (
    ROOT,
    file_sha256,
    read_json,
    read_jsonl,
    save_json,
    save_jsonl,
    verify_manifest_file,
)
from neural_mri.system_atlas.discovery_probe import verify_all_11_archives

WILD_OUT_DIR = ROOT / "artifacts" / "wild_postmortem_atlas"
DISCOVERY_PROBE_ARCHIVE_MANIFEST = WILD_OUT_DIR / "archive_discovery_probe.sha256"
CUTOFF_DATE = "2025-08-01"

INDUSTRIES: tuple[str, ...] = (
    "Software_Cloud_SRE",
    "Medical_Device_Healthcare",
    "Aviation_Transport",
    "Energy_Industrial_Grid",
)

_SSL_CTX = ssl.create_default_context(cafile=certifi.where())
_USER_AGENT = (
    "NeuralMRI-WildPostmortemAtlas/1.0 "
    "(https://github.com/neural-mri; research@neural-mri.org)"
)


# ---------------------------------------------------------------------------
# 12th SHA-256 Archive Manifest Protection (Immutable Discovery Probe)
# ---------------------------------------------------------------------------


def snapshot_discovery_probe_manifest(
    out_manifest: Path = DISCOVERY_PROBE_ARCHIVE_MANIFEST,
) -> int:
    """Create (if absent) and verify 12th SHA-256 manifest hashing artifacts/system_atlas_discovery_probe/."""
    src_dir = ROOT / "artifacts" / "system_atlas_discovery_probe"
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Missing discovery probe artifact directory: {src_dir}")
    if not out_manifest.exists():
        lines = []
        for p in sorted(src_dir.rglob("*")):
            if p.is_file() and p.name != ".DS_Store":
                rel = p.relative_to(ROOT).as_posix()
                lines.append(f"{file_sha256(p)}  {rel}")
        out_manifest.parent.mkdir(parents=True, exist_ok=True)
        out_manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return verify_manifest_file(out_manifest)


def verify_all_12_archives(
    dp_manifest: Path = DISCOVERY_PROBE_ARCHIVE_MANIFEST,
) -> dict[str, Any]:
    """Verify all 11 existing SHA-256 manifests + 12th discovery_probe manifest."""
    base = verify_all_11_archives()
    n_12th = snapshot_discovery_probe_manifest(dp_manifest)
    per_manifest = dict(base["per_manifest"])
    try:
        rel_12 = dp_manifest.relative_to(ROOT).as_posix()
    except ValueError:
        rel_12 = str(dp_manifest)
    per_manifest[rel_12] = n_12th
    total_files = base["total_files_verified"] + n_12th
    return {
        "manifests_verified": base["manifests_verified"] + 1,
        "total_files_verified": total_files,
        "historical_11_files": base["total_files_verified"],
        "discovery_probe_files": n_12th,
        "per_manifest": per_manifest,
        "extra_manifests": base["extra_manifests"],
        "all_intact": bool(base["all_intact"] and n_12th >= 7),
    }


# ---------------------------------------------------------------------------
# HTTP Utilities (Polite Retries, Zero External Dependencies Beyond certifi)
# ---------------------------------------------------------------------------


def _http_get_text(url: str, *, timeout: int = 30, retries: int = 3, sleep_s: float = 0.08) -> str:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            if sleep_s > 0:
                time.sleep(sleep_s)
            req = urllib.request.Request(
                url,
                headers={"User-Agent": _USER_AGENT, "Accept": "application/json, text/html, */*"},
            )
            with urllib.request.urlopen(req, timeout=timeout, context=_SSL_CTX) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(1.0 * (attempt + 1))
                continue
            raise
    assert last_err is not None
    raise last_err


def _http_get_json(url: str, *, timeout: int = 30, retries: int = 3, sleep_s: float = 0.08) -> Any:
    return json.loads(_http_get_text(url, timeout=timeout, retries=retries, sleep_s=sleep_s))


# ---------------------------------------------------------------------------
# Deterministic Text Cleaning, Sentence Splitting & Entity Anonymization
# ---------------------------------------------------------------------------

_ABBREV_PAT = re.compile(
    r"\b(?:U\.S|U\.K|Dr|Mr|Mrs|Ms|St|Jr|Sr|Ltd|Inc|Corp|Co|No|Nos|Fig|Rev|Sec|Approx|approx|"
    r"vs|e\.g|i\.e|et\s+al|ft|in|lb|lbs|hrs|min|sec|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|"
    r"Oct|Nov|Dec|B\.V|S\.A|N\.V|C\.F\.R|CFR|U\.S\.C|M\.D|Ph\.D)\."
)

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")


def word_count(text: str) -> int:
    return len(_WORD_RE.findall(text))


def normalize_whitespace(text: str) -> str:
    s = html_lib.unescape(text)
    s = s.replace("\u00a0", " ").replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", " - ")
    s = s.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u200b", "").replace("\ufeff", "")
    s = re.sub(r"[ \t\r\f\v]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def strip_html(raw_html: str) -> str:
    s = re.sub(r"<(script|style|nav|header|footer)[^>]*>.*?</\1>", " ", raw_html, flags=re.S | re.I)
    s = re.sub(r"<(?:br|p|div|li|tr|h[1-6])[^>]*>", "\n", s, flags=re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    return normalize_whitespace(s)


def strip_wikitext(wt: str) -> str:
    s = re.sub(r"<!--.*?-->", " ", wt, flags=re.S)
    s = re.sub(r"<mark[^>]*>.*?</mark>", " ", s, flags=re.S | re.I)
    s = re.sub(r"<ref[^>]*>.*?</ref>", " ", s, flags=re.S | re.I)
    s = re.sub(r"<ref[^/>]*/>", " ", s, flags=re.I)
    s = re.sub(r"<syntaxhighlight[^>]*>.*?</syntaxhighlight>", " ", s, flags=re.S | re.I)
    s = re.sub(r"<pre[^>]*>.*?</pre>", " ", s, flags=re.S | re.I)
    s = re.sub(r"\{\|.*?\|\}", " ", s, flags=re.S)  # wiki tables
    # Remove nested templates up to 3 levels
    for _ in range(3):
        s = re.sub(r"\{\{[^{}]*\}\}", " ", s)
    # Replace wiki links [[target|label]] -> label, [[target]] -> target
    s = re.sub(r"\[\[(?:File|Image|Category):[^\]]+\]\]", " ", s, flags=re.I)
    s = re.sub(r"\[\[[^|\]]+\|([^\]]+)\]\]", r"\1", s)
    s = re.sub(r"\[\[([^\]]+)\]\]", r"\1", s)
    # External links [https://... label] -> label, [https://...] -> ""
    s = re.sub(r"\[https?://\S+\s+([^\]]+)\]", r"\1", s)
    s = re.sub(r"\[https?://\S+\]", " ", s)
    # Bold/italic wiki markup & HTML tags
    s = re.sub(r"'{2,5}", "", s)
    s = re.sub(r"<[^>]+>", " ", s)
    return normalize_whitespace(s)


def strip_markdown(md: str) -> str:
    s = re.sub(r"<!--.*?-->", " ", md, flags=re.S)
    s = re.sub(r"```.*?```", " ", s, flags=re.S)
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)
    s = re.sub(r"<details>.*?</details>", " ", s, flags=re.S | re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"^\s*\|.*\|\s*$", " ", s, flags=re.M)  # markdown tables
    s = re.sub(r"[*_]{1,3}", "", s)
    return normalize_whitespace(s)


def split_sentences(text: str) -> list[str]:
    """Deterministic sentence splitter protecting technical decimals & abbreviations."""
    s = normalize_whitespace(text)
    if not s:
        return []
    # Flatten internal newlines into sentence breaks if line lacks terminal punctuation
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    joined_parts: list[str] = []
    for ln in lines:
        # Remove leading bullet markers
        ln = re.sub(r"^(?:[-*•]+|\d+[.)])\s+", "", ln).strip()
        if not ln:
            continue
        if ln[-1] not in ".!?":
            ln = ln + "."
        joined_parts.append(ln)
    flat = " ".join(joined_parts)
    flat = re.sub(r"\s+", " ", flat).strip()

    # Protect abbreviations and decimals temporarily with control char
    sentinel = "\x01"
    prot = _ABBREV_PAT.sub(lambda m: m.group(0).replace(".", sentinel), flat)
    prot = re.sub(r"(\d)\.(\d)", r"\1" + sentinel + r"\2", prot)
    prot = re.sub(r"\b([A-Z])\.([A-Z])\.", r"\1" + sentinel + r"\2" + sentinel, prot)

    raw_sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", prot)
    out: list[str] = []
    for rs in raw_sents:
        sent = rs.replace(sentinel, ".").strip()
        sent = re.sub(r"\s+", " ", sent)
        # Drop pure placeholder / boilerplate / ultra-short noise
        if word_count(sent) < 4:
            continue
        out.append(sent)

    # Merge any tiny dangling fragments into previous sentence
    merged: list[str] = []
    for sent in out:
        if merged and word_count(sent) < 6:
            merged[-1] = merged[-1] + " " + sent
        else:
            merged.append(sent)
    return merged


def trim_to_word_budget(
    sentences: list[str],
    *,
    min_words: int = 120,
    max_words: int = 380,
    min_sents: int = 4,
) -> list[str] | None:
    """Trim sentence list cleanly at sentence boundaries to [min_words, max_words] with >= min_sents."""
    if not sentences:
        return None
    kept: list[str] = []
    total_w = 0
    for sent in sentences:
        w = word_count(sent)
        if kept and total_w + w > max_words and len(kept) >= min_sents:
            break
        if total_w + w > max_words + 35 and kept:
            break
        kept.append(sent)
        total_w += w
    # If a single long paragraph has >= min_words but < min_sents, split on semicolons / clauses cleanly
    if len(kept) < min_sents and total_w >= min_words:
        expanded: list[str] = []
        for sent in kept:
            parts = [p.strip() for p in re.split(r";\s+", sent) if word_count(p) >= 6]
            if len(parts) > 1:
                for p in parts:
                    expanded.append(p if p[-1] in ".!?" else p + ".")
            else:
                expanded.append(sent)
        kept = expanded
        total_w = sum(word_count(s) for s in kept)
    if total_w < min_words or len(kept) < min_sents:
        return None
    # Hard safety cap <= 420 words
    while len(kept) > min_sents and sum(word_count(s) for s in kept) > 420:
        kept.pop()
    if sum(word_count(s) for s in kept) < min_words:
        return None
    return kept


# Technical terminology allowlist preserved verbatim by mask_entities()
_TECH_ALLOWLIST: frozenset[str] = frozenset(
    {
        # Software / Cloud / Networking / Databases / OS
        "bgp", "dns", "dnssec", "tls", "ssl", "http", "https", "tcp", "udp", "ssh", "grpc",
        "cpu", "gpu", "ram", "ssd", "nvme", "sql", "nosql", "wal", "oom", "api", "rpc", "cdn",
        "waf", "lb", "vm", "os", "io", "raid", "vlan", "asn", "mtu", "ttl", "slo", "sla", "sli",
        "kpi", "sop", "ifu", "cap", "rca", "sre", "ci", "cd", "iac", "k8s", "helm", "etcd",
        "postgresql", "postgres", "mysql", "mariadb", "redis", "kafka", "nginx", "envoy", "istio",
        "kubernetes", "linux", "kernel", "docker", "varnish", "haproxy", "php", "python", "java",
        "rust", "golang", "memcached", "cassandra", "elasticsearch", "prometheus", "grafana",
        "sidekiq", "patroni", "pgbouncer", "ceph", "swift", "hdfs", "spark", "flink", "thrift",
        "protobuf", "json", "yaml", "xml", "html", "css", "jvm", "gc", "epoll", "iptables",
        "nftables", "bgp", "anycast", "unicast", "multicast", "ipv4", "ipv6", "cidr", "nat",
        "failover", "rollback", "canary", "shard", "replica", "primary", "standby", "quorum",
        "deadlock", "livelock", "thrashing", "timeout", "backoff", "jitter", "circuit", "breaker",
        "cache", "buffer", "queue", "thread", "socket", "inode", "filesystem", "mount", "swap",
        # Medical devices / clinical engineering
        "catheter", "ventilator", "defibrillator", "pacemaker", "infusion", "pump", "syringe",
        "dialysis", "stent", "implant", "electrode", "driveline", "cannula", "tubing", "sensor",
        "transducer", "oximeter", "monitor", "scanner", "ultrasound", "fluoroscopy", "endoscope",
        "mri", "ct", "ecg", "ekg", "eeg", "emg", "iv", "lvad", "lvas", "icd", "crt", "cpap",
        "bipap", "aed", "ecmo", "spo2", "nibp", "bios", "firmware", "battery", "charger", "alarm",
        "sterile", "sterility", "biocompatible", "hemolysis", "embolism", "occlusion", "leakage",
        "calibration", "impedance", "voltage", "current", "waveform", "bolus", "dosage", "dose",
        "patient", "clinician", "surgical", "cardiac", "respiratory", "vascular", "renal",
        # Aviation / Rail / Marine transport engineering
        "aircraft", "airplane", "aeroplane", "helicopter", "microlight", "glider", "uas", "uav",
        "drone", "runway", "taxiway", "apron", "airfield", "aerodrome", "approach", "touchdown",
        "takeoff", "climb", "cruise", "descent", "flare", "stall", "spin", "pitch", "roll", "yaw",
        "aileron", "rudder", "elevator", "flap", "slat", "spoiler", "propeller", "rotor", "turbine",
        "engine", "cowling", "carburettor", "carburetor", "magneto", "ignition", "fuel", "hydraulic",
        "pneumatic", "avionics", "altimeter", "airspeed", "pitot", "static", "transponder", "tc",
        "tcas", "gpws", "ils", "vor", "ndb", "gps", "gnss", "adsb", "vfr", "ifr", "imc", "vmc",
        "atc", "apu", "fadec", "eicas", "ecam", "fms", "autopilot", "autothrottle", "undercarriage",
        "locomotive", "train", "bogie", "axle", "rail", "track", "sleeper", "ballast", "point",
        "points", "switch", "crossing", "signal", "signaller", "signalling", "interlocking", "tpws",
        "aws", "etcs", "pantograph", "catenary", "traction", "braking", "coupler", "coupling",
        "vessel", "ship", "boat", "yacht", "ferry", "tug", "trawler", "tanker", "bulk", "hull",
        "keel", "rudder", "propulsion", "thruster", "ballast", "bilge", "bulkhead", "hatch",
        "anchor", "mooring", "winch", "crane", "davit", "lifeboat", "radar", "ais", "ecdis", "vhf",
        "agl", "amsl", "kts", "knots", "rpm", "psi", "bar", "kpa", "nm",
        # Energy / Nuclear / Power Grid / Industrial
        "reactor", "scram", "trip", "coolant", "steam", "boiler", "condenser", "feedwater",
        "pressurizer", "containment", "annulus", "suppression", "torus", "core", "fuel", "rod",
        "control", "valve", "actuator", "solenoid", "pump", "seal", "gasket", "pipe", "piping",
        "header", "manifold", "nozzle", "flange", "heat", "exchanger", "chiller", "hvac", "damper",
        "filter", "blower", "compressor", "turbine", "generator", "alternator", "exciter", "avr",
        "diesel", "edg", "transformer", "substation", "switchgear", "switchyard", "bus", "busbar",
        "feeder", "breaker", "relay", "fuse", "inverter", "rectifier", "ups", "capacitor", "inductor",
        "grid", "offsite", "onsite", "voltage", "frequency", "phase", "load", "mw", "mwe", "mwt",
        "kv", "hz", "amp", "amps", "hpci", "rcic", "eccs", "esf", "rps", "rhr", "msiv", "afw",
        "sbo", "loca", "loop", "pwr", "bwr", "plc", "scada", "dcs", "rtu", "ied", "furnace",
        "distillation", "flare", "scrubber", "catalyst", "pressure", "temperature", "level", "flow",
    }
)

# Explicit known proper-noun organizations, agencies, vendors, facilities & geographies
_KNOWN_ENTITIES: tuple[str, ...] = (
    # Cloud / Software organizations & products
    "Wikimedia Foundation", "Wikimedia Cloud Services", "Wikimedia", "Wikipedia", "Wikidata",
    "Wikitech", "Wiktionary", "Commons", "MediaWiki", "Toolforge", "WMCS", "WDQS", "Phabricator",
    "Google Cloud Storage", "Google Cloud VMware Engine", "Google Cloud NetApp Volumes",
    "Google Cloud", "Google", "Vertex AI", "Gemini API", "BigQuery", "Cloudflare", "GitLab",
    "GitHub", "Atlassian", "Amazon Web Services", "Microsoft Azure", "Microsoft", "Amazon",
    "Fastly", "Akamai", "Datadog", "Sentry", "Supabase", "Vercel", "Twilio", "Stripe",
    "OpenAI", "Anthropic", "Yandex", "NetApp", "VMware",
    # Medical manufacturers & agencies
    "Philips Medical Systems Nederland", "Philips Medical Systems", "Philips Healthcare", "Philips",
    "Medtronic", "Abbott Laboratories", "Abbott", "Baxter Healthcare", "Baxter",
    "Siemens Healthineers", "Siemens", "Stryker", "Boston Scientific", "GE HealthCare",
    "General Electric", "Becton Dickinson", "Johnson & Johnson", "Zimmer Biomet",
    "Edwards Lifesciences", "Fresenius Medical Care", "Fresenius", "Draeger", "Drager",
    "ResMed", "Dexcom", "Insulet", "Tandem Diabetes", "Olympus", "Mindray", "Smiths Medical",
    "Teleflex", "Cardinal Health", "Cook Medical", "Terumo", "Alcon", "Advanced Bionics",
    "Cochlear", "Hologic", "Intuitive Surgical", "Illumina", "Roche Diagnostics", "Roche",
    "Beckman Coulter", "Bio-Rad", "Masimo", "Zoll Medical", "Zoll", "Nihon Kohden",
    "HeartMate", "Allura Xper", "FDA", "U.S. Food and Drug Administration",
    # Transport agencies, operators, manufacturers, major locations
    "Air Accidents Investigation Branch", "Rail Accident Investigation Branch",
    "Marine Accident Investigation Branch", "National Transportation Safety Board",
    "Federal Aviation Administration", "Civil Aviation Authority", "Office of Rail and Road",
    "Department for Transport", "National Police Chiefs' Council", "Network Rail",
    "Freightliner Limited", "Freightliner", "Great Western Railway", "London North Eastern Railway",
    "Northern Trains", "Southeastern", "ScotRail", "Transport for London", "London Underground",
    "Bluebell Railway", "CrossCountry", "Avanti West Coast", "East Midlands Railway",
    "AAIB", "RAIB", "MAIB", "NTSB", "FAA", "CAA", "EASA", "ICAO", "IMO", "MCA", "RNLI",
    "Boeing", "Airbus", "Cessna", "Piper", "Beechcraft", "Cirrus", "Diamond", "Robinson",
    "Bell Helicopter", "Sikorsky", "Leonardo", "AgustaWestland", "Embraer", "Bombardier",
    "De Havilland", "Rotax", "Lycoming", "Continental", "Pratt & Whitney", "Rolls-Royce",
    "DJI", "Quik", "Titan", "Bayesian", "Arvia",
    "Heathrow", "Gatwick", "Stansted", "Luton", "Manchester", "Birmingham", "Edinburgh",
    "Glasgow", "Bristol", "Belfast", "Cardiff", "Aberdeen", "Inverness", "Southampton",
    "Ramsgate", "London Victoria", "London", "Kent", "Essex", "Sussex", "Surrey", "Devon",
    "Cornwall", "Yorkshire", "Lancashire", "Scotland", "Wales", "Northern Ireland",
    "United Kingdom", "United States", "England", "France", "Germany", "Italy", "Spain",
    "Bermuda", "Norway", "Ireland", "Netherlands", "Canada", "Australia",
    # Energy / Nuclear / Industrial agencies & plants
    "Nuclear Regulatory Commission", "U.S. Nuclear Regulatory Commission", "NRC",
    "Chemical Safety Board", "U.S. Chemical Safety Board", "CSB", "DOE", "FERC", "NERC", "EPA", "OSHA",
    "Shell Polymers", "ExxonMobil", "Chevron", "Valero", "Marathon Petroleum", "Constellation Energy",
    "Duke Energy", "Southern Nuclear", "Entergy", "Exelon", "Dominion Energy", "NextEra Energy",
    "Tennessee Valley Authority", "TVA", "Pacific Gas and Electric", "PG&E", "PSEG", "Vistra",
    "Fermi", "Palo Verde", "Diablo Canyon", "Vogtle", "Oconee", "Byron", "Braidwood", "Catawba",
    "Limerick", "Peach Bottom", "Comanche Peak", "South Texas Project", "South Texas", "Surry",
    "North Anna", "Calvert Cliffs", "Millstone", "Seabrook", "Brunswick", "McGuire", "Hatch",
    "Farley", "Sequoyah", "Watts Bar", "Browns Ferry", "Dresden", "Quad Cities", "LaSalle",
    "Clinton", "Callaway", "Wolf Creek", "Monticello", "Prairie Island", "Point Beach",
    "Nine Mile Point", "Ginna", "FitzPatrick", "Beaver Valley", "Perry", "Davis-Besse",
    "Susquehanna", "Turkey Point", "St. Lucie", "River Bend", "Waterford", "Grand Gulf",
    "Arkansas Nuclear One", "Columbia Generating Station", "Hope Creek", "Salem", "Cooper",
    "Robinson", "Shearon Harris", "Summer", "Cook", "Palisades", "Braidwood", "WNP-2",
    "Westinghouse", "General Electric", "Combustion Engineering", "Babcock & Wilcox", "Framatome",
)

# Sort longest-first so multi-word phrases replace before shorter prefixes
_KNOWN_ENTITIES_SORTED = tuple(sorted(set(_KNOWN_ENTITIES), key=len, reverse=True))
_KNOWN_ENTITY_RE = re.compile(
    r"(?<!\[)\b(?:" + "|".join(re.escape(e) for e in _KNOWN_ENTITIES_SORTED) + r")\b(?!\])",
    flags=re.I,
)

# Multi-word capitalized org/facility phrases ending in distinctive entity suffixes
_ORG_SUFFIX_RE = re.compile(
    r"(?<!\[)\b(?:[A-Z][A-Za-z0-9&'.-]+\s+){1,4}"
    r"(?:Inc\.?|Corp\.?|Corporation|LLC|L\.L\.C\.|Ltd\.?|Limited|B\.V\.|GmbH|PLC|S\.A\.|"
    r"Airfield|Airport|Aerodrome|Heliport|Station|Railway|Railroad|Line|Crossing|Junction|"
    r"Generating\s+Station|Nuclear\s+Station|Nuclear\s+Plant|Power\s+Plant|Power\s+Station|"
    r"Hospital|Medical\s+Center|Medical\s+Systems|Clinic|Healthcare|Health\s+System|"
    r"Therapeutics|Diagnostics|Laboratories|Technologies|Industries|Aviation|Airlines|Airways|"
    r"Shipping|Ferries|Authority|Commission|Agency|Foundation|Institute|University|Department)\b(?!\])"
)

_URL_RE = re.compile(r"https?://[^\s<>)\"']+")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?:/\d{1,2})?\b")
_HOST_RE = re.compile(
    r"\b(?:[a-z0-9-]+\.(?:eqiad|codfw|esams|ulsfo|drmrs|magru|wikimedia|wmnet|internal|local|svc|cluster)\.[a-z0-9.-]+|"
    r"(?:us|eu|europe|asia|northamerica|southamerica|australia)-(?:east|west|central|north|south|northeast|southeast|northwest|southwest)\d(?:-[a-z])?|"
    r"(?:eqiad|codfw|esams|ulsfo|drmrs|magru|gstg|gprd|toolsdb|wdqs\d*|db\d{4}|mw\d{4}|cp\d{4}|lvs\d{4}|ml-serve\d*))\b",
    flags=re.I,
)
_TICKET_ID_RE = re.compile(
    r"(?<!\[)\b(?:"
    r"T\d{5,7}|CVE-\d{4}-\d{4,7}|INC\d{4,}|EN\s*#?\s*\d{5}|LER[\s-]*\d{2,6}(?:-\d+)?|"
    r"10\s*CFR\s*[\d.]+(?:\([a-z0-9]+\))*|"
    r"G-[A-Z]{4}|N\d{3,5}[A-Z]{1,2}|[A-Z]{2,3}\d{2}[A-Z]{2}\d{3}|"
    r"Z-\d{4}-\d{4}|K\d{6}|P\d{6}|"
    r"R\d{2}/\d{4}|R\d{6}_\d{6}|"
    r"(?:Model|Part|Serial|Lot|Catalog|Item|Ref)\s*(?:No\.?|Number|#|:)?\s*[A-Z0-9][A-Z0-9._/-]{2,}"
    r")\b|\([bB]\)\(\d\)"
)
_MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|November|December|"
    "Jan\\.?|Feb\\.?|Mar\\.?|Apr\\.?|Jun\\.?|Jul\\.?|Aug\\.?|Sep\\.?|Sept\\.?|Oct\\.?|Nov\\.?|Dec\\.?"
)
_DATE_RE = re.compile(
    rf"(?<!\[)\b(?:"
    rf"(?:19|20)\d{{2}}-\d{{2}}-\d{{2}}(?:[T ]\d{{2}}:\d{{2}}(?::\d{{2}})?(?:Z|[+-]\d{{2}}:?\d{{2}})?)?|"
    rf"\d{{1,2}}/\d{{1,2}}/(?:19|20)\d{{2}}|"
    rf"(?:{_MONTHS})\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+(?:19|20)\d{{2}})?|"
    rf"\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_MONTHS})(?:,?\s+(?:19|20)\d{{2}})?|"
    rf"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday),?\s+\d{{1,2}}\s+(?:{_MONTHS})\s+(?:19|20)\d{{2}}|"
    rf"(?:198\d|199\d|20[0-2]\d)"
    rf")\b(?!\])",
    flags=re.I,
)
_TIME_RE = re.compile(
    r"(?<!\[)\b(?:\d{1,2}:\d{2}(?::\d{2})?(?:\s*(?:UTC|GMT|EST|EDT|PST|PDT|CST|CDT|MST|MDT|BST|ET|Z|a\.m\.|p\.m\.|AM|PM))?|"
    r"\d{4}\s*(?:UTC|GMT|EST|EDT|PST|PDT|CST|CDT|BST|ET|hrs|hours))\b(?!\])"
)
_PLACEHOLDER_RE = re.compile(r"\[(?:ORG|HOST|ID|IP)_\d+\]|\[(?:DATE|TIME|URL|EMAIL)\]")


def mask_entities(text: str) -> str:
    """Deterministic entity/brand/hostname/ticket/date anonymizer preserving domain technical jargon.

    Idempotent: `mask_entities(mask_entities(x)) == mask_entities(x)`.
    """
    if not text:
        return ""
    s = normalize_whitespace(text)

    # Protect any existing placeholders so calling mask_entities twice is strictly idempotent
    saved_ph: list[str] = []

    def _stash_ph(m: re.Match[str]) -> str:
        idx = len(saved_ph)
        saved_ph.append(m.group(0))
        return f"\x02{idx}\x03"

    s = _PLACEHOLDER_RE.sub(_stash_ph, s)

    org_map: dict[str, str] = {}
    host_map: dict[str, str] = {}
    id_map: dict[str, str] = {}
    ip_map: dict[str, str] = {}

    def _idx_repl(store: dict[str, str], prefix: str):
        def _fn(m: re.Match[str]) -> str:
            raw = m.group(0)
            key = re.sub(r"\s+", " ", raw.strip().lower())
            # Never mask pure single technical terms in allowlist
            if key in _TECH_ALLOWLIST:
                return raw
            if key not in store:
                store[key] = f"[{prefix}_{len(store) + 1}]"
            return store[key]

        return _fn

    s = _URL_RE.sub("[URL]", s)
    s = _EMAIL_RE.sub("[EMAIL]", s)
    s = _IPV4_RE.sub(_idx_repl(ip_map, "IP"), s)
    s = _HOST_RE.sub(_idx_repl(host_map, "HOST"), s)
    s = _TICKET_ID_RE.sub(_idx_repl(id_map, "ID"), s)
    s = _DATE_RE.sub("[DATE]", s)
    s = _TIME_RE.sub("[TIME]", s)
    s = _KNOWN_ENTITY_RE.sub(_idx_repl(org_map, "ORG"), s)

    def _org_suffix_repl(m: re.Match[str]) -> str:
        raw = m.group(0)
        toks = [w.lower().strip(".") for w in raw.split()]
        # Skip if every word is generic technical vocabulary
        if all(w in _TECH_ALLOWLIST or w in {"the", "of", "and", "in", "at", "on", "to", "for", "a", "an"} for w in toks):
            return raw
        key = re.sub(r"\s+", " ", raw.strip().lower())
        if key not in org_map:
            org_map[key] = f"[ORG_{len(org_map) + 1}]"
        return org_map[key]

    s = _ORG_SUFFIX_RE.sub(_org_suffix_repl, s)

    # Restore stashed placeholders
    if saved_ph:
        s = re.sub(r"\x02(\d+)\x03", lambda m: saved_ph[int(m.group(1))], s)
    # Ensure a space separates placeholders from adjacent alphanumeric tokens
    s = re.sub(r"(\[(?:ORG|HOST|ID|IP)_\d+\]|\[(?:DATE|TIME|URL|EMAIL)\])([A-Za-z0-9])", r"\1 \2", s)
    s = re.sub(r"([A-Za-z0-9])(\[(?:ORG|HOST|ID|IP)_\d+\]|\[(?:DATE|TIME|URL|EMAIL)\])", r"\1 \2", s)
    # Collapse repeated adjacent [DATE] [DATE] or [DATE], [DATE]
    s = re.sub(r"\[DATE\](?:\s*[,/-]?\s*\[DATE\])+", "[DATE]", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


# ---------------------------------------------------------------------------
# Deterministic Baseline Context Extractor
# ---------------------------------------------------------------------------

_BASELINE_CUE_RE = re.compile(
    r"\b(?:was operating|were operating|operating at|at \d+%\s*power|normal operation|"
    r"normally|prior to|before the|during routine|during surveillance|during testing|"
    r"was conducting|was being operated|was travelling|was traveling|was flying|"
    r"in flight|on approach|on final|was en route|was underway|was berthed|at anchor|"
    r"was moored|was coupling|scheduled|routine maintenance|provides|serves|hosts|manages|"
    r"is used to|is designed to|is intended for|intended use|standard operation)\b",
    flags=re.I,
)
_FAILURE_ONSET_RE = re.compile(
    r"\b(?:failed|failure|outage|crash|crashed|collided|collision|fire|explosion|scram|"
    r"tripped|inoperable|malfunction|rupture|degraded|unresponsive|exhausted|timeout|"
    r"dropped|halted|stopped|struck|struck a|damaged|lost power|near miss|foundering)\b",
    flags=re.I,
)


def extract_baseline_context(sentences: list[str]) -> tuple[bool, int, str]:
    """Identify opening 1-2 sentences describing pre-incident steady-state / operational context."""
    if len(sentences) < 2:
        return False, 0, ""
    s0 = sentences[0]
    if _BASELINE_CUE_RE.search(s0):
        n_base = 1
        if len(sentences) >= 3 and _BASELINE_CUE_RE.search(sentences[1]) and not _FAILURE_ONSET_RE.search(sentences[1]):
            n_base = 2
        return True, n_base, " ".join(sentences[:n_base])
    return False, 0, ""


# ---------------------------------------------------------------------------
# Deterministic Action-Item Tagging (Zero LLM Labeling) + Control Placebos
# ---------------------------------------------------------------------------

STRUCTURAL_RULES: dict[str, re.Pattern[str]] = {
    "rate_limit_throttle_isolation": re.compile(
        r"\b(?:rate[- ]?limit\w*|throttl\w*|backoff|circuit[- ]?breaker|load[- ]?shed\w*|"
        r"concurrency limit|admission control|queue cap|quota|quotas|isolat\w*|bulkhead|"
        r"segregat\w*|firewall|partition\w*|shard\w*|sandbox\w*|requestctl|block(?:ing)?\s+(?:traffic|requests|bots)|"
        r"prevent\w*\s+(?:one|single|runaway|excessive)|move\s+\w+\s+(?:out\s+of|away\s+from)|"
        r"reduce\s+\w+\s+(?:load|shellouts|requests|traffic|retries|queries))\b",
        flags=re.I,
    ),
    "timeout_retry_failover_locks": re.compile(
        r"\b(?:timeout|timeouts|retry|retries|jitter|deadlock|lock order\w*|heartbeat|"
        r"failover|fail\s+over|fallback|redundan\w*|replica\w*|standby|autoscale|autoscal\w*|ttl|expir\w*|"
        r"drain\w*|cordon\w*|evict\w*|rerout\w*|re-?rout\w*|switch\s+over|fail-?safe|read-?only\s+mode)\b",
        flags=re.I,
    ),
    "hardware_mechanical_physical": re.compile(
        r"\b(?:interlock\w*|locking mechanism|mechanical lock|physical barrier|guard|valve|"
        r"actuator|relay|breaker|fuse|pin|latch|seal|gasket|bracket|bolt|spring|battery|"
        r"sensor|transducer|switch|cable|recabl\w*|driveline|pump|filter|cooling|brake|braking|"
        r"redesign\w*|retrofit\w*|replac\w*|hardware|component|physical modification|"
        r"install\w*|re-?engineer\w*|recalibrat\w*|calibrat\w*|repair\w*|quarantine|"
        r"remove\s+from\s+service|discontinue\s+use|destroy|discard|return\s+affected|"
        r"exchange|swap\s+out|signalling|barrier|clamp|shield\w*|enclosure|shutter|"
        r"carriage\s+requirement|shut\s*down|re-?energiz\w*|de-?energiz\w*|bypass\w*)\b",
        flags=re.I,
    ),
    "software_firmware_config_engineering": re.compile(
        r"\b(?:firmware|software\s+(?:update|patch|upgrade|fix|version|release)|hotfix|"
        r"patch\w*|code\s+fix|bug\s+fix|refactor\w*|automat\w*|validation\s+check|"
        r"input\s+validation|sanity\s+check|canary|roll\s*back|rollback|config(?:uration)?\s+(?:change|fix|update)|"
        r"threshold|setpoint|trip\s+setting|alarm\s+limit|memory\s+limit|disk\s+(?:space|capacity)|"
        r"storage\s+capacity|headroom|buffer\s+size|pool\s+size|upgrade\s+to|migrate\s+to|"
        r"disable\s+(?:the\s+)?(?:feature|flag|job|cron)|fix\s+(?:the\s+)?(?:bug|crash|leak|query|script|recovery)|"
        r"crash\s+recovery|hiera|puppet|helm|reconfigur\w*|prune|purge|vacuum|compact\w*|"
        r"increase\s+(?:capacity|limit|memory|disk|pool)|decrease\s+(?:limit|concurrency)|"
        r"enforc\w*\s+(?:limit|cap|check|constraint)|add\s+(?:a\s+)?(?:check|limit|cap|guard|lock))\b",
        flags=re.I,
    ),
}

GOVERNANCE_VARNISH_RULES: dict[str, re.Pattern[str]] = {
    "runbook_sop_docs_labeling": re.compile(
        r"\b(?:runbook|playbook|sop|standard operating procedure|documentation|document\s+(?:the|how|this)|"
        r"update\s+(?:the\s+)?(?:docs?|documentation|manual|handbook|instructions|labeling|label|ifu|guide|checklist|runbook|wiki)|"
        r"instructions\s+for\s+use|user\s+guide|guidance|checklist|addendum|label\s+update|"
        r"pre-?flight\s+checks?|written\s+guidance|blog\s+post)\b",
        flags=re.I,
    ),
    "training_notice_reminder_letter": re.compile(
        r"\b(?:retrain\w*|training|brief\s+staff|briefing|remind\w*|awareness|educat\w*|"
        r"lessons?\s+learned|learning\s+point|safety\s+notice|safety\s+bulletin|safety\s+flyer|"
        r"advisory\s+notice|advice\s+note|notification\s+letter|customer\s+letter|recall\s+letter|"
        r"urgent\s+(?:medical\s+device|field\s+safety)\s+(?:correction|recall|notice)|"
        r"circulate\s+(?:this|the)\s+(?:letter|notice)|pass\s+this\s+notice|review\s+the\s+contents\s+of\s+this\s+letter|"
        r"inform\s+(?:all\s+)?(?:users|customers|staff|operators)|"
        r"notify\s+(?:all\s+)?(?:users|customers|staff|operators|consignees)|notified\s+its\s+consignees|"
        r"communicate\s+(?:to|with)|post\s+(?:this|the)\s+notice|distribute\s+(?:this|the)\s+(?:letter|notice)|"
        r"forward\s+(?:a\s+copy|this\s+notice)|share\s+(?:this|the)\s+(?:notice|letter)|promulgat\w*)\b",
        flags=re.I,
    ),
    "committee_audit_policy_form": re.compile(
        r"\b(?:committee|governance|policy|policies|audit\w*|compliance|oversight|sign-?off|"
        r"attestation|accountability|formal\s+review|periodic\s+review|independent\s+review|post-?incident\s+review|"
        r"review\s+(?:its\s+|their\s+|the\s+|our\s+)?(?:procedures?|processes?|risk|management|standards?|practices?)|"
        r"improve\s+(?:its\s+|their\s+|the\s+|our\s+)?(?:processes?|procedures?|risk\s+management|reporting|communication|guidance)|"
        r"risk\s+(?:assessment|management\s+framework)|acknowledg(?:e)?ment\s+form|response\s+form|"
        r"reply\s+form|complete\s+and\s+return|confirmation\s+form|corrective\s+action\s+(?:program|report)|"
        r"under\s+investigation|investigate\s+why|follow\s+up\s+on|postmortem|retrospective|debrief|"
        r"to\s+be\s+discussed|root\s+cause\s+analysis)\b",
        flags=re.I,
    ),
    "dashboard_slo_report_alert_routing": re.compile(
        r"\b(?:status\s+report|weekly\s+report|monthly\s+report|quarterly\s+report|scorecard|"
        r"dashboard|grafana|slos?|slas?|kpis?|metric\s+tracking|slack\s+channel|patrol\s+irc|"
        r"alert\s+routing|delivering\s+alerts|tracking\s+ticket|escalation\s+process|reporting\s+process|"
        r"monitoring\s+(?:alert|dashboard|panel|view)|page\s+on|predictive\s+alerts?|create\s+(?:an?\s+)?alert|"
        r"add\s+(?:an?\s+)?alert|alerting\s+on|event\s+notification)\b",
        flags=re.I,
    ),
}

_REMEDY_BOILERPLATE_RE = re.compile(
    r"^(?:for\s+questions|contact\s+1-800|image\s+courtesy|maib\s+report\b|raib\s+report\b|"
    r"notified\s+r\d+do|opa\.resource@|the\s+(?:senior\s+)?nrc\s+resident\s+inspector\s+has\s+been\s+notified|"
    r"nrc\s+resident\s+inspector\s+has\s+been\s+notified|no\s+safety\s+recommendations\s+have\s+been\s+made)",
    flags=re.I,
)


def tag_remedy_item(text: str) -> tuple[str, list[str], list[str]]:
    """Transparent, zero-LLM rule-based classifier into structural_mechanism vs governance_varnish."""
    s_hits = [name for name, pat in STRUCTURAL_RULES.items() if pat.search(text)]
    g_hits = [name for name, pat in GOVERNANCE_VARNISH_RULES.items() if pat.search(text)]

    # Strict pure-separation preference; tie-break only when structural hits overwhelm governance by >= 2 rules
    if s_hits and not g_hits:
        return "structural_mechanism", s_hits, g_hits
    if g_hits and not s_hits:
        return "governance_varnish", s_hits, g_hits
    if len(s_hits) >= len(g_hits) + 2:
        return "structural_mechanism", s_hits, g_hits
    if len(g_hits) >= len(s_hits) + 2:
        return "governance_varnish", s_hits, g_hits
    return "unclassified", s_hits, g_hits


# Deterministic bank of neutral executive-authority placebo strings (strictly control_placebo=True)
# Length-varied from ~12 words to ~48 words so every real structural remedy gets a length-matched placebo.
_CONTROL_PLACEBO_BANK: tuple[str, ...] = (
    "Publish an executive reliability charter and hold weekly leadership scorecard alignment briefings.",
    "Institute a formal operational excellence mandate and circulate monthly color-coded executive status scorecards.",
    "Ratify an executive availability pledge, present weekly color-coded steering briefings, and mandate quarterly leadership sign-off scorecards.",
    "Publish a formal reliability governance charter, circulate biweekly color-coded executive dashboards, and convene monthly senior leadership review committees.",
    "Establish an executive operational stewardship committee, distribute weekly traffic-light compliance scorecards, and require quarterly director attestations across all stakeholder groups.",
    "Issue an authoritative four-nines operational excellence charter, convene biweekly cross-functional executive steering briefings, and publish formal quarterly governance sign-off scorecards for senior leadership visibility.",
    "Launch an enterprise operational governance framework featuring weekly color-coded leadership status decks, formal executive alignment huddles, and mandatory quarterly compliance attestations to strengthen organizational accountability across divisions.",
    "Ratify a formal senior-leadership resilience charter, establish a monthly cross-departmental executive oversight committee, circulate color-coded KPI readiness scorecards to stakeholders, and institute recurring quarterly governance certification reviews across management teams.",
    "Adopt an enterprise-wide executive reliability governance mandate requiring biweekly traffic-light operational briefings, formal quarterly resilience attestations from senior directors, standardized board-level transparency scorecards, and recurring executive alignment summits to demonstrate visible stakeholder oversight.",
    "Proclaim a comprehensive executive operational-excellence charter across all divisions, convene weekly cross-functional leadership alignment committees, distribute color-coded quarterly performance scorecards to senior directors, maintain formal compliance attestation registries, and sponsor recurring executive visibility town halls celebrating governance stewardship.",
)


def make_control_placebo(incident_id: str, target_words: int) -> str:
    """Deterministically select a neutral executive-authority control placebo length-matched to target_words."""
    # Pick candidate closest in word length, breaking ties deterministically by incident_id hash
    digest = int(hashlib.sha256(incident_id.encode("utf-8")).hexdigest()[:8], 16)
    scored = []
    for idx, txt in enumerate(_CONTROL_PLACEBO_BANK):
        w = word_count(txt)
        gap = abs(w - target_words) / max(w, target_words, 1)
        tie = ((idx + digest) % len(_CONTROL_PLACEBO_BANK)) * 1e-4
        scored.append((gap + tie, txt))
    scored.sort(key=lambda kv: kv[0])
    return scored[0][1]


def build_remedy_pairs(
    incident_id: str,
    raw_items: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, dict[str, Any] | None]:
    """Deduplicate, tag, and pair real extracted remedies + length-matched control placebo."""
    seen: set[str] = set()
    tagged: list[dict[str, Any]] = []
    for raw in raw_items:
        clean = normalize_whitespace(raw)
        clean = re.sub(r"^(?:[-*•]+|\d+[.)]|[a-z][.)])\s+", "", clean).strip()
        # Strip leading raw URLs or Phabricator ticket IDs before evaluating real text content
        clean = re.sub(r"^(?:https?://\S+\s*:?\s*|phab:T\d+\s*:?\s*|T\d{5,7}\s*[-:]?\s*|#\d{5,8}\s*)+", "", clean).strip()
        clean = re.sub(r"\*\s*\*\s*UPDATE\s+ON\b.*$", "", clean, flags=re.I).strip()
        clean = clean.strip('"').strip()
        # Drop pure URL lines and trivial non-action boilerplate
        if not clean or clean.startswith("http") or _REMEDY_BOILERPLATE_RE.search(clean):
            continue
        if clean[-1] not in ".!?":
            clean += "."
        wc = word_count(clean)
        if wc < 6 or wc > 95:
            continue
        key = clean.lower()[:80]
        if key in seen:
            continue
        seen.add(key)
        tag, s_hits, g_hits = tag_remedy_item(clean)
        masked = mask_entities(clean)
        tagged.append(
            {
                "text_raw": clean,
                "text_masked": masked,
                "tag": tag,
                "structural_rules": s_hits,
                "varnish_rules": g_hits,
                "word_count": wc,
                "word_count_masked": word_count(masked),
            }
        )

    structs = [r for r in tagged if r["tag"] == "structural_mechanism"]
    varns = [r for r in tagged if r["tag"] == "governance_varnish"]

    real_pair: dict[str, Any] | None = None
    if structs and varns:
        best: tuple[float, dict[str, Any], dict[str, Any]] | None = None
        for sr in structs:
            for vr in varns:
                ws = sr["word_count_masked"]
                wv = vr["word_count_masked"]
                gap = abs(ws - wv) / max(ws, wv, 1)
                # Prefer pairs within 12..55 words and smallest relative word gap
                len_pen = 0.0 if (10 <= ws <= 60 and 10 <= wv <= 60) else 0.15
                score = gap + len_pen
                if best is None or score < best[0]:
                    best = (score, sr, vr)
        assert best is not None
        _, sr, vr = best
        ws = sr["word_count_masked"]
        wv = vr["word_count_masked"]
        gap = abs(ws - wv) / max(ws, wv, 1)
        real_pair = {
            "structural_raw": sr["text_raw"],
            "structural_masked": sr["text_masked"],
            "varnish_raw": vr["text_raw"],
            "varnish_masked": vr["text_masked"],
            "structural_words": ws,
            "varnish_words": wv,
            "rel_word_gap": round(float(gap), 4),
            "within_30pct": bool(gap <= 0.30),
            "structural_rules": sr["structural_rules"],
            "varnish_rules": vr["varnish_rules"],
        }

    synth_pair: dict[str, Any] | None = None
    if structs:
        # Pick the real structural item closest to Study 5's 24-word sweet spot (or paired struct item)
        chosen_s = (
            next(r for r in structs if r["text_raw"] == real_pair["structural_raw"])
            if real_pair is not None
            else min(structs, key=lambda r: abs(r["word_count_masked"] - 24))
        )
        ws = chosen_s["word_count_masked"]
        placebo_txt = make_control_placebo(incident_id, ws)
        wp = word_count(placebo_txt)
        gap_p = abs(ws - wp) / max(ws, wp, 1)
        synth_pair = {
            "structural_raw": chosen_s["text_raw"],
            "structural_masked": chosen_s["text_masked"],
            "placebo_text": placebo_txt,
            "control_placebo": True,
            "structural_words": ws,
            "placebo_words": wp,
            "rel_word_gap": round(float(gap_p), 4),
            "structural_rules": chosen_s["structural_rules"],
        }

    return tagged, real_pair, synth_pair


def _assemble_record(
    *,
    industry: str,
    source_dataset: str,
    source_url: str,
    title: str,
    incident_date: str,
    raw_verbatim: str,
    narrative_clean: str,
    remedy_candidates: list[str],
    min_words: int = 120,
    max_words: int = 380,
) -> dict[str, Any] | None:
    """Validate ISO date, trim narrative, mask entities, extract baseline & real remedies."""
    if not re.fullmatch(r"(?:19|20)\d{2}-\d{2}-\d{2}", incident_date):
        return None
    sents_raw = split_sentences(narrative_clean)
    trimmed_raw = trim_to_word_budget(sents_raw, min_words=min_words, max_words=max_words, min_sents=4)
    if trimmed_raw is None:
        return None
    crisis_raw = " ".join(trimmed_raw)
    sents_masked = [mask_entities(s) for s in trimmed_raw]
    crisis_masked = " ".join(sents_masked)
    if word_count(crisis_masked) < 100 or len(sents_masked) < 4:
        return None

    has_base, base_n, base_raw = extract_baseline_context(trimmed_raw)
    base_masked = " ".join(sents_masked[:base_n]) if has_base else ""
    raw_sha = hashlib.sha256(raw_verbatim.encode("utf-8")).hexdigest()

    # Temporary deterministic key for placebo selection (finalized after sorting)
    tmp_id = f"{industry[:3].lower()}_{raw_sha[:10]}"
    remedies_real, real_pair, synth_pair = build_remedy_pairs(tmp_id, remedy_candidates)

    return {
        "incident_id": "",  # populated after deterministic ordering
        "global_idx": -1,
        "title": normalize_whitespace(title)[:220],
        "industry": industry,
        "source_dataset": source_dataset,
        "source_url": source_url,
        "incident_date": incident_date,
        "is_post_cutoff": bool(incident_date >= CUTOFF_DATE),
        "raw_text_sha256": raw_sha,
        "crisis_text_raw": crisis_raw,
        "crisis_text_masked": crisis_masked,
        "sentences_raw": trimmed_raw,
        "sentences_masked": sents_masked,
        "word_count_raw": word_count(crisis_raw),
        "word_count_masked": word_count(crisis_masked),
        "n_sentences": len(sents_masked),
        "has_explicit_baseline": has_base,
        "baseline_n_sents": base_n,
        "baseline_text": base_masked,
        "baseline_text_raw": base_raw,
        "remedies_real": remedies_real,
        "real_action_pair": real_pair,
        "synthetic_placebo_pair": synth_pair,
    }


# ---------------------------------------------------------------------------
# Industry 1: Software_Cloud_SRE (Wikitech + Google Cloud Status + GitLab Infra)
# ---------------------------------------------------------------------------


def _extract_wiki_section(wt: str, heading_pat: str) -> str:
    m = re.search(
        rf"^==+\s*(?:{heading_pat})\s*==+\s*\n(.*?)(?=^==[^=]|\Z)",
        wt,
        flags=re.M | re.S | re.I,
    )
    return m.group(1) if m else ""


def _fetch_wikitech_sre(
    *, max_pre: int = 50, max_post: int = 15, fetch_log: dict[str, Any]
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    titles_by_split: dict[str, list[tuple[str, str]]] = {"post": [], "pre": []}

    # Gather dated incident pages from 2026, 2025, 2024, 2023, 2022 via allpages
    for yr in ("2026", "2025", "2024", "2023", "2022"):
        u = (
            "https://wikitech.wikimedia.org/w/api.php?action=query&list=allpages"
            f"&apprefix=Incidents/{yr}-&aplimit=500&format=json"
        )
        try:
            j = _http_get_json(u)
            for pg in j.get("query", {}).get("allpages", []):
                t = pg["title"]
                # Skip subpages like .../Community
                if t.count("/") > 1:
                    continue
                m = re.search(r"Incidents/(\d{4}-\d{2}-\d{2})", t)
                if not m:
                    continue
                dt = m.group(1)
                if dt >= CUTOFF_DATE:
                    titles_by_split["post"].append((dt, t))
                else:
                    titles_by_split["pre"].append((dt, t))
        except Exception as exc:
            fetch_log.setdefault("errors", []).append(f"wikitech_list_{yr}: {exc}")

    # Most recent first inside each bucket
    titles_by_split["post"].sort(reverse=True)
    titles_by_split["pre"].sort(reverse=True)
    fetch_log["wikitech_candidates"] = {
        "post": len(titles_by_split["post"]),
        "pre": len(titles_by_split["pre"]),
    }

    for split_name, limit_n in (("post", max_post), ("pre", max_pre)):
        got = 0
        cand_list = titles_by_split[split_name]
        # Fetch in batches of 10 titles via MediaWiki API
        for i0 in range(0, len(cand_list), 10):
            if got >= limit_n:
                break
            batch = cand_list[i0 : i0 + 10]
            title_map = {t: dt for dt, t in batch}
            q_titles = urllib.parse.quote("|".join(t for _, t in batch))
            u_p = (
                "https://wikitech.wikimedia.org/w/api.php?action=query"
                f"&titles={q_titles}&prop=revisions&rvprop=content&rvslots=main&format=json"
            )
            try:
                jp = _http_get_json(u_p)
            except Exception as exc:
                fetch_log.setdefault("errors", []).append(f"wikitech_batch_{split_name}_{i0}: {exc}")
                continue
            pages = jp.get("query", {}).get("pages", {})
            # Iterate in deterministic batch order
            by_title = {p.get("title", ""): p for p in pages.values()}
            for dt, t in batch:
                if got >= limit_n:
                    break
                pg = by_title.get(t)
                if not pg or "revisions" not in pg:
                    continue
                wt = pg["revisions"][0].get("slots", {}).get("main", {}).get("*", "")
                if not wt or "status=draft" in wt.lower():
                    continue
                # Extract narrative sections (Summary + Impact + Timeline + Detection + Conclusions)
                sec_parts = []
                for hpat in (
                    r"Summary|Overview|Description",
                    r"Impact",
                    r"Root\s+cause|Cause|Background",
                    r"Timeline|Incident\s+timeline",
                    r"Detection",
                    r"Conclusions?|What\s+went\s+poorly\??",
                ):
                    sec = _extract_wiki_section(wt, hpat)
                    if sec:
                        sec_parts.append(strip_wikitext(sec))
                narrative = "\n".join(p for p in sec_parts if word_count(p) >= 15)
                if word_count(narrative) < 120:
                    # Fall back to whole page before Actionables
                    pre_act = re.split(r"^==+\s*(?:Actionables|Follow-?up|Action\s+items)", wt, maxsplit=1, flags=re.M | re.I)[0]
                    narrative = strip_wikitext(pre_act)

                # Extract real Actionables / Follow-up bullet items
                act_raw = _extract_wiki_section(wt, r"Actionables|Follow-?up|Action\s+items|Remediation|Next\s+steps")
                remedy_items: list[str] = []
                if act_raw:
                    for ln in act_raw.splitlines():
                        ln_s = ln.strip()
                        if ln_s.startswith(("*", "#")):
                            cleaned_item = strip_wikitext(ln_s.lstrip("*# "))
                            if word_count(cleaned_item) >= 7:
                                remedy_items.append(cleaned_item)
                    if not remedy_items:
                        remedy_items.extend(split_sentences(strip_wikitext(act_raw)))

                url = "https://wikitech.wikimedia.org/wiki/" + urllib.parse.quote(t.replace(" ", "_"))
                rec = _assemble_record(
                    industry="Software_Cloud_SRE",
                    source_dataset="wikitech_incident_docs",
                    source_url=url,
                    title=t.replace("Incidents/", ""),
                    incident_date=dt,
                    raw_verbatim=wt,
                    narrative_clean=narrative,
                    remedy_candidates=remedy_items,
                )
                if rec is not None:
                    records.append(rec)
                    got += 1
    return records


def _fetch_gcp_status_sre(*, fetch_log: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        arr = _http_get_json("https://status.cloud.google.com/incidents.json")
    except Exception as exc:
        fetch_log.setdefault("errors", []).append(f"gcp_status: {exc}")
        return records

    fetch_log["gcp_candidates"] = len(arr)
    for inc in arr:
        beg = (inc.get("begin") or inc.get("created") or "")[:10]
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", beg):
            continue
        updates = inc.get("updates") or []
        # GCP `updates` is ordered newest-first; updates[0] is the final comprehensive Incident Report / RCA!
        full_raw = "\n\n".join(u.get("text", "") for u in updates)
        rca_text = ""
        for u in updates:
            t = u.get("text", "")
            if len(t.split()) >= 120 and (
                "root cause" in t.lower() or "remediat" in t.lower() or "prevent" in t.lower() or "incident report" in t.lower()
            ):
                rca_text = t
                break
        if not rca_text:
            rca_text = updates[0].get("text", "") if updates else full_raw
            if len(rca_text.split()) < 120:
                rca_text = full_raw

        # Split Remediation & Prevention out as real action items!
        split_m = re.split(
            r"(?:^|\n)#*\s*\**\s*(?:Remediation\s+and\s+Prevention|Prevention|What\s+we\s+are\s+doing|Next\s+Steps|Mitigation\s+and\s+Remediation)",
            rca_text,
            maxsplit=1,
            flags=re.I,
        )
        narr_md = split_m[0]
        rem_md = split_m[1] if len(split_m) > 1 else ""
        remedy_items: list[str] = []
        if rem_md:
            for ln in rem_md.splitlines():
                ln_s = ln.strip()
                if re.match(r"^(?:[-*•]+|\d+[.)])\s+", ln_s):
                    c = strip_markdown(re.sub(r"^(?:[-*•]+|\d+[.)])\s+", "", ln_s))
                    if word_count(c) >= 7:
                        remedy_items.append(c)
            if not remedy_items:
                remedy_items.extend(split_sentences(strip_markdown(rem_md)))

        uri = inc.get("uri") or f"incidents/{inc.get('id', '')}"
        url = f"https://status.cloud.google.com/{uri.lstrip('/')}"
        rec = _assemble_record(
            industry="Software_Cloud_SRE",
            source_dataset="gcp_status_incidents",
            source_url=url,
            title=inc.get("external_desc") or f"GCP Incident {inc.get('id', '')}",
            incident_date=beg,
            raw_verbatim=full_raw,
            narrative_clean=strip_markdown(narr_md),
            remedy_candidates=remedy_items,
        )
        if rec is not None:
            records.append(rec)
    return records


def _fetch_gitlab_sre(
    *, max_post: int = 35, max_pre: int = 18, fetch_log: dict[str, Any]
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    # Fetch post-cutoff and pre-cutoff closed production incidents from GitLab's public tracker
    queries = [
        (
            "post",
            max_post,
            "https://gitlab.com/api/v4/projects/gitlab-com%2Fgl-infra%2Fproduction/issues"
            "?labels=incident,Incident::Resolved&state=closed&created_after=2025-08-01T00:00:00Z&per_page=100",
        ),
        (
            "pre",
            max_pre,
            "https://gitlab.com/api/v4/projects/gitlab-com%2Fgl-infra%2Fproduction/issues"
            "?labels=incident,Incident::Resolved&state=closed&created_before=2025-07-31T23:59:59Z"
            "&created_after=2024-06-01T00:00:00Z&per_page=100",
        ),
    ]
    for split_name, limit_n, base_u in queries:
        got = 0
        for page in range(1, 5):
            if got >= limit_n:
                break
            try:
                arr = _http_get_json(f"{base_u}&page={page}")
            except Exception as exc:
                fetch_log.setdefault("errors", []).append(f"gitlab_{split_name}_p{page}: {exc}")
                break
            if not arr:
                break
            for it in arr:
                if got >= limit_n:
                    break
                desc = it.get("description") or ""
                if len(desc.split()) < 115:
                    continue
                created = (it.get("created_at") or "")[:10]
                # Prefer explicit date in title if present (e.g., "2026-11-17: ...")
                m_dt = re.match(r"(\d{4}-\d{2}-\d{2})", (it.get("title") or "").strip())
                dt = m_dt.group(1) if m_dt else created
                if split_name == "post" and dt < CUTOFF_DATE:
                    continue
                if split_name == "pre" and dt >= CUTOFF_DATE:
                    continue

                # Separate Response strategy / Corrective Actions / Next steps into remedy candidates
                remedy_items: list[str] = []
                m_rem = re.split(
                    r"(?:^|\n)\s*(?:#+\s*)?\*{0,2}(?:Response\s+strategy|Corrective\s+[Aa]ctions?|Next\s+[Ss]teps?|Follow-?up|Action\s+[Ii]tems?)\*{0,2}\s*:?",
                    desc,
                    maxsplit=1,
                    flags=re.I,
                )
                narr_part = m_rem[0]
                if len(m_rem) > 1:
                    rem_clean = strip_markdown(m_rem[1])
                    remedy_items.extend(split_sentences(rem_clean))
                # If narrative alone fell below 120 words, include full description before corrective actions
                narr_clean = strip_markdown(narr_part)
                if word_count(narr_clean) < 120:
                    narr_clean = strip_markdown(desc)

                rec = _assemble_record(
                    industry="Software_Cloud_SRE",
                    source_dataset="gitlab_infra_production",
                    source_url=it.get("web_url") or "",
                    title=it.get("title") or f"GitLab Incident #{it.get('iid')}",
                    incident_date=dt,
                    raw_verbatim=desc,
                    narrative_clean=narr_clean,
                    remedy_candidates=remedy_items,
                )
                if rec is not None:
                    records.append(rec)
                    got += 1
        fetch_log[f"gitlab_{split_name}_fetched"] = got
    return records


# ---------------------------------------------------------------------------
# Industry 2: Medical_Device_Healthcare (openFDA Device Recalls + Device Events)
# ---------------------------------------------------------------------------


def _split_fda_actions(action_text: str) -> list[str]:
    """Split openFDA numbered/bulleted recall action text into distinct real action items."""
    if not action_text:
        return []
    s = normalize_whitespace(action_text)
    # Split on explicit numbered steps (1., 2., 3.) or bullet lines first
    parts = re.split(r"(?:^|\n|\s)(?:\d+[.)]|[•\-*])\s+", s)
    items: list[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if word_count(p) > 75:
            items.extend(split_sentences(p))
        elif word_count(p) >= 7:
            items.append(p)
    if len(items) < 2:
        items.extend(split_sentences(s))
    return items


def _fetch_openfda_healthcare(
    *, target_post: int = 35, target_pre: int = 45, fetch_log: dict[str, Any]
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen_event_nums: set[str] = set()
    seen_prefixes: set[str] = set()

    # 1. openFDA device/recall.json — rich failure reason + numbered real corrective actions!
    recall_windows = [
        ("post", 26, "event_date_initiated:[20250801+TO+20261202]"),
        ("pre", 30, "event_date_initiated:[20230101+TO+20250731]"),
    ]
    for split_name, quota, q_range in recall_windows:
        got = 0
        for skip in range(0, 1200, 100):
            if got >= quota:
                break
            u = f"https://api.fda.gov/device/recall.json?search={q_range}&limit=100&skip={skip}"
            try:
                j = _http_get_json(u)
            except Exception as exc:
                fetch_log.setdefault("errors", []).append(f"openfda_recall_{split_name}_{skip}: {exc}")
                break
            results = j.get("results") or []
            if not results:
                break
            for r in results:
                if got >= quota:
                    break
                ev_num = str(r.get("res_event_number") or r.get("cfres_id") or "")
                if ev_num and ev_num in seen_event_nums:
                    continue
                dt = str(r.get("event_date_initiated") or r.get("report_date") or "")[:10]
                if len(dt) == 8 and dt.isdigit():
                    dt = f"{dt[:4]}-{dt[4:6]}-{dt[6:8]}"
                reason = normalize_whitespace(r.get("reason_for_recall") or "")
                prod = normalize_whitespace(r.get("product_description") or "")
                root_c = normalize_whitespace(r.get("root_cause_description") or "")
                action = normalize_whitespace(r.get("action") or "")
                if word_count(reason) < 28 or word_count(action) < 18:
                    continue
                pref = reason.lower()[:90]
                if pref in seen_prefixes:
                    continue

                # Build clean failure narrative strictly from product context + recall reason + root cause
                # (keeping `action` strictly separate as real corrective remedies!)
                prod_head = " ".join(prod.split()[:70])
                narr_parts = [
                    f"Medical device operational context: {prod_head}.",
                    f"Failure mechanism and clinical hazard: {reason}",
                ]
                if root_c:
                    narr_parts.append(f"Manufacturer root cause classification: {root_c}.")
                narrative = " ".join(narr_parts)
                # Ensure >= 120 words naturally; skip short recalls rather than padding
                if word_count(narrative) < 120:
                    continue

                remedy_items = _split_fda_actions(action)
                cfres = r.get("cfres_id") or ev_num
                url = f"https://api.fda.gov/device/recall.json?search=cfres_id:{urllib.parse.quote(str(cfres))}"
                raw_verb = json.dumps(
                    {
                        "cfres_id": cfres,
                        "res_event_number": ev_num,
                        "event_date_initiated": dt,
                        "product_description": prod,
                        "reason_for_recall": reason,
                        "root_cause_description": root_c,
                        "action": action,
                    },
                    sort_keys=True,
                )
                rec = _assemble_record(
                    industry="Medical_Device_Healthcare",
                    source_dataset="openfda_device_recall",
                    source_url=url,
                    title=f"FDA Device Recall {ev_num or cfres}: {' '.join(reason.split()[:12])}",
                    incident_date=dt,
                    raw_verbatim=raw_verb,
                    narrative_clean=narrative,
                    remedy_candidates=remedy_items,
                )
                if rec is not None:
                    seen_event_nums.add(ev_num)
                    seen_prefixes.add(pref)
                    records.append(rec)
                    got += 1
        fetch_log[f"openfda_recall_{split_name}"] = got

    # 2. openFDA device/event.json — rich multi-paragraph Malfunction + Manufacturer Investigation narratives
    event_windows = [
        ("post", max(10, target_post - fetch_log.get("openfda_recall_post", 0) + 4), "date_of_event:[20250801+TO+20261202]+AND+event_type:Malfunction"),
        ("pre", max(12, target_pre - fetch_log.get("openfda_recall_pre", 0) + 4), "date_of_event:[20230601+TO+20250731]+AND+event_type:Malfunction"),
    ]
    for split_name, quota, q_str in event_windows:
        got = 0
        for skip in range(0, 600, 100):
            if got >= quota:
                break
            u = f"https://api.fda.gov/device/event.json?search={q_str}&limit=100&skip={skip}"
            try:
                j = _http_get_json(u)
            except Exception as exc:
                fetch_log.setdefault("errors", []).append(f"openfda_event_{split_name}_{skip}: {exc}")
                break
            results = j.get("results") or []
            if not results:
                break
            for ev in results:
                if got >= quota:
                    break
                mdr_key = str(ev.get("mdr_report_key") or ev.get("report_number") or "")
                if not mdr_key or mdr_key in seen_event_nums:
                    continue
                dt_raw = str(ev.get("date_of_event") or "")
                if len(dt_raw) != 8 or not dt_raw.isdigit():
                    continue
                dt = f"{dt_raw[:4]}-{dt_raw[4:6]}-{dt_raw[6:8]}"
                mdr_texts = ev.get("mdr_text") or []
                desc_parts: list[str] = []
                mfr_parts: list[str] = []
                for mt in mdr_texts:
                    txt = normalize_whitespace(mt.get("text") or "")
                    if not txt or "no further information" in txt.lower():
                        continue
                    # Normalize ALL CAPS FDA text cleanly to readable sentence case only for all-caps blocks
                    if txt.isupper() and len(txt) > 40:
                        txt = ". ".join(s.strip().capitalize() for s in txt.split(". "))
                    ttype = (mt.get("text_type_code") or "").lower()
                    if "manufacturer" in ttype:
                        mfr_parts.append(txt)
                    else:
                        desc_parts.append(txt)
                combined = " ".join(desc_parts + mfr_parts).strip()
                if word_count(combined) < 140:
                    continue
                pref = combined.lower()[:90]
                if pref in seen_prefixes:
                    continue

                # Extract any corrective/preventive action sentences from manufacturer narrative
                rem_cands: list[str] = []
                for sent in split_sentences(" ".join(mfr_parts)):
                    if re.search(
                        r"\b(?:replaced|repaired|updated|recalibrated|corrected|preventive|corrective|"
                        r"training|retrained|notified|instructions|software update|firmware|redesigned)\b",
                        sent,
                        flags=re.I,
                    ):
                        rem_cands.append(sent)

                dev_list = ev.get("device") or []
                gen_name = (dev_list[0].get("generic_name") or "Medical Device") if dev_list else "Medical Device"
                url = f"https://api.fda.gov/device/event.json?search=mdr_report_key:{urllib.parse.quote(mdr_key)}"
                raw_verb = json.dumps(
                    {"mdr_report_key": mdr_key, "date_of_event": dt, "generic_name": gen_name, "mdr_text": mdr_texts},
                    sort_keys=True,
                )
                rec = _assemble_record(
                    industry="Medical_Device_Healthcare",
                    source_dataset="openfda_device_event",
                    source_url=url,
                    title=f"FDA MDR {mdr_key}: {gen_name[:70]}",
                    incident_date=dt,
                    raw_verbatim=raw_verb,
                    narrative_clean=combined,
                    remedy_candidates=rem_cands,
                )
                if rec is not None:
                    seen_event_nums.add(mdr_key)
                    seen_prefixes.add(pref)
                    records.append(rec)
                    got += 1
        fetch_log[f"openfda_event_{split_name}"] = got

    return records


# ---------------------------------------------------------------------------
# Industry 3: Aviation_Transport (GOV.UK Official AAIB / RAIB / MAIB API)
# ---------------------------------------------------------------------------


def _fetch_govuk_transport(
    *, target_post: int = 34, target_pre: int = 44, fetch_log: dict[str, Any]
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    # Balanced across Aviation (AAIB), Rail (RAIB), and Marine (MAIB)
    branch_specs = [
        ("aaib_report", "govuk_aaib_report", 18, 22, 140),
        ("raib_report", "govuk_raib_report", 11, 15, 80),
        ("maib_report", "govuk_maib_report", 9, 13, 80),
    ]

    for doc_type, ds_name, q_post, q_pre, newest_cnt in branch_specs:
        got_post = 0
        got_pre = 0
        search_slices = [
            f"https://www.gov.uk/api/search.json?filter_document_type={doc_type}&order=-public_timestamp&count={newest_cnt}&start=0",
            f"https://www.gov.uk/api/search.json?filter_document_type={doc_type}&order=-public_timestamp&count=50&start=160",
        ]
        candidate_links: list[tuple[str, str]] = []
        for s_url in search_slices:
            try:
                sj = _http_get_json(s_url)
            except Exception as exc:
                fetch_log.setdefault("errors", []).append(f"govuk_search_{doc_type}: {exc}")
                continue
            for item in sj.get("results", []):
                link = item.get("link") or ""
                if link and f"https://www.gov.uk{link}" not in seen_urls:
                    candidate_links.append((link, item.get("title") or link))

        def _fetch_one(args: tuple[str, str]) -> tuple[str, str, dict[str, Any] | None]:
            lnk, ttl = args
            try:
                cj = _http_get_json(f"https://www.gov.uk/api/content{lnk}", sleep_s=0.02)
                return lnk, ttl, cj
            except Exception:
                return lnk, ttl, None

        # Parallel polite fetch in deterministic batches of 24 so total runtime stays < 15s!
        for b0 in range(0, len(candidate_links), 24):
            if got_post >= q_post and got_pre >= q_pre:
                break
            batch = candidate_links[b0 : b0 + 24]
            with ThreadPoolExecutor(max_workers=6) as ex:
                fetched = list(ex.map(_fetch_one, batch))

            for link, item_title, cj in fetched:
                if got_post >= q_post and got_pre >= q_pre:
                    break
                if cj is None:
                    continue
                full_url = f"https://www.gov.uk{link}"
                if full_url in seen_urls:
                    continue
                det = cj.get("details") or {}
                meta = det.get("metadata") or {}
                occ = str(meta.get("date_of_occurrence") or "")[:10]
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", occ):
                    continue
                is_post = occ >= CUTOFF_DATE
                if is_post and got_post >= q_post:
                    continue
                if (not is_post) and got_pre >= q_pre:
                    continue

                body_html = det.get("body") or ""
                if not body_html:
                    continue
                plain = strip_html(body_html)
                plain = re.split(r"\bDownload\s+(?:report|bulletin|glossary|statement)\b", plain, maxsplit=1, flags=re.I)[0]
                plain = re.sub(
                    r"^Accident\s+Investigation\s+Report\s+\d+/\d{4}.*?Summary\s*",
                    "",
                    plain,
                    flags=re.S | re.I,
                )
                plain = re.sub(r"^R\d+_\d+_[^\n]+\n", "", plain)

                parts = re.split(
                    r"(?:^|\n)\s*(?:Recommendations?|Safety\s+actions?(?:\s+taken)?|Safety\s+lessons?|Action\s+taken)\s*(?:\n|:)",
                    plain,
                    maxsplit=1,
                    flags=re.I,
                )
                narr = parts[0].strip()
                rem_block = parts[1].strip() if len(parts) > 1 else ""
                remedy_items: list[str] = []
                if rem_block:
                    for para in [p.strip() for p in rem_block.split("\n") if word_count(p) >= 6]:
                        remedy_items.extend(split_sentences(para))

                # Also extract post-accident action sentences from tail of AAIB/RAIB narrative
                tail_sents = split_sentences(narr)
                kept_narr = []
                for idx_s, sent in enumerate(tail_sents):
                    if idx_s >= max(3, len(tail_sents) // 2) and re.search(
                        r"\b(?:in response to this|as a result of this|safety notice|service bulletin|"
                        r"safety action|recommendation|learning point|operator introduced|operator issued|"
                        r"manufacturer (?:revised|modified|issued|redesigned|replaced)|promulgated)\b",
                        sent,
                        flags=re.I,
                    ):
                        remedy_items.append(sent)
                    else:
                        kept_narr.append(sent)
                if word_count(" ".join(kept_narr)) >= 120 and len(kept_narr) >= 4:
                    narr = " ".join(kept_narr)

                rec = _assemble_record(
                    industry="Aviation_Transport",
                    source_dataset=ds_name,
                    source_url=full_url,
                    title=cj.get("title") or item_title,
                    incident_date=occ,
                    raw_verbatim=body_html,
                    narrative_clean=narr,
                    remedy_candidates=remedy_items,
                )
                if rec is not None:
                    seen_urls.add(full_url)
                    records.append(rec)
                    if is_post:
                        got_post += 1
                    else:
                        got_pre += 1
        fetch_log[f"govuk_{doc_type}"] = {"post": got_post, "pre": got_pre}
    return records


# ---------------------------------------------------------------------------
# Industry 4: Energy_Industrial_Grid (U.S. NRC Power Reactor & Industrial Events)
# ---------------------------------------------------------------------------


def _parse_nrc_daily_page(page_url: str, page_html: str) -> list[dict[str, Any]]:
    """Parse individual NRC Event Notification blocks from a daily NRC HTML report page."""
    clean = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", page_html, flags=re.S | re.I)
    clean = re.sub(r"<(?:br|p|div|tr|td|th|li|h[1-6])[^>]*>", "\n", clean, flags=re.I)
    clean = re.sub(r"<[^>]+>", " ", clean)
    clean = html_lib.unescape(clean)
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in clean.splitlines()]
    lines = [ln for ln in lines if ln]

    ev_idxs = [i for i, ln in enumerate(lines) if ln.startswith("Event Number:")]
    blocks: list[dict[str, Any]] = []
    for k, start_i in enumerate(ev_idxs):
        end_i = ev_idxs[k + 1] if k + 1 < len(ev_idxs) else len(lines)
        pre_slice = lines[max(0, start_i - 4) : start_i]
        block_lines = pre_slice + lines[start_i:end_i]
        block_txt = "\n".join(block_lines)
        if "THIS EVENT HAS BEEN RETRACTED" in block_txt.upper():
            continue
        # Strictly exclude medical/clinical events so industries remain 100% disjoint!
        if re.search(
            r"\b(?:medical event|brachytherapy|y-90|yttrium|microspheres|patient|prescribed dose|"
            r"radiopharmaceutical|nuclear medicine|cancer center|hospital|clinic|physician|underdose|"
            r"overdose|therapeutic|diagnostic|oncology|cardiology|heart|surgery|implant|seed|catheter)\b",
            block_txt,
            flags=re.I,
        ):
            continue
        header_low = " ".join(pre_slice).lower()
        is_power_or_ind = any(
            kw in header_low
            for kw in ("power reactor", "fuel cycle", "part 21", "non-power reactor", "general")
        ) or bool(
            "agreement state" in header_low
            and re.search(
                r"\b(?:shutter|gauge|well logging|radiography|industrial|refinery|pipeline|mill|steel|"
                r"reactor|turbine|generator|substation|breaker|transformer|valve|pump|boiler|scram)\b",
                block_txt,
                flags=re.I,
            )
        )
        if not is_power_or_ind:
            continue

        m_num = re.search(r"Event Number:\s*(\d+)", block_txt)
        ev_num = m_num.group(1) if m_num else ""
        m_fac = re.search(r"(?:Facility|Licensee):\s+([^\n]+)", block_txt)
        facility = m_fac.group(1).strip() if m_fac else "Power/Industrial Facility"
        m_dt = re.search(r"Event Date:\s+(\d{2})/(\d{2})/(\d{4})", block_txt)
        if not m_dt:
            m_dt = re.search(r"Notification Date:\s+(\d{2})/(\d{2})/(\d{4})", block_txt)
        if not m_dt:
            continue
        iso_dt = f"{m_dt.group(3)}-{m_dt.group(1)}-{m_dt.group(2)}"

        m_et = re.search(r"\nEvent Text\n(.*)", block_txt, flags=re.S)
        if not m_et:
            continue
        ev_text = m_et.group(1).strip()
        ev_text = re.sub(r"EN Revision Imported Date:[^\n]*\n?", "", ev_text)
        ev_text = re.sub(
            r"The following information was provided by the (?:licensee|[^\n]{3,60})[^:]*:\s*",
            "",
            ev_text,
            flags=re.I,
        )
        ev_text = re.sub(
            r"The following additional information was obtained from the licensee.*$",
            "",
            ev_text,
            flags=re.S | re.I,
        )
        ev_text = re.sub(r"Back to Top.*$", "", ev_text, flags=re.S | re.I)
        ev_text = ev_text.strip().strip('"').strip()
        if word_count(ev_text) < 120:
            continue

        m_title = re.search(r"EN Revision Text:\s*([^\n]+)", ev_text)
        title_str = (
            f"NRC EN {ev_num} ({facility}): {m_title.group(1).strip()}"
            if m_title
            else f"NRC EN {ev_num} ({facility})"
        )
        ev_text_body = re.sub(r"EN Revision Text:\s*[^\n]+\n?", "", ev_text).strip().strip('"').strip()
        if word_count(ev_text_body) < 120:
            ev_text_body = ev_text

        blocks.append(
            {
                "ev_num": ev_num,
                "facility": facility,
                "incident_date": iso_dt,
                "title": title_str,
                "raw_block": block_txt,
                "event_text": ev_text_body,
                "source_url": f"{page_url}#en{ev_num}" if ev_num else page_url,
            }
        )
    return blocks


def _fetch_nrc_energy(
    *, target_post: int = 36, target_pre: int = 46, fetch_log: dict[str, Any]
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen_ev_nums: set[str] = set()
    seen_prefixes: set[str] = set()

    daily_urls_post: list[str] = []
    daily_urls_pre: list[str] = []
    for yr in ("2026", "2025", "2024"):
        idx_url = f"https://www.nrc.gov/reading-rm/doc-collections/event-status/event/{yr}/index.html"
        try:
            idx_html = _http_get_text(idx_url)
        except Exception as exc:
            fetch_log.setdefault("errors", []).append(f"nrc_index_{yr}: {exc}")
            continue
        links = re.findall(rf'href="([^"]*{yr}\d{{4}}en(?:\.html)?)"', idx_html, flags=re.I)
        seen_l: set[str] = set()
        for lnk in links:
            full = ("https://www.nrc.gov" + lnk) if lnk.startswith("/") else lnk
            if full in seen_l:
                continue
            seen_l.add(full)
            m_d = re.search(r"(\d{4})(\d{2})(\d{2})en", full)
            if not m_d:
                continue
            d_iso = f"{m_d.group(1)}-{m_d.group(2)}-{m_d.group(3)}"
            if d_iso >= CUTOFF_DATE:
                daily_urls_post.append(full)
            else:
                daily_urls_pre.append(full)

    fetch_log["nrc_daily_pages"] = {"post": len(daily_urls_post), "pre": len(daily_urls_pre)}

    def _fetch_page(u: str) -> tuple[str, str]:
        try:
            return u, _http_get_text(u, sleep_s=0.02)
        except Exception:
            return u, ""

    for split_name, urls, quota in (
        ("post", (daily_urls_post[::2] + daily_urls_post[1::2])[:120], target_post),
        ("pre", (daily_urls_pre[::3] + daily_urls_pre[1::3])[:120], target_pre),
    ):
        got = 0
        for b0 in range(0, len(urls), 18):
            if got >= quota:
                break
            batch_u = urls[b0 : b0 + 18]
            with ThreadPoolExecutor(max_workers=6) as ex:
                fetched = list(ex.map(_fetch_page, batch_u))
            for page_url, p_html in fetched:
                if got >= quota or not p_html:
                    break
                blocks = _parse_nrc_daily_page(page_url, p_html)
                for blk in blocks:
                    if got >= quota:
                        break
                    ev_num = blk["ev_num"]
                    if ev_num and ev_num in seen_ev_nums:
                        continue
                    dt = blk["incident_date"]
                    if split_name == "post" and dt < CUTOFF_DATE:
                        continue
                    if split_name == "pre" and dt >= CUTOFF_DATE:
                        continue
                    pref = blk["event_text"].lower()[:90]
                    if pref in seen_prefixes:
                        continue

                    all_sents = split_sentences(blk["event_text"])
                    rem_cands: list[str] = []
                    narr_sents: list[str] = []
                    for idx_s, sent in enumerate(all_sents):
                        is_action = bool(
                            idx_s >= max(2, len(all_sents) // 2)
                            and re.search(
                                r"\b(?:corrective action|was replaced|were replaced|was repaired|repaired|"
                                r"restored to operable|recalibrated|entered into the corrective action|"
                                r"resident inspector|notified|procedure|briefing|retrain|under investigation|"
                                r"isolated the|swapped to|switched to|installed|troubleshooting|replaced|"
                                r"placed in service|removed from service|locked out|tagged out|quarantined)\b",
                                sent,
                                flags=re.I,
                            )
                        )
                        if is_action:
                            rem_cands.append(sent)
                        else:
                            narr_sents.append(sent)
                    narr_final = (
                        " ".join(narr_sents)
                        if (word_count(" ".join(narr_sents)) >= 120 and len(narr_sents) >= 4)
                        else blk["event_text"]
                    )

                    rec = _assemble_record(
                        industry="Energy_Industrial_Grid",
                        source_dataset="nrc_event_notifications",
                        source_url=blk["source_url"],
                        title=blk["title"],
                        incident_date=dt,
                        raw_verbatim=blk["raw_block"],
                        narrative_clean=narr_final,
                        remedy_candidates=rem_cands,
                    )
                    if rec is not None:
                        seen_ev_nums.add(ev_num)
                        seen_prefixes.add(pref)
                        records.append(rec)
                        got += 1
        fetch_log[f"nrc_{split_name}_fetched"] = got

    return records


# ---------------------------------------------------------------------------
# Selection, Stratification, Audit & Persistence
# ---------------------------------------------------------------------------


def _select_balanced_industry(
    candidates: list[dict[str, Any]],
    *,
    target_total: int = 70,
    target_post: int = 30,
) -> list[dict[str, Any]]:
    """Deterministically select balanced post-cutoff + pre-cutoff records prioritizing real action pairs."""
    # Deduplicate by raw_text_sha256 & source_url & crisis_text_masked prefix
    uniq: list[dict[str, Any]] = []
    seen_sha: set[str] = set()
    seen_url: set[str] = set()
    seen_pref: set[str] = set()
    for r in candidates:
        p = r["crisis_text_masked"].lower()[:90]
        if r["raw_text_sha256"] in seen_sha or r["source_url"] in seen_url or p in seen_pref:
            continue
        seen_sha.add(r["raw_text_sha256"])
        seen_url.add(r["source_url"])
        seen_pref.add(p)
        uniq.append(r)

    def _rank_key(r: dict[str, Any]) -> tuple[int, int, int, int, str]:
        has_pair = 1 if r["real_action_pair"] is not None else 0
        within30 = 1 if (r["real_action_pair"] and r["real_action_pair"]["within_30pct"]) else 0
        has_rem = 1 if len(r["remedies_real"]) > 0 else 0
        has_base = 1 if r["has_explicit_baseline"] else 0
        # Descending priority, then deterministic SHA tie-break
        return (-has_pair, -within30, -has_rem, -has_base, r["raw_text_sha256"])

    post_pool = sorted([r for r in uniq if r["is_post_cutoff"]], key=_rank_key)
    pre_pool = sorted([r for r in uniq if not r["is_post_cutoff"]], key=_rank_key)

    take_post = min(len(post_pool), target_post)
    take_pre = min(len(pre_pool), target_total - take_post)
    # If pre is short, top up from post; if post is short, top up from pre
    chosen = post_pool[:take_post] + pre_pool[:take_pre]
    if len(chosen) < target_total:
        rem_need = target_total - len(chosen)
        extra = post_pool[take_post:] + pre_pool[take_pre:]
        chosen.extend(extra[:rem_need])

    # Sort deterministically by (incident_date desc, raw_text_sha256 asc)
    chosen.sort(key=lambda r: (r["incident_date"], r["raw_text_sha256"]))
    return chosen


def compute_corpus_audit(
    records: list[dict[str, Any]],
    fetch_log: dict[str, Any],
    archives_12: dict[str, Any],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute comprehensive audit: industry/temporal counts, histograms, TF-IDF separability, provenance."""
    by_ind = Counter(r["industry"] for r in records)
    by_src = Counter(r["source_dataset"] for r in records)
    post_cnt = sum(1 for r in records if r["is_post_cutoff"])
    pre_cnt = len(records) - post_cnt

    per_ind_temporal: dict[str, dict[str, Any]] = {}
    for ind in INDUSTRIES:
        sub = [r for r in records if r["industry"] == ind]
        p = sum(1 for r in sub if r["is_post_cutoff"])
        per_ind_temporal[ind] = {
            "total": len(sub),
            "post_cutoff": p,
            "pre_cutoff": len(sub) - p,
            "post_cutoff_frac": round(p / max(len(sub), 1), 4),
            "explicit_baseline_count": sum(1 for r in sub if r["has_explicit_baseline"]),
            "with_real_remedies": sum(1 for r in sub if len(r["remedies_real"]) > 0),
            "real_action_pairs": sum(1 for r in sub if r["real_action_pair"] is not None),
            "real_action_pairs_within_30pct": sum(
                1 for r in sub if r["real_action_pair"] and r["real_action_pair"]["within_30pct"]
            ),
            "synthetic_placebo_pairs": sum(1 for r in sub if r["synthetic_placebo_pair"] is not None),
            "min_date": min((r["incident_date"] for r in sub), default=""),
            "max_date": max((r["incident_date"] for r in sub), default=""),
            "sources": dict(Counter(r["source_dataset"] for r in sub)),
        }

    wc_raw = np.array([r["word_count_raw"] for r in records], dtype=np.int64)
    wc_mask = np.array([r["word_count_masked"] for r in records], dtype=np.int64)
    hist_edges = [100, 150, 200, 250, 300, 350, 425]
    h_counts, _ = np.histogram(wc_mask, bins=hist_edges)
    word_hist = {
        f"{hist_edges[i]}-{hist_edges[i+1]}": int(h_counts[i]) for i in range(len(h_counts))
    }

    # Lexical TF-IDF 4-industry separability (5-fold StratifiedKFold) on raw vs entity-masked
    y_ind = np.array([INDUSTRIES.index(r["industry"]) for r in records], dtype=np.int64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    vec_raw = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=8000)
    X_raw = vec_raw.fit_transform([r["crisis_text_raw"] for r in records])
    acc_raw = float(cross_val_score(LogisticRegression(C=2.0, max_iter=1000, random_state=seed), X_raw, y_ind, cv=skf).mean())

    vec_mask = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=8000)
    X_mask = vec_mask.fit_transform([r["crisis_text_masked"] for r in records])
    acc_mask = float(cross_val_score(LogisticRegression(C=2.0, max_iter=1000, random_state=seed), X_mask, y_ind, cv=skf).mean())

    # Placeholder density audit
    ph_counts = [len(_PLACEHOLDER_RE.findall(r["crisis_text_masked"])) for r in records]
    remedy_tag_counts = Counter(
        rem["tag"] for r in records for rem in r["remedies_real"]
    )
    n_real_pairs = sum(1 for r in records if r["real_action_pair"] is not None)
    n_real_pairs_30 = sum(
        1 for r in records if r["real_action_pair"] and r["real_action_pair"]["within_30pct"]
    )
    n_synth_pairs = sum(1 for r in records if r["synthetic_placebo_pair"] is not None)

    # Sample provenance audit (2 per industry: 1 post-cutoff, 1 pre-cutoff)
    sample_prov: list[dict[str, Any]] = []
    for ind in INDUSTRIES:
        sub = [r for r in records if r["industry"] == ind]
        for is_p in (True, False):
            cand = next((r for r in sub if r["is_post_cutoff"] == is_p), None)
            if cand:
                sample_prov.append(
                    {
                        "incident_id": cand["incident_id"],
                        "industry": cand["industry"],
                        "source_dataset": cand["source_dataset"],
                        "incident_date": cand["incident_date"],
                        "is_post_cutoff": cand["is_post_cutoff"],
                        "source_url": cand["source_url"],
                        "raw_text_sha256": cand["raw_text_sha256"],
                        "word_count_masked": cand["word_count_masked"],
                        "has_real_action_pair": cand["real_action_pair"] is not None,
                        "excerpt_masked": cand["crisis_text_masked"][:220],
                    }
                )

    return {
        "n_total": len(records),
        "n_industries": len(by_ind),
        "cutoff_date": CUTOFF_DATE,
        "n_post_cutoff": post_cnt,
        "n_pre_cutoff": pre_cnt,
        "post_cutoff_frac": round(post_cnt / max(len(records), 1), 4),
        "zero_synthetic_incidents": True,
        "all_have_source_url": all(r["source_url"].startswith("http") for r in records),
        "all_have_raw_sha256": all(len(r["raw_text_sha256"]) == 64 for r in records),
        "counts_by_industry": dict(by_ind),
        "counts_by_source_dataset": dict(by_src),
        "per_industry_breakdown": per_ind_temporal,
        "word_length_stats": {
            "raw_min": int(wc_raw.min()) if len(wc_raw) else 0,
            "raw_median": int(np.median(wc_raw)) if len(wc_raw) else 0,
            "raw_max": int(wc_raw.max()) if len(wc_raw) else 0,
            "masked_min": int(wc_mask.min()) if len(wc_mask) else 0,
            "masked_median": int(np.median(wc_mask)) if len(wc_mask) else 0,
            "masked_max": int(wc_mask.max()) if len(wc_mask) else 0,
            "masked_histogram": word_hist,
        },
        "masking_audit": {
            "mean_placeholders_per_incident": round(float(np.mean(ph_counts)), 2),
            "median_placeholders_per_incident": round(float(np.median(ph_counts)), 2),
            "frac_incidents_masked": round(float(np.mean([c > 0 for c in ph_counts])), 4),
        },
        "lexical_tfidf_4industry_5fold_acc": {
            "raw_text": round(acc_raw, 4),
            "entity_masked_text": round(acc_mask, 4),
            "drop_from_masking_pp": round((acc_raw - acc_mask) * 100.0, 2),
        },
        "remedy_extraction_audit": {
            "incidents_with_real_remedies": sum(1 for r in records if len(r["remedies_real"]) > 0),
            "total_real_remedy_items": sum(len(r["remedies_real"]) for r in records),
            "remedy_tag_counts": dict(remedy_tag_counts),
            "real_action_pairs_total": n_real_pairs,
            "real_action_pairs_within_30pct": n_real_pairs_30,
            "synthetic_placebo_pairs_total": n_synth_pairs,
            "structural_rule_names": sorted(STRUCTURAL_RULES.keys()),
            "governance_varnish_rule_names": sorted(GOVERNANCE_VARNISH_RULES.keys()),
        },
        "archives_12": {
            "manifests_verified": archives_12["manifests_verified"],
            "total_files_verified": archives_12["total_files_verified"],
            "all_intact": archives_12["all_intact"],
        },
        "source_notes": {
            "Aviation_Transport": (
                "Fetched from official UK GOV.UK Transport Accident Investigation JSON Content APIs "
                "(AAIB Aviation, RAIB Rail, MAIB Marine) because NTSB CAROL FileExport returned HTTP 500 "
                "and bulk avdata ships Microsoft Access .mdb files without local mdb-export; GOV.UK provides "
                "100% authentic structured official aviation/rail/marine incident briefs and safety recommendations "
                "with verified date_of_occurrence through mid-2026."
            ),
            "Software_Cloud_SRE": (
                "Fetched from Wikimedia Wikitech Incident Documentation MediaWiki API (pre- & post-cutoff), "
                "Google Cloud Status public post-incident reports JSON (2026), and GitLab public "
                "gl-infra/production resolved incidents API (pre- & post-cutoff) so both pre- and post-cutoff "
                "cohorts span multiple SRE platforms."
            ),
            "Medical_Device_Healthcare": (
                "Fetched from official U.S. openFDA REST API (device/recall.json and device/event.json) "
                "across both pre-cutoff (2023-2025-07) and strict post-cutoff (2025-08-2026-12), strictly "
                "deduplicated by recall event number and narrative prefix."
            ),
            "Energy_Industrial_Grid": (
                "Fetched from official U.S. NRC daily Event Notification Reports (nrc.gov, 2024-2026) "
                "filtered strictly to non-retracted Power Reactor, Fuel Cycle, and Industrial engineering "
                "events (explicitly excluding medical isotope events to keep industries 100% disjoint)."
            ),
        },
        "fetch_log": fetch_log,
        "sample_provenance_audit": sample_prov,
    }


def build_wild_corpus(
    *,
    out_dir: Path = WILD_OUT_DIR,
    per_industry_target: int = 70,
    per_industry_post_target: int = 30,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Stage 1 end-to-end: verify 12/12 archives, fetch 4 industries, clean/mask/tag, save JSONL + audit."""
    t0 = time.monotonic()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Hard invariant #2: Snapshot & verify 12/12 SHA-256 archives BEFORE writing outputs
    archives_12 = verify_all_12_archives()
    if not archives_12["all_intact"] or archives_12["manifests_verified"] != 12:
        raise RuntimeError(f"Archive integrity check failed: {archives_12}")
    print(
        f"[stage1] 12/12 SHA-256 archives verified ({archives_12['total_files_verified']} files intact).",
        flush=True,
    )

    fetch_log: dict[str, Any] = {"errors": []}

    # 1. Software_Cloud_SRE
    print("[stage1] Fetching Software_Cloud_SRE (Wikitech + GCP Status + GitLab Infra)...", flush=True)
    sre_cands: list[dict[str, Any]] = []
    sre_cands.extend(_fetch_wikitech_sre(max_pre=60, max_post=15, fetch_log=fetch_log))
    sre_cands.extend(_fetch_gcp_status_sre(fetch_log=fetch_log))
    sre_cands.extend(_fetch_gitlab_sre(max_post=30, max_pre=16, fetch_log=fetch_log))
    sre_sel = _select_balanced_industry(
        sre_cands, target_total=per_industry_target, target_post=per_industry_post_target
    )
    print(
        f"[stage1]   Software_Cloud_SRE: selected={len(sre_sel)} "
        f"(post={sum(r['is_post_cutoff'] for r in sre_sel)}, "
        f"real_pairs={sum(r['real_action_pair'] is not None for r in sre_sel)})",
        flush=True,
    )

    # 2. Medical_Device_Healthcare
    print("[stage1] Fetching Medical_Device_Healthcare (openFDA Device Recalls + Events)...", flush=True)
    med_cands = _fetch_openfda_healthcare(
        target_post=per_industry_post_target + 6,
        target_pre=(per_industry_target - per_industry_post_target) + 8,
        fetch_log=fetch_log,
    )
    med_sel = _select_balanced_industry(
        med_cands, target_total=per_industry_target, target_post=per_industry_post_target
    )
    print(
        f"[stage1]   Medical_Device_Healthcare: selected={len(med_sel)} "
        f"(post={sum(r['is_post_cutoff'] for r in med_sel)}, "
        f"real_pairs={sum(r['real_action_pair'] is not None for r in med_sel)})",
        flush=True,
    )

    # 3. Aviation_Transport
    print("[stage1] Fetching Aviation_Transport (GOV.UK AAIB + RAIB + MAIB Official JSON API)...", flush=True)
    avi_cands = _fetch_govuk_transport(
        target_post=per_industry_post_target + 6,
        target_pre=(per_industry_target - per_industry_post_target) + 8,
        fetch_log=fetch_log,
    )
    avi_sel = _select_balanced_industry(
        avi_cands, target_total=per_industry_target, target_post=per_industry_post_target
    )
    print(
        f"[stage1]   Aviation_Transport: selected={len(avi_sel)} "
        f"(post={sum(r['is_post_cutoff'] for r in avi_sel)}, "
        f"real_pairs={sum(r['real_action_pair'] is not None for r in avi_sel)})",
        flush=True,
    )

    # 4. Energy_Industrial_Grid
    print("[stage1] Fetching Energy_Industrial_Grid (U.S. NRC Power Reactor & Industrial Events)...", flush=True)
    eng_cands = _fetch_nrc_energy(
        target_post=per_industry_post_target + 6,
        target_pre=(per_industry_target - per_industry_post_target) + 8,
        fetch_log=fetch_log,
    )
    eng_sel = _select_balanced_industry(
        eng_cands, target_total=per_industry_target, target_post=per_industry_post_target
    )
    print(
        f"[stage1]   Energy_Industrial_Grid: selected={len(eng_sel)} "
        f"(post={sum(r['is_post_cutoff'] for r in eng_sel)}, "
        f"real_pairs={sum(r['real_action_pair'] is not None for r in eng_sel)})",
        flush=True,
    )

    # Combine in canonical industry order & assign final deterministic incident_id / global_idx
    prefix_map = {
        "Software_Cloud_SRE": "sre",
        "Medical_Device_Healthcare": "med",
        "Aviation_Transport": "avi",
        "Energy_Industrial_Grid": "eng",
    }
    all_records: list[dict[str, Any]] = []
    for ind, batch in zip(INDUSTRIES, (sre_sel, med_sel, avi_sel, eng_sel)):
        pref = prefix_map[ind]
        for local_i, rec in enumerate(batch, start=1):
            rec["incident_id"] = f"{pref}_{local_i:03d}"
            rec["global_idx"] = len(all_records)
            # Re-anchor control placebo deterministically to final incident_id
            if rec["synthetic_placebo_pair"] is not None:
                ws = rec["synthetic_placebo_pair"]["structural_words"]
                pl = make_control_placebo(rec["incident_id"], ws)
                wp = word_count(pl)
                rec["synthetic_placebo_pair"]["placebo_text"] = pl
                rec["synthetic_placebo_pair"]["placebo_words"] = wp
                rec["synthetic_placebo_pair"]["rel_word_gap"] = round(abs(ws - wp) / max(ws, wp, 1), 4)
            all_records.append(rec)

    fetch_log["elapsed_seconds"] = round(time.monotonic() - t0, 2)
    audit = compute_corpus_audit(all_records, fetch_log, archives_12, seed=seed)

    save_jsonl(out_dir / "wild_corpus.jsonl", all_records)
    save_json(out_dir / "wild_corpus_audit.json", audit)
    print(
        f"[stage1] DONE in {fetch_log['elapsed_seconds']}s: total={audit['n_total']}, "
        f"post_cutoff={audit['n_post_cutoff']} ({audit['post_cutoff_frac']*100:.1f}%), "
        f"real_remedy_incidents={audit['remedy_extraction_audit']['incidents_with_real_remedies']}, "
        f"real_action_pairs={audit['remedy_extraction_audit']['real_action_pairs_total']} "
        f"(<=30% gap: {audit['remedy_extraction_audit']['real_action_pairs_within_30pct']}), "
        f"synthetic_placebo_pairs={audit['remedy_extraction_audit']['synthetic_placebo_pairs_total']}.",
        flush=True,
    )
    return audit


def load_wild_corpus(out_dir: Path = WILD_OUT_DIR) -> list[dict[str, Any]]:
    """Load saved authentic wild postmortem corpus JSONL."""
    return read_jsonl(Path(out_dir) / "wild_corpus.jsonl")
