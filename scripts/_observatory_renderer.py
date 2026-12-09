"""HTML, Asset Assembly, and Public-Firewall Verification for the Maximal WebGL2 Observatory.

Zero-DL, Zero-CDN template renderer emitting:
  - `index.html` (2.5D Parallax Visual Essay + 12 embedded WebGL2 stages + one-click Theater expansion)
  - `views/index.html` (12-View Maximal Atlas Gallery)
  - `views/<slug>.html` (12 dedicated standalone full-screen 60k-85k particle WebGL2 Theater pages)
  - `assets/styles.css`, `assets/theater.js`, and `assets/app.js`
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

ASSETS_SRC_DIR = Path(__file__).resolve().parent / "observatory_assets"

FAVICON_DATA_URI = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E"
    "%3Ccircle cx='16' cy='16' r='14' fill='%2305070d' stroke='%2338bdf8' stroke-width='2.5'/%3E"
    "%3Ccircle cx='16' cy='16' r='6' fill='%23e879f9'/%3E%3C/svg%3E"
)

THEATER_VIEWS: list[dict[str, str]] = [
    {
        "num": "01",
        "slug": "01-undulating-manifold",
        "title": "How Wide an AI's Thinking Opens Up Inside",
        "chapter_id": "chapter-0-hero",
        "chapter_tag": "Opening Story",
    },
    {
        "num": "02",
        "slug": "02-double-shadow-collapse",
        "title": "Why Flat Scorecards Hide What Happens Inside",
        "chapter_id": "chapter-0-rig",
        "chapter_tag": "Chapter 0",
    },
    {
        "num": "03",
        "slug": "03-grassmannian-4d-cloud",
        "title": "4-Corner Idea Cloud: Truth, Safety & Choices",
        "chapter_id": "chapter-0-rig",
        "chapter_tag": "Chapter 0",
    },
    {
        "num": "04",
        "slug": "04-mri-eval-gyro-gantry",
        "title": "The 30-Second AI Brain Scanner (6 Quick Checkups)",
        "chapter_id": "chapter-1-mri-eval",
        "chapter_tag": "Chapter 1",
    },
    {
        "num": "05",
        "slug": "05-spectral-pulse-landscape",
        "title": "How Well Brain Scans Predict Real Problem-Solving",
        "chapter_id": "chapter-1-mri-eval",
        "chapter_tag": "Chapter 1",
    },
    {
        "num": "06",
        "slug": "06-shortcut-angiography-crystals",
        "title": "Real Thinking vs. Lucky Guesses & Smooth-Talking Fluff",
        "chapter_id": "chapter-2-angiography",
        "chapter_tag": "Chapter 2",
    },
    {
        "num": "07",
        "slug": "07-so4-hopf-geodesic-bridge",
        "title": "Taking the Safe Curved Bridge Between Ideas",
        "chapter_id": "chapter-3-platonic",
        "chapter_tag": "Chapter 3",
    },
    {
        "num": "08",
        "slug": "08-gate1-hollow-donut-null",
        "title": "The Fake Donut Trick: How Random Noise Fools Tests",
        "chapter_id": "chapter-3-platonic",
        "chapter_tag": "Chapter 3",
    },
    {
        "num": "09",
        "slug": "09-uncollapsed-sideband-chamber",
        "title": "Reading the AI's Mind Before It Speaks",
        "chapter_id": "chapter-4-sideband",
        "chapter_tag": "Chapter 4",
    },
    {
        "num": "10",
        "slug": "10-grassmannian-keystone-arches",
        "title": "Why Copy-Paste Clutter Pushes Out the One Clue That Matters",
        "chapter_id": "chapter-5-memory",
        "chapter_tag": "Chapter 5",
    },
    {
        "num": "11",
        "slug": "11-long-context-128k-ribbons",
        "title": "Remembering One Key Fact Across a Whole Book",
        "chapter_id": "chapter-5-memory",
        "chapter_tag": "Chapter 5",
    },
    {
        "num": "12",
        "slug": "12-dark-continuum-synthesizer",
        "title": "What Three Different AIs Share Beneath Surface Words",
        "chapter_id": "chapter-6-dark-continuum",
        "chapter_tag": "Chapter 6",
    },
]


def load_frontend_assets() -> dict[str, str]:
    """Read and assemble modular offline CSS/JS assets from `scripts/observatory_assets/`."""
    styles_css = (ASSETS_SRC_DIR / "styles.css").read_text(encoding="utf-8")
    theater_parts = [
        (ASSETS_SRC_DIR / name).read_text(encoding="utf-8")
        for name in ("core.js", "builders_part1.js", "builders_part2.js", "theater_ui.js")
    ]
    theater_js = "\n".join(theater_parts)
    app_js = (ASSETS_SRC_DIR / "app.js").read_text(encoding="utf-8")
    return {
        "styles.css": styles_css,
        "theater.js": theater_js,
        "app.js": app_js,
    }


def _stage_corner_actions(slug: str, label: str) -> str:
    return (
        f'<div class="gl-stage-actions">'
        f'<button type="button" class="gl-act-btn gl-act-neon" data-ask-neon-view="{slug}" '
        f'aria-label="Highlight dots and ask the AI Guide about {label}" '
        f'title="Open full-screen 3D view, circle dots, and ask the AI Guide">✦ Ask AI</button>'
        f'<button type="button" class="gl-act-btn" data-maximize-view="{slug}" '
        f'aria-label="Expand {label} to full-screen 3D" title="Open full-screen interactive 3D view">⤢ Full 3D</button>'
        f'<a class="gl-act-btn gl-act-ext" href="./views/{slug}.html" '
        f'aria-label="Open standalone page for {label}" title="Open standalone 3D page">↗</a>'
        f"</div>"
    )


def render_index_html(tier: str) -> str:
    vault_btn = (
        '<button type="button" class="masthead-link vault-trigger" id="vault-open-btn">Private Lab Notes</button>'
        if tier == "vault"
        else ""
    )
    vault_dialog = (
        """
  <dialog id="vault-dialog" class="vault-dialog" aria-labelledby="vault-dialog-title">
    <div class="dialog-head">
      <h2 id="vault-dialog-title" style="margin:0;font-size:1.3rem;">Private Lab Deep-Dive: Flat-Score Traps</h2>
      <button type="button" class="dialog-close" id="vault-close-btn">Close</button>
    </div>
    <div id="vault-dialog-body"></div>
  </dialog>
"""
        if tier == "vault"
        else ""
    )
    parent_link = (
        '<a class="masthead-link" href="../index.html">Main Project Home</a>'
        if tier == "public"
        else ""
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Looking Inside an AI's Brain in 3D — Why Flat Scorecards Miss How AI Thinks</title>
  <link rel="icon" href="{FAVICON_DATA_URI}" />
  <link rel="stylesheet" href="./assets/styles.css" />
</head>
<body>
  <header class="corner-masthead" id="corner-masthead" aria-label="Site navigation" inert>
    <button type="button" class="wordmark" id="wordmark-top">Looking Inside an AI's Brain</button>
    <div class="masthead-actions">
      <div class="segmented" role="group" aria-label="Display mode">
        <button type="button" class="seg-btn active" data-view-mode="story" aria-pressed="true">Story + 3D Demos</button>
        <button type="button" class="seg-btn" data-view-mode="compact" aria-pressed="false">Quick Dashboard</button>
      </div>
      <a class="masthead-link theater-atlas-link" href="./views/index.html">All 12 3D Views</a>
      {vault_btn}
      {parent_link}
    </div>
  </header>

  <section class="hero-stage" id="chapter-0-hero" aria-label="Opening stage">
    <div class="hero-theater-actions">
      <button type="button" class="gl-act-btn gl-act-neon" data-ask-neon-view="01-undulating-manifold" aria-label="Highlight dots and ask the AI Guide about the Opening 3D Landscape" title="Open full-screen 3D view, circle dots, and ask our AI Guide">✦ Highlight &amp; Ask AI</button>
      <button type="button" class="gl-act-btn" data-maximize-view="01-undulating-manifold" aria-label="Expand Opening 3D Landscape to full screen" title="Explore this 3D brain landscape in full screen">⤢ Full 3D</button>
      <a class="gl-act-btn gl-act-ext" href="./views/01-undulating-manifold.html" aria-label="Open standalone page for the Opening 3D Landscape" title="Open standalone 3D page">Full Page ↗</a>
    </div>
    <div class="hero-layer hero-z-scene" data-parallax="0.18">
      <img id="hero-plate-img" src="./assets/plates/plate_0_manifold_thesis.webp" alt="A simple flat line graph sitting above a glowing 3D landscape of how an AI thinks inside" />
    </div>
    <div class="hero-z-title" data-parallax="0.32">
      <h1 class="hero-title">Looking Inside an AI's Brain</h1>
    </div>
    <div class="hero-layer hero-z-mid" data-parallax="0.52">
      <canvas class="hero-canvas" id="hero-manifold-canvas" width="1280" height="720" aria-label="Interactive 3D glowing landscape of AI thinking"></canvas>
    </div>
    <div class="hero-layer hero-z-near" data-parallax="0.82">
      <svg class="hero-reticle" viewBox="0 0 1440 900" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
        <circle cx="720" cy="465" r="290" fill="none" stroke="#9fb0c7" stroke-opacity="0.22" stroke-width="1" stroke-dasharray="4 8" />
        <circle cx="720" cy="465" r="375" fill="none" stroke="#38bdf8" stroke-opacity="0.18" stroke-width="1" />
        <line x1="88" y1="465" x2="215" y2="465" stroke="#9fb0c7" stroke-opacity="0.35" stroke-width="1" />
        <line x1="1225" y1="465" x2="1352" y2="465" stroke="#9fb0c7" stroke-opacity="0.35" stroke-width="1" />
        <path d="M96 96 H144 M96 96 V144 M1344 96 H1296 M1344 96 V144 M96 804 H144 M96 804 V756 M1344 804 H1296 M1344 804 V756" fill="none" stroke="#cbd5e1" stroke-opacity="0.4" stroke-width="1.25" />
      </svg>
    </div>
    <div class="hero-lower">
      <p class="hero-sub">Judging an AI only by a flat test score is like judging a mountain range by its shadow on the ground. Explore real 3D scans of how AI actually thinks below.</p>
      <div class="hero-cta-row">
        <a class="cta-primary" href="#chapter-0-rig">Start the Visual Tour</a>
        <a class="cta-secondary" href="./views/index.html">Explore All 12 3D Views</a>
      </div>
    </div>
  </section>

  <main class="essay-main">
    <!-- CHAPTER 0: WHY FLAT SCORECARDS MISS HOW AI THINKS -->
    <section class="chapter" id="chapter-0-rig">
      <div class="chapter-header">
        <h2>Why Flat Scorecards Miss How AI Actually Thinks</h2>
        <p class="chapter-lead">When an AI reads a hard question, its thinking opens up 5 to 9 times wider in its middle layers before squeezing back down to pick one word at a time. Drag the angle or flattening sliders below to watch four completely separate groups of ideas crash right on top of each other when squashed onto a flat chart.</p>
      </div>
      <div class="chapter-grid">
        <div>
          <div class="parallax-stage portrait-plate" data-stage="ch0">
            <div class="p-plane p-scene" data-depth="0.12">
              <img id="plate-0-img" src="./assets/plates/plate_0_manifold_thesis.webp" alt="A flat line chart above a glowing 3D landscape of AI thought" />
            </div>
            <div class="p-plane p-near" data-depth="0.35">
              <svg class="p-overlay-svg" viewBox="0 0 800 600" aria-hidden="true">
                <path d="M24 24 H64 M24 24 V64 M776 576 H736 M776 576 V536" stroke="#38bdf8" stroke-opacity="0.55" stroke-width="1.5" fill="none" />
                <line x1="400" y1="26" x2="400" y2="48" stroke="#fbbf24" stroke-opacity="0.6" stroke-width="1.2" />
              </svg>
            </div>
          </div>
          <p class="plate-caption">Two AIs can look tied—or even backward—on a flat chart while thinking in completely different ways inside. Across three totally different AI families (Qwen3, Granite, and Mamba), thinking opens 5× to 9× wider in the middle layers before narrowing to speak.</p>
        </div>

        <div class="bench-card" id="rig-ch0">
          <div class="bench-head">
            <span class="bench-fig-id">Interactive Demo 0 · Flattening Test</span>
            <h3 class="bench-title">Watch Separate Ideas Collide on a Flat Chart</h3>
          </div>
          <div class="bench-controls">
            <div class="control-group">
              <label for="ch0-angle">Viewing Angle <span class="control-val" id="ch0-angle-val">38°</span></label>
              <input id="ch0-angle" type="range" min="0" max="180" value="38" step="1" />
            </div>
            <div class="control-group">
              <label for="ch0-compress">Squash to Flat <span class="control-val" id="ch0-compress-val">0% (Full 3D)</span></label>
              <input id="ch0-compress" type="range" min="0" max="100" value="0" step="1" />
            </div>
            <div class="control-group">
              <label for="ch0-block">Choose an Idea Cloud</label>
              <select id="ch0-block">
                <option value="block_426">Idea Group 426: Truth &amp; Safety (333 dots)</option>
                <option value="all_16">All 16 Idea Groups Combined (3,849 dots)</option>
                <option value="block_150">Idea Group 150: Risk &amp; Choices (194 dots)</option>
                <option value="block_232">Idea Group 232: Repeating Cycles (360 dots)</option>
              </select>
            </div>
          </div>
          <div class="instrument-split">
            <div class="instrument-canvas-wrap gl-stage-ch0">
              {_stage_corner_actions("02-double-shadow-collapse", "Why Flat Scorecards Hide What Happens Inside")}
              <canvas id="ch0-depth-canvas" class="gl-canvas" width="560" height="416" aria-label="3D landscape of AI thinking sitting beneath a flat line chart"></canvas>
            </div>
            <div class="instrument-canvas-wrap gl-stage-ch0">
              {_stage_corner_actions("03-grassmannian-4d-cloud", "4-Corner Idea Cloud")}
              <canvas id="ch0-cloud-canvas" class="gl-canvas" width="560" height="416" aria-label="3D cloud of four separate groups of AI ideas"></canvas>
            </div>
          </div>
          <div class="metrics-strip" id="ch0-metrics"></div>
          <div class="bench-foot">
            <span class="bench-hint">Drag either 3D picture to rotate it, or click Full 3D to zoom in and tap individual dots.</span>
            <span class="bench-readout" id="ch0-readout">Measuring gap between idea corners</span>
          </div>
        </div>
      </div>
    </section>

    <!-- CHAPTER 1: A 30-SECOND BRAIN SCAN FOR AI -->
    <section class="chapter" id="chapter-1-mri-eval">
      <div class="chapter-header">
        <h2>A 30-Second Brain Scan for AI (Catching Fake Ties)</h2>
        <p class="chapter-lead">Instead of waiting hours for an AI to type thousands of test answers, six quick internal checkups scan an AI's brain in under 30 seconds on a laptop. These checkups spot hidden damage from shrinking an AI's file size or memory—even when standard word-guessing charts get fooled backward.</p>
      </div>
      <div class="chapter-grid reverse">
        <div class="bench-card" id="rig-ch1">
          <div class="bench-head">
            <span class="bench-fig-id">Interactive Demo 1 · 6-Checkup Scanner</span>
            <h3 class="bench-title">Compare Two AI Brains Side by Side</h3>
          </div>
          <div class="bench-controls">
            <div class="segmented" id="ch1-pulse-tabs" role="tablist" aria-label="Choose a brain checkup"></div>
          </div>
          <div class="bench-controls">
            <div class="control-group">
              <label for="ch1-duel-select">Choose a Head-to-Head Matchup</label>
              <select id="ch1-duel-select">
                <option value="iso_2p5">Same File Size (2.5-bit): Smart Shrink vs. Careless Shrink</option>
                <option value="kv_4bit">Shrunk Working Memory (4-bit): Spike-Balanced vs. Unbalanced</option>
                <option value="cross_sub">Two Brain Designs: Qwen3 (Full Lookback) vs. Granite Hybrid (Fast Stream + 4 Lookback)</option>
                <option value="clamp_sub">Short-Memory Squeeze Test: Qwen3 vs. Granite Hybrid</option>
                <option value="track_a">More Saved Matchups: Shrunk Weights, Long Memory &amp; Brain Designs</option>
              </select>
            </div>
          </div>
          <div class="instrument-split">
            <div class="instrument-canvas-wrap gl-stage-split" id="ch1-gantry-svg-host" aria-label="3D 6-checkup AI brain scanner rings">
              {_stage_corner_actions("04-mri-eval-gyro-gantry", "The 30-Second AI Brain Scanner")}
              <canvas id="ch1-gantry-canvas" class="gl-canvas" width="540" height="390" aria-label="3D spinning rings comparing two AI brains across six checkups"></canvas>
            </div>
            <div class="instrument-canvas-wrap gl-stage-split">
              {_stage_corner_actions("05-spectral-pulse-landscape", "How Well Brain Scans Predict Real Problem-Solving")}
              <canvas id="ch1-compare-canvas" class="gl-canvas" width="540" height="390" aria-label="3D glowing pillars comparing scores of two AIs"></canvas>
            </div>
          </div>
          <div class="metrics-strip" id="ch1-metrics"></div>
          <div class="bench-foot">
            <span class="bench-hint" id="ch1-hint">Pick any of the 6 checkups above to spin the scanner rings and see how the two AIs differ.</span>
            <span class="bench-readout" id="ch1-readout">Loading brain scan</span>
          </div>
        </div>

        <div>
          <div class="parallax-stage" data-stage="ch1">
            <div class="p-plane p-scene" data-depth="0.14">
              <img id="plate-1-img" src="./assets/plates/plate_1_mri_eval_tomography.webp" alt="Six glowing scanner rings separating two AI brains that cast the same flat shadow" />
            </div>
            <div class="p-plane p-mid" data-depth="0.28">
              <svg class="p-overlay-svg" viewBox="0 0 1280 720" aria-hidden="true">
                <circle cx="640" cy="435" r="210" fill="none" stroke="#38bdf8" stroke-opacity="0.28" stroke-width="1.2" stroke-dasharray="6 10" />
              </svg>
            </div>
            <div class="p-plane p-near" data-depth="0.46">
              <svg class="p-overlay-svg" viewBox="0 0 1280 720" aria-hidden="true">
                <path d="M32 32 H82 M32 32 V82 M1248 688 H1198 M1248 688 V638" stroke="#e879f9" stroke-opacity="0.6" stroke-width="1.8" fill="none" />
              </svg>
            </div>
          </div>
          <p class="plate-caption">Two compressed AIs with the exact same file size (0 bytes apart): the carelessly shrunk one actually scores slightly better at guessing everyday filler words—fooling a standard flat chart—yet fails 7× worse on real multi-step puzzles (3.0% vs. 21.1%)! Meanwhile, Granite Hybrid's 4 full-lookback layers keep step order straight while its 36 fast-stream layers shrug off short-memory limits.</p>
          <div class="bench-card" style="margin-top:1rem;">
            <div class="bench-head">
              <span class="bench-fig-id">How Accurate Are These Predictions?</span>
              <h3 class="bench-title">Predicting Real Scores on 36 Brand-New Puzzles (Across 6 AI Setups)</h3>
            </div>
            <div class="bar-list" id="ch1-corr-bars"></div>
          </div>
        </div>
      </div>
    </section>

    <!-- CHAPTER 2: REAL THINKING VS. LUCKY GUESSES & SMOOTH-TALKING FLUFF -->
    <section class="chapter" id="chapter-2-angiography">
      <div class="chapter-header">
        <h2>Real Thinking vs. Lucky Guesses &amp; Smooth-Talking Fluff</h2>
        <p class="chapter-lead">A right-looking final answer often hides broken math steps, rambling long text, or confident corporate buzzwords. Click through the four cleanup steps below to peel off each trick and see how much genuine thinking is really underneath.</p>
      </div>
      <div class="chapter-grid">
        <div>
          <div class="parallax-stage" data-stage="ch2">
            <div class="p-plane p-scene" data-depth="0.14">
              <img id="plate-2-img" src="./assets/plates/plate_2_shortcut_angiography.webp" alt="Two glass crystals: deep glowing activity inside the left crystal versus a hollow right crystal with a surface lightning bolt" />
            </div>
            <div class="p-plane p-near" data-depth="0.44">
              <svg class="p-overlay-svg" viewBox="0 0 1280 720" aria-hidden="true">
                <line x1="640" y1="36" x2="640" y2="684" stroke="#9fb0c7" stroke-opacity="0.22" stroke-width="1" stroke-dasharray="4 6" />
                <path d="M28 28 H76 M28 28 V76 M1252 28 H1204 M1252 28 V76" stroke="#fbbf24" stroke-opacity="0.55" stroke-width="1.6" fill="none" />
              </svg>
            </div>
          </div>
          <p class="plate-caption">Deep thinking lighting up the middle (left) vs. a hollow shortcut skimming the surface (right). When we checked every math step by hand, over a third (25 of 70, or 35.7%) of "correct" answers actually had broken arithmetic inside! And our strict rules honestly ruled out an early live-nudging experiment when it underperformed.</p>
        </div>

        <div class="bench-card" id="rig-ch2">
          <div class="bench-head">
            <span class="bench-fig-id">Interactive Demo 2 · Fluff Remover</span>
            <h3 class="bench-title">Strip Away Shortcuts to Reveal Real Thinking</h3>
          </div>
          <div class="bench-controls">
            <div class="segmented" id="ch2-stage-tabs" role="tablist" aria-label="Choose a cleanup step">
              <button type="button" class="seg-btn active" data-stage="0" role="tab" aria-selected="true">Raw Test Scores</button>
              <button type="button" class="seg-btn" data-stage="1" role="tab" aria-selected="false">+ Check Every Math Step</button>
              <button type="button" class="seg-btn" data-stage="2" role="tab" aria-selected="false">+ Remove Length Bias</button>
              <button type="button" class="seg-btn" data-stage="3" role="tab" aria-selected="false">+ Strip Fancy Wording</button>
            </div>
          </div>
          <div class="instrument-canvas-wrap gl-stage-ch2" style="margin-bottom:1.1rem;">
            {_stage_corner_actions("06-shortcut-angiography-crystals", "Real Thinking vs. Lucky Guesses & Fluff")}
            <canvas id="ch2-angiography-gl" class="gl-canvas" width="680" height="300" aria-label="Two 3D glass crystals showing deep thinking on the left versus surface shortcuts on the right"></canvas>
          </div>
          <div class="bar-list" id="ch2-decomp-bars"></div>
          <div style="margin-top:1.25rem;padding-top:1rem;border-top:1px solid var(--border);">
            <div style="display:flex;justify-content:space-between;align-items:baseline;gap:0.75rem;margin-bottom:0.75rem;">
              <strong style="font-size:var(--text-body);color:var(--ink);">How Well Each AI Notices a Broken Step Mid-Answer (Higher = Better)</strong>
              <span class="status-cell status-falsified" id="ch2-pilot-badge">Loading check</span>
            </div>
            <div class="bar-list" id="ch2-pulse5-bars"></div>
          </div>
          <div class="bench-foot">
            <span class="bench-hint" id="ch2-stage-note">Click the four cleanup steps above to watch fake score boosts fade away until only real thinking stays.</span>
            <span class="bench-readout" id="ch2-readout">Step 1 active</span>
          </div>
        </div>
      </div>
    </section>

    <!-- CHAPTER 3: TAKING THE SAFE CURVED BRIDGE & THE FAKE DONUT TRICK -->
    <section class="chapter" id="chapter-3-platonic">
      <div class="chapter-header">
        <h2>Taking the Safe Curved Bridge Between Ideas (and Avoiding Fake Donuts)</h2>
        <p class="chapter-lead">Blending two AI ideas in a straight line cuts right through an empty dead zone where the AI stops making sense. Following the natural curved path keeps its thinking clear—and even lets a tiny 10-number rule transfer straight from one AI to a totally different AI. Slide the controls below to test both the curved bridge and an easy-to-fall-for optical illusion.</p>
      </div>
      <div class="chapter-grid reverse">
        <div class="bench-card" id="rig-ch3">
          <div class="bench-head">
            <span class="bench-fig-id">Interactive Demo 3 · Curved Path &amp; Illusion Test</span>
            <h3 class="bench-title">Curved Bridge vs. Straight Shortcut &amp; The Fake Donut Trick</h3>
          </div>
          <div class="bench-controls">
            <div class="control-group">
              <label for="ch3-t">Travel Along Path <span class="control-val" id="ch3-t-val">50%</span></label>
              <input id="ch3-t" type="range" min="0" max="100" value="50" step="1" />
            </div>
            <div class="control-group">
              <label for="ch3-topk">Keep Only Loudest Dots <span class="control-val" id="ch3-topk-val">100% (All)</span></label>
              <input id="ch3-topk" type="range" min="3" max="100" value="100" step="1" />
            </div>
            <div class="control-group">
              <label for="ch3-suite">Choose Idea Pair</label>
              <select id="ch3-suite">
                <option value="suite1_truth">Truth &amp; Safety (32.2% less error)</option>
                <option value="suite2_tree">Risk &amp; Choices (70.6% less error)</option>
              </select>
            </div>
          </div>
          <div class="instrument-split">
            <div class="instrument-canvas-wrap gl-stage-split">
              {_stage_corner_actions("07-so4-hopf-geodesic-bridge", "Taking the Safe Curved Bridge Between Ideas")}
              <canvas id="ch3-geodesic-canvas" class="gl-canvas" width="540" height="390" aria-label="3D glowing curved bridge looping around a red dead zone compared with a straight dashed line"></canvas>
            </div>
            <div class="instrument-canvas-wrap gl-stage-split">
              {_stage_corner_actions("08-gate1-hollow-donut-null", "The Fake Donut Trick")}
              <canvas id="ch3-gate1-canvas" class="gl-canvas" width="540" height="390" aria-label="3D cloud of random dots turning into a fake hollow donut when inner dots are erased"></canvas>
            </div>
          </div>
          <div class="metrics-strip" id="ch3-metrics"></div>
          <div class="bench-foot">
            <span class="bench-hint">Drag "Keep Only Loudest Dots" down to 3% to watch completely random dots turn into a fake hollow donut!</span>
            <span class="bench-readout" id="ch3-readout">Comparing curved bridge vs. straight line</span>
          </div>
        </div>

        <div>
          <div class="parallax-stage" data-stage="ch3">
            <div class="p-plane p-scene" data-depth="0.14">
              <img id="plate-3-img" src="./assets/plates/plate_3_platonic_tensor_bridge.webp" alt="A wide glowing bridge carrying 3D shapes between two AIs above a tiny narrow keyhole for plain text" />
            </div>
            <div class="p-plane p-near" data-depth="0.45">
              <svg class="p-overlay-svg" viewBox="0 0 1280 720" aria-hidden="true">
                <path d="M40 360 H180 M1100 360 H1240" stroke="#38bdf8" stroke-opacity="0.45" stroke-width="1.4" />
                <circle cx="640" cy="360" r="14" fill="none" stroke="#fbbf24" stroke-opacity="0.65" stroke-width="1.2" />
              </svg>
            </div>
          </div>
          <p class="plate-caption">Once we wipe away background noise that makes every AI thought look 99.5% alike, a tiny 10-number rule matches a giant 4,608-number system 100.0% of the time (461× smaller!) and carries straight over from Qwen3 to Granite with zero retraining (59.57%, beating a non-shared rule by +14.12 points).</p>
        </div>
      </div>
    </section>

    <!-- CHAPTER 4: READING THE AI'S MIND BEFORE IT SPEAKS -->
    <section class="chapter" id="chapter-4-sideband">
      <div class="chapter-header">
        <h2>Reading the AI's Mind Before It Speaks (and Catching Mistakes Halfway)</h2>
        <p class="chapter-lead">Before an AI finishes typing a smooth-sounding reply, its middle layers already know far more than its final output layer—and its internal path reveals confused loops halfway through a problem. Worse, trying to steer a stressed system with a rigid one-size-fits-all rule makes crises worse 63.3% of the time, whereas reading the live situation fixes 93.3% of them.</p>
      </div>
      <div class="chapter-grid">
        <div>
          <div class="parallax-stage" data-stage="ch4">
            <div class="p-plane p-scene" data-depth="0.14">
              <img id="plate-4-img" src="./assets/plates/plate_4_live_manifold_sideband.webp" alt="A glowing 3D brainwave monitor floating above a row of words being typed out" />
            </div>
            <div class="p-plane p-near" data-depth="0.42">
              <svg class="p-overlay-svg" viewBox="0 0 1280 720" aria-hidden="true">
                <line id="ch4-plate-cursor" x1="640" y1="70" x2="640" y2="640" stroke="#38bdf8" stroke-opacity="0.7" stroke-width="2" stroke-dasharray="6 4" />
              </svg>
            </div>
          </div>
          <p class="plate-caption">Drag the timeline slider to watch the glowing 3D brain activity move in lockstep with the words below—comparing deep thinking vs. speaking, catching bad problem-solving attempts halfway, and steering out of a crisis.</p>
        </div>

        <div class="bench-card" id="rig-ch4">
          <div class="bench-head">
            <span class="bench-fig-id">Interactive Demo 4 · Live Mind Monitor</span>
            <h3 class="bench-title">Thinking vs. Speaking, Early Warnings &amp; Crisis Steering</h3>
          </div>
          <div class="bench-controls">
            <div class="segmented" id="ch4-mode-tabs" role="tablist" aria-label="Choose a live brain monitor">
              <button type="button" class="seg-btn active" data-sideband="depth" role="tab" aria-selected="true">Mind vs. Mouth</button>
              <button type="button" class="seg-btn" data-sideband="horizon" role="tab" aria-selected="false">Stop Bad Tries Halfway</button>
              <button type="button" class="seg-btn" data-sideband="rk4" role="tab" aria-selected="false">Steering Out of Crisis</button>
            </div>
          </div>
          <div class="bench-controls">
            <div class="control-group">
              <label for="ch4-scrub">Move Along Timeline <span class="control-val" id="ch4-scrub-val">56%</span></label>
              <input id="ch4-scrub" type="range" min="0" max="100" value="56" step="1" />
            </div>
          </div>
          <div class="instrument-canvas-wrap gl-stage-wide">
            {_stage_corner_actions("09-uncollapsed-sideband-chamber", "Reading the AI's Mind Before It Speaks")}
            <canvas id="ch4-sideband-canvas" class="gl-canvas" width="760" height="400" aria-label="3D live monitor of AI thinking layers, early warnings, and crisis steering paths"></canvas>
          </div>
          <div class="metrics-strip" id="ch4-metrics"></div>
          <div class="bench-foot">
            <span class="bench-hint">Drag the slider to compare deep thinking (Layer 20) vs. speaking (Layer 33), sharp turns, and crisis safety margins.</span>
            <span class="bench-readout" id="ch4-readout">Timeline at 56%</span>
          </div>
        </div>
      </div>
    </section>

    <!-- CHAPTER 5: WHY COPY-PASTE CLUTTER PUSHES OUT THE ONE CLUE THAT MATTERS -->
    <section class="chapter" id="chapter-5-memory">
      <div class="chapter-header">
        <h2>Why Copy-Paste Clutter Pushes Out the One Clue That Matters</h2>
        <p class="chapter-lead">Imagine a desk that only holds 6 sticky notes. When 28 loud copy-paste log lines show up, basic AI memory fills every slot with duplicates and throws away the 1 quiet clue needed to hold the story together. Smart memory makes duplicates share credit so the one unique clue stays locked in place—even across a whole book.</p>
      </div>
      <div class="chapter-grid reverse">
        <div class="bench-card" id="rig-ch5">
          <div class="bench-head">
            <span class="bench-fig-id">Interactive Demo 5 · Live Memory Test</span>
            <h3 class="bench-title">Duplicate-Splitting Memory &amp; Book-Length Recall</h3>
          </div>
          <div class="bench-controls">
            <div class="control-group">
              <label for="ch5-clones">Copy-Paste Duplicates <span class="control-val" id="ch5-clones-val">12 copies</span></label>
              <input id="ch5-clones" type="range" min="1" max="32" value="12" step="1" />
            </div>
            <div class="control-group">
              <label for="ch5-ridge">Duplicate Penalty Strength</label>
              <select id="ch5-ridge">
                <option value="0.20">Strong penalty (splits copies sharply)</option>
                <option value="0.50" selected>Balanced default (recommended)</option>
                <option value="1.00">Gentle penalty (softer split)</option>
              </select>
            </div>
          </div>
          <div class="instrument-split">
            <div class="instrument-canvas-wrap gl-stage-split">
              {_stage_corner_actions("10-grassmannian-keystone-arches", "Why Copy-Paste Clutter Pushes Out the One Clue That Matters")}
              <canvas id="ch5-schur-canvas" class="gl-canvas" width="540" height="390" aria-label="Two 3D arches: a broken arch crowded by duplicates on the left versus an intact arch held by a glowing keystone on the right"></canvas>
            </div>
            <div class="instrument-canvas-wrap gl-stage-split">
              {_stage_corner_actions("11-long-context-128k-ribbons", "Remembering One Key Fact Across a Whole Book")}
              <canvas id="ch5-kv-canvas" class="gl-canvas" width="540" height="390" aria-label="3D glowing ribbons comparing memory accuracy from 16,000 up to 128,000 word pieces"></canvas>
            </div>
          </div>
          <div class="metrics-strip" id="ch5-metrics"></div>
          <div class="bench-foot">
            <span class="bench-hint">Runs live right in your browser: slide duplicates past 6 to watch basic memory break the left arch while smart memory saves the right one.</span>
            <span class="bench-readout" id="ch5-readout">Calculating memory advantage</span>
          </div>
        </div>

        <div>
          <div class="parallax-stage" data-stage="ch5">
            <div class="p-plane p-scene" data-depth="0.14">
              <img id="plate-5-img" src="./assets/plates/plate_5_grassmannian_missing_link.webp" alt="A broken arch overwhelmed by duplicate tiles beside a strong arch held together by one glowing keystone" />
            </div>
            <div class="p-plane p-near" data-depth="0.44">
              <svg class="p-overlay-svg" viewBox="0 0 1280 720" aria-hidden="true">
                <path d="M640 42 V678" stroke="#9fb0c7" stroke-opacity="0.24" stroke-width="1.2" />
                <path d="M32 688 H82 M32 688 V638 M1248 32 H1198 M1248 32 V82" stroke="#38bdf8" stroke-opacity="0.55" stroke-width="1.6" fill="none" />
              </svg>
            </div>
          </div>
          <p class="plate-caption">Across noisy book-length documents (16,000 to 128,000 word-pieces) on a laptop, standard compressed memory forgets completely (0.0% at 128,000), while balanced smart memory remembers 80.0% (82.7% average)—and its ultra-tiny 162 MB mode still remembers 66.7% at 113.8× smaller memory! Stripping away jargon also lets AIs match identical breakdowns across totally different industries 76.56% of the time on the first try (89.84% in the top 3).</p>
        </div>
      </div>
    </section>

    <!-- CHAPTER 6: WHAT THREE DIFFERENT AIS SHARE + HONEST 9-CHECK SCORECARD -->
    <section class="chapter" id="chapter-6-dark-continuum">
      <div class="chapter-header">
        <h2>What Three Different AIs Share Beneath Surface Words (and Our Honest Scorecard)</h2>
        <p class="chapter-lead">When we strip away 85 known human clues—topic words, writing style, named failure patterns, and word-chopping quirks—three totally different AIs (Qwen3, Granite, and Mamba) still agree on an 8-direction hidden shared space with zero leftover surface-word cheating. Click the filter steps below, then explore all 9 strict reality checks—including the ideas that failed!</p>
      </div>
      <div class="chapter-grid">
        <div>
          <div class="parallax-stage" data-stage="ch6">
            <div class="p-plane p-scene" data-depth="0.14">
              <img id="plate-6-img" src="./assets/plates/plate_6_dark_continuum.webp" alt="A frosted glass filter blocking ordinary 3D shapes to reveal a glowing 8-lobed shared core behind it" />
            </div>
            <div class="p-plane p-near" data-depth="0.45">
              <svg class="p-overlay-svg" viewBox="0 0 1280 720" aria-hidden="true">
                <circle cx="910" cy="360" r="228" fill="none" stroke="#e879f9" stroke-opacity="0.28" stroke-width="1.2" stroke-dasharray="5 9" />
              </svg>
            </div>
          </div>
          <p class="plate-caption">Filtering out 85 surface clues makes Granite's fake word-splitting ring vanish completely (score drops from +6.27 to +0.06), while the genuine 8-direction shared core across all three AIs (7.76 of 8.00 full width, 99.9% balanced across topics) and the real double-ring pattern (+3.73) stay rock solid.</p>
        </div>

        <div class="bench-card" id="rig-ch6-switchboard">
          <div class="bench-head">
            <span class="bench-fig-id">Interactive Demo 6 · Surface-Clue Filter</span>
            <h3 class="bench-title">Peel Away 85 Surface Clues Step by Step</h3>
          </div>
          <div class="bench-controls">
            <div class="segmented" id="ch6-erasure-tabs" role="tablist" aria-label="Choose a filter step">
              <button type="button" class="seg-btn active" data-erasure="0" role="tab" aria-selected="true">Unfiltered Raw AI</button>
              <button type="button" class="seg-btn" data-erasure="1" role="tab" aria-selected="false">- Topics &amp; Words (48)</button>
              <button type="button" class="seg-btn" data-erasure="2" role="tab" aria-selected="false">- Named Patterns (18)</button>
              <button type="button" class="seg-btn" data-erasure="3" role="tab" aria-selected="false">- Length &amp; Quirks (All 85)</button>
            </div>
          </div>
          <div class="instrument-canvas-wrap gl-stage-wide">
            {_stage_corner_actions("12-dark-continuum-synthesizer", "What Three Different AIs Share Beneath Surface Words")}
            <canvas id="ch6-continuum-canvas" class="gl-canvas" width="720" height="400" aria-label="3D frosted glass filter clearing away surface clues to reveal a glowing 8-direction shared core"></canvas>
          </div>
          <div class="metrics-strip" id="ch6-metrics"></div>
          <div class="bench-foot">
            <span class="bench-hint" id="ch6-hint">Click the filter buttons to watch Granite's fake word-splitting halo disappear while the real shared core shines on.</span>
            <span class="bench-readout" id="ch6-readout">Unfiltered view active</span>
          </div>
        </div>
      </div>

      <div class="bench-card" id="rig-ch6-ledger" style="margin-top:2rem;">
        <div class="bench-head">
          <span class="bench-fig-id">Honest Scorecard · All 9 Reality Checks</span>
          <h3 class="bench-title">Our 9 Strict Reality Checks (Including What Failed!)</h3>
        </div>
        <div class="bench-controls">
          <div class="control-group" style="max-width:340px;">
            <label for="ledger-search">Search checks, findings, or failures</label>
            <input id="ledger-search" type="search" placeholder="Search donut, fluff, order, live nudging..." />
          </div>
          <div class="control-group" style="max-width:260px;">
            <label for="ledger-category">Result Type</label>
            <select id="ledger-category">
              <option value="ALL">All 9 Reality Checks</option>
              <option value="Promoted Law">Confirmed Findings</option>
              <option value="Null Trap Exposed">Illusions Caught</option>
              <option value="Candid Falsification">Did Not Hold Up (Honest Failures)</option>
            </select>
          </div>
          <div style="margin-left:auto;font-size:var(--text-sm);color:var(--ink-muted);" id="ledger-count">Showing 9 of 9 checks</div>
        </div>
        <div class="table-scroll">
          <table class="ledger-table">
            <thead>
              <tr>
                <th>Check</th>
                <th>What We Tested</th>
                <th>Outcome</th>
                <th>Real Measured Result</th>
                <th>What It Means in Plain English</th>
              </tr>
            </thead>
            <tbody id="ledger-tbody"></tbody>
          </table>
        </div>
      </div>
    </section>
  </main>

  <footer class="site-footer">
    <div id="footer-provenance">Looking Inside an AI's Brain · Self-Contained Interactive Visual Story</div>
    <div>Every number on this page comes straight from saved, tamper-checked lab records (no made-up numbers, no external downloads).</div>
  </footer>
  {vault_dialog}
  <script src="./data/brain_imaging_bundle.js"></script>
  <script src="./assets/theater.js"></script>
  <script src="./assets/app.js"></script>
</body>
</html>
"""


def render_theater_view_html(view_spec: dict[str, str]) -> str:
    """Render a standalone dedicated full-screen WebGL2 Theater page (`views/<slug>.html`)."""
    num = view_spec["num"]
    slug = view_spec["slug"]
    title = view_spec["title"]
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{num} · {title} — Looking Inside an AI's Brain</title>
  <link rel="icon" href="{FAVICON_DATA_URI}" />
  <link rel="stylesheet" href="../assets/styles.css" />
</head>
<body class="theater-standalone" data-theater-view="{slug}">
  <div id="theater-root" class="theater-root standalone" role="main" aria-label="{title} Full-Screen 3D Explorer"></div>
  <script src="../data/brain_imaging_bundle.js"></script>
  <script src="../assets/theater.js"></script>
</body>
</html>
"""


def render_atlas_index_html(tier: str) -> str:
    """Render the sleek 12-View Maximal Atlas Gallery (`views/index.html`)."""
    tier_badge = "Private Lab Preview" if tier == "vault" else "Open Public Guide"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>12 Interactive 3D Views — Looking Inside an AI's Brain</title>
  <link rel="icon" href="{FAVICON_DATA_URI}" />
  <link rel="stylesheet" href="../assets/styles.css" />
</head>
<body data-theater-gallery="1">
  <header class="atlas-header" aria-label="3D Gallery navigation">
    <a class="t-btn t-btn-back" href="../index.html">← Back to Story</a>
    <span style="font-family:var(--font-display);font-weight:700;font-size:1.02rem;color:var(--ink);">12 Interactive 3D Brain Views</span>
    <span class="dock-pts-badge">{tier_badge}</span>
  </header>

  <main class="atlas-main">
    <section class="atlas-hero">
      <span class="atlas-kicker">Full-Screen Interactive 3D Explorers · No Background Needed</span>
      <h1>12 Interactive 3D Views Inside an AI's Brain</h1>
      <p>Every 3D landscape, 6-checkup brain scanner, crystal comparison, curved idea bridge, duplicate-splitting memory arch, and shared-thought core runs live in full screen. Spin around, zoom in, tap or circle any dots, ask our AI Guide in plain English, or save a crisp 4K picture.</p>
      <div class="atlas-summary-bar">
        <span class="atlas-stat-pill">12 Full-Screen 3D Pages</span>
        <span class="atlas-stat-pill">60,000–85,000 Glowing Dots / View</span>
        <span class="atlas-stat-pill">3,849 Real Recorded AI Thoughts</span>
        <span class="atlas-stat-pill">Tap or Circle Any Dot to Ask AI</span>
        <span class="atlas-stat-pill">100% Offline · Runs Right Here</span>
      </div>
    </section>

    <section class="atlas-grid" id="atlas-grid" aria-label="12 Interactive 3D Views"></section>
  </main>

  <footer class="site-footer">
    <div id="atlas-provenance">Looking Inside an AI's Brain · 12 Interactive 3D Views</div>
    <div><a href="../index.html">Return to Full Visual Story</a></div>
  </footer>
  <script src="../data/brain_imaging_bundle.js"></script>
  <script src="../assets/theater.js"></script>
</body>
</html>
"""


def verify_public_firewall(
    root: Path,
    out_dir: Path,
    extra_files: list[Path] | None = None,
) -> dict[str, Any]:
    """Recursively audit 100% of public output files (including `views/*.html` & `assets/theater.js`)."""
    import install_git_guards

    scanned = 0
    violations: list[dict[str, str]] = []
    targets = sorted(p for p in out_dir.rglob("*") if p.is_file())
    if extra_files:
        targets.extend(extra_files)

    text_exts = {".html", ".css", ".js", ".json", ".csv", ".md", ".svg"}
    forbidden_uri = "file:" + "//"
    forbidden_dom_sink = "inner" + "HTML"

    for fp in targets:
        if fp.suffix.lower() not in text_exts:
            continue
        scanned += 1
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        rel = str(fp.relative_to(root))

        if forbidden_uri in txt:
            violations.append({"file": rel, "rule_id": "ZERO_LOCAL_URI_GUARD", "matched": forbidden_uri})

        if fp.suffix.lower() == ".js" and forbidden_dom_sink in txt:
            violations.append({"file": rel, "rule_id": "ZERO_XSS_SINK_GUARD", "matched": forbidden_dom_sink})

        if fp.suffix.lower() in {".html", ".css", ".js"}:
            ext_urls = [
                u for u in re.findall(r"https?://[^\s\"'<>)]+", txt)
                if u != "http://www.w3.org/2000/svg"
            ]
            for u in ext_urls:
                violations.append({"file": rel, "rule_id": "ZERO_CDN_URL_GUARD", "matched": u})

        hits = install_git_guards.scan_text_for_forbidden_terms(txt)
        for h in hits:
            violations.append({"file": rel, "rule_id": h["rule_id"], "matched": h["matched"]})

    return {"files_scanned": scanned, "violations": violations, "passed": len(violations) == 0}
