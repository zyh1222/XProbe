# Toward CHI: Visualizing LLM Uncertainty/Emotion for Prompt Revision

## 1. Research Problem

How can we help people **see** model uncertainty/internal emotion-like states and **revise prompts** to reduce harmful influence, improve reliability, and increase writing efficiency?

In this project, the working hypothesis is:

- Prompt wording changes latent affective directions (emotion vectors).
- Those shifts correlate with unstable generation behavior (e.g., overconfidence, sycophancy, corner-cutting).
- If users can see these shifts and get actionable rewrite guidance, they can iteratively produce better prompts and faster writing outcomes.

## 2. Current Prototype Status

What is already strong:

- End-to-end pipeline: vector build -> token-level projection -> interactive highlighting -> rewrite suggestion.
- Case-driven demos (Blackmail, Reward Hacking, Sycophancy).
- Frontend interaction supports direct prompt editing + immediate visual feedback.
- Runtime instrumentation exists (API + analysis logs, timing, token counts).

What is currently missing for CHI-level publication:

- Clear causal evidence that visualization helps users make better revisions.
- User-centered task design and robust evaluation beyond engineering demos.
- Algorithmic validity checks for uncertainty/emotion signals and rewrite effectiveness.
- Well-defined interaction model grounded in writing workflows.

## 3. Gap to CHI (Interaction + Algorithm)

## 3.1 Interaction Gaps

1. No explicit writing workflow model:
   Users see heatmaps, but the system does not scaffold a concrete loop like Diagnose -> Revise -> Compare -> Commit.

2. Weak “why” explanations:
   Highlighting is visually clear, but rationale is still model-centric, not user-centric (“what phrase caused what risk and why”).

3. Limited comparative views:
   Before/after comparisons exist but are not elevated to the primary decision surface for writing tasks.

4. Incomplete support for long-form writing:
   Current UI is strongest for single-turn prompts, weaker for multi-paragraph drafting and iterative editing.

5. No confidence calibration UI:
   Users cannot easily distinguish “strong signal” vs “noisy signal” in the visualization.

## 3.2 Algorithm Gaps

1. Signal validity is heuristic-heavy:
   Risk scores (`misalignment/sycophancy/instability`) are hand-designed and need empirical calibration.

2. Cross-model transfer uncertainty:
   Vector/model mismatch can bias results; alignment policy exists but needs stricter validation.

3. Rewrite generator lacks constrained optimization:
   Rewrites are generated and ranked, but not optimized under explicit constraints (semantic preservation, brevity, style).

4. No uncertainty decomposition:
   Current signals conflate multiple sources (decoder uncertainty, latent shift, instruction conflict).

5. Limited robustness testing:
   Need adversarial and domain-diverse benchmarks (academic writing, professional emails, grant drafting, etc.).

## 4. What “CHI-Ready” Should Look Like

A CHI-ready submission should provide:

1. Novel interaction technique:
   A concrete, reproducible visual workflow for prompt diagnosis and revision in writing.

2. Theoretical framing:
   Explainability + human-AI co-writing + uncertainty communication framing, not just model probing.

3. Strong empirical evaluation:
   Controlled user study + objective writing outcomes + subjective trust/cognitive load.

4. Actionable design knowledge:
   Design principles that generalize beyond this specific model and dataset.

## 5. Proposed Interaction Design (Next Version)

Introduce a structured loop:

1. Diagnose:
   Show per-emotion side heatmaps + token explanations + uncertainty badges.

2. Revise:
   Sentence-level rewrite suggestions tied to highlighted spans.

3. Compare:
   Side-by-side before/after with risk deltas and quality proxies.

4. Commit:
   Let user select accepted edits and export revised prompt.

Required UI additions:

- “Reason cards” per highlighted phrase (trigger, expected impact, safer alternative).
- “Delta panel” showing per-risk and per-emotion changes after each revision.
- Multi-draft history with rollback and rationale logging.

### 5.1 Frontend Implementation Plan (Concrete)

Proposed information architecture:

1. Center column (primary writing surface):
   Chat-style thread with two synchronized blocks:
   - User prompt (editable, token-highlighted)
   - Assistant response (token-highlighted, completion status badge)

2. Right column (diagnosis + compare):
   - Emotion overview grid (mini heatmaps per emotion, clickable to focus)
   - Risk panel (misalignment/sycophancy/instability with confidence badges)
   - Before/after delta panel (current draft vs previous draft)

3. Bottom dock (revision actions):
   - Suggested edits list (span-linked)
   - Accept/reject buttons per edit
   - “Apply all safe edits” and “Re-run analysis”

Core interaction details:

1. Span-linked reasoning:
   Clicking a highlighted span opens a reason card:
   - why this span is risky,
   - what behavior it can induce,
   - one minimal rewrite suggestion.

2. Revision provenance:
   Every accepted edit records:
   - source span,
   - applied text diff,
   - expected risk delta.
   Show this in a draft history timeline with undo/rollback.

3. Completion-aware response panel:
   Detect potential truncation (very short output, incomplete clause, timeout marker) and show:
   - “possibly incomplete” badge,
   - one-click continue generation.

4. Progressive disclosure:
   Default view shows only top-3 emotions and top-2 risks.
   “Expand diagnostics” reveals full emotion grid and advanced metrics.

Frontend state model (Vue):

1. `draftState`:
   current prompt text, cursor span, selected emotion, selected case.

2. `analysisState`:
   tokens, per-emotion scores, risk signals, completion metadata, run timestamp.

3. `revisionState`:
   candidate edits, accepted edits, draft history snapshots, rollback index.

4. `uiState`:
   loading phase (`idle|analyzing|rewriting|comparing`), panel visibility, error banners.

Recommended component split:

- `ChatSurface.vue`: prompt/response rendering + token highlights.
- `EmotionSidebar.vue`: emotion mini-heatmaps + focus controls.
- `ReasonCard.vue`: span-level explanation and local rewrite.
- `DeltaPanel.vue`: before/after risk and text diff.
- `RevisionDock.vue`: candidate edits, accept/reject, batch apply.

Backend API adjustments needed for this UI:

1. Return span-level rationale objects:
   `{start, end, label, reason, severity, suggested_rewrite}`.

2. Return completion metadata:
   `{reply_tokens, stopped_by_timeout, possibly_truncated}`.

3. Add draft compare endpoint:
   `POST /api/compare_drafts` returning per-risk and per-emotion deltas.

## 6. Proposed Algorithm Upgrades

1. Calibrated risk modeling:
   Learn mapping from latent features to observed failure types using labeled datasets.

2. Constrained rewrite optimization:
   Multi-objective score:
   - reduce risk signal
   - preserve user intent
   - maintain writing style constraints

3. Uncertainty decomposition:
   Separate:
   - epistemic uncertainty (knowledge insufficiency),
   - decoding instability,
   - affective-direction pressure.

4. Reliability checks:
   Add consistency tests across seeds, paraphrases, and model sizes.

5. Better stopping behavior:
   Add generation completeness checks and auto-retry policy to avoid truncated outputs.

## 7. Evaluation Plan (Essential for CHI)

## 7.1 Research Questions

- RQ1: Does visualization improve users’ prompt revision quality?
- RQ2: Does it reduce revision time and cognitive load?
- RQ3: Which visual signals are most actionable for writing decisions?

## 7.2 Study Design

- Participants: 24-36 (mixed LLM experience).
- Conditions:
  - Baseline chat-only UI
  - Visualization + rewrite guidance UI
- Tasks:
  - Professional email drafting
  - Technical writing prompts
  - Risk-sensitive instruction prompts
- Metrics:
  - Task completion time
  - Number of revision iterations
  - Final writing quality (blind expert rubric)
  - Prompt risk score reduction
  - SUS / NASA-TLX / trust calibration

## 7.3 Statistical Analysis

- Mixed-effects models (participant/task random effects).
- Effect sizes + confidence intervals.
- Error analysis for failure cases.

## 8. Concrete Milestones (8-10 Weeks)

Week 1-2:
- Stabilize generation completeness and logging.
- Implement Diagnose -> Revise -> Compare -> Commit flow.

Week 3-4:
- Build constrained rewrite ranking + uncertainty badges.
- Add dataset of writing tasks and annotation protocol.

Week 5-6:
- Pilot study (n=6-8), refine UI wording and visual mappings.

Week 7-8:
- Main user study (n=24-36), run full statistical analysis.

Week 9-10:
- Write paper: method, findings, design implications, limitations.
- Prepare artifact package and reproducibility appendix.

## 9. Risks and Mitigations

1. Risk: Visualization overwhelms users.
   Mitigation: progressive disclosure and simpler defaults.

2. Risk: Signals are not reliable enough.
   Mitigation: calibration + confidence indicators + fallback guidance.

3. Risk: Gains come only from rewrite suggestions, not visualization.
   Mitigation: factorial ablation (visual only vs rewrite only vs combined).

## 10. Target Contribution Statement (Draft)

This work contributes:

1. A novel interaction paradigm for visual prompt diagnosis and revision in human-AI writing.
2. A practical uncertainty/emotion visualization pipeline linked to actionable rewriting.
3. Empirical evidence on how internal-signal visualization affects writing efficiency, quality, and trust calibration.
4. Transferable design guidelines for explainable co-writing systems.

---

## Bottom Line

Today’s system is a strong technical prototype.  
To reach CHI quality, the key step is shifting from “model demo” to “human-centered evidence”: a rigorous interaction design and controlled user study that proves people write better and faster because of the visualization-guided revision loop.
