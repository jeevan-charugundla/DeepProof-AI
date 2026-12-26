# Problem Analysis

## Problem
Generative AI and editing tools can produce realistic synthetic or manipulated images, videos, and audio. These assets can be used for impersonation, fraud, misinformation, and fabricated evidence. Existing detectors may focus on one media type, offer limited explanations, or fail on generators and transformations not represented in training data.

## Proposed solution
DeepProof AI is a multimodal media-forensics workflow that accepts media, runs specialised detectors, extracts supporting forensic indicators, checks signed provenance credentials when present, combines evidence transparently, and returns an explainable assessment with uncertainty.

## Research question
Can combining specialised detectors, forensic evidence, and provenance checks provide a more useful and transparent media-authenticity assessment than a single binary classifier?

## Proposed contribution
- Cross-generator evaluation.
- Robustness testing under compression and resizing.
- Calibrated three-way outcomes.
- Evidence visualisation.
- Multimodal evidence aggregation where feasible.

## Non-goals
DeepProof does not prove an event occurred, determine whether a person is truthful, replace professional forensic examination, or guarantee detection of every generator.
