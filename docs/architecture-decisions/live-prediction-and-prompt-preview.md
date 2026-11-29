# Live prediction and prompt preview

Status: Accepted

## Context

The live session accepts one frame at a time and returns a committed mask. A
coupled reconstruction runner needs to read the candidate, compute geometric
evidence against its prior map, and commit the corrected memory before the next
frame. A prompt picker needs independent revisions on a frozen frame, with
include and exclude points and a preview that matches the approved first mask.
The RTSP example uses the existing one-call prompt and tracking methods.

## Options

| Approach | Effect |
| --- | --- |
| Commit inside tracking and correct the returned mask | Keeps the present API. The correction changes display output while subsequent frames still see the original memory. |
| Add a second live predictor for geometry | Keeps the live adapter changes isolated. The finite and live paths would each own correction, cache lifetime, and retention rules. |
| Share the existing predict and commit core | Uses the thesis-pinned native correction and finite source behavior. The live session owns the arriving frame and its pending candidate. Preview and tracking use the same prompt computation with separate state. |

## Decision

Use the shared predictor core. Integrate the geometry commit and frame-source
contracts from StreamSAM commit `a6c70ef` into the live-input change. Preserve
the existing finite-video entry points and the two distinct correction modes.
The native delta modifies ordinary memory logits and preserves the predictor's
presence and object pointer. Keep one retention policy for both forward paths
where their contracts match.

The live session stages the approved prompt on frame F. It exposes the frame-zero
candidate before advancing to the next submitted frame. The predictor handles F
as a conditioning frame with no geometry delta. For subsequent frames, predict
returns the native candidate with source identity intact. Commit accepts the
corresponding candidate and optional native delta, then returns committed logits.
The session retains the active frame and prediction iterator until commit or
close. It releases that transaction before admitting the next frame. Each
model call scopes inference mode to that call so reconstruction can use
autograd while the candidate is pending. The existing `prompt_point`,
`prompt_points`, `prompt_box`, and `track` methods remain
convenience calls that return masks. Those calls can skip copies of native
logits and presence scores that only the split API exposes. The existing
labeled-points convention
uses coordinates shaped `(N, 2)` with `(N,)` labels. Omitted labels default to
include, including the RTSP reconnect path.

A preview owns one frozen frame and its cached image features. Each revision
clears previous prompt output and computes a mask from the full revised point
list. Preview and frame-zero tracking use the same low-resolution consolidation
and final projection on the model device. The memory encoder runs when the
approved prompt starts tracking. A cleared point list returns an empty preview.
The run starts with its own state and uses the same pixels, model, and precision on F.
A new frozen frame starts a new preview cache. The picker client owns displayed
revision order and approval.

The coupled caller supplies frames in its chosen order and keeps the RGB-D
observation paired with the candidate. PR #4's RTSP reader retains its latest-frame
queue, reconnect budgets, and terminal-error reporting. Camera input, the
phone protocol, and picker UI changes are separate work.

## Acceptance criteria

- **C1** WHEN the runner processes the approved first frame and the next supplied frames THE SYSTEM SHALL preserve their identities, grids, and order.
- **C2** WHEN the caller commits a native geometry delta THE SYSTEM SHALL produce the same committed logits and subsequent memory-dependent prediction as the thesis predictor on identical input. An ordinary commit shall preserve the existing tracking result.
- **C3** WHEN a candidate is pending THE SYSTEM SHALL reject another prediction and mismatched or duplicate commits. Closing or failing a session shall release the pending frame and iterator without publishing a result.
- **C4** WHEN a prompt includes positive and negative points THE SYSTEM SHALL preserve their labels and coordinates. Omitted labels shall preserve the existing positive-only behavior.
- **C5** WHEN a full point list is revised on the same frozen frame THE SYSTEM SHALL reuse one image encoding, avoid temporal memory writes, and return the same mask as a fresh prediction for those points. The approved preview and first tracking mask shall match. Clearing the points shall return an empty preview without encoding F again.
- **C6** WHEN the RTSP publisher disconnects or fails THE SYSTEM SHALL preserve the reader and example's current retry, error, and queue behavior. The upper branch shall retain CUDA decode, software fallback, and CPU and GPU mask delivery.
- **C7** WHEN paired warmed runs exercise unchanged tracking behavior THE SYSTEM SHALL stay within 5% of baseline median frame latency and 10% of baseline p95 on the matched fixture. Measure preview p50 and p95 separately from cold encoding and verify one backbone call across revisions. Measure geometry processing separately. These checks target regression on the test fixture.

## Frame lifecycle

```mermaid
flowchart TB
    Frozen["Frozen frame"]
    Preview["Prompt preview"]
    Run["Tracking session"]
    Candidate["Frame candidate"]
    Correction["Map evidence"]
    Memory["Committed memory"]

    Frozen -->|"① encode once"| Preview
    Preview -->|"② approve points"| Run
    Run -->|"③ predict frame"| Candidate
    Candidate -->|"④ compute delta"| Correction
    Correction -->|"⑤ commit frame"| Memory
    Memory -->|"⑥ admit next frame"| Run

    class Memory success
    classDef success fill:#d3f9d8,stroke:#2f9e44,color:#1a3620
```

## Delivery

PR #3 owns the shared predictor, live frame transaction, and prompt preview.
PR #4 inherits that contract and keeps the camera lifecycle verified. PR #5
inherits both and combines the current RTSP outage handling with its decode
optimizations. Preserve the existing PRs and refresh the stack above current
`main`. Publish each reviewed head with a recovery ref and exact branch lease.
After delivery review, merge #3 and then #4 into `main`, checking the final
head, base, and repository requirements at each merge. Refresh #5 against the
merged stack and leave it open for its optimization review.
