# StreamSAM architecture

The finite API works from a file or ordered image source. The live API accepts
one supplied frame at a time and owns the pending prediction until commit.
Applications that need prompt revisions use a frozen-frame preview and start
tracking with the approved points.

```mermaid
flowchart LR
    App(["Python application"])
    subgraph StreamSAM["StreamSAM Python library"]
        Files["Finite video API (Python)"]
        Live["Live video session (Python)"]
        Preview["Frozen-frame preview (Python)"]
        Core["SAM 2 predictor and memory (PyTorch)"]
        Files -->|"predict and commit"| Core
        Live -->|"predict and commit"| Core
        Preview -->|"decode labeled prompts"| Core
    end
    App -.->|"open ordered source (Python)"| Files
    App -.->|"submit frames (Python)"| Live
    App -.->|"revise points (Python)"| Preview
    style StreamSAM fill:none,stroke:#5577cc,stroke-width:2px,stroke-dasharray:7 4
```

The [pipeline guide](SAM2_GPU_STREAMING_PIPELINE.md) explains finite-video
buffering and GPU staging. The [live prediction decision](architecture-decisions/live-prediction-and-prompt-preview.md)
defines the live commit and preview contracts.
