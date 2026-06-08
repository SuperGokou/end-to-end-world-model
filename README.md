# Project 09: End-to-End Autonomous Driving & World Model

> 🌐 English | [中文 / Chinese](README.zh.md)

> Section: Planning & Control / End-to-End (E2E & Foundation) | Priority: P0 (Next-generation technical route, determines the L3+ ceiling) | Upstream/Downstream dependencies: Upstream = BEV Perception 01 / Occupancy 03 / Localization 05 / Prediction 06 / Data Closed-Loop 11 / Auto-Annotation 12 / Simulation 13 / Shadow 14; Downstream = Trajectory Planning & Control 08 (safety fallback) / Domain Controller 10 / Safety Approval 17 | Owning team: End-to-End & Foundation Model Division (E2E & Foundation Model Team) | Target mass-production/deployment date: 2026 Q4 End-to-End "one-stage" Urban NOA gray release, 2027 Q4 mass-production SOP, 2028+ World Model pre-training at scale

---

## 1. Project Overview & Value

### 1.1 Project Positioning

This project builds the two foundational capabilities of the company's next-generation autonomous driving: an **End-to-End agent** and a **World Model**:

1. **End-to-End Autonomous Driving Model**: A neural network that takes multi-sensor raw/intermediate features as input and directly outputs a drivable trajectory (or even control quantities), connecting perception-prediction-decision-planning, reducing module-level information loss and human-rule bottlenecks, and improving long-tail scenario generalization (drawing on the "planning-oriented" integrated paradigms of UniAD/VAD, etc.).
2. **World Model**: Learns the spatio-temporal evolution laws of the driving environment, used for (a) generative simulation (synthesizing long-tail/dangerous scenarios, supplementing Project 13), (b) serving as a predictable prior and pre-training backbone for the end-to-end model (along the lines of GAIA/DriveDreamer), and (c) supporting model-predictive decision-making that "reasons in the mind".

This project and Project 08 (classical planning-control) form a **hybrid architecture**: end-to-end is responsible for human-like behavior, generalization, and long-tail; classical planning-control is responsible for provable safety fallback. The two are collaborative rather than substitutive — this is the realistic choice for the progressive (L2++→L4) route under interpretability and safety-compliance constraints.

### 1.2 Business Value

| Value Dimension | Description | Quantified Target |
|---------|------|---------|
| Long-tail generalization | Reduce rule enumeration, data-driven long-tail coverage | Long-tail scenario takeover rate drops ≥ 40% vs. modular |
| Human-like experience | Imitate human driving, more natural game-theory/yielding | Human-likeness subjective score ≥ 4.2/5 |
| R&D efficiency | Data-driven closed-loop replaces rule stacking | New-city launch cycle shortened ≥ 50% |
| Simulation supply | World model generates long-tail scenarios | Synthetic scenarios ≥ 30% of training set |
| Data efficiency | World model pre-training reduces annotation dependence | Downstream task annotation volume drops ≥ 30% |
| Route ceiling | Capability ceiling supporting L3+ | Urban MPI (miles per intervention) rises quarter over quarter |

### 1.3 Scope Boundaries

- **In Scope**: End-to-end model architecture (one-stage/two-stage), imitation learning + reinforcement learning training, world model (generative simulation + pre-training), interpretability, safety fallback collaboration, integration with scaled training infrastructure.
- **Out of Scope**: Underlying perception BEV backbone training (Project 01, this project reuses its features), classical planning-control fallback implementation (Project 08), training data collection and annotation base (Projects 11/12).

---

## 2. Technical Background & Current State

### 2.1 End-to-End Architecture Route Comparison

| Route | Representative | Input→Output | Pros | Cons | Selection |
|------|------|----------|------|------|------|
| Pure end-to-end (One-Model) | Pixels→control | Sensors→steering wheel/throttle | Minimal information loss, extremely simple | Black box, uninterpretable, hard to prove safe, huge data demand | Long-term research, not on vehicle for now |
| One-stage planning-capable end-to-end | UniAD/VAD approach | Sensors→BEV→Query→trajectory | Planning-oriented, visible intermediate representations, relatively interpretable | Complex training, needs large compute | **Primary choice (mass-production target)** |
| Two-stage | Perception module + learned planning | Perception output→learned planning→trajectory | Reuses existing perception, decoupled, easy to debug | Still has information bottleneck | Adopted in transition period |
| Modular + rules | Classical stack (07+08) | Per-module | Interpretable, provably safe, calibratable | Poor long-tail, rule bloat | Safety fallback retained long-term |

**Selection Rationale**: Adopt a hybrid architecture of **one-stage planning-capable end-to-end as primary, two-stage as transition, and modular planning-control as safety fallback**. One-stage retains visible intermediate representations such as BEV/Occupancy/Agent Query, enjoying both the benefits of end-to-end joint optimization and meeting interpretability and safety-review requirements; classical planning-control (08) persists long-term as the final trajectory verification gate.

### 2.2 World Model Route Comparison

| Route | Representative | Representation | Usage | Selection |
|------|------|------|------|------|
| Pixel-level generation | GAIA-1, DriveDreamer | Video generation | Long-tail visual scenario synthesis, controllable generation | Adopted for simulation supply |
| BEV/Occupancy generation | OccWorld, Drive-WM | Occupancy grid evolution | Geometrically consistent future prediction, planning prior | Adopted for pre-training + decision |
| Latent-space world model | Dreamer family (MBRL) | Latent state | Model-predictive policy / RL training | Adopted for RL training |
| Tokenized autoregression | GPT-style spatio-temporal token | Discrete token | Scalable pre-training backbone | Scaled pre-training exploration |

**Selection Rationale**: Multiple representations in parallel — pixel-level for **generative simulation** (reinforcing Project 13 long-tail), Occupancy/BEV-level for **geometrically consistent future reasoning and end-to-end pre-training backbone**, latent-space for **offline RL / policy optimization**.

### 2.3 Training Paradigm

Imitation learning (IL, mainly behavior cloning) as the foundation, overlaid with (a) inverse reinforcement learning / contrastive learning to mitigate distribution shift and causal confusion, (b) closed-loop reinforcement learning (in the world model / Simulation 13) to optimize long-term safety and comfort rewards, and (c) world-model self-supervised pre-training to improve data efficiency.

---

## 3. System Architecture

### 3.1 Module Decomposition

Four major subsystems: end-to-end inference model (online, deployed on the domain controller), world model (mainly offline/cloud), scaled training platform (cloud), and safety fallback and interpretability (online).

### 3.2 Data Flow ASCII Block Diagram

```
┌──────────────────────── Online Inference (vehicle side, Domain Controller 10) ────────────────────────┐
│                                                                         │
│  Multi-camera/LiDAR/mmWave ──▶ Shared BEV/Occupancy backbone (reuse Project 01/03) │
│         │                          │                                    │
│         ▼                          ▼                                    │
│  ┌──────────────────────────────────────────────┐                      │
│  │  One-stage End-to-End E2E (10Hz, ≤100ms)       │                      │
│  │  BEV features ─▶ TrackFormer(Agent Query)       │                      │
│  │              ─▶ MapFormer(online vector map)    │                      │
│  │              ─▶ MotionFormer(prediction, aligns Project 06) │          │
│  │              ─▶ OccFormer(occupancy, aligns Project 03) │              │
│  │              ─▶ Planner Head ─▶ multimodal traj proposal │             │
│  └───────────────┬──────────────────────────────┘                      │
│                  │ traj candidates + intermediate repr (interpretable)   │
│                  ▼                                                       │
│  ┌──────────────────────────────────────────────┐                      │
│  │  Safety Fallback & Arbitration Guardian         │                     │
│  │  Rule-based trajectory verification             │                     │
│  │  (collision/boundary/dynamics)                  │                     │
│  │  E2E traj ✓ → adopt   ✗ → fall back to          │                     │
│  │  Project 08 classical trajectory                │                     │
│  └───────────────┬──────────────────────────────┘                      │
│                  ▼  Final trajectory → Project 08 control layer execution │
└─────────────────────────────────────────────────────────────────────┘
                  ▲ Shadow mode comparison (Project 14)   │ Full/anomaly upload
                  │                                  ▼
┌──────────────── Offline/Cloud ──────────────────────────────────────┐
│  Data Closed-Loop 11 ─▶ Auto-Annotation 12 ─▶ Training data lake     │
│        │                                                            │
│        ▼                                                            │
│  ┌─────────────────────────┐   ┌──────────────────────────────┐    │
│  │ World Model              │──▶│ Scaled Training Platform      │    │
│  │ - Pixel/BEV/latent gen   │   │ IL pre-train → RL fine-tune  │    │
│  │ - Generative sim→Proj 13 │◀──│ Closed-loop eval (Sim 13)    │    │
│  │ - Pre-training backbone  │   │ Model version/gray (Proj16/17)│   │
│  └─────────────────────────┘   └──────────────────────────────┘    │
└────────────────────────────────────────────────────────────────────┘
```

### 3.3 Input/Output Definitions

**End-to-End Model Inputs:**

| Source | Data | Notes |
|------|------|------|
| Perception 01 | Multi-camera images / BEV features | Shared backbone, reduces duplicate compute |
| Occupancy 03 | Occupancy features | General obstacle prior |
| Localization 05 | ego pose / velocity | Ego state |
| Map 04 | Prior map (optional, weak dependency) | Mapless/light-map capability as goal |
| Navigation | Goal point / routing intent | High-level command (turn right/go straight) |

**End-to-End Model Outputs:**

| Target | Data | Notes |
|------|------|------|
| Guardian / Project 08 | Multimodal trajectory (Top-K + probability) | 6~8s horizon |
| HMI / Interpretability | Intermediate representations (Agent/Map/Occ/attention) | Visualization and review |
| Data Closed-Loop 11 | Inference diagnostics, confidence, fallback flag | Shadow comparison and feedback |

---

## 4. Key Technologies & Algorithms

### 4.1 One-Stage End-to-End Backbone (UniAD/VAD Paradigm)

- **Shared BEV Encoding**: Multi-cameras obtain BEV features via BEVFormer-class temporal fusion, reusing the Project 01 backbone.
- **Query-based Cascading**: TrackFormer (detection-tracking) → MapFormer (online vector map) → MotionFormer (multi-agent prediction) → OccFormer (future occupancy) → Planner, with each task cascaded via differentiable Queries, gradients back-propagated end-to-end, with **planning as the final optimization objective**.
- **Multimodal Trajectory Head**: Outputs K candidate trajectories and probabilities (mixture density / anchor regression) for Guardian to select from.

### 4.2 Imitation Learning (IL)

- Mainly behavior cloning, with loss including trajectory regression (L1/L2 + endpoint) and auxiliary supervision from intermediate tasks (detection/prediction/occupancy).
- **Causal Confusion Mitigation**: History trajectory dropout/perturbation, goal-oriented supervision, contrastive learning, avoiding the "copy historical speed" shortcut.

### 4.3 Reinforcement Learning (RL) & Closed-Loop Training

- Closed-loop rollout in the world model / Simulation (13), reward = safety (collision/out-of-bounds penalty) + comfort (jerk/acc) + efficiency (progress) + compliance (traffic rules) + human-likeness (distance to human distribution).
- Algorithms: offline RL (IQL/CQL, leveraging large-scale logs) + online/model RL (Dreamer-style MBRL). GAE advantage estimation, KL constraint to prevent deviating too far from the IL prior.

### 4.4 World Model

| Sub-capability | Method | Usage |
|--------|------|------|
| Video generation | Diffusion model + temporal Transformer, controllable conditioning (layout/action/weather) | Generate long-tail visual scenarios (rain/snow/night, accidents) |
| Occupancy evolution | OccWorld-class autoregressive occupancy prediction | Geometrically consistent future, planning prior |
| Latent-space dynamics | RSSM (recurrent state-space model) | "In-mind reasoning" in MBRL |
| Controllable editing | Layout/agent behavior conditioning injection | Directionally construct dangerous game-theory scenarios |

### 4.5 Hybrid Architecture & Safety Fallback (Guardian)

- **Trajectory Verification Gate**: Perform rule-based verification on end-to-end output (collision, lane boundary, dynamics feasibility, traffic-rule hard constraints). Pass → adopt; fail → fall back to Project 08 classical trajectory.
- **Uncertainty Estimation**: Model confidence (ensemble / MC-Dropout / evidential deep learning) below threshold → conservative mode or fallback.
- **OOD Detection**: Out-of-distribution scenario recognition → degrade + prompt takeover.

### 4.6 Interpretability

Intermediate representation visualization (detection/map/prediction/occupancy), attention attribution, trajectory decision-factor decomposition (why decelerate / why yield), satisfying safety review (Project 17) and accident attribution.

### 4.7 Scaled Training

Data scaling (Projects 11/12 PB-scale logs), self-supervised world-model pre-training + downstream fine-tuning, data mixing ratio and hard-example mining (active learning, Project 12), Scaling-Law-driven joint expansion of model/data/compute.

---

## 5. Functional Requirements & Technical Metrics

### 5.1 Model Inference KPIs

| Metric | Target | Notes |
|------|--------|------|
| End-to-end inference latency | ≤ 100 ms (P99 ≤ 150ms) | Vehicle-side domain controller, including backbone |
| Inference frequency | ≥ 10 Hz | Aligned with planning-control cycle |
| Model parameter count (vehicle-side) | ≤ 1.5 B (after quantization) | Constrained by domain-controller compute |
| Vehicle-side compute usage | ≤ 60% AI SoC | Reserve for fallback/perception |
| Quantization precision loss | mAP/planning metric degradation ≤ 2% | INT8/mixed precision |
| Trajectory output modality count K | 6 | Multimodal |

### 5.2 Driving Capability KPIs

| Metric | Target | Condition |
|------|--------|------|
| Urban MPI (miles per intervention) | ≥ 50 km (gray) → ≥ 200km (SOP) | Urban NOA |
| End-to-end trajectory adoption rate | ≥ 90% | Proportion where Guardian does not fall back |
| Collision rate (simulation closed-loop) | < 0.1 times/1000km | Large-scale Simulation 13 |
| Human-likeness (subjective) | ≥ 4.2/5 | Evaluator blind rating |
| Intersection passing success rate | ≥ 98% | Unprotected left turn / roundabout |
| OOD detection rate | ≥ 95% | Injected out-of-distribution scenarios |

### 5.3 World Model KPIs

| Metric | Target | Notes |
|------|--------|------|
| Video generation FID | ≤ 25 | Visual realism |
| Occupancy prediction IoU (future 3s) | ≥ 0.6 | Geometric consistency |
| Generated scenario diversity | ≥ 200 long-tail templates | Controllable generation |
| Pre-training downstream gain | Annotation efficiency ↑ ≥ 30% | Same precision with less annotation |
| Generated scenario sim2real consistency | Closed-loop metric difference ≤ 10% | Validated by Simulation 13 |

---

## 6. Data Requirements & Data Flow

### 6.1 Data Sources (Interface with 11/12/14)

| Data | Scale/Year | Source | Usage |
|------|---------|------|------|
| Mass-production vehicle logs | PB scale | Data Closed-Loop 11 | IL training main data |
| Pre/post manual takeover segments | Tens of millions of clips | Shadow Mode 14 | Hard-example/adversarial fine-tuning |
| Auto-annotation (trajectory/3D box/occupancy) | PB scale | Auto-Annotation 12 | Supervision signal |
| Active learning hard examples | Continuous | Project 12 | Data mixing ratio optimization |
| World model synthetic scenarios | ≥ 30% of training set | Generated by this project | Long-tail reinforcement |

### 6.2 Shadow Mode Closed-Loop (Core)

The end-to-end model runs inference in parallel with production planning-control in **Shadow Mode (Project 14)** but does not take over, recording the trajectory disagreement between the two; segments with large disagreement are prioritized for upload → hard-example mining → retraining. This is the key validation means before end-to-end goes safely onto the vehicle.

### 6.3 Data Closed-Loop

Data collection (14) → cleaning/mining (11) → auto-annotation (12) → training (this project) → simulation closed-loop evaluation (13) → shadow validation (14) → gray-release approval (16/17) → new data collection, forming a self-evolving flywheel.

---

## 7. Software & Hardware Dependencies

### 7.1 Software Dependencies

| Category | Selection | Notes |
|------|------|------|
| Training framework | PyTorch + DeepSpeed/Megatron | Large-scale distributed |
| Model library | mmdet3d, UniAD/VAD open-source reference | One-stage reference implementation |
| Generative model | Diffusers, in-house diffusion/world model | Video/occupancy generation |
| RL framework | In-house + Ray RLlib | Offline/online RL |
| Inference deployment | TensorRT, vehicle-side compiler (interface with Project 10) | INT8 quantization, operator optimization |
| Simulation interface | Interface with Project 13 (CARLA/in-house closed-loop) | Closed-loop rollout |
| Data platform | Interface with Project 11 DataEngine | Data lake/version |

### 7.2 Hardware Dependencies

| Component | Requirement | Related |
|------|------|------|
| Training cluster | ≥ 512×H100/domestic equivalent GPU, IB interconnect | Cloud |
| Vehicle-side AI SoC | ≥ 500 TOPS (INT8), NPU supports Transformer | Project 10 |
| Safety MCU | Runs Guardian/fallback (ASIL-D) | Project 10/08 |
| Storage | PB-scale data lake + high-speed read | Project 11 |

---

## 8. Development Plan & Milestones

| Phase | Time | Main Work | Deliverables | Exit Criteria |
|------|------|---------|--------|---------|
| P0 Pre-research | 2025 Q3 | One-stage reproduction, world model prototype, data baseline | Technical report, baseline | Simulation runs basic driving |
| P1 Two-stage on vehicle | 2025 Q4 | Learned planning (two-stage) + shadow mode | E2E v0.5 | Shadow trajectory consistency rate ≥ 80% |
| P2 One-stage training | 2026 Q1-Q2 | One-stage end-to-end + IL large-scale training | E2E v1.0 | Simulation collision rate < 0.2/1000km |
| P3 World model | 2026 Q2-Q3 | Generative simulation + pre-training backbone | WM v1.0 | Synthetic scenario proportion ≥ 20% |
| P4 RL closed-loop | 2026 Q3 | Simulation closed-loop RL fine-tuning, safety fallback integration | E2E v1.5 | Adoption rate ≥ 85% |
| P5 Urban gray release | 2026 Q4 | Vehicle-side deployment, Guardian, gray-release approval | Gray-release firmware | Urban MPI ≥ 50km |
| P6 Mass-production SOP | 2027 Q4 | Scaled training, long-tail governance, SOP | Mass-production model | MPI ≥ 200km, pass approval 17 |
| P7 Scaling | 2028+ | World Model pre-training at scale, Scaling | Quarterly model | MPI rises quarter over quarter |

---

## 9. Team Configuration & Division of Labor

| Role | Headcount | Responsibilities |
|------|------|------|
| Project lead / chief architect | 1 | E2E route, hybrid architecture, cross-department collaboration |
| End-to-end model engineer | 8 | One-stage/two-stage architecture, IL training, model heads |
| World model engineer | 5 | Generative simulation, occupancy/video generation, pre-training |
| Reinforcement learning engineer | 3 | Offline/online RL, reward design, closed-loop training |
| Training infrastructure engineer | 4 | Distributed training, data pipeline, Scaling |
| Vehicle-side deployment/quantization engineer | 3 | Quantization, TensorRT, vehicle-side operators (interface with 10) |
| Safety fallback/interpretability engineer | 3 | Guardian, uncertainty, OOD, interpretability |
| Evaluation engineer | 3 | Simulation closed-loop evaluation, shadow comparison, metric system |
| Data engineer | 3 | Data mixing ratio, hard-example mining (interface with 11/12/14) |
| **Total** | **33** | — |

---

## 10. Testing & Validation Plan

### 10.1 Evaluation Levels

| Level | Method | Pass Criteria |
|------|------|---------|
| Open-loop evaluation | Log replay, trajectory vs. human comparison | ADE/FDE meets spec |
| Closed-loop simulation | Project 13 large-scale closed-loop rollout | Collision rate/passing rate meets spec |
| World model evaluation | FID/IoU/diversity/sim2real | Section 5 KPIs |
| Shadow mode | Project 14 fleet parallel, no takeover | Consistency rate↑, dangerous disagreement↓ |
| Gray-release real vehicle | Restricted area with safety operator | MPI meets spec |
| Safety approval | Project 17 system | Approval conclusion |

### 10.2 Evaluation Metric System

- Open-loop: ADE/FDE, collision prediction, L2 trajectory error.
- Closed-loop: collision rate, out-of-bounds rate, passing success rate, comfort metrics, compliance violation count, MPI.
- Long-tail specific: success rate on dangerous scenarios injected from the world model / simulation.

### 10.3 Shadow Mode Specific

End-to-end vs. production planning-control frame-by-frame trajectory comparison, disagreement graded (minor/medium/dangerous), dangerous disagreement prioritized for feedback; count shadow takeover "false alarms / misses" to assess on-vehicle risk.

---

## 11. Safety & Compliance

### 11.1 Functional Safety (ISO 26262)

- The end-to-end model itself is QM/ASIL-B (hard to fully prove), achieving the system-level safety goal via **Guardian (ASIL-D) + Project 08 classical fallback**.
- Safety architecture: E2E (SoC, QM) + Guardian trajectory verification (SoC) + classical planning-control fallback (safety MCU, ASIL-D), failure → fall back to a verified safe path.

### 11.2 SOTIF (ISO 21448)

- The core SOTIF challenge of end-to-end: unexpected model behavior on OOD/untrained distributions.
- Measures: OOD detection, uncertainty gating, Operational Design Domain (ODD) monitoring, the world model actively constructing unknown-unsafe scenarios to "make them known", continuously shrinking the unknown-unsafe region.

### 11.3 Degradation & Fallback

| Trigger | Action |
|------|------|
| Low end-to-end confidence / OOD | Switch to conservative mode or fall back to classical planning-control (08) |
| Trajectory verification fails | Adopt classical fallback trajectory |
| Model inference timeout / SoC fault | Safety MCU takes over, MRM stop |
| Persistent anomaly | Degrade + request takeover |

### 11.4 Compliance & Ethics

Complies with GB/T, UN-R157, etc.; training data compliance (privacy desensitization, face/license-plate blurring, interface with Project 16 cybersecurity); decisions auditable and traceable; avoid data bias leading to discriminatory driving behavior.

---

## 12. Risks & Mitigations

| Risk | Level | Impact | Mitigation |
|------|------|------|------|
| End-to-end uninterpretable, hard to prove safe | High | Cannot get approval / bear liability | Guardian + classical fallback, interpretable intermediate representations, formal verification |
| Distribution shift / causal confusion | High | Copy history, behavior degradation | Closed-loop RL, history perturbation, contrastive learning, shadow validation |
| Insufficient long-tail data | High | Failure in rare scenarios | World model generation, active learning, hard-example mining |
| Insufficient vehicle-side compute | High | Latency over limit / downgraded config | Quantization distillation, architecture lightweighting, joint selection with Project 10 |
| sim2real gap | Medium | Good in simulation, poor on real vehicle | World model improving realism, sim2real calibration, shadow verification |
| Training cost / compute ROI | Medium | Budget overrun | Scaling Law guides investment, data mixing ratio optimization |
| Unclear fallback boundary/liability with Project 08 | Medium | Arbitration conflict | Define clear Guardian arbitration protocol: classical planning-control is the final safety gate |
| Data compliance / privacy | Medium | Legal risk | Desensitization pipeline, compliance audit (Project 16) |

---

## 13. Cost & Resource Budget

| Category | Item | Budget (10k CNY/year) |
|------|------|--------------|
| Personnel | 33-person team | 1650 |
| Training compute | GPU cluster (512+ cards) depreciation/electricity/cloud | 4500 |
| Data storage/bandwidth | PB-scale data lake (cost shared with 11) | 600 |
| Simulation compute | Closed-loop simulation (shared with 13) | 500 |
| Vehicle-side validation | Shadow/gray-release fleet (shared with 14) | 400 |
| Software/tools | Framework support, commercial licenses | 100 |
| **Total** | — | **~7750** |

> Note: Compute is the main cost item; investment pace must be guided by Scaling Law and data ROI, avoiding blindly stacking compute.

---

## 14. Deliverables

1. **End-to-End Model**: One-stage/two-stage model weights + training/inference code + version ledger.
2. **World Model**: Generative simulation model + pre-training backbone + controllable generation interface (interface with Project 13).
3. **Guardian Safety Fallback Module**: Trajectory verification + uncertainty/OOD + arbitration logic (interface with Project 08).
4. **Training Platform and Pipeline**: Distributed training, data mixing ratio, hard-example mining process.
5. **Vehicle-Side Deployment Package**: Quantized model + inference engine (interface with Project 10), including compute/latency report.
6. **Evaluation System**: Open-loop/closed-loop/shadow evaluation suite + metric dashboard.
7. **Safety and Interpretability Documents**: SOTIF analysis, safety concept, interpretability scheme, compliance review materials (interface with 17).

---

## 15. Acceptance Criteria

### 15.1 Functional Acceptance

- One-stage end-to-end runs through the full pipeline in urban NOA, with intermediate representation visualization usable.
- World model can generate long-tail scenarios and connect to Simulation 13 closed-loop evaluation.
- Guardian fallback/rollback/degradation all triggerable and conform to design.

### 15.2 Performance Acceptance (Quantified Thresholds)

| Metric | Acceptance Threshold |
|------|---------|
| Inference latency P99 | ≤ 150 ms |
| Inference frequency | ≥ 10 Hz |
| Urban MPI (gray release) | ≥ 50 km |
| Urban MPI (SOP) | ≥ 200 km |
| End-to-end trajectory adoption rate | ≥ 90% |
| Simulation collision rate | < 0.1 times/1000km |
| OOD detection rate | ≥ 95% |
| World model video FID | ≤ 25 |
| Occupancy prediction IoU (3s) | ≥ 0.6 |
| Pre-training annotation efficiency gain | ≥ 30% |

### 15.3 Safety Acceptance

- Pass system-level functional safety assessment (E2E + Guardian + classical fallback achieving ASIL-D safety goal).
- Pass SOTIF review, with OOD/ODD monitoring and unknown-unsafe governance mechanisms complete.
- Pass Project 17 safety approval process, obtain gray-release/mass-production approval conclusion.
- Pass training data compliance audit (privacy desensitization, interface with Project 16).

### 15.4 Closed-Loop Acceptance

- Data collection→mining→annotation→training→simulation→shadow→gray-release self-evolving closed-loop runs through.
- Shadow mode disagreement continuously declines, dangerous-disagreement governance coverage ≥ 95%.
- World model synthetic scenarios ≥ 30% of training set, sim2real closed-loop metric difference ≤ 10%.
