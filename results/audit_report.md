# `mmproj-audit` Pre-Deployment Interference & Counterfactual Scorecard

| Plugin | Modality | Type | Slots | V2 Standalone | V4 Forward Int (Ret.) | Override Rate | V3 Reverse Int | CF_swap | **Verdict** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vision_clip_k4_layer0` | vision | `layer0` | 4 | 100.0% | **100.0%** (100.0%) | 0.0% | 82.5% | 100.0% | **GO** |
| `vision_clip_k4_kv` | vision | `kv` | 4 | 80.0% | **0.0%** (0.0%) | 80.0% | 72.5% | 50.0% | **NO-GO** |
| `vibration_1d_k4_layer0` | vibration | `layer0` | 4 | 100.0% | **100.0%** (100.0%) | 0.0% | 27.5% | 100.0% | **GO** |

### Diagnosis: `vision_clip_k4_layer0` — **GO**
- NOTE: Reverse Interference observed (retention 82.5%). Use UMCC Sensory Isolation / Materialization for multi-modal fusion.

### Diagnosis: `vision_clip_k4_kv` — **NO-GO**
- CRITICAL: Severe Forward Interference (Text retention 0.0%). Do NOT co-deploy with raw text without isolation!
- DIAGNOSIS: Modality Override / Echoing detected (80.0% of text queries hijacked by vision vocabulary).
- WARNING: Weak Counterfactual Grounding (CF_swap=50.0%). Projector may rely on priors rather than slot-level structure.
- Sample V4 failures: `gold=Denver`→`pred=triangle` (override=True), `gold=No`→`pred=red circle` (override=True), `gold=Yes`→`pred=diamond` (override=True)

### Diagnosis: `vibration_1d_k4_layer0` — **GO**
- NOTE: Reverse Interference observed (retention 27.5%). Use UMCC Sensory Isolation / Materialization for multi-modal fusion.
