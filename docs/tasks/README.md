# Task Guides

Each guide describes one SURE-EVAL task, including supported metrics, concrete
pipeline IDs, pipeline nodes, input/output formats, and CLI examples.

Task guides use canonical reported metrics (`metric`) first. When a task needs
a compatibility selector or method selector, the guide lists that separately
from the concrete `pipeline_id`. Generated descriptions also expose relative
`task_config_path` / `route_config_path`, `script_entrypoint`, and `executor`
fields so users and agents can trace a route back to implementation code.

Use `sure-eval metric routes <task> ...` for live route discovery. For the
committed machine-readable inventory of registered atomic routes and curated
multi-metric bundles, see [Pipeline Catalog](../pipeline_catalog.md).

- [ASR — Automatic Speech Recognition](./asr.md)
- [S2TT — Speech-to-Text Translation](./s2tt.md)
- [SD — Speaker Diarization](./sd.md)
- [SV — Speaker Verification](./sv.md)
- [SA-ASR — Speaker-Aware ASR](./sa_asr.md)
- [TTS — Text-to-Speech](./tts.md)
- [TTA — Text-to-Audio](./tta.md)
- [VC — Voice Conversion](./vc.md)
- [SE — Speech Enhancement](./se.md)
- [RIR — RIR Estimation and Spatial Audio](./rir.md)
- [TSE — Target Speaker Extraction](./tse.md)
- [Classification / SER / GR](./classification.md)
- [KWS — Keyword Spotting](./kws.md)
- [VAD — Voice Activity Detection](./vad.md)
- [FULL_DUPLEX — Full-Duplex Dialogue Timing](./full_duplex.md)
- [DOA — Direction of Arrival](./doa.md)
- [MER — Music Emotion Recognition](./mer.md)
- [LID — Spoken Language Identification](./lid.md)
- [SLU — Spoken Language Understanding](./slu.md)

## Visual benchmark tasks

These nine tasks share the [Vision Question Answering Contract](../contracts/vision_question_answering.md).
`vqa` names the shared family and contract; select a concrete task below for scoring.

- [MME](./mme.md) — `mme`
- [MMBench](./mmbench.md) — `mmbench`
- [MMMU](./mmmu.md) — `mmmu`
- [MathVista](./mathvista.md) — `mathvista`
- [OCRBench](./ocrbench.md) — `ocrbench`
- [DocVQA](./docvqa.md) — `docvqa`
- [ChartQA](./chartqa.md) — `chartqa`
- [CV-Bench 2D](./cvbench_2d.md) — `cvbench_2d`
- [CV-Bench 3D](./cvbench_3d.md) — `cvbench_3d`
