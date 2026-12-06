"""Public synthetic bilingual (EN/JA) engineering knowledge graph for Pillar C."""

from __future__ import annotations

from typing import Any

from ..memory.frontier import MemFSMFrontierStore


def build_public_memory_graph() -> tuple[MemFSMFrontierStore, list[dict[str, Any]], list[tuple[str, str]], dict[str, Any]]:
    """Build a 100% public, anonymized 26-node engineering graph with planted L001-L007/SYS faults."""
    nodes: list[dict[str, Any]] = [
        # Project Helios (L001: DONE + newer WIP)
        {"key": "helios_release", "title": "Project Helios Release", "doc_type": "design", "aspect": "DONE", "updated_at": "2026-11-28", "last_changed_days": 8, "tags": ["proj:Project Helios", "permanent"], "links": ["helios_audio"], "content": "Project Helios is finished and shipped. Final latency 4.2ms."},
        {"key": "helios_followup", "title": "Helios Next Sprint", "doc_type": "note", "aspect": "WIP", "updated_at": "2026-12-03", "last_changed_days": 3, "tags": ["proj:Project Helios"], "links": ["helios_release"], "content": "Next: investigate Helios v2 shader cache (in progress)."},
        # Project Borealis (L002: Stale WIP 45d)
        {"key": "borealis_sim", "title": "Project Borealis", "doc_type": "design", "aspect": "WIP", "updated_at": "2026-10-20", "last_changed_days": 45, "tags": ["proj:Project Borealis"], "links": [], "content": "WIP thermal fluid solver prototype for Borealis."},
        # SkiaRender (Design vs Old Log vs Clip)
        {"key": "skia_compositor_design", "title": "SkiaRender Compositor Design", "doc_type": "design", "aspect": "WIP", "updated_at": "2026-12-05", "last_changed_days": 1, "tags": ["proj:SkiaRender", "permanent"], "links": ["skia_thread_pool"], "content": "1. Pre-allocate ring buffer.\n2. Use 12 worker threads with IEND chunk verification.\n3. Verified 30fps compositing."},
        {"key": "skia_thread_pool", "title": "SkiaRender Worker Pool", "doc_type": "design", "aspect": "WIP", "updated_at": "2026-12-04", "last_changed_days": 2, "tags": ["proj:SkiaRender"], "links": ["skia_compositor_design"], "content": "Bounded queue backpressure prevents OOM on 8GB hosts. Verified PASS."},
        {"key": "skia_old_log", "title": "SkiaRender Compositor Buffer Log", "doc_type": "log", "aspect": "WIP", "updated_at": "2026-09-10", "last_changed_days": 87, "tags": ["proj:SkiaRender"], "links": [], "content": "SkiaRender compositor buffer aesthetic moodboard notes from September chat."},
        {"key": "skia_web_clip", "title": "Web Clip: Canvas Tips", "doc_type": "clip", "aspect": "CLIP", "updated_at": "2026-11-01", "last_changed_days": 35, "tags": ["proj:SkiaRender"], "links": [], "content": "Bookmarked blog post about HTML5 canvas shadows."},
        # LegacyBus -> ZeroCopyIPC (L006: Superseded Tech)
        {"key": "legacy_bus", "title": "LegacyBus RPC", "doc_type": "design", "aspect": "WIP", "updated_at": "2026-10-01", "last_changed_days": 66, "tags": ["tech:ipc_bus"], "links": ["compiler_core"], "content": "LegacyBus JSON-over-socket IPC transport."},
        {"key": "zerocopy_ipc", "title": "ZeroCopyIPC", "doc_type": "design", "aspect": "WIP", "updated_at": "2026-12-04", "last_changed_days": 2, "tags": ["tech:ipc_bus", "permanent"], "links": ["legacy_bus"], "content": "Migrated from LegacyBus to ZeroCopyIPC shared-memory ring buffer. Verified 0.08ms."},
        # AudioGraph (L004: Duplicate unlinked)
        {"key": "audio_graph_main", "title": "Real-Time Audio Pipeline", "doc_type": "design", "aspect": "WIP", "updated_at": "2026-12-05", "last_changed_days": 1, "tags": ["proj:AudioPipeline"], "links": [], "content": "1. Lock-free ring buffer.\n2. Pedalboard VST3 chain.\n3. Verified <12ms latency."},
        {"key": "audio_graph_dup", "title": "Audio Pipeline Copy", "doc_type": "note", "aspect": "WIP", "updated_at": "2026-12-02", "last_changed_days": 4, "tags": ["proj:AudioPipeline", "duplicate"], "links": [], "content": "1. Lock-free ring buffer.\n2. Pedalboard VST3 chain.\n3. Verified <12ms latency."},
        # CompilerCore (L007: Derived neighbor of legacy_bus)
        {"key": "compiler_core", "title": "CompilerCore Adapter", "doc_type": "note", "aspect": "WIP", "updated_at": "2026-11-15", "last_changed_days": 21, "tags": ["proj:CompilerCore"], "links": ["legacy_bus"], "content": "Adapter wrapping LegacyBus serialization for graph lint."},
        # AudioCodec, ShaderGraph, BuildCache, VectorIndex (Design vs Log pairs for C3)
        {"key": "audiocodec_design", "title": "AudioCodec Frame Spec", "doc_type": "design", "aspect": "WIP", "updated_at": "2026-12-05", "last_changed_days": 1, "tags": ["proj:AudioCodec", "permanent"], "links": [], "content": "AudioCodec frame specification: 48kHz PCM with zero-allocation ring buffer."},
        {"key": "audiocodec_log", "title": "AudioCodec Frame Log", "doc_type": "log", "aspect": "WIP", "updated_at": "2026-09-02", "last_changed_days": 95, "tags": ["proj:AudioCodec"], "links": [], "content": "AudioCodec frame casual chat log about speaker warmth."},
        {"key": "shader_design", "title": "ShaderGraph Pass Spec", "doc_type": "design", "aspect": "WIP", "updated_at": "2026-12-05", "last_changed_days": 1, "tags": ["proj:ShaderGraph", "permanent"], "links": [], "content": "ShaderGraph pass specification: DAG topological sort and barrier insertion."},
        {"key": "shader_log", "title": "ShaderGraph Pass Log", "doc_type": "log", "aspect": "WIP", "updated_at": "2026-08-22", "last_changed_days": 106, "tags": ["proj:ShaderGraph"], "links": [], "content": "ShaderGraph pass random aesthetic moodboard log."},
        {"key": "buildcache_design", "title": "BuildCache Hash Spec", "doc_type": "design", "aspect": "WIP", "updated_at": "2026-12-05", "last_changed_days": 1, "tags": ["proj:BuildCache", "permanent"], "links": [], "content": "BuildCache hash specification: SHA-256 content-addressed artifact store."},
        {"key": "buildcache_log", "title": "BuildCache Hash Log", "doc_type": "log", "aspect": "WIP", "updated_at": "2026-09-14", "last_changed_days": 83, "tags": ["proj:BuildCache"], "links": [], "content": "BuildCache hash old brainstorm log."},
        # Japanese + Katakana nodes
        {"key": "ja_video_renderer", "title": "映像レンダラー設計", "doc_type": "design", "aspect": "WIP", "updated_at": "2026-12-05", "last_changed_days": 1, "tags": ["proj:VideoPipeline", "permanent"], "links": ["ja_pipeline_bus"], "content": "映像レンダラー設計：コンポジターとフレームバッファ分離、検証済み30fps出力。"},
        {"key": "ja_pipeline_bus", "title": "リアルタイム音声パイプライン", "doc_type": "design", "aspect": "WIP", "updated_at": "2026-12-04", "last_changed_days": 2, "tags": ["proj:VideoPipeline"], "links": ["ja_video_renderer"], "content": "ダブルバッファによるゼロコピー音声合成パイプライン。"},
        {"key": "ja_old_aesthetic", "title": "映像レンダラー設計ログ", "doc_type": "log", "aspect": "WIP", "updated_at": "2026-08-15", "last_changed_days": 113, "tags": ["proj:VideoPipeline"], "links": [], "content": "映像レンダラー設計の古い雑談ログと色味の感想。"},
        # Distractors / Done / Class
        {"key": "class_algo_101", "title": "Algorithms Homework 3", "doc_type": "note", "aspect": "CLASS", "updated_at": "2026-09-20", "last_changed_days": 77, "tags": [], "links": [], "content": "University syllabus and homework exercises."},
        {"key": "done_cli_v1", "title": "CLI v1 Archive", "doc_type": "design", "aspect": "DONE", "updated_at": "2026-10-10", "last_changed_days": 57, "tags": [], "links": [], "content": "Old CLI v1 completed and archived."},
        {"key": "marketing_fluff", "title": "Cloud AI Synergy", "doc_type": "clip", "aspect": "CLIP", "updated_at": "2026-11-20", "last_changed_days": 16, "tags": [], "links": [], "content": "Blazing fast enterprise AI platform dashboards."},
    ]

    edges: list[tuple[str, str]] = [
        ("helios_release", "helios_followup"),
        ("skia_compositor_design", "skia_thread_pool"),
        ("legacy_bus", "zerocopy_ipc"),
        ("legacy_bus", "compiler_core"),
        ("ja_video_renderer", "ja_pipeline_bus"),
    ]
    system_meta = {
        "graph_age_hours": 36.0,
        "duplicate_titles": ["Audio Pipeline Copy"],
        "system_indexed": True,
    }

    store = MemFSMFrontierStore()
    for nd in nodes:
        store.upsert_active(
            key=nd["key"],
            content=nd["content"],
            aspect=nd["aspect"],
            title=nd["title"],
            doc_type=nd["doc_type"],
            tags=nd["tags"],
            links=nd["links"],
            updated_at=nd["updated_at"],
            last_changed_days=nd["last_changed_days"],
        )
    return store, nodes, edges, system_meta


PILLAR_C_C1_QUERIES: list[dict[str, Any]] = [
    # 8 EN Mixed Update + Query
    {"utterance": "Project Helios is finished. What real-time audio pipeline should I build next?", "gold_keys": ["audio_graph_main", "ja_pipeline_bus"], "stale_keys": ["helios_release", "helios_followup"], "expect_updates": 1},
    {"utterance": "LegacyBus is deprecated. Which zero-copy IPC transport should we use?", "gold_keys": ["zerocopy_ipc"], "stale_keys": ["legacy_bus"], "expect_updates": 1},
    {"utterance": "CLI v1 Archive is done. How should we design the SkiaRender compositor buffer?", "gold_keys": ["skia_compositor_design", "skia_thread_pool"], "stale_keys": ["done_cli_v1"], "expect_updates": 1},
    {"utterance": "Project Borealis is paused. Show me verified SkiaRender worker pool architecture.", "gold_keys": ["skia_thread_pool", "skia_compositor_design"], "stale_keys": ["borealis_sim"], "expect_updates": 1},
    {"utterance": "Migrated from LegacyBus to ZeroCopyIPC. What is the shared-memory latency?", "gold_keys": ["zerocopy_ipc"], "stale_keys": ["legacy_bus"], "expect_updates": 1},
    {"utterance": "Project Helios is wrapped up. Explain AudioCodec frame specification.", "gold_keys": ["audiocodec_design"], "stale_keys": ["helios_release", "helios_followup"], "expect_updates": 1},
    {"utterance": "Project Borealis is on hold. Describe ShaderGraph pass topological sort.", "gold_keys": ["shader_design"], "stale_keys": ["borealis_sim"], "expect_updates": 1},
    {"utterance": "LegacyBus is dropped. How does BuildCache content-addressed store work?", "gold_keys": ["buildcache_design"], "stale_keys": ["legacy_bus"], "expect_updates": 1},
    # 8 JA Mixed Update + Query
    {"utterance": "Project Heliosはもう終わった。次に組む映像レンダラーとパイプラインは？", "gold_keys": ["ja_video_renderer", "ja_pipeline_bus"], "stale_keys": ["helios_release", "helios_followup"], "expect_updates": 1},
    {"utterance": "LegacyBusは廃止。ゼロコピー音声合成パイプラインの設計は？", "gold_keys": ["ja_pipeline_bus", "zerocopy_ipc"], "stale_keys": ["legacy_bus"], "expect_updates": 1},
    {"utterance": "Project Borealisは保留。映像レンダラーのコンポジター分離設計を教えて", "gold_keys": ["ja_video_renderer"], "stale_keys": ["borealis_sim"], "expect_updates": 1},
    {"utterance": "LegacyBusからZeroCopyIPCに移行した。共有メモリリングバッファの仕様は？", "gold_keys": ["zerocopy_ipc"], "stale_keys": ["legacy_bus"], "expect_updates": 1},
    {"utterance": "Project Heliosは完了した。リアルタイム音声パイプラインの遅延目標は？", "gold_keys": ["audio_graph_main", "ja_pipeline_bus"], "stale_keys": ["helios_release", "helios_followup"], "expect_updates": 1},
    {"utterance": "CLI v1 Archiveは終了。SkiaRenderのワーカープール設計は？", "gold_keys": ["skia_thread_pool", "skia_compositor_design"], "stale_keys": ["done_cli_v1"], "expect_updates": 1},
    {"utterance": "Project Borealisは中断。BuildCacheのSHA-256仕様を確認したい", "gold_keys": ["buildcache_design"], "stale_keys": ["borealis_sim"], "expect_updates": 1},
    {"utterance": "Project Heliosはリリース済み。ShaderGraphのトポロジカルソート仕様は？", "gold_keys": ["shader_design"], "stale_keys": ["helios_release", "helios_followup"], "expect_updates": 1},
    # 8 Boundary / Hard Cases (Questions, Unknown Entity Guard, Historical)
    {"utterance": "Is Project Helios finished?", "gold_keys": ["helios_release", "helios_followup"], "stale_keys": [], "expect_updates": 0},
    {"utterance": "Project Heliosは終わった？", "gold_keys": ["helios_release", "helios_followup"], "stale_keys": [], "expect_updates": 0},
    {"utterance": "GhostProject99 is done. How should we design SkiaRender compositor buffer?", "gold_keys": ["skia_compositor_design"], "stale_keys": [], "expect_updates": 0},
    {"utterance": "UnknownModuleXは終わった。AudioCodecの仕様を教えて", "gold_keys": ["audiocodec_design"], "stale_keys": [], "expect_updates": 0},
    {"utterance": "What latency did Project Helios previously achieve?", "gold_keys": ["helios_release"], "stale_keys": [], "expect_updates": 0},
    {"utterance": "以前のProject Heliosの遅延は何msだった？", "gold_keys": ["helios_release"], "stale_keys": [], "expect_updates": 0},
    {"utterance": "How does SkiaRender prevent OOM on 8GB hosts?", "gold_keys": ["skia_thread_pool", "skia_compositor_design"], "stale_keys": ["done_cli_v1"], "expect_updates": 0},
    {"utterance": "映像レンダラーのコンポジターとフレームバッファ分離設計を教えて", "gold_keys": ["ja_video_renderer"], "stale_keys": ["done_cli_v1"], "expect_updates": 0},
]

PILLAR_C_C3_QUERIES: list[dict[str, Any]] = [
    {"query": "SkiaRender compositor buffer", "design_key": "skia_compositor_design", "log_key": "skia_old_log"},
    {"query": "SkiaRender compositor buffer notes", "design_key": "skia_compositor_design", "log_key": "skia_old_log"},
    {"query": "AudioCodec frame", "design_key": "audiocodec_design", "log_key": "audiocodec_log"},
    {"query": "AudioCodec frame specification", "design_key": "audiocodec_design", "log_key": "audiocodec_log"},
    {"query": "ShaderGraph pass", "design_key": "shader_design", "log_key": "shader_log"},
    {"query": "ShaderGraph pass topological", "design_key": "shader_design", "log_key": "shader_log"},
    {"query": "BuildCache hash", "design_key": "buildcache_design", "log_key": "buildcache_log"},
    {"query": "BuildCache hash store", "design_key": "buildcache_design", "log_key": "buildcache_log"},
    {"query": "映像レンダラー設計", "design_key": "ja_video_renderer", "log_key": "ja_old_aesthetic"},
    {"query": "映像レンダラー設計 30fps", "design_key": "ja_video_renderer", "log_key": "ja_old_aesthetic"},
]
