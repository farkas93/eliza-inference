# Immutable runtime contracts used by setup and the medium launcher.
LLAMA_LEGACY_MTP_REVISION="6fcaa16f4b360649933a54d1f91ad40ed35c0e11"
# Includes Qwen4Exp MTP, subsequent QSA fixes, and the November KV-shift fix.
LLAMA_QWEN4_MTP_REVISION="6023692b1e13a6d4ee6b93f989c4713e474e6165"
# EXPERIMENTAL PREVIEW — TEMPORARY: Dory2.0 (looped GDP model) is not in a
# llama.cpp release. Mainline support is pending ggml-org/llama.cpp#32765 and
# #32766; until those ship, the shan18 fork branch nemotron-academia is pinned.
# Removal plan: docs/desktop-node.md ("Muse Glimmer 1.5 and Dory2.0").
LLAMA_DORY_REPO="https://github.com/shan18/llama.cpp"
LLAMA_DORY_REVISION="c7a2009584dce855eb7dece379010e89f1ceb521"
