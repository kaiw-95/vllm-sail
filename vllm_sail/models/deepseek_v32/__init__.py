# SPDX-License-Identifier: Apache-2.0
"""SAIL's DeepSeek V3.2 and GLM DSA main models and shared MTP draft.

The backbone and decoder follow vLLM's ``models/deepseek_v32/nvidia/model.py``
at baf1dbedbdfdd45ef1f77740c7a9752b520998c0. Both use the shared MLA
wrapper and checkpoint loader from ``model_executor.models.deepseek_v2`` so
the PPU indexer produces the query and cache formats its sparse backend uses.
The draft reuses the decoder and the DeepSeek MTP checkpoint loader.
"""
